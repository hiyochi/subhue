from __future__ import annotations

from typing import Any

from ..schema.fx_plan import FxPlan
from ..schema.ir import Segment, split_graphemes
from .color_math import ass_bgr, ass_style_color


def ass_time(ms: int) -> str:
    ms = max(0, int(ms))
    cs = (ms // 10) % 100
    total_s = ms // 1000
    s = total_s % 60
    m = (total_s // 60) % 60
    h = total_s // 3600
    return f"{h}:{m:02d}:{s:02d}.{cs:02d}"


def escape_ass_text(text: str) -> str:
    return text.replace("\\", "\\\u200b").replace("{", "｛").replace("}", "｝").replace("\r", "").replace("\n", "\\N")


def _sanitize_ass_field(value: str) -> str:
    return str(value).replace("\r", "").replace("\n", " ").replace(",", " ").replace("{", "｛").replace("}", "｝")


def style_line(
    name: str,
    font: str,
    size: int,
    primary: str,
    outline_color: str,
    outline_width: float,
    shadow: float,
    alignment: int = 2,
    bold: bool = True,
    spacing: float = 0.0,
) -> str:
    return (
        f"Style: {_sanitize_ass_field(name)},{_sanitize_ass_field(font)},{size},{ass_style_color(primary)},{ass_style_color(primary)},"
        f"{ass_style_color(outline_color)},&H60000000,{-1 if bold else 0},0,0,0,100,100,"
        f"{spacing},0,1,{outline_width},{shadow},{alignment},40,40,0,1"
    )


def dialogue(
    layer: int,
    start_ms: int,
    end_ms: int,
    style: str,
    name: str,
    margin_v: int,
    effect: str,
    text: str,
    margin_h: int = 40,
) -> str:
    return (
        f"Dialogue: {layer},{ass_time(start_ms)},{ass_time(end_ms)},{_sanitize_ass_field(style)},{_sanitize_ass_field(name)},"
        f"{margin_h},{margin_h},{margin_v},{_sanitize_ass_field(effect)},{text}"
    )


def words_timing_healthy(seg: Segment) -> bool:
    words = seg.words or []
    seg_dur = max(1, seg.end_ms - seg.start_ms)
    max_gap_ms = max(350, int(seg_dur * 0.25))
    prev_end = seg.start_ms
    for w in words:
        if w.end_ms - w.start_ms < 20:
            return False
        if w.start_ms - prev_end > max_gap_ms:
            return False
        prev_end = max(prev_end, w.end_ms)
    return True


def grapheme_kf_durations(seg: Segment) -> list[int]:
    """Allocate karaoke \\kf centiseconds across graphemes using aligned words when healthy."""
    graphemes = split_graphemes(seg.text)
    if not graphemes:
        return []
    total_cs = max(len(graphemes), (seg.end_ms - seg.start_ms) // 10)
    words = seg.words or []
    if words and words_timing_healthy(seg):
        norm_text = "".join(g for g in graphemes if not g.isspace()).lower()
        norm_words = "".join(ch for w in words for ch in w.text if not ch.isspace()).lower()
        if norm_text and norm_words == norm_text:
            cs_out: list[int] = []
            cursor_g = 0
            cursor_ms = seg.start_ms
            for w_idx, w in enumerate(words):
                while cursor_g < len(graphemes) and graphemes[cursor_g].isspace():
                    gap_cs = max(0, (w.start_ms - cursor_ms) // 10) if cursor_ms < w.start_ms else 0
                    cs_out.append(gap_cs)
                    cursor_ms += gap_cs * 10
                    cursor_g += 1
                w_gs = split_graphemes("".join(ch for ch in w.text if not ch.isspace()))
                w_len = max(len(w_gs), 1)
                w_end_ms = seg.end_ms if w_idx == len(words) - 1 else w.end_ms
                span_cs = max(w_len, (max(w_end_ms, cursor_ms) - cursor_ms) // 10)
                base, rem = divmod(span_cs, w_len)
                for j in range(w_len):
                    cs_out.append(base + (1 if j < rem else 0))
                    cursor_g += 1
                cursor_ms = max(cursor_ms + span_cs * 10, w.end_ms)
            while cursor_g < len(graphemes):
                cs_out.append(0)
                cursor_g += 1
            if len(cs_out) == len(graphemes):
                return cs_out
    weights = [0.25 if g.isspace() else 1.0 for g in graphemes]
    weight_sum = sum(weights) or 1.0
    allocated = [max(1, round(total_cs * w / weight_sum)) for w in weights]
    diff = total_cs - sum(allocated)
    allocated[-1] = max(1, allocated[-1] + diff)
    return allocated


def star_drawing(size: int = 28) -> str:
    """Return ASS vector drawing commands for a 5-pointed star."""
    scale = size / 100.0
    pts = [
        (0, -50),
        (14, -16),
        (50, -15),
        (22, 8),
        (32, 44),
        (0, 23),
        (-32, 44),
        (-22, 8),
        (-50, -15),
        (-14, -16),
    ]
    scaled = [(round(x * scale), round(y * scale)) for x, y in pts]
    first = scaled[0]
    rest = " ".join(f"l {x} {y}" for x, y in scaled[1:])
    return f"{{\\p1}}m {first[0]} {first[1]} {rest}{{\\p0}}"


def segment_role(seg: Segment, plan: FxPlan) -> str | None:
    role = plan.segment_roles.get(seg.id)
    if role:
        return role
    if isinstance(seg.fx, dict) and seg.fx.get("role") in {"lyric", "chorus", "hook", "call", "mc"}:
        return str(seg.fx["role"])
    return None


def estimate_text_px(text: str, font_size: int, spacing: float) -> float:
    graphemes = split_graphemes(text)
    width = 0.0
    for g in graphemes:
        if g.isspace():
            width += font_size * 0.35
        elif ord(g[0]) < 128:
            width += font_size * 0.62
        else:
            width += font_size * 1.02
    return width + max(0, len(graphemes) - 1) * spacing


def build_extra_styles(
    plan: FxPlan,
    roles_used: set[str],
    *,
    scale_y: float,
    editable: bool,
) -> tuple[list[str], int, int]:
    accent_face = plan.accent_font or plan.font
    accent_bold = False if plan.accent_font else plan.bold
    chorus_size = plan.orig_style.font_size + max(1, round(2 * scale_y))
    hook_size = plan.orig_style.font_size + max(4, round(8 * scale_y))
    call_size = max(22, round(50 * scale_y))
    chorus_outline = plan.chorus_outline_color or plan.orig_style.outline_color
    extra_styles: list[str] = []
    if "chorus" in roles_used:
        extra_styles.append(
            style_line(
                "Chorus",
                plan.font,
                chorus_size,
                "#FFFFFF",
                chorus_outline,
                plan.orig_style.outline_width + 0.2,
                plan.orig_style.shadow,
                bold=plan.bold,
                spacing=plan.orig_style.spacing,
            )
        )
    if "hook" in roles_used:
        extra_styles.append(
            style_line(
                "Hook",
                accent_face,
                hook_size,
                "#FFFFFF",
                plan.accent_outline_color,
                plan.orig_style.outline_width + 0.6,
                plan.orig_style.shadow + 0.3,
                bold=accent_bold,
                spacing=max(plan.orig_style.spacing, 1.5),
            )
        )
    if plan.calls or "call" in roles_used:
        extra_styles.append(
            style_line(
                "Call",
                accent_face,
                call_size,
                "#FFFFFF",
                plan.accent_outline_color,
                4.0,
                1.5,
                alignment=8,
                bold=accent_bold,
                spacing=1.5,
            )
        )
    if plan.title_card and not editable:
        tc = plan.title_card
        extra_styles.append(
            style_line(
                "CardTitle",
                accent_face,
                max(22, round(52 * scale_y)),
                "#FFFFFF",
                tc.outline_color,
                3.8,
                1.5,
                alignment=7,
                bold=accent_bold,
                spacing=1.5,
            )
        )
        if tc.subtitle:
            extra_styles.append(
                style_line(
                    "CardSub",
                    plan.font,
                    max(14, round(28 * scale_y)),
                    tc.sub_color,
                    tc.text_outline_color,
                    2.5,
                    1.0,
                    alignment=7,
                    bold=plan.bold,
                    spacing=1.0,
                )
            )
    if (plan.title_card or ("hook" in roles_used and plan.hook_stars)) and not editable:
        vec_outline = plan.title_card.outline_color if plan.title_card else plan.accent_outline_color
        extra_styles.append(
            style_line("CardVector", "Arial", 40, "#FFFFFF", vec_outline, 2.0, 0.0, alignment=5, bold=False)
        )
    return extra_styles, hook_size, call_size


def render_title_card(plan: FxPlan, *, scale_y: float) -> list[str]:
    tc = plan.title_card
    if not tc or tc.end_ms <= tc.start_ms:
        return []
    bar_h = round(92 * scale_y)
    bar_w = max(4, round(8 * scale_y))
    bar_x = round(54 * scale_y)
    bar_y = round(42 * scale_y)
    star_x = round(96 * scale_y)
    star_y = round(76 * scale_y)
    tx0, tx1 = round(114 * scale_y), round(132 * scale_y)
    ty_title = round(34 * scale_y)
    ty_sub = round(92 * scale_y)
    bar_shape = f"{{\\p1}}m 0 0 l {bar_w} 0 l {bar_w} {bar_h} l 0 {bar_h}{{\\p0}}"
    out = [
        dialogue(
            plan.layer("harmony"),
            tc.start_ms,
            tc.end_ms,
            "CardVector",
            "TitleCard",
            0,
            "title_card#fx",
            rf"{{\an7\pos({bar_x},{bar_y})\1c&H{ass_bgr(tc.accent_color)}&\3c&H00FFFFFF&\bord2\blur1\fad(300,450)}}{bar_shape}",
            0,
        ),
        dialogue(
            plan.layer("harmony") + 1,
            tc.start_ms + 150,
            tc.end_ms,
            "CardVector",
            "TitleCard",
            0,
            "title_card#fx",
            rf"{{\an5\pos({star_x},{star_y})\1c&H{ass_bgr(tc.star_color)}&\3c&H{ass_bgr(tc.accent_color)}&\bord2\blur1.5\fad(300,450)"
            r"\t(0,600,\frz360)\t(600,1200,\fscx118\fscy118)\t(1200,1800,\fscx100\fscy100)}"
            + star_drawing(max(18, round(34 * scale_y))),
            0,
        ),
        dialogue(
            plan.layer("harmony") + 1,
            tc.start_ms,
            tc.end_ms,
            "CardTitle",
            "TitleCard",
            0,
            "title_card#fx",
            rf"{{\an7\move({tx0},{ty_title},{tx1},{ty_title},0,360)\fad(300,450)}}{escape_ass_text(tc.title)}",
            0,
        ),
    ]
    if tc.subtitle:
        out.append(
            dialogue(
                plan.layer("harmony") + 1,
                tc.start_ms + 150,
                tc.end_ms,
                "CardSub",
                "TitleCard",
                0,
                "title_card#fx",
                rf"{{\an7\move({tx0 + 2},{ty_sub},{tx1 + 2},{ty_sub},0,380)\fad(300,450)}}{escape_ass_text(tc.subtitle)}",
                0,
            )
        )
    return out


def render_calls(plan: FxPlan, *, scale_y: float) -> list[str]:
    beat_pop = r"\t(0,100,\fscx114\fscy114)\t(100,260,\fscx100\fscy100)"
    call_margin_v = round(44 * scale_y)
    out: list[str] = []
    for c_idx, badge in enumerate(plan.calls):
        if badge.end_ms <= badge.start_ms or not badge.text.strip():
            continue
        color_tag = rf"\1c&H{ass_bgr(plan.accent_color)}&" if badge.accent else ""
        out.append(
            dialogue(
                plan.layer("harmony"),
                badge.start_ms,
                badge.end_ms,
                "Call",
                "Call",
                call_margin_v,
                f"call_{c_idx + 1}#fx",
                rf"{{\fad(80,90){color_tag}{beat_pop}}}{escape_ass_text(badge.text.strip())}",
                40,
            )
        )
    return out


def render_call_segment(seg: Segment, plan: FxPlan, speaker_name: str, *, scale_y: float) -> str:
    beat_pop = r"\t(0,100,\fscx114\fscy114)\t(100,260,\fscx100\fscy100)"
    call_margin_v = round(44 * scale_y)
    return dialogue(
        plan.layer("harmony"),
        seg.start_ms,
        seg.end_ms,
        "Call",
        speaker_name,
        call_margin_v,
        f"{seg.id}#fx",
        rf"{{\fad(80,90)\1c&H{ass_bgr(plan.accent_color)}&{beat_pop}}}{escape_ass_text(seg.text)}",
        40,
    )


def render_hook_stars(
    seg: Segment,
    plan: FxPlan,
    speaker_name: str,
    *,
    play_x: int,
    y_block_top: int,
    y_block_bottom: int,
    hook_size: int,
    scale_y: float,
) -> list[str]:
    dur_ms = max(200, seg.end_ms - seg.start_ms)
    mid_ms = dur_ms // 2
    est_w = estimate_text_px(seg.text, hook_size, max(plan.orig_style.spacing, 1.5))
    offset = max(round(120 * scale_y), round(est_w / 2 + 44 * scale_y))
    sx_pair = (
        max(round(36 * scale_y), play_x // 2 - offset),
        min(play_x - round(36 * scale_y), play_x // 2 + offset),
    )
    star_y = round(y_block_top + (y_block_bottom - y_block_top) * 0.5)
    star_col = plan.title_card.accent_color if plan.title_card else plan.accent_outline_color
    out: list[str] = []
    for sx in sx_pair:
        out.append(
            dialogue(
                plan.layer("orig"),
                seg.start_ms,
                seg.end_ms,
                "CardVector",
                speaker_name,
                0,
                f"{seg.id}#fx",
                rf"{{\an5\pos({sx},{star_y})\1c&H{ass_bgr(plan.accent_color)}&\3c&H{ass_bgr(star_col)}&\bord2\blur1.5\fad(150,180)"
                rf"\t(0,{mid_ms},\frz180\fscx125\fscy125)\t({mid_ms},{dur_ms},\frz360\fscx95\fscy95)}}"
                + star_drawing(max(16, round(28 * scale_y))),
                0,
            )
        )
    return out


def compute_gradient_sequence(
    spans: list[Any],
    fallback: list[str],
    grapheme_count: int,
    gradient_fn: Any,
) -> list[str]:
    seq: list[str] = []
    for idx in range(grapheme_count):
        color = None
        for span in spans:
            if span.start_grapheme <= idx < span.end_grapheme:
                length = max(span.end_grapheme - span.start_grapheme, 1)
                t = (idx - span.start_grapheme + 0.5) / length
                color = gradient_fn(span.colors, t)
                break
        if color is None:
            color = fallback[0] if len(fallback) == 1 else gradient_fn(fallback, (idx + 0.5) / max(grapheme_count, 1))
        seq.append(color)
    return seq
