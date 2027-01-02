from __future__ import annotations

import re
from typing import Any

from ..schema.fx_plan import FxPlan
from ..schema.ir import ColorSpan, Segment, Speaker, TranscriptIR, split_graphemes
from .ass_fx import (
    _font_libass_metrics,
    _place_top_rect,
    ass_time,
    build_extra_styles,
    call_layout_metrics,
    compute_continuity_map,
    compute_gradient_sequence,
    dialogue,
    escape_ass_text,
    estimate_text_px,
    grapheme_kf_durations,
    measure_grapheme_positions,
    render_call_segment_lines,
    render_calls,
    render_char_fade_lines,
    render_char_karaoke_lines,
    render_focus_blur_tag,
    render_hook_split_tone,
    render_hook_stars,
    render_sparkle_particles,
    render_title_card,
    render_wipe_clip_tag,
    segment_role,
    style_line,
)
from .color_math import (
    ass_bgr,
    ass_color_tag,
    contrast_color,
    gradient_color,
    tint_outline,
)

__all__ = ["ASS_HEADER", "ass_time", "render_ass"]

ASS_HEADER = """[Script Info]
ScriptType: v4.00+
PlayResX: {play_x}
PlayResY: {play_y}
WrapStyle: 2
ScaledBorderAndShadow: yes
Collisions: Ignore
YCbCr Matrix: TV.709
"""

_escape_ass_text = escape_ass_text
_dialogue = dialogue
_style_line = style_line


_LATIN_ACCENT_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9'’,\-\.! ]*[A-Za-z0-9!]|[A-Za-z0-9]")


def _apply_auto_latin_accent(
    text: str,
    primary: list[str],
    spans: list[ColorSpan],
    accent_color: str,
) -> list[str]:
    """Tint embedded ASCII/Latin words inside CJK lines without overriding explicit color spans."""
    graphemes = split_graphemes(text)
    if not graphemes or not any(ord(g[0]) >= 0x2E80 for g in graphemes if g):
        return primary
    covered = [any(sp.start_grapheme <= idx < sp.end_grapheme for sp in spans) for idx in range(len(graphemes))]
    out = list(primary)
    accent = accent_color.upper()
    # Map code-point regex matches onto grapheme indices safely for ASCII runs.
    joined = "".join(graphemes)
    if len(joined) != len(graphemes):
        return primary
    for m in _LATIN_ACCENT_RE.finditer(joined):
        s, e = m.start(), m.end()
        while s < e and joined[s] == " ":
            s += 1
        while e > s and joined[e - 1] in " ,.-":
            e -= 1
        if s >= e or not any(ch.isalnum() for ch in joined[s:e]):
            continue
        for idx in range(s, e):
            if idx < len(out) and not covered[idx]:
                out[idx] = accent
    return out


def _render_accent_bar(
    seg: Segment,
    plan: FxPlan,
    speaker_name: str,
    *,
    play_x: int,
    y_bar: int,
    half_w: int,
    layer: int,
) -> str:
    """Emit a sleek centered diamond + expanding hairline rule under chorus/hook lines."""
    half = max(90, min(260, int(half_w)))
    gap = 12
    dia = 6
    draw = (
        f"m {-half} -1 l {-gap} -1 {-gap} 1 {-half} 1 {-half} -1 "
        f"m {gap} -1 l {half} -1 {half} 1 {gap} 1 {gap} -1 "
        f"m 0 {-dia} l {dia} 0 0 {dia} {-dia} 0 0 {-dia}"
    )
    bar_c = ass_bgr(plan.accent_bar_color)
    tags = (
        f"{{\\an7\\pos({play_x // 2},{y_bar})\\p1\\bord0\\shad0\\1c&H{bar_c}&\\1a&H34&"
        r"\fad(80,180)\fscx0\fscy100\t(0,260,\fscx100\fscy100)}"
    )
    return dialogue(layer, seg.start_ms, seg.end_ms, "Orig", speaker_name, 0, f"{seg.id}#fx", tags + draw + "{\\p0}", 0)


def _color_map_for_spans(
    text: str,
    spans: list[ColorSpan],
    fallback_colors: list[str],
    fallback_default: str,
    *,
    outline_mode: str = "outline",
    outline_color: str = "#101010",
    gradient_range: tuple[float, float] = (0.0, 1.0),
    colored_outline_mode: str = "fixed",
) -> tuple[list[str], list[str]]:
    """Return (primary_colors per grapheme, outline_colors per grapheme)."""
    graphemes = split_graphemes(text)
    n = len(graphemes)
    if not fallback_colors:
        fallback_colors = [fallback_default]
    g_lo, g_hi = gradient_range
    align_full = len(spans) == 1 and spans[0].start_grapheme == 0 and spans[0].end_grapheme >= n
    primary: list[str] = []
    covered: list[bool] = []
    for idx in range(n):
        color: str | None = None
        for span in spans:
            if span.start_grapheme <= idx < span.end_grapheme:
                length = max(span.end_grapheme - span.start_grapheme, 1)
                local_t = (idx - span.start_grapheme + 0.5) / length
                t = g_lo + local_t * (g_hi - g_lo) if align_full else local_t
                color = gradient_color(span.colors, t)
                break
        if color is None:
            local_t = (idx + 0.5) / max(n, 1)
            t = g_lo + local_t * (g_hi - g_lo)
            color = fallback_colors[0] if len(fallback_colors) == 1 else gradient_color(fallback_colors, t)
            covered.append(False)
        else:
            covered.append(True)
        primary.append(color.upper())
    outline: list[str] = []
    for idx, c in enumerate(primary):
        if outline_mode == "fill":
            outline.append(contrast_color([c]))
        elif covered[idx] and colored_outline_mode == "match":
            outline.append(c)
        elif covered[idx] and colored_outline_mode == "tint":
            outline.append(tint_outline(c))
        else:
            outline.append(outline_color)
    return primary, outline


def _wrap_runs(
    text: str,
    colors: list[str],
    breaks: list[int],
    *,
    outline_colors: list[str] | None = None,
    outline_field: int = 3,
    reset_outline: bool = False,
    emit_primary: bool = True,
    kf_centis: list[int] | None = None,
) -> str:
    graphemes = split_graphemes(text)
    if not graphemes:
        return ""
    break_set = set(breaks)
    parts: list[str] = []
    current_primary: str | None = None
    current_outline: str | None = None
    for idx, g in enumerate(graphemes):
        if idx in break_set:
            parts.append("\\N")
        if emit_primary:
            primary = colors[idx] if idx < len(colors) else "#FFFFFF"
            if primary != current_primary:
                parts.append(ass_color_tag(primary))
                current_primary = primary
        if outline_colors is not None:
            outline = outline_colors[idx]
            if outline != current_outline:
                parts.append(f"{{\\{outline_field}c&H{ass_bgr(outline)}&}}")
                current_outline = outline
        if kf_centis is not None and idx < len(kf_centis):
            parts.append(f"{{\\kf{kf_centis[idx]}}}")
        parts.append(escape_ass_text(g))
    return "".join(parts)


def _segment_fallback_colors(seg: Segment, speakers: dict[str, Speaker]) -> list[str]:
    colors: list[str] = []
    for sid in seg.speaker_ids:
        sp = speakers.get(sid)
        if sp and sp.style.color and sp.style.color.upper() not in colors:
            colors.append(sp.style.color.upper())
    return colors


_TRAILING_PUNCT = frozenset("，、。；：,.;:")
_INNER_CJK_PUNCT = frozenset("，、；")


def _span_palette_colors(spans: list[ColorSpan]) -> list[str]:
    colors: list[str] = []
    for sp in spans:
        for c in sp.colors:
            cu = c.upper()
            if cu not in colors:
                colors.append(cu)
    return colors


def _clean_render_text(
    text: str,
    *,
    is_cjk_target: bool,
    strip_trailing: bool,
    replace_inner_cjk: bool,
) -> str:
    """Apply index-preserving render-time punctuation cleanup without mutating IR."""
    if not text or (not strip_trailing and not replace_inner_cjk):
        return text
    gs = split_graphemes(text)
    if replace_inner_cjk and is_cjk_target:
        last_idx = len(gs) - 1
        # Keep strictly 1:1 grapheme replacement so breaks and color_spans never shift.
        gs = [" " if (g in _INNER_CJK_PUNCT and 0 < i < last_idx) else g for i, g in enumerate(gs)]
    if strip_trailing:
        while gs and gs[-1] in _TRAILING_PUNCT:
            # Preserve ellipses like "..." or "..".
            if gs[-1] == "." and len(gs) >= 2 and gs[-2] == ".":
                break
            gs.pop()
    return "".join(gs)


def _split_singing_placement(seg: Segment, plan: FxPlan, *, editable: bool) -> str | None:
    if editable or plan.singing_layout == "inherit":
        return None
    role = segment_role(seg, plan)
    if role in {"call", "mc"} or seg.kind != "singing":
        return None
    return plan.singing_layout


def _layout_metrics(
    plan: FxPlan,
    play_x: int,
    play_y: int,
    *,
    orig_lines: int,
    tr_lines: int,
    orig_font_info: tuple[str, int] | None = None,
    tr_font_info: tuple[str, int] | None = None,
) -> dict[str, int]:
    safe = plan.safe_zones
    tr_mult = _font_libass_metrics(str(tr_font_info[0]), int(tr_font_info[1]))[1] if tr_font_info else 1.25
    orig_mult = _font_libass_metrics(str(orig_font_info[0]), int(orig_font_info[1]))[1] if orig_font_info else 1.25
    tr_line_h = int(plan.translation_style.font_size * max(1.15, tr_mult))
    orig_line_h = int(plan.orig_style.font_size * max(1.15, orig_mult))
    tr_margin_v = safe.bottom + plan.translation_style.margin_v
    if plan.collision_avoidance and tr_lines > 0:
        orig_margin_v = max(
            safe.bottom + plan.orig_style.margin_v,
            tr_margin_v + tr_lines * tr_line_h + plan.translation_style.gap,
        )
    else:
        orig_margin_v = safe.bottom + plan.orig_style.margin_v
    top_margin_v = safe.top + plan.orig_style.top_margin_v
    return {
        "tr_margin_v": tr_margin_v,
        "orig_margin_v": orig_margin_v,
        "top_margin_v": top_margin_v,
        "tr_line_h": tr_line_h,
        "orig_line_h": orig_line_h,
    }


def _pos_tag(play_x: int, play_y: int, margin_v: int, *, top: bool = False, y: int | None = None) -> str:
    anchor_y = y if y is not None else (margin_v if top else play_y - margin_v)
    alignment = 8 if top else 2
    return f"{{\\an{alignment}\\pos({play_x // 2},{anchor_y})}}"


def _clip_strips(
    play_x: int,
    y0: int,
    y1: int,
    colors: list[str],
    steps: int,
) -> list[tuple[int, int, str]]:
    steps = max(2, min(int(steps), 64))
    strips: list[tuple[int, int, str]] = []
    for i in range(steps):
        x1 = 0 if i == 0 else round(play_x * i / steps)
        x2 = play_x if i == steps - 1 else round(play_x * (i + 1) / steps)
        if x2 <= x1:
            continue
        t = (x1 + x2) / 2 / play_x
        strips.append((x1, x2, gradient_color(colors, t)))
    return strips


def _text_width_lines(text: str, breaks: list[int]) -> int:
    graphemes = split_graphemes(text)
    if not graphemes:
        return 1
    return len([b for b in breaks if 0 < b < len(graphemes)]) + 1


def _split_lines(text: str, breaks: list[int]) -> list[str]:
    graphemes = split_graphemes(text)
    if not graphemes:
        return []
    break_set = {b for b in breaks if 0 < b < len(graphemes)}
    out: list[list[str]] = [[]]
    for idx, g in enumerate(graphemes):
        if idx in break_set:
            out.append([])
        out[-1].append(g)
    return ["".join(chunk) for chunk in out]


def _has_multi_color(colors: list[str]) -> bool:
    return len({c.upper() for c in colors}) > 1


def render_ass(
    ir: TranscriptIR,
    plan: FxPlan | None = None,
    *,
    editable: bool = False,
    font_families_out: list[str] | None = None,
    font_files: dict[str, tuple[str | Any, int]] | None = None,
    source_fingerprint: str | None = None,
) -> dict[str, Any]:
    plan = plan or FxPlan()
    editable = editable or plan.editable
    media = ir.media
    fallback_dims = str(media.display_width or 1920), str(media.display_height or 1080)
    play_x = max(
        1, int(plan.model_extra.get("play_res_x") or fallback_dims[0]) if plan.model_extra else int(fallback_dims[0])
    )
    play_y = max(
        1, int(plan.model_extra.get("play_res_y") or fallback_dims[1]) if plan.model_extra else int(fallback_dims[1])
    )
    color_space = (media.color_space or "").lower()
    if "2020" in color_space:
        ycbcr_matrix = "TV.2020"
    elif "601" in color_space or "170m" in color_space or "470bg" in color_space:
        ycbcr_matrix = "TV.601"
    else:
        ycbcr_matrix = "TV.709"
    lang = plan.translation_language
    segments = sorted(ir.segments, key=lambda s: (s.start_ms, s.track, s.end_ms))

    max_orig_lines = 1
    max_tr_lines = 1

    for seg in segments:
        max_orig_lines = max(max_orig_lines, _text_width_lines(seg.text, seg.layout.orig_breaks))
        tr_text = seg.translations.get(lang, "")
        if tr_text:
            max_tr_lines = max(max_tr_lines, _text_width_lines(tr_text, seg.layout.tr_breaks.get(lang, [])))
    orig_finfo = font_files.get(plan.font) if font_files else None
    tr_family_key = plan.translation_font or plan.font
    tr_finfo = font_files.get(tr_family_key) if font_files else None
    metrics = _layout_metrics(
        plan,
        play_x,
        play_y,
        orig_lines=max_orig_lines,
        tr_lines=max_tr_lines if plan.display_mode == "bilingual" else 0,
        orig_font_info=orig_finfo,
        tr_font_info=tr_finfo,
    )

    roles_used = {r for seg in segments if (r := segment_role(seg, plan)) is not None}
    uses_accent = bool(
        not editable
        and plan.accent_font
        and (plan.title_card is not None or bool(plan.calls) or "hook" in roles_used or "call" in roles_used)
    )
    uses_lyric_font = bool(
        not editable
        and (plan.lyric_font or plan.lyric_translation_font)
        and any(
            seg.kind == "singing" and segment_role(seg, plan) not in {"call", "mc", "hook", "comment"}
            for seg in segments
        )
    )
    families = [plan.font]
    if plan.translation_font and plan.translation_font not in families:
        families.append(plan.translation_font)
    if uses_accent and plan.accent_font and plan.accent_font not in families:
        families.append(plan.accent_font)
    if uses_lyric_font:
        if plan.lyric_font and plan.lyric_font not in families:
            families.append(plan.lyric_font)
        if plan.lyric_translation_font and plan.lyric_translation_font not in families:
            families.append(plan.lyric_translation_font)
    if font_families_out is not None:
        font_families_out.extend(f for f in families if f not in font_families_out)

    scale_y = play_y / 1080.0
    extra_styles, hook_size, _call_size = build_extra_styles(plan, roles_used, scale_y=scale_y, editable=editable)

    header = (
        ASS_HEADER.replace("{play_x}", str(play_x)).replace("{play_y}", str(play_y)).replace("TV.709", ycbcr_matrix)
    )
    if editable:
        meta_comments = [
            f"; Subhue-Base-Revision: {ir.revision}",
            f"; Subhue-Display-Mode: {plan.display_mode}",
            f"; Subhue-Translation-Language: {plan.translation_language}",
            f"; Subhue-Segment-Count: {len(segments)}",
        ]
        if source_fingerprint:
            meta_comments.insert(1, f"; Subhue-Source-Fingerprint: {source_fingerprint}")
        header = header + "\n".join(meta_comments) + "\n"
    lines: list[str] = [
        header,
        "[V4+ Styles]",
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding",
        style_line(
            "Orig",
            plan.font,
            plan.orig_style.font_size,
            "#FFFFFF",
            plan.orig_style.outline_color,
            plan.orig_style.outline_width,
            plan.orig_style.shadow,
            bold=plan.bold,
            spacing=plan.orig_style.spacing,
        ),
        style_line(
            "Trans",
            plan.translation_font or plan.font,
            plan.translation_style.font_size,
            plan.translation_style.fallback_color,
            plan.translation_style.outline_color,
            plan.translation_style.outline_width,
            plan.translation_style.shadow,
            bold=plan.translation_bold,
            spacing=plan.translation_style.spacing,
        ),
        style_line(
            "Top",
            plan.font,
            plan.orig_style.font_size,
            "#FFFFFF",
            plan.orig_style.outline_color,
            plan.orig_style.outline_width,
            plan.orig_style.shadow,
            alignment=8,
            bold=plan.bold,
            spacing=plan.orig_style.spacing,
        ),
        style_line(
            "Glow",
            plan.font,
            plan.orig_style.font_size,
            "#FFFFFF",
            "#FFFFFF",
            plan.orig_style.outline_width + plan.glow_outline_add,
            0.0,
            bold=plan.bold,
            spacing=plan.orig_style.spacing,
        ),
        *extra_styles,
        "",
        "[Events]",
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
    ]

    stats = {"orig_lines": 0, "translation_lines": 0, "fx_lines": 0, "clip_strips": 0, "segments": len(segments)}
    if plan.title_card and not editable:
        tc_lines = render_title_card(plan, scale_y=scale_y)
        lines.extend(tc_lines)
        stats["fx_lines"] += len(tc_lines)
    call_occupied: list[tuple[int, int, int, int]] = []
    call_metrics = call_layout_metrics(scale_y)
    if plan.calls and not editable:
        call_lines = render_calls(plan, scale_y=scale_y, occupied=call_occupied)
        lines.extend(call_lines)
        stats["fx_lines"] += len(call_lines)

    # Pre-place `role == "call"` segments so top-track harmony lines avoid both badges and call translations.
    call_seg_y: dict[str, int] = {}
    if not editable:
        for seg in sorted(
            (s for s in segments if segment_role(s, plan) == "call"),
            key=lambda s: (s.start_ms, s.end_ms, s.id),
        ):
            tr_txt = seg.translations.get(lang, "")
            has_bilingual_tr = plan.display_mode == "bilingual" and bool(tr_txt.strip())
            call_h = call_metrics["font_size"] + (
                call_metrics["tr_gap"] + call_metrics["tr_font_size"] if has_bilingual_tr else 0
            )
            call_seg_y[seg.id] = _place_top_rect(
                seg.start_ms,
                seg.end_ms,
                call_h,
                call_occupied,
                base_y=call_metrics["margin_v"],
                gap=call_metrics["gap"],
            )

    split_by_seg: dict[str, str] = {}
    for seg in segments:
        sp = _split_singing_placement(seg, plan, editable=editable)
        if sp:
            split_by_seg[seg.id] = sp

    # Track occupied bottom height of non-split track==0 cues so split singing bottom lines avoid dialogue.
    bottom_block_spans: list[tuple[int, int, int]] = []
    if plan.collision_avoidance and split_by_seg:
        for seg in segments:
            if seg.track > 0 or seg.id in split_by_seg or seg.id in call_seg_y:
                continue
            o_lines = _text_width_lines(
                _clean_render_text(
                    seg.text,
                    is_cjk_target=False,
                    strip_trailing=plan.strip_trailing_punct,
                    replace_inner_cjk=False,
                )
                if not editable
                else seg.text,
                seg.layout.orig_breaks,
            )
            r_tr = seg.translations.get(lang, "")
            c_tr = (
                _clean_render_text(
                    r_tr,
                    is_cjk_target=True,
                    strip_trailing=plan.strip_trailing_punct,
                    replace_inner_cjk=plan.replace_inner_cjk_punct,
                )
                if not editable
                else r_tr
            )
            t_lines = (
                _text_width_lines(c_tr, seg.layout.tr_breaks.get(lang, []))
                if (plan.display_mode == "bilingual" and c_tr)
                else 0
            )
            if plan.bilingual_order == "tr_top" and plan.display_mode == "bilingual" and t_lines > 0:
                b_top = (
                    plan.safe_zones.bottom
                    + plan.orig_style.margin_v
                    + o_lines * metrics["orig_line_h"]
                    + plan.translation_style.gap
                    + t_lines * metrics["tr_line_h"]
                )
            elif plan.display_mode == "bilingual" and t_lines > 0:
                b_top = (
                    metrics["tr_margin_v"]
                    + t_lines * metrics["tr_line_h"]
                    + plan.translation_style.gap
                    + o_lines * metrics["orig_line_h"]
                )
            elif plan.display_mode == "translated_only" and c_tr:
                t_only_lines = _text_width_lines(c_tr, seg.layout.tr_breaks.get(lang, []))
                b_top = metrics["orig_margin_v"] + t_only_lines * metrics["tr_line_h"]
            else:
                b_top = plan.safe_zones.bottom + plan.orig_style.margin_v + o_lines * metrics["orig_line_h"]
            bottom_block_spans.append((seg.start_ms, seg.end_ms, b_top))

    top_margin_by_seg: dict[str, int] = {}
    top_segs = sorted(
        (s for s in segments if (s.track > 0 or s.id in split_by_seg) and s.id not in call_seg_y),
        key=lambda s: (s.start_ms, s.end_ms, s.id),
    )
    top_occupied: list[tuple[int, int, int, int]] = []
    for seg in top_segs:
        sp = split_by_seg.get(seg.id)
        if sp == "split_orig_top":
            seg_top_h = metrics["orig_line_h"] + 12
        elif sp == "split_tr_top":
            seg_top_h = metrics["tr_line_h"] + 12
        else:
            seg_top_h = metrics["orig_line_h"] * 2 + 16
        base_top = metrics["top_margin_v"]
        if plan.collision_avoidance and call_occupied:
            overlap_bottom = max(
                (yb for cs, ce, _yt, yb in call_occupied if seg.start_ms < ce and seg.end_ms > cs),
                default=0,
            )
            if overlap_bottom > 0:
                base_top = max(base_top, overlap_bottom + call_metrics["gap"])
        top_margin_by_seg[seg.id] = _place_top_rect(
            seg.start_ms,
            seg.end_ms,
            seg_top_h,
            top_occupied,
            base_y=base_top,
            gap=0,
        )

    continuity = (
        compute_continuity_map(segments, gap_ms=plan.continuous_gap_ms) if plan.suppress_continuous_fade else {}
    )

    for seg in segments:
        speaker_colors = _segment_fallback_colors(seg, ir.speakers)
        speaker_name = " / ".join(ir.speakers[s].name for s in seg.speaker_ids if s in ir.speakers) or "Default"
        is_top = seg.track > 0
        split_mode = split_by_seg.get(seg.id)
        orig_is_top = True if split_mode == "split_orig_top" else (False if split_mode == "split_tr_top" else is_top)
        tr_is_top = True if split_mode == "split_tr_top" else (False if split_mode == "split_orig_top" else is_top)
        role = segment_role(seg, plan)
        is_lyric_line = seg.kind == "singing" and role not in {"call", "mc", "comment"}
        if is_lyric_line and plan.lyric_color and (not speaker_colors or speaker_colors == ["#FFFFFF"]):
            fallback = [plan.lyric_color]
        else:
            fallback = speaker_colors or ["#FFFFFF"]
        if role == "comment" and not editable:
            cm_margin = max(8, round(10 * scale_y))
            cm_size = max(12, round(plan.orig_style.font_size * 0.78))
            cm_bord = max(1.0, round(1.2 * scale_y, 2))
            cm_tr = seg.translations.get(lang, "").strip()
            cm_orig = seg.text.strip()
            if plan.display_mode == "translated_only":
                cm_body = escape_ass_text(cm_tr) if cm_tr else ""
                cm_font = plan.translation_font or plan.font
            elif plan.display_mode == "original_only":
                cm_body = escape_ass_text(cm_orig) if cm_orig else ""
                cm_font = plan.font
            else:
                parts_cm = [escape_ass_text(p) for p in (cm_tr, cm_orig) if p]
                cm_body = r"\N".join(parts_cm)
                cm_font = (plan.translation_font or plan.font) if cm_tr else plan.font
            if cm_body:
                cm_tags = f"{{\\an7\\fn{cm_font}\\fs{cm_size}\\fsp0\\bord{cm_bord:g}\\shad0\\1c&HFFFFFF&\\3c&H000000&}}"
                lines.append(
                    dialogue(
                        plan.layer("fx") + 1,
                        seg.start_ms,
                        seg.end_ms,
                        "Orig",
                        speaker_name,
                        cm_margin,
                        f"{seg.id}#fx",
                        cm_tags + cm_body,
                        cm_margin,
                    )
                )
                stats["fx_lines"] += 1
            continue
        if role == "call" and not editable:
            c_lines, c_fx, c_tr = render_call_segment_lines(
                seg,
                plan,
                speaker_name,
                scale_y=scale_y,
                y_top=call_seg_y[seg.id],
                lang=lang,
                tr_text=seg.translations.get(lang, ""),
            )
            lines.extend(c_lines)
            stats["fx_lines"] += c_fx
            stats["translation_lines"] += c_tr
            continue
        style_orig = (
            "Top" if orig_is_top else ("Chorus" if role == "chorus" else ("Hook" if role == "hook" else "Orig"))
        )
        style_tr = "Top" if tr_is_top else "Trans"
        render_orig_text = (
            _clean_render_text(
                seg.text,
                is_cjk_target=False,
                strip_trailing=plan.strip_trailing_punct,
                replace_inner_cjk=False,
            )
            if not editable
            else seg.text
        )
        orig_lines_n = _text_width_lines(render_orig_text, seg.layout.orig_breaks)
        raw_tr_text = seg.translations.get(lang, "")
        seg_tr_text = (
            _clean_render_text(
                raw_tr_text,
                is_cjk_target=True,
                strip_trailing=plan.strip_trailing_punct,
                replace_inner_cjk=plan.replace_inner_cjk_punct,
            )
            if not editable
            else raw_tr_text
        )
        seg_tr_lines = (
            _text_width_lines(seg_tr_text, seg.layout.tr_breaks.get(lang, []))
            if (plan.display_mode == "bilingual" and seg_tr_text)
            else 0
        )
        use_tr_top = plan.bilingual_order == "tr_top" and plan.display_mode == "bilingual" and seg_tr_lines > 0
        if split_mode == "split_orig_top":
            margin_v_orig = top_margin_by_seg.get(seg.id, metrics["top_margin_v"])
            base_split_bottom = plan.safe_zones.bottom + plan.translation_style.margin_v
            if plan.collision_avoidance and bottom_block_spans:
                overlap_top = max(
                    (bt for bs, be, bt in bottom_block_spans if seg.start_ms < be and seg.end_ms > bs),
                    default=0,
                )
                if overlap_top > 0:
                    base_split_bottom = max(base_split_bottom, overlap_top + plan.translation_style.gap)
            margin_v_tr = base_split_bottom
            tr_pos_y = play_y - margin_v_tr
        elif split_mode == "split_tr_top":
            margin_v_tr = top_margin_by_seg.get(seg.id, metrics["top_margin_v"])
            tr_pos_y = margin_v_tr
            base_split_bottom = plan.safe_zones.bottom + plan.orig_style.margin_v
            if plan.collision_avoidance and bottom_block_spans:
                overlap_top = max(
                    (bt for bs, be, bt in bottom_block_spans if seg.start_ms < be and seg.end_ms > bs),
                    default=0,
                )
                if overlap_top > 0:
                    base_split_bottom = max(base_split_bottom, overlap_top + plan.translation_style.gap)
            margin_v_orig = base_split_bottom
        elif is_top:
            base_top_orig = top_margin_by_seg.get(seg.id, metrics["top_margin_v"])
            top_scale = plan.top_track_scale if (not editable and plan.top_track_scale != 1.0) else 1.0
            scaled_tr_lh = max(1, round(metrics["tr_line_h"] * top_scale))
            scaled_orig_lh = max(1, round(metrics["orig_line_h"] * top_scale))
            if use_tr_top:
                margin_v_tr = base_top_orig
                tr_pos_y = margin_v_tr
                margin_v_orig = margin_v_tr + seg_tr_lines * scaled_tr_lh + plan.translation_style.gap
            else:
                margin_v_orig = base_top_orig
                margin_v_tr = margin_v_orig + scaled_orig_lh
                tr_pos_y = margin_v_orig + orig_lines_n * scaled_orig_lh + plan.translation_style.gap
        elif use_tr_top:
            margin_v_orig = plan.safe_zones.bottom + plan.orig_style.margin_v
            margin_v_tr = (
                margin_v_orig + orig_lines_n * metrics["orig_line_h"] + plan.translation_style.gap
                if plan.collision_avoidance
                else metrics["tr_margin_v"]
            )
            tr_pos_y = play_y - margin_v_tr
        else:
            margin_v_orig = (
                max(
                    plan.safe_zones.bottom + plan.orig_style.margin_v,
                    metrics["tr_margin_v"] + seg_tr_lines * metrics["tr_line_h"] + plan.translation_style.gap,
                )
                if (plan.collision_avoidance and seg_tr_lines > 0)
                else plan.safe_zones.bottom + plan.orig_style.margin_v
            )
            margin_v_tr = metrics["tr_margin_v"]
            tr_pos_y = play_y - margin_v_tr
        orig_pos_tag = _pos_tag(play_x, play_y, margin_v_orig, top=orig_is_top)
        tr_pos_tag = _pos_tag(play_x, play_y, margin_v_tr, top=tr_is_top, y=tr_pos_y)
        y_block_top = (
            (play_y - margin_v_orig - metrics["orig_line_h"] * orig_lines_n) if not orig_is_top else margin_v_orig
        )
        y_block_bottom = y_block_top + metrics["orig_line_h"] * orig_lines_n
        is_spoken = seg.kind in {"speech", "mc"} or role == "mc"
        if role == "chorus" and plan.chorus_outline_color and plan.orig_style.outline_mode == "outline":
            active_outline = plan.chorus_outline_color
        elif role == "hook" and plan.orig_style.outline_mode == "outline":
            active_outline = plan.accent_outline_color
        elif is_spoken and plan.mc_outline_color and plan.orig_style.outline_mode == "outline":
            active_outline = plan.mc_outline_color
        elif is_lyric_line and plan.lyric_outline_color and plan.orig_style.outline_mode == "outline":
            active_outline = plan.lyric_outline_color
        else:
            active_outline = plan.orig_style.outline_color
        has_prev, has_next = continuity.get(seg.id, (False, False))
        if role == "chorus" and not editable:
            raw_fi, raw_fo = 180, 180
        elif role == "hook" and not editable:
            raw_fi, raw_fo = 150, 180
        elif not editable and (plan.fade_in_ms > 0 or plan.fade_out_ms > 0):
            raw_fi, raw_fo = plan.fade_in_ms, plan.fade_out_ms
        else:
            raw_fi, raw_fo = 0, 0
        eff_fi = 0 if (plan.suppress_continuous_fade and has_prev) else raw_fi
        eff_fo = 0 if (plan.suppress_continuous_fade and has_next) else raw_fo
        fad_tag = f"{{\\fad({eff_fi},{eff_fo})}}" if (not editable and (eff_fi > 0 or eff_fo > 0)) else ""
        use_focus_blur = not editable and not is_spoken and plan.char_transition == "focus" and role != "hook"
        if use_focus_blur:
            focus_fi = eff_fi if eff_fi > 0 else (0 if (plan.suppress_continuous_fade and has_prev) else 320)
            focus_fo = eff_fo if eff_fo > 0 else (0 if (plan.suppress_continuous_fade and has_next) else 320)
            blur_tag = render_focus_blur_tag(
                seg.end_ms - seg.start_ms,
                base_blur=plan.text_blur,
                fade_in_ms=focus_fi,
                fade_out_ms=focus_fo,
                peak_blur=plan.focus_blur_max,
            )
            if not fad_tag and (focus_fi > 0 or focus_fo > 0):
                fad_tag = f"{{\\fad({focus_fi},{focus_fo})}}"
        else:
            blur_tag = (
                f"{{\\blur{plan.text_blur:g}}}" if (not editable and plan.text_blur > 0 and role != "hook") else ""
            )
        pop_tag = (
            r"{\t(0,150,\fscx108\fscy108)\t(150,350,\fscx100\fscy100)}" if (role == "hook" and not editable) else ""
        )
        use_karaoke = plan.karaoke and not editable and not is_spoken and role != "hook"
        use_char_karaoke = use_karaoke and plan.karaoke_style in {"swap", "pop"}
        use_kf_karaoke = use_karaoke and plan.karaoke_style == "kf"
        use_char_fade = (
            not editable and not is_spoken and not use_karaoke and role != "hook" and plan.char_transition == "fade"
        )
        kf_centis = grapheme_kf_durations(seg) if use_karaoke else None
        kf_prefix = f"{{\\2c&H{ass_bgr(plan.karaoke_pre_color)}&}}" if use_kf_karaoke else ""
        want_glow = (
            (not editable) and not is_spoken and ((role in {"chorus", "hook"}) or (role is None and plan.glow_fx))
        )
        base_lyric_size = (
            plan.lyric_font_size
            if (is_lyric_line and plan.lyric_font_size is not None and not editable)
            else plan.orig_style.font_size
        )
        is_top_secondary = seg.track >= 1 and not editable and plan.top_track_scale != 1.0
        scaled_orig_size = (
            max(12, round(base_lyric_size * plan.top_track_scale))
            if (is_top_secondary and role != "hook")
            else base_lyric_size
        )
        active_font_size = (
            hook_size
            if role == "hook"
            else (scaled_orig_size + max(1, round(2 * scale_y)) if role == "chorus" else scaled_orig_size)
        )
        lyric_style_tags = ""
        lyric_glow_tags = ""
        parts_lt: list[str] = []
        parts_lg: list[str] = []
        if is_lyric_line and not editable and role != "hook":
            if plan.lyric_font:
                parts_lt.append(f"\\fn{plan.lyric_font}")
                parts_lg.append(f"\\fn{plan.lyric_font}")
            if plan.lyric_spacing is not None:
                parts_lt.append(f"\\fsp{plan.lyric_spacing:g}")
                parts_lg.append(f"\\fsp{plan.lyric_spacing:g}")
            if plan.lyric_font_size is not None or is_top_secondary:
                parts_lt.append(f"\\fs{active_font_size}")
                parts_lg.append(f"\\fs{active_font_size}")
            if plan.lyric_outline_width is not None:
                parts_lt.append(f"\\bord{plan.lyric_outline_width:g}")
            if plan.lyric_shadow is not None:
                parts_lt.append(f"\\shad{plan.lyric_shadow:g}")
        elif is_lyric_line and not editable and plan.lyric_shadow is not None:
            parts_lt.append(f"\\shad{plan.lyric_shadow:g}")
        elif is_top_secondary and role != "hook":
            parts_lt.append(f"\\fs{active_font_size}")
            parts_lg.append(f"\\fs{active_font_size}")
        if parts_lt:
            lyric_style_tags = "{" + "".join(parts_lt) + "}"
        if parts_lg:
            lyric_glow_tags = "{" + "".join(parts_lg) + "}"
        active_spacing = (
            max(plan.orig_style.spacing, 1.5)
            if role == "hook"
            else (
                plan.lyric_spacing
                if (is_lyric_line and not editable and role != "hook" and plan.lyric_spacing is not None)
                else plan.orig_style.spacing
            )
        )
        active_font_family = (
            plan.accent_font
            if (role == "hook" and plan.accent_font)
            else (
                plan.lyric_font
                if (is_lyric_line and not editable and role != "hook" and plan.lyric_font)
                else plan.font
            )
        )
        active_font_info = font_files.get(active_font_family) if font_files else None
        tr_active_font = (
            plan.lyric_translation_font
            if (is_lyric_line and not editable and plan.lyric_translation_font)
            else (plan.translation_font or plan.font)
        )
        tr_active_finfo = font_files.get(tr_active_font) if font_files else tr_finfo
        tr_active_spacing = (
            plan.lyric_translation_spacing
            if (is_lyric_line and not editable and plan.lyric_translation_spacing is not None)
            else plan.translation_style.spacing
        )
        est_line_w = max(
            (
                estimate_text_px(part, active_font_size, active_spacing, font_info=active_font_info)
                for part in _split_lines(render_orig_text, seg.layout.orig_breaks)
            ),
            default=0.0,
        )
        est_tr_w = (
            max(
                (
                    estimate_text_px(
                        part, plan.translation_style.font_size, tr_active_spacing, font_info=tr_active_finfo
                    )
                    for part in _split_lines(seg_tr_text, seg.layout.tr_breaks.get(lang, []))
                ),
                default=0.0,
            )
            if (plan.display_mode == "bilingual" and seg_tr_text)
            else 0.0
        )
        if plan.bilingual_gradient_align and plan.display_mode == "bilingual" and est_line_w > 0 and est_tr_w > 0:
            max_bw = max(est_line_w, est_tr_w)
            orig_pad = (1.0 - est_line_w / max_bw) * 0.5
            tr_pad = (1.0 - est_tr_w / max_bw) * 0.5
            orig_grad_range = (orig_pad, 1.0 - orig_pad)
            tr_grad_range = (tr_pad, 1.0 - tr_pad)
        else:
            orig_grad_range = (0.0, 1.0)
            tr_grad_range = (0.0, 1.0)
        wipe_tag = (
            render_wipe_clip_tag(
                play_x // 2,
                est_line_w,
                y_block_top,
                y_block_bottom,
                seg.end_ms - seg.start_ms,
                play_x=play_x,
                play_y=play_y,
            )
            if (
                not editable
                and not is_spoken
                and plan.char_transition == "wipe"
                and not use_char_karaoke
                and plan.render_mode != "clip"
            )
            else ""
        )

        if plan.display_mode in {"bilingual", "original_only"}:
            primary, outline = _color_map_for_spans(
                seg.text,
                seg.color_spans,
                fallback,
                fallback[0],
                outline_mode=plan.orig_style.outline_mode,
                outline_color=active_outline,
                gradient_range=orig_grad_range,
                colored_outline_mode=plan.colored_outline_mode if not editable else "fixed",
            )
            if plan.auto_latin_accent and not editable and not is_spoken:
                primary = _apply_auto_latin_accent(seg.text, primary, seg.color_spans, plan.accent_color)
            if (
                plan.chromatic_ghost is not None
                and plan.chromatic_ghost.enabled
                and not editable
                and not is_spoken
                and not use_char_karaoke
                and plan.render_mode != "clip"
                and role in {"chorus", "hook", "lyric"}
            ):
                cg = plan.chromatic_ghost
                cg_alpha = max(0, min(255, round(cg.alpha * 255)))
                cg_bord = max(1.0, round(plan.orig_style.outline_width + 0.8, 1))
                plain_ghost = _wrap_runs(
                    render_orig_text, ["#FFFFFF"] * len(primary), seg.layout.orig_breaks, emit_primary=False
                )
                base_y_g = margin_v_orig if orig_is_top else (play_y - margin_v_orig)
                align_g = 8 if orig_is_top else 2
                for sign, g_col in ((-1.0, cg.left_color), (1.0, cg.right_color)):
                    gx = round(play_x / 2.0 + sign * cg.dx, 1)
                    gy = round(base_y_g + sign * cg.dy, 1)
                    g_bgr = ass_bgr(g_col)
                    g_tags = (
                        f"{{\\an{align_g}\\pos({gx:g},{gy:g})}}"
                        + fad_tag
                        + pop_tag
                        + wipe_tag
                        + lyric_glow_tags
                        + f"{{\\bord{cg_bord:g}\\blur{cg.blur:g}\\shad0\\1c&H{g_bgr}&\\1a&H{cg_alpha:02X}&\\3c&H{g_bgr}&\\3a&H{min(255, cg_alpha + 24):02X}&}}"
                    )
                    lines.append(
                        dialogue(
                            max(0, plan.layer("orig") - 1),
                            seg.start_ms,
                            seg.end_ms,
                            style_orig,
                            speaker_name,
                            margin_v_orig,
                            f"{seg.id}#fx",
                            g_tags + plain_ghost,
                            plan.orig_style.margin_h,
                        )
                    )
                    stats["fx_lines"] += 1
            if plan.accent_bar and not editable and role in {"chorus", "hook"}:
                lines.append(
                    _render_accent_bar(
                        seg,
                        plan,
                        speaker_name,
                        play_x=play_x,
                        y_bar=min(play_y - 4, y_block_bottom + max(4, round(6 * scale_y))),
                        half_w=min(220, round(120 + est_line_w * 0.25)),
                        layer=plan.layer("fx") + 1,
                    )
                )
                stats["fx_lines"] += 1
            emitted_clip = False
            emitted_char_fx = False
            if use_char_karaoke and kf_centis is not None:
                positions = measure_grapheme_positions(
                    seg.text,
                    seg.layout.orig_breaks,
                    play_x=play_x,
                    play_y=play_y,
                    margin_v=margin_v_orig,
                    font_size=active_font_size,
                    spacing=active_spacing,
                    top=orig_is_top,
                    font_info=active_font_info,
                )
                kfx_lines = render_char_karaoke_lines(
                    seg,
                    plan,
                    style_orig,
                    speaker_name,
                    primary=primary,
                    outline=outline,
                    positions=positions,
                    kf_centis=kf_centis,
                    margin_v=margin_v_orig,
                    base_blur=plan.text_blur if role != "hook" else 0.0,
                    layer=plan.layer("orig"),
                    fade_in_ms=0 if (plan.suppress_continuous_fade and has_prev) else None,
                    fade_out_ms=0 if (plan.suppress_continuous_fade and has_next) else None,
                    extra_tags="".join(parts_lt),
                    rest_bord=(
                        plan.lyric_outline_width
                        if (is_lyric_line and not editable and role != "hook" and plan.lyric_outline_width is not None)
                        else None
                    ),
                )
                if kfx_lines:
                    lines.extend(kfx_lines)
                    stats["fx_lines"] += len(kfx_lines)
                    emitted_char_fx = True
            elif use_char_fade:
                positions = measure_grapheme_positions(
                    seg.text,
                    seg.layout.orig_breaks,
                    play_x=play_x,
                    play_y=play_y,
                    margin_v=margin_v_orig,
                    font_size=active_font_size,
                    spacing=active_spacing,
                    top=orig_is_top,
                    font_info=active_font_info,
                )
                fade_lines = render_char_fade_lines(
                    seg,
                    plan,
                    style_orig,
                    speaker_name,
                    primary=primary,
                    outline=outline,
                    positions=positions,
                    margin_v=margin_v_orig,
                    base_blur=plan.text_blur if role != "hook" else 0.0,
                    layer=plan.layer("orig"),
                    fade_in_ms=0 if (plan.suppress_continuous_fade and has_prev) else None,
                    fade_out_ms=0 if (plan.suppress_continuous_fade and has_next) else None,
                    extra_tags="".join(parts_lt),
                )
                if fade_lines:
                    lines.extend(fade_lines)
                    stats["fx_lines"] += len(fade_lines)
                    emitted_char_fx = True
            if not emitted_char_fx and plan.render_mode == "clip" and not editable:
                gradient_full = compute_gradient_sequence(
                    seg.color_spans, fallback, len(split_graphemes(render_orig_text)), gradient_color
                )
                if _has_multi_color(gradient_full):
                    plain_text = _wrap_runs(
                        render_orig_text, ["#FFFFFF"] * len(primary), seg.layout.orig_breaks, emit_primary=False
                    )
                    outline_color = (
                        contrast_color(gradient_full) if plan.orig_style.outline_mode == "fill" else active_outline
                    )
                    y0, y1 = max(0, y_block_top - 4), min(play_y, y_block_bottom + 4)
                    for x1, x2, color in _clip_strips(play_x, y0, y1, gradient_full, plan.clip_steps):
                        text = (
                            orig_pos_tag
                            + fad_tag
                            + lyric_style_tags
                            + f"{{\\clip({x1},{y0},{x2},{y1})\\c&H{ass_bgr(color)}&\\3c&H{ass_bgr(outline_color)}&}}{plain_text}"
                        )
                        lines.append(
                            dialogue(
                                plan.layer("orig"),
                                seg.start_ms,
                                seg.end_ms,
                                style_orig,
                                speaker_name,
                                margin_v_orig,
                                f"{seg.id}#orig",
                                text,
                                plan.orig_style.margin_h,
                            )
                        )
                        stats["clip_strips"] += 1
                    stats["orig_lines"] += 1
                    emitted_clip = True
            if not emitted_clip and not emitted_char_fx:
                text = (
                    orig_pos_tag
                    + fad_tag
                    + pop_tag
                    + wipe_tag
                    + blur_tag
                    + lyric_style_tags
                    + kf_prefix
                    + _wrap_runs(
                        render_orig_text,
                        primary,
                        seg.layout.orig_breaks,
                        outline_colors=outline,
                        kf_centis=kf_centis if use_kf_karaoke else None,
                    )
                )
                lines.append(
                    dialogue(
                        plan.layer("orig"),
                        seg.start_ms,
                        seg.end_ms,
                        style_orig,
                        speaker_name,
                        margin_v_orig,
                        f"{seg.id}#orig",
                        text,
                        plan.orig_style.margin_h,
                    )
                )
                stats["orig_lines"] += 1
            if role == "hook" and plan.hook_split_tone and not editable:
                plain_hook = _wrap_runs(
                    render_orig_text, ["#FFFFFF"] * len(primary), seg.layout.orig_breaks, emit_primary=False
                )
                lines.append(
                    render_hook_split_tone(
                        seg,
                        plan,
                        style_orig,
                        speaker_name,
                        orig_pos_tag=orig_pos_tag,
                        fad_tag=fad_tag,
                        pop_tag=pop_tag,
                        wrapped_text=plain_hook,
                        margin_v=margin_v_orig,
                        play_x=play_x,
                        y_block_top=y_block_top,
                        y_block_bottom=y_block_bottom,
                        layer=plan.layer("orig") + 1,
                    )
                )
                stats["fx_lines"] += 1
            if want_glow:
                glow_blur = (
                    plan.chorus_glow_blur + 1.0
                    if role == "hook"
                    else (plan.chorus_glow_blur if role == "chorus" else plan.glow_blur)
                )
                glow_body = _wrap_runs(
                    render_orig_text,
                    primary,
                    seg.layout.orig_breaks,
                    outline_colors=primary,
                    outline_field=3,
                    emit_primary=False,
                )
                glow_bord = plan.orig_style.outline_width + plan.glow_outline_add
                text = (
                    orig_pos_tag
                    + fad_tag
                    + pop_tag
                    + wipe_tag
                    + lyric_glow_tags
                    + f"{{\\1a&HFF&\\3a&H50&\\bord{glow_bord:g}\\blur{glow_blur:g}}}{glow_body}"
                )
                glow_style = "Hook" if role == "hook" else ("Chorus" if role == "chorus" else "Glow")
                lines.append(
                    dialogue(
                        plan.layer("fx"),
                        seg.start_ms,
                        seg.end_ms,
                        glow_style,
                        speaker_name,
                        margin_v_orig,
                        f"{seg.id}#fx",
                        text,
                        plan.orig_style.margin_h,
                    )
                )
                stats["fx_lines"] += 1
            if role == "hook" and plan.hook_stars and not editable:
                star_lines = render_hook_stars(
                    seg,
                    plan,
                    speaker_name,
                    play_x=play_x,
                    y_block_top=y_block_top,
                    y_block_bottom=y_block_bottom,
                    hook_size=hook_size,
                    scale_y=scale_y,
                    font_info=active_font_info,
                )
                lines.extend(star_lines)
                stats["fx_lines"] += len(star_lines)
            if plan.sparkle_fx and role in {"chorus", "hook"} and not editable:
                sp_lines = render_sparkle_particles(
                    seg,
                    plan,
                    speaker_name,
                    play_x=play_x,
                    play_y=play_y,
                    y_block_top=y_block_top,
                    y_block_bottom=y_block_bottom,
                    est_width=est_line_w,
                    primary_colors=primary,
                    scale_y=scale_y,
                    layer=plan.layer("harmony"),
                )
                lines.extend(sp_lines)
                stats["fx_lines"] += len(sp_lines)

        tr_text = seg_tr_text
        if plan.display_mode in {"bilingual", "translated_only"} and tr_text:
            tr_spans = seg.translation_color_spans.get(lang, [])
            tr_breaks = seg.layout.tr_breaks.get(lang, [])
            tr_fallback = (
                _span_palette_colors(seg.color_spans) or fallback if (not tr_spans and seg.color_spans) else fallback
            )
            if plan.translation_style.color_mode == "solid":
                tr_fill_hex = (
                    plan.lyric_color
                    if (is_lyric_line and not tr_spans and plan.lyric_color and not editable)
                    else plan.translation_style.fallback_color
                )
                tr_primary = [tr_fill_hex] * len(split_graphemes(tr_text))
                tr_outline_hex = (
                    plan.mc_outline_color
                    if (is_spoken and plan.mc_outline_color)
                    else (
                        plan.lyric_outline_color
                        if (is_lyric_line and plan.lyric_outline_color and not editable)
                        else plan.translation_style.outline_color
                    )
                )
                tr_outline = [tr_outline_hex] * len(tr_primary)
            elif plan.translation_style.color_mode == "subtle_outline":
                tr_primary = ["#FFFFFF"] * len(split_graphemes(tr_text))
                tr_outline, _ = _color_map_for_spans(
                    tr_text,
                    tr_spans,
                    tr_fallback,
                    tr_fallback[0],
                    outline_mode="outline",
                    gradient_range=tr_grad_range,
                )
            else:
                tr_primary, _ = _color_map_for_spans(
                    tr_text,
                    tr_spans,
                    tr_fallback,
                    tr_fallback[0],
                    outline_mode="outline",
                    gradient_range=tr_grad_range,
                )
                tr_outline_hex = (
                    plan.mc_outline_color
                    if (is_spoken and plan.mc_outline_color)
                    else (
                        plan.lyric_outline_color
                        if (is_lyric_line and plan.lyric_outline_color and not editable)
                        else plan.translation_style.outline_color
                    )
                )
                tr_outline = [tr_outline_hex] * len(tr_primary)
            tr_lyric_tags = ""
            tr_parts: list[str] = []
            if is_lyric_line and not editable:
                if plan.lyric_translation_font:
                    tr_parts.append(f"\\fn{plan.lyric_translation_font}")
                if plan.lyric_translation_spacing is not None:
                    tr_parts.append(f"\\fsp{plan.lyric_translation_spacing:g}")
                if plan.lyric_outline_width is not None:
                    tr_parts.append(f"\\bord{plan.lyric_outline_width:g}")
                if plan.lyric_shadow is not None:
                    tr_parts.append(f"\\shad{plan.lyric_shadow:g}")
            if is_top_secondary:
                tr_scaled = max(12, round(plan.translation_style.font_size * plan.top_track_scale))
                tr_parts.append(f"\\fs{tr_scaled}")
            if tr_parts:
                tr_lyric_tags = "{" + "".join(tr_parts) + "}"
            tr_margin = margin_v_tr
            tr_style = style_tr
            tr_tag = tr_pos_tag
            if plan.display_mode == "translated_only" and not tr_is_top:
                tr_margin = metrics["orig_margin_v"]
                tr_tag = _pos_tag(play_x, play_y, tr_margin, top=False)
            include_tr_outline = (
                plan.translation_style.color_mode in {"subtle_outline", "solid"}
                or plan.orig_style.outline_mode == "fill"
                or (is_spoken and plan.mc_outline_color is not None)
                or (is_lyric_line and plan.lyric_outline_color is not None and not editable)
            )
            text = (
                tr_tag
                + fad_tag
                + blur_tag
                + tr_lyric_tags
                + _wrap_runs(tr_text, tr_primary, tr_breaks, outline_colors=tr_outline if include_tr_outline else None)
            )
            tr_margin_h_raw = getattr(plan.translation_style, "margin_h", 40)
            tr_margin_h = tr_margin_h_raw if isinstance(tr_margin_h_raw, int) else 40
            lines.append(
                dialogue(
                    plan.layer("tr"),
                    seg.start_ms,
                    seg.end_ms,
                    tr_style,
                    speaker_name,
                    tr_margin,
                    f"{seg.id}#tr:{lang}",
                    text,
                    tr_margin_h,
                )
            )
            stats["translation_lines"] += 1

    return {
        "ass_text": "\n".join(lines) + "\n",
        "stats": stats,
        "play_res": {"x": play_x, "y": play_y},
        "metrics": metrics,
        "font_families": families,
        "editable": editable,
    }
