from __future__ import annotations

import functools
import math
import random
import zlib
from pathlib import Path
from typing import Any

from fontTools.ttLib import TTFont
from PIL import ImageFont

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


def vector_shape(shape: str = "star5", size: int = 28) -> str:
    """Return libass-compatible ASS vector drawing commands centered at (0, 0)."""
    scale = size / 100.0
    if shape == "sparkle4":
        pts = [
            (0, -50),
            (11, -11),
            (50, 0),
            (11, 11),
            (0, 50),
            (-11, 11),
            (-50, 0),
            (-11, -11),
        ]
    elif shape == "bezier_star4":
        # Symmetric concave cubic-Bezier 4-point star derived from polar axis pull.
        r = 50.0 * scale
        c = 10.0 * scale

        def _f(v: float) -> str:
            return f"{round(v, 1):g}"

        return (
            rf"{{\p1}}"
            f"m 0 {_f(-r)} "
            f"b 0 {_f(-c)} {_f(c)} 0 {_f(r)} 0 "
            f"b {_f(c)} 0 0 {_f(c)} 0 {_f(r)} "
            f"b 0 {_f(c)} {_f(-c)} 0 {_f(-r)} 0 "
            f"b {_f(-c)} 0 0 {_f(-c)} 0 {_f(-r)}"
            rf"{{\p0}}"
        )
    elif shape == "diamond":
        pts = [(0, -50), (34, 0), (0, 50), (-34, 0)]
    elif shape == "note8":
        # Stylized filled eighth note with oval head, stem, and curved flag.
        def _sc(v: float) -> int:
            return round(v * scale)

        return (
            rf"{{\p1}}"
            f"m {_sc(4)} {_sc(-44)} l {_sc(14)} {_sc(-44)} "
            f"b {_sc(26)} {_sc(-30)} {_sc(40)} {_sc(-20)} {_sc(34)} {_sc(2)} "
            f"b {_sc(30)} {_sc(-12)} {_sc(22)} {_sc(-20)} {_sc(14)} {_sc(-24)} "
            f"l {_sc(14)} {_sc(24)} "
            f"b {_sc(14)} {_sc(38)} {_sc(0)} {_sc(46)} {_sc(-16)} {_sc(44)} "
            f"b {_sc(-32)} {_sc(42)} {_sc(-38)} {_sc(28)} {_sc(-30)} {_sc(16)} "
            f"b {_sc(-22)} {_sc(4)} {_sc(-6)} {_sc(4)} {_sc(4)} {_sc(12)} "
            f"l {_sc(4)} {_sc(-44)}"
            rf"{{\p0}}"
        )
    elif shape == "snowflake":
        pts = []
        for i in range(6):
            ang = math.radians(i * 60 - 90)
            left = math.radians(i * 60 - 90 - 9)
            right = math.radians(i * 60 - 90 + 9)
            mid_l = math.radians(i * 60 - 90 - 20)
            mid_r = math.radians(i * 60 - 90 + 20)
            valley = math.radians(i * 60 - 90 + 30)
            pts.extend(
                [
                    (22 * math.cos(mid_l), 22 * math.sin(mid_l)),
                    (34 * math.cos(left), 34 * math.sin(left)),
                    (50 * math.cos(ang), 50 * math.sin(ang)),
                    (34 * math.cos(right), 34 * math.sin(right)),
                    (22 * math.cos(mid_r), 22 * math.sin(mid_r)),
                    (12 * math.cos(valley), 12 * math.sin(valley)),
                ]
            )
    else:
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


def star_drawing(size: int = 28) -> str:
    """Return ASS vector drawing commands for a 5-pointed star."""
    return vector_shape("star5", size)


@functools.lru_cache(maxsize=32)
def _font_libass_metrics(font_path: str, font_number: int) -> tuple[float, float]:
    """Return (upm / win_height_scale, line_height_multiplier) matching libass OS/2 scaling.

    libass scales fonts so that (usWinAscent + usWinDescent) == ASS Fontsize, whereas
    Pillow/FreeType scale so that unitsPerEm == pixel size.
    """
    try:
        with TTFont(font_path, lazy=True, fontNumber=font_number) as tt:
            head = tt.get("head", None)
            upm = float(getattr(head, "unitsPerEm", 0) or 0)
            if upm <= 0:
                return 1.0, 1.0
            os2 = tt.get("OS/2", None)
            if os2 is not None:
                win_h = float((getattr(os2, "usWinAscent", 0) or 0) + (getattr(os2, "usWinDescent", 0) or 0))
                if win_h > 0:
                    return upm / win_h, 1.0
            hhea = tt.get("hhea", None)
            if hhea is not None:
                hhea_h = float((getattr(hhea, "ascent", 0) or 0) - (getattr(hhea, "descent", 0) or 0))
                if hhea_h > 0:
                    return upm / hhea_h, 1.0
    except Exception:
        pass
    return 1.0, 1.0


@functools.lru_cache(maxsize=32)
def _load_pil_font(font_path: str, font_number: int, font_size: float) -> ImageFont.FreeTypeFont | None:
    try:
        return ImageFont.truetype(font_path, size=max(1.0, font_size), index=font_number)
    except Exception:
        return None


def _heuristic_grapheme_width(g: str, font_size: int) -> float:
    if g.isspace():
        return font_size * 0.35
    if ord(g[0]) < 128:
        return font_size * 0.62
    return font_size * 1.02


def measure_grapheme_positions(
    text: str,
    breaks: list[int],
    *,
    play_x: int,
    play_y: int,
    margin_v: int,
    font_size: int,
    spacing: float = 0.0,
    top: bool = False,
    font_info: tuple[str | Path, int] | None = None,
) -> list[dict[str, float]]:
    """Compute per-grapheme (x, y) centers matching ASS \\an2 / \\an8 block layout."""
    graphemes = split_graphemes(text)
    if not graphemes:
        return []
    break_set = {b for b in breaks if 0 < b < len(graphemes)}
    lines_idx: list[list[int]] = [[]]
    for idx in range(len(graphemes)):
        if idx in break_set:
            lines_idx.append([])
        lines_idx[-1].append(idx)
    n_lines = len(lines_idx)
    if font_info is not None:
        win_scale, lh_mult = _font_libass_metrics(str(font_info[0]), int(font_info[1]))
        line_h = float(font_size) * lh_mult
        pil_font = _load_pil_font(str(font_info[0]), int(font_info[1]), font_size * win_scale)
    else:
        line_h = float(int(font_size * 1.25))
        pil_font = None
    y_block_top = margin_v if top else play_y - margin_v - n_lines * line_h
    positions: list[dict[str, float]] = [{} for _ in graphemes]
    for li, idxs in enumerate(lines_idx):
        line_gs = [graphemes[i] for i in idxs]
        widths: list[float] = []
        if pil_font is not None:
            try:
                prev = 0.0
                for k in range(len(line_gs)):
                    cum = float(pil_font.getlength("".join(line_gs[: k + 1])))
                    widths.append(max(0.0, cum - prev))
                    prev = cum
            except Exception:
                widths = [_heuristic_grapheme_width(g, font_size) for g in line_gs]
        else:
            widths = [_heuristic_grapheme_width(g, font_size) for g in line_gs]
        total_w = sum(widths) + max(0, len(line_gs) - 1) * spacing
        x_cursor = play_x / 2.0 - total_w / 2.0
        y_center = y_block_top + (li + 0.5) * line_h
        for pos_i, g_idx in enumerate(idxs):
            w = widths[pos_i]
            positions[g_idx] = {
                "x": round(x_cursor + w / 2.0, 1),
                "y": round(y_center, 1),
                "w": round(w, 1),
                "h": float(line_h),
                "line": float(li),
            }
            x_cursor += w + spacing
    return positions


def _grapheme_timings(seg: Segment, kf_centis: list[int]) -> list[tuple[int, int]]:
    cursor = seg.start_ms
    out: list[tuple[int, int]] = []
    for idx, cs in enumerate(kf_centis):
        s_ms = cursor
        e_ms = seg.end_ms if idx == len(kf_centis) - 1 else min(seg.end_ms, cursor + max(0, cs) * 10)
        out.append((s_ms, max(s_ms, e_ms)))
        cursor = e_ms
    return out


def render_wipe_clip_tag(
    x_center: int,
    est_width: float,
    y_top: int,
    y_bottom: int,
    duration_ms: int,
    *,
    play_x: int,
    play_y: int,
    wipe_ms: int | None = None,
) -> str:
    """Return an animated horizontal \\clip wipe reveal tag (libass-native)."""
    half = max(12, round(est_width / 2.0) + 18)
    x0 = max(0, x_center - half)
    x1 = min(play_x, x_center + half)
    y0 = max(0, y_top - 8)
    y1 = min(play_y, y_bottom + 8)
    dur = wipe_ms if wipe_ms is not None else min(420, max(120, int(duration_ms * 0.25)))
    dur = max(1, min(dur, max(1, duration_ms)))
    return rf"{{\clip({x0},{y0},{x0},{y1})\t(0,{dur},\clip({x0},{y0},{x1},{y1}))}}"


def compute_continuity_map(segments: list[Segment], *, gap_ms: int = 80) -> dict[str, tuple[bool, bool]]:
    """Return {seg_id: (has_prev, has_next)} for segments touching within gap_ms on the same track."""
    by_track: dict[int, list[Segment]] = {}
    for seg in segments:
        by_track.setdefault(seg.track, []).append(seg)
    result: dict[str, tuple[bool, bool]] = {seg.id: (False, False) for seg in segments}
    tol = max(0, int(gap_ms))
    for segs in by_track.values():
        ordered = sorted(segs, key=lambda s: (s.start_ms, s.end_ms, s.id))
        for i in range(len(ordered) - 1):
            prev_s = ordered[i]
            cur_s = ordered[i + 1]
            if cur_s.start_ms - prev_s.end_ms <= tol:
                p_prev, _ = result[prev_s.id]
                _, c_next = result[cur_s.id]
                result[prev_s.id] = (p_prev, True)
                result[cur_s.id] = (True, c_next)
    return result


def render_focus_blur_tag(
    duration_ms: int,
    *,
    base_blur: float = 0.0,
    fade_in_ms: int = 0,
    fade_out_ms: int = 0,
    peak_blur: float = 24.0,
) -> str:
    """Return a single-line bokeh focus-in / focus-out ASS blur transform tag (libass-native)."""
    dur = max(1, int(duration_ms))
    fi = max(0, min(int(fade_in_ms), dur // 2))
    fo = max(0, min(int(fade_out_ms), dur - fi))
    base = max(0.0, float(base_blur))
    peak = max(base, float(peak_blur))
    if peak <= base or (fi <= 0 and fo <= 0):
        return f"{{\\blur{base:g}}}" if base > 0 else ""
    parts: list[str] = []
    if fi > 0:
        parts.append(f"\\blur{peak:g}\\t(0,{fi},\\blur{base:g})")
    elif base > 0:
        parts.append(f"\\blur{base:g}")
    if fo > 0:
        parts.append(f"\\t({dur - fo},{dur},\\blur{peak:g})")
    return "{" + "".join(parts) + "}"


def render_char_karaoke_lines(
    seg: Segment,
    plan: FxPlan,
    style_name: str,
    speaker_name: str,
    *,
    primary: list[str],
    outline: list[str],
    positions: list[dict[str, float]],
    kf_centis: list[int],
    margin_v: int,
    base_blur: float,
    layer: int,
    fade_in_ms: int | None = None,
    fade_out_ms: int | None = None,
    extra_tags: str = "",
    rest_bord: float | None = None,
) -> list[str]:
    """Render 3-phase per-character karaoke highlights (swap / pop) within [seg.start_ms, seg.end_ms]."""
    graphemes = split_graphemes(seg.text)
    if not graphemes or len(positions) != len(graphemes) or len(kf_centis) != len(graphemes):
        return []
    timings = _grapheme_timings(seg, kf_centis)
    n = len(graphemes)
    dur_total = max(1, seg.end_ms - seg.start_ms)
    lead_in = max(0, plan.fade_in_ms or 160) if fade_in_ms is None else max(0, int(fade_in_ms))
    lead_out = max(0, plan.fade_out_ms or 160) if fade_out_ms is None else max(0, int(fade_out_ms))
    stagger = min(plan.char_stagger_ms, max(0, dur_total // max(n * 4, 1)))
    pre_bgr = ass_bgr(plan.karaoke_pre_color)
    blur_base = f"\\blur{base_blur:g}" if base_blur > 0 else ""
    base_bord = plan.orig_style.outline_width if rest_bord is None else float(rest_bord)
    out: list[str] = []
    mode = plan.karaoke_style

    for idx, g in enumerate(graphemes):
        if g.isspace():
            continue
        p = positions[idx]
        pos_tag = f"\\an5\\pos({p['x']:g},{p['y']:g})"
        p_bgr = ass_bgr(primary[idx] if idx < len(primary) else "#FFFFFF")
        o_bgr = ass_bgr(outline[idx] if idx < len(outline) else plan.orig_style.outline_color)
        syl_s, syl_e = timings[idx]
        sdur = max(1, syl_e - syl_s)
        in_start = min(syl_s, seg.start_ms + idx * stagger)
        out_end = max(syl_e, min(seg.end_ms, seg.end_ms - (n - 1 - idx) * stagger))
        ch = escape_ass_text(g)

        if mode == "swap":
            # Primary <-> outline color-swap (Bandori S3 OP1 / Little Busters! pattern).
            # If the glyph fill matches karaoke_pre_color (e.g. uncolored white text),
            # swap against its outline color so fill and border always stay readable.
            theme_bgr = o_bgr if p_bgr.upper() == pre_bgr.upper() else p_bgr
            if in_start < syl_s:
                fi = min(lead_in, syl_s - in_start)
                out.append(
                    dialogue(
                        layer,
                        in_start,
                        syl_s,
                        style_name,
                        speaker_name,
                        margin_v,
                        f"{seg.id}#fx",
                        rf"{{{pos_tag}{extra_tags}\1c&H{theme_bgr}&\3c&H{pre_bgr}&{blur_base}\fad({fi},0)}}{ch}",
                        plan.orig_style.margin_h,
                    )
                )
            fi_syl = min(lead_in, max(1, sdur // 2)) if in_start >= syl_s else 0
            fo_syl = min(lead_out, max(1, sdur // 2)) if syl_e >= out_end else 0
            fad_syl = f"\\fad({fi_syl},{fo_syl})" if (fi_syl or fo_syl) else ""
            out.append(
                dialogue(
                    layer,
                    syl_s,
                    max(syl_s + 1, syl_e),
                    style_name,
                    speaker_name,
                    margin_v,
                    f"{seg.id}#fx",
                    rf"{{{pos_tag}{extra_tags}{blur_base}\1c&H{theme_bgr}&\3c&H{pre_bgr}&{fad_syl}"
                    rf"\t(0,{sdur},\1c&H{pre_bgr}&\3c&H{theme_bgr}&)}}{ch}",
                    plan.orig_style.margin_h,
                )
            )
            if syl_e < out_end:
                fo = min(lead_out, out_end - syl_e)
                out.append(
                    dialogue(
                        layer,
                        syl_e,
                        out_end,
                        style_name,
                        speaker_name,
                        margin_v,
                        f"{seg.id}#fx",
                        rf"{{{pos_tag}{extra_tags}\1c&H{pre_bgr}&\3c&H{theme_bgr}&{blur_base}\fad(0,{fo})}}{ch}",
                        plan.orig_style.margin_h,
                    )
                )
        else:
            # Glow + scale pop highlight (wav.ass pattern).
            hit_ms = min(100, max(20, sdur // 3))
            glow_bord = base_bord + min(3.0, plan.glow_outline_add * 0.6)
            glow_blur = max(3.0, base_blur + 3.0)
            if in_start < syl_s:
                fi = min(lead_in, syl_s - in_start)
                out.append(
                    dialogue(
                        layer,
                        in_start,
                        syl_s,
                        style_name,
                        speaker_name,
                        margin_v,
                        f"{seg.id}#fx",
                        rf"{{{pos_tag}{extra_tags}\1c&H{p_bgr}&\3c&H{o_bgr}&{blur_base}\fad({fi},0)}}{ch}",
                        plan.orig_style.margin_h,
                    )
                )
            fi_syl = min(lead_in, max(1, sdur // 2)) if in_start >= syl_s else 0
            fo_syl = min(lead_out, max(1, sdur // 2)) if syl_e >= out_end else 0
            fad_syl = f"\\fad({fi_syl},{fo_syl})" if (fi_syl or fo_syl) else ""
            out.append(
                dialogue(
                    layer + 1,
                    syl_s,
                    max(syl_s + 1, syl_e),
                    style_name,
                    speaker_name,
                    margin_v,
                    f"{seg.id}#fx",
                    rf"{{{pos_tag}{extra_tags}\1c&H{p_bgr}&\3c&H{o_bgr}&\bord{glow_bord:g}\blur{glow_blur:g}{fad_syl}"
                    rf"\t(0,{hit_ms},\3c&H{pre_bgr}&\fscx124\fscy124)"
                    rf"\t({hit_ms},{sdur},\3c&H{o_bgr}&\fscx100\fscy100\bord{base_bord:g}\blur{base_blur:g})}}{ch}",
                    plan.orig_style.margin_h,
                )
            )
            if syl_e < out_end:
                fo = min(lead_out, out_end - syl_e)
                out.append(
                    dialogue(
                        layer,
                        syl_e,
                        out_end,
                        style_name,
                        speaker_name,
                        margin_v,
                        f"{seg.id}#fx",
                        rf"{{{pos_tag}{extra_tags}\1c&H{p_bgr}&\3c&H{o_bgr}&{blur_base}\fad(0,{fo})}}{ch}",
                        plan.orig_style.margin_h,
                    )
                )
    return out


def render_char_fade_lines(
    seg: Segment,
    plan: FxPlan,
    style_name: str,
    speaker_name: str,
    *,
    primary: list[str],
    outline: list[str],
    positions: list[dict[str, float]],
    margin_v: int,
    base_blur: float,
    layer: int,
    fade_in_ms: int | None = None,
    fade_out_ms: int | None = None,
    extra_tags: str = "",
) -> list[str]:
    """Render staggered per-character lead-in / lead-out transition lines within [seg.start_ms, seg.end_ms]."""
    graphemes = split_graphemes(seg.text)
    if not graphemes or len(positions) != len(graphemes):
        return []
    n = len(graphemes)
    dur_total = max(1, seg.end_ms - seg.start_ms)
    lead_in = max(80, plan.fade_in_ms or 180) if fade_in_ms is None else max(0, int(fade_in_ms))
    lead_out = max(80, plan.fade_out_ms or 180) if fade_out_ms is None else max(0, int(fade_out_ms))
    stagger = min(plan.char_stagger_ms, max(0, dur_total // max(n * 3, 1)))
    blur_base = f"\\blur{base_blur:g}" if base_blur > 0 else ""
    out: list[str] = []
    for idx, g in enumerate(graphemes):
        if g.isspace():
            continue
        p = positions[idx]
        p_bgr = ass_bgr(primary[idx] if idx < len(primary) else "#FFFFFF")
        o_bgr = ass_bgr(outline[idx] if idx < len(outline) else plan.orig_style.outline_color)
        s_ms = min(seg.end_ms - 1, seg.start_ms + idx * stagger)
        e_ms = max(s_ms + 1, seg.end_ms - (n - 1 - idx) * stagger)
        span = max(1, e_ms - s_ms)
        fi = min(lead_in, max(1, span // 2))
        fo = min(lead_out, max(1, span - fi))
        out.append(
            dialogue(
                layer,
                s_ms,
                e_ms,
                style_name,
                speaker_name,
                margin_v,
                f"{seg.id}#fx",
                rf"{{\an5\pos({p['x']:g},{p['y']:g}){extra_tags}\1c&H{p_bgr}&\3c&H{o_bgr}&{blur_base}\fad({fi},{fo})}}{escape_ass_text(g)}",
                plan.orig_style.margin_h,
            )
        )
    return out


def render_sparkle_particles(
    seg: Segment,
    plan: FxPlan,
    speaker_name: str,
    *,
    play_x: int,
    play_y: int,
    y_block_top: int,
    y_block_bottom: int,
    est_width: float,
    primary_colors: list[str],
    scale_y: float,
    layer: int,
) -> list[str]:
    """Emit deterministic seeded glitter/note/snowflake particles (KE AutoTags glitter pattern)."""
    dur_ms = seg.end_ms - seg.start_ms
    if dur_ms < 250:
        return []
    seed = zlib.crc32(seg.id.encode("utf-8")) & 0xFFFFFFFF
    rng = random.Random(seed)
    count = min(14, max(2, int(plan.sparkle_density * max(1.0, est_width / (260.0 * max(scale_y, 0.25))))))
    half_w = max(40.0, est_width / 2.0 + 18.0 * scale_y)
    cx = play_x / 2.0
    cy = (y_block_top + y_block_bottom) / 2.0
    shape_cmd = vector_shape(plan.sparkle_shape, max(14, round(20 * scale_y)))
    palette = list({c.upper() for c in primary_colors if c}) or [plan.accent_color]
    out: list[str] = []
    # Stratified horizontal bucketing prevents particle clumping across the line width.
    bucket_w = (2.0 * half_w) / count
    strata = list(range(count))
    rng.shuffle(strata)
    for b_idx in strata:
        p_dur = rng.randint(420, min(950, max(450, dur_ms)))
        offset = rng.randint(0, max(0, dur_ms - p_dur))
        ps = seg.start_ms + offset
        pe = min(seg.end_ms, ps + p_dur)
        if pe - ps < 150:
            continue
        x_lo = -half_w + b_idx * bucket_w
        x_hi = x_lo + bucket_w
        x0 = max(12, min(play_x - 12, round(cx + rng.uniform(x_lo, x_hi))))
        y0 = max(12, min(play_y - 12, round(cy + rng.uniform(-22 * scale_y, 16 * scale_y))))
        dx = rng.uniform(-26 * scale_y, 26 * scale_y)
        dy = rng.uniform(-64 * scale_y, -24 * scale_y)
        x1 = max(12, min(play_x - 12, round(x0 + dx)))
        y1 = max(12, min(play_y - 12, round(y0 + dy)))
        col = rng.choice(palette)
        col_bgr = ass_bgr(col)
        s_init = rng.randint(55, 95)
        s_peak = rng.randint(105, 145)
        s_end = rng.randint(40, 75)
        span = pe - ps
        t1 = max(40, span // 3)
        t2 = max(t1 + 40, (span * 2) // 3)
        rot = rng.randint(-45, 45)
        rot_tag = rf"\frz{rot}" if plan.sparkle_shape != "note8" else ""
        out.append(
            dialogue(
                layer,
                ps,
                pe,
                "CardVector",
                speaker_name,
                0,
                f"{seg.id}#fx",
                rf"{{\an5\move({x0},{y0},{x1},{y1})\bord0\shad0\blur0.8\1c&H{col_bgr}&{rot_tag}"
                rf"\fscx{s_init}\fscy{s_init}\fad(40,120)"
                rf"\t(0,{t1},\1a&H90&\fscx{s_peak}\fscy{s_peak})"
                rf"\t({t1},{t2},\1a&H10&\fscx{s_init}\fscy{s_init})"
                rf"\t({t2},{span},\1a&HD0&\fscx{s_end}\fscy{s_end})}}{shape_cmd}",
                0,
            )
        )
    return out


def render_hook_split_tone(
    seg: Segment,
    plan: FxPlan,
    style_name: str,
    speaker_name: str,
    *,
    orig_pos_tag: str,
    fad_tag: str,
    pop_tag: str,
    wrapped_text: str,
    margin_v: int,
    play_x: int,
    y_block_top: int,
    y_block_bottom: int,
    layer: int,
) -> str:
    """Render an upper-half bright split-tone overlay using \\iclip (Seekladoom 黑白clip-上下 pattern)."""
    y_mid = round((y_block_top + y_block_bottom) / 2.0)
    top_col = ass_bgr(plan.accent_color)
    out_col = ass_bgr(plan.accent_outline_color)
    return dialogue(
        layer,
        seg.start_ms,
        seg.end_ms,
        style_name,
        speaker_name,
        margin_v,
        f"{seg.id}#fx",
        f"{orig_pos_tag}{fad_tag}{pop_tag}"
        rf"{{\clip(0,{max(0, y_block_top - 12)},{play_x},{y_mid})\1c&H{top_col}&\3c&H{out_col}&}}{wrapped_text}",
        plan.orig_style.margin_h,
    )


def segment_role(seg: Segment, plan: FxPlan) -> str | None:
    role = plan.segment_roles.get(seg.id)
    if role:
        return role
    if isinstance(seg.fx, dict) and seg.fx.get("role") in {"lyric", "chorus", "hook", "call", "mc"}:
        return str(seg.fx["role"])
    return None


_SINGLE_WEIGHT_ACCENT_FONTS = frozenset(
    {
        "smiley sans",
        "得意黑",
        "anton",
        "bangers",
        "dela gothic one",
        "mochiy pop one",
        "rocknroll one",
        "poetsen one",
        "lilita one",
        "luckiest guy",
        "permanent marker",
        "jf-openhuninn-2.1",
        "huninn",
        "chillroundm",
        "chillroundf",
    }
)


def _resolve_accent_bold(plan: FxPlan) -> bool:
    if plan.accent_bold is not None:
        return bool(plan.accent_bold)
    if plan.accent_font and plan.accent_font.strip().lower() in _SINGLE_WEIGHT_ACCENT_FONTS:
        return False
    return plan.bold


def estimate_text_px(
    text: str,
    font_size: int,
    spacing: float,
    *,
    font_info: tuple[str | Path, int] | None = None,
) -> float:
    graphemes = split_graphemes(text)
    if not graphemes:
        return 0.0
    if font_info is not None:
        win_scale, _lh_mult = _font_libass_metrics(str(font_info[0]), int(font_info[1]))
        pil_font = _load_pil_font(str(font_info[0]), int(font_info[1]), font_size * win_scale)
        if pil_font is not None:
            try:
                return float(pil_font.getlength(text)) + max(0, len(graphemes) - 1) * spacing
            except Exception:
                pass
    width = sum(_heuristic_grapheme_width(g, font_size) for g in graphemes)
    return width + max(0, len(graphemes) - 1) * spacing


def build_extra_styles(
    plan: FxPlan,
    roles_used: set[str],
    *,
    scale_y: float,
    editable: bool,
) -> tuple[list[str], int, int]:
    accent_face = plan.accent_font or plan.font
    accent_bold = _resolve_accent_bold(plan)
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
                round(plan.orig_style.outline_width + 0.2 * scale_y, 2),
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
                round(plan.orig_style.outline_width + 0.6 * scale_y, 2),
                round(plan.orig_style.shadow + 0.3 * scale_y, 2),
                bold=accent_bold,
                spacing=max(plan.orig_style.spacing, round(1.5 * scale_y, 2)),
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
                round(4.0 * scale_y, 2),
                round(1.5 * scale_y, 2),
                alignment=8,
                bold=accent_bold,
                spacing=round(1.5 * scale_y, 2),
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
                round(3.8 * scale_y, 2),
                round(1.5 * scale_y, 2),
                alignment=7,
                bold=accent_bold,
                spacing=round(1.5 * scale_y, 2),
            )
        )
        if tc.subtitle:
            has_han = any("\u3400" <= ch <= "\u4dbf" or "\u4e00" <= ch <= "\u9fff" for ch in tc.subtitle)
            has_kana = any("\u3040" <= ch <= "\u30ff" for ch in tc.subtitle)
            sub_face = plan.translation_font if plan.translation_font and has_han and not has_kana else plan.font
            extra_styles.append(
                style_line(
                    "CardSub",
                    sub_face,
                    max(14, round(28 * scale_y)),
                    tc.sub_color,
                    tc.text_outline_color,
                    round(2.5 * scale_y, 2),
                    round(1.0 * scale_y, 2),
                    alignment=7,
                    bold=plan.bold,
                    spacing=round(1.0 * scale_y, 2),
                )
            )
    if (plan.title_card or plan.sparkle_fx or ("hook" in roles_used and plan.hook_stars)) and not editable:
        vec_outline = plan.title_card.outline_color if plan.title_card else plan.accent_outline_color
        extra_styles.append(
            style_line(
                "CardVector",
                "Arial",
                max(12, round(40 * scale_y)),
                "#FFFFFF",
                vec_outline,
                round(2.0 * scale_y, 2),
                0.0,
                alignment=5,
                bold=False,
            )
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
            + vector_shape(plan.hook_shape, max(18, round(34 * scale_y))),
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


def call_layout_metrics(scale_y: float) -> dict[str, int]:
    call_margin_v = round(44 * scale_y)
    call_size = max(22, round(50 * scale_y))
    call_tr_size = max(16, round(30 * scale_y))
    call_gap = max(8, round(14 * scale_y))
    call_tr_gap = max(4, round(6 * scale_y))
    return {
        "margin_v": call_margin_v,
        "font_size": call_size,
        "tr_font_size": call_tr_size,
        "gap": call_gap,
        "tr_gap": call_tr_gap,
        "lane_step": call_size + call_gap,
    }


def _place_top_rect(
    start_ms: int,
    end_ms: int,
    height: int,
    occupied: list[tuple[int, int, int, int]],
    *,
    base_y: int,
    gap: int,
) -> int:
    y_top = base_y
    overlapping = [(yt, yb) for cs, ce, yt, yb in occupied if start_ms < ce and end_ms > cs]
    overlapping.sort()
    for yt, yb in overlapping:
        if y_top + height <= yt:
            break
        y_top = max(y_top, yb + gap)
    occupied.append((start_ms, end_ms, y_top, y_top + height))
    return y_top


def render_calls(
    plan: FxPlan,
    *,
    scale_y: float,
    occupied: list[tuple[int, int, int, int]] | None = None,
) -> list[str]:
    beat_pop = r"\t(0,100,\fscx114\fscy114)\t(100,260,\fscx100\fscy100)"
    m = call_layout_metrics(scale_y)
    spans = occupied if occupied is not None else []
    out: list[str] = []
    indexed = [
        (c_idx, badge) for c_idx, badge in enumerate(plan.calls) if badge.end_ms > badge.start_ms and badge.text.strip()
    ]
    indexed.sort(key=lambda item: (item[1].start_ms, item[1].end_ms, item[0]))
    for c_idx, badge in indexed:
        y_top = _place_top_rect(
            badge.start_ms,
            badge.end_ms,
            m["font_size"],
            spans,
            base_y=m["margin_v"],
            gap=m["gap"],
        )
        color_tag = rf"\1c&H{ass_bgr(plan.accent_color)}&" if badge.accent else ""
        out.append(
            dialogue(
                plan.layer("harmony"),
                badge.start_ms,
                badge.end_ms,
                "Call",
                "Call",
                y_top,
                f"call_{c_idx + 1}#fx",
                rf"{{\fad(80,90){color_tag}{beat_pop}}}{escape_ass_text(badge.text.strip())}",
                40,
            )
        )
    return out


def render_call_segment_lines(
    seg: Segment,
    plan: FxPlan,
    speaker_name: str,
    *,
    scale_y: float,
    y_top: int,
    lang: str,
    tr_text: str = "",
) -> tuple[list[str], int, int]:
    beat_pop = r"\t(0,100,\fscx114\fscy114)\t(100,260,\fscx100\fscy100)"
    m = call_layout_metrics(scale_y)
    out: list[str] = []
    fx_count = 0
    tr_count = 0
    if plan.display_mode == "translated_only" and tr_text.strip():
        out.append(
            dialogue(
                plan.layer("harmony"),
                seg.start_ms,
                seg.end_ms,
                "Call",
                speaker_name,
                y_top,
                f"{seg.id}#tr:{lang}",
                rf"{{\fad(80,90)\1c&H{ass_bgr(plan.accent_color)}&{beat_pop}}}{escape_ass_text(tr_text.strip())}",
                40,
            )
        )
        return out, 0, 1
    out.append(
        dialogue(
            plan.layer("harmony"),
            seg.start_ms,
            seg.end_ms,
            "Call",
            speaker_name,
            y_top,
            f"{seg.id}#fx",
            rf"{{\fad(80,90)\1c&H{ass_bgr(plan.accent_color)}&{beat_pop}}}{escape_ass_text(seg.text)}",
            40,
        )
    )
    fx_count = 1
    if plan.display_mode == "bilingual" and tr_text.strip():
        tr_y = y_top + m["font_size"] + m["tr_gap"]
        tr_outline = ass_bgr(plan.translation_style.outline_color)
        out.append(
            dialogue(
                plan.layer("harmony"),
                seg.start_ms,
                seg.end_ms,
                "Call",
                speaker_name,
                tr_y,
                f"{seg.id}#tr:{lang}",
                rf"{{\fad(80,90)\fs{m['tr_font_size']}\bord2.5\shad1.0\1c&HFFFFFF&\3c&H{tr_outline}&}}"
                + escape_ass_text(tr_text.strip()),
                40,
            )
        )
        tr_count = 1
    return out, fx_count, tr_count


def render_call_segment(seg: Segment, plan: FxPlan, speaker_name: str, *, scale_y: float, lane: int = 0) -> str:
    m = call_layout_metrics(scale_y)
    lines, _, _ = render_call_segment_lines(
        seg,
        plan,
        speaker_name,
        scale_y=scale_y,
        y_top=m["margin_v"] + max(0, lane) * m["lane_step"],
        lang=plan.translation_language,
        tr_text="",
    )
    return lines[0]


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
    font_info: tuple[str | Path, int] | None = None,
) -> list[str]:
    dur_ms = max(200, seg.end_ms - seg.start_ms)
    mid_ms = dur_ms // 2
    est_w = estimate_text_px(
        seg.text, hook_size, max(plan.orig_style.spacing, round(1.5 * scale_y, 2)), font_info=font_info
    )
    offset = max(round(120 * scale_y), round(est_w / 2 + 44 * scale_y))
    sx_pair = (
        max(round(36 * scale_y), play_x // 2 - offset),
        min(play_x - round(36 * scale_y), play_x // 2 + offset),
    )
    star_y = round(y_block_top + (y_block_bottom - y_block_top) * 0.5)
    star_col = plan.title_card.accent_color if plan.title_card else plan.accent_outline_color
    out: list[str] = []
    for sx in sx_pair:
        anim_tag = (
            rf"\t(0,{mid_ms},\frz-12\fscx120\fscy120)\t({mid_ms},{dur_ms},\frz10\fscx96\fscy96)"
            if plan.hook_shape == "note8"
            else rf"\t(0,{mid_ms},\frz180\fscx125\fscy125)\t({mid_ms},{dur_ms},\frz360\fscx95\fscy95)"
        )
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
                f"{anim_tag}}}" + vector_shape(plan.hook_shape, max(16, round(28 * scale_y))),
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
