from __future__ import annotations

from typing import Any

from ..schema.fx_plan import FxPlan
from ..schema.ir import ColorSpan, Segment, Speaker, TranscriptIR, split_graphemes
from .color_math import (
    ass_bgr,
    ass_color_tag,
    ass_style_color,
    contrast_color,
    gradient_color,
)

ASS_HEADER = """[Script Info]
ScriptType: v4.00+
PlayResX: {play_x}
PlayResY: {play_y}
WrapStyle: 2
ScaledBorderAndShadow: yes
Collisions: Ignore
YCbCr Matrix: TV.709
"""


def ass_time(ms: int) -> str:
    ms = max(0, int(ms))
    cs = (ms // 10) % 100
    total_s = ms // 1000
    s = total_s % 60
    m = (total_s // 60) % 60
    h = total_s // 3600
    return f"{h}:{m:02d}:{s:02d}.{cs:02d}"


def _escape_ass_text(text: str) -> str:
    return (
        text.replace("\\", "\\\\")
        .replace("{", "｛")
        .replace("}", "｝")
        .replace("\r", "")
        .replace("\n", "\\N")
    )


def _color_map_for_spans(
    text: str,
    spans: list[ColorSpan],
    fallback_colors: list[str],
    fallback_default: str,
    *,
    outline_mode: str = "outline",
    outline_color: str = "#101010",
) -> tuple[list[str], list[str]]:
    """Return (primary_colors per grapheme, outline_colors per grapheme)."""
    graphemes = split_graphemes(text)
    n = len(graphemes)
    if not fallback_colors:
        fallback_colors = [fallback_default]
    primary: list[str] = []
    for idx in range(n):
        color: str | None = None
        for span in spans:
            if span.start_grapheme <= idx < span.end_grapheme:
                length = max(span.end_grapheme - span.start_grapheme, 1)
                t = (idx - span.start_grapheme + 0.5) / length
                color = gradient_color(span.colors, t)
                break
        if color is None:
            if len(fallback_colors) == 1:
                color = fallback_colors[0]
            else:
                t = (idx + 0.5) / max(n, 1)
                color = gradient_color(fallback_colors, t)
        primary.append(color.upper())
    outline: list[str] = []
    for idx in range(n):
        if outline_mode == "fill":
            outline.append(contrast_color([primary[idx]]))
        else:
            outline.append(outline_color)
    return primary, outline


def _words_timing_healthy(seg: Segment) -> bool:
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


def _grapheme_kf_durations(seg: Segment) -> list[int]:
    """Allocate karaoke \\kf centiseconds across graphemes using aligned words when matching."""
    graphemes = split_graphemes(seg.text)
    if not graphemes:
        return []
    total_cs = max(len(graphemes), (seg.end_ms - seg.start_ms) // 10)
    words = seg.words or []
    if words and _words_timing_healthy(seg):
        norm_text = "".join(g for g in graphemes if not g.isspace()).lower()
        norm_words = "".join(
            ch for w in words for ch in w.text if not ch.isspace()
        ).lower()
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
        elif reset_outline and idx == 0:
            pass
        if kf_centis is not None and idx < len(kf_centis):
            parts.append(f"{{\\kf{kf_centis[idx]}}}")
        parts.append(_escape_ass_text(g))
    return "".join(parts)


def _segment_fallback_colors(seg: Segment, speakers: dict[str, Speaker]) -> list[str]:
    colors: list[str] = []
    for sid in seg.speaker_ids:
        sp = speakers.get(sid)
        if sp and sp.style.color and sp.style.color.upper() not in colors:
            colors.append(sp.style.color.upper())
    return colors


def _style_line(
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
        f"Style: {name},{font},{size},{ass_style_color(primary)},{ass_style_color(primary)},"
        f"{ass_style_color(outline_color)},&H60000000,{1 if bold else 0},0,0,0,100,100,"
        f"{spacing},0,1,{outline_width},{shadow},{alignment},40,40,0,1"
    )


def _layout_metrics(
    plan: FxPlan,
    play_x: int,
    play_y: int,
    *,
    orig_lines: int,
    tr_lines: int,
) -> dict[str, int]:
    safe = plan.safe_zones
    tr_line_h = int(plan.translation_style.font_size * 1.25)
    orig_line_h = int(plan.orig_style.font_size * 1.25)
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


def _dialogue(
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
        f"Dialogue: {layer},{ass_time(start_ms)},{ass_time(end_ms)},{style},{name},"
        f"{margin_h},{margin_h},{margin_v},{effect},{text}"
    )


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


def render_ass(
    ir: TranscriptIR,
    plan: FxPlan | None = None,
    *,
    editable: bool = False,
    font_families_out: list[str] | None = None,
) -> dict[str, Any]:
    plan = plan or FxPlan()
    editable = editable or plan.editable
    media = ir.media
    fallback_dims = str(media.display_width or 1920), str(media.display_height or 1080)
    play_x = int(plan.model_extra.get("play_res_x") or fallback_dims[0]) if plan.model_extra else int(fallback_dims[0])
    play_y = int(plan.model_extra.get("play_res_y") or fallback_dims[1]) if plan.model_extra else int(fallback_dims[1])
    lang = plan.translation_language
    segments = sorted(ir.segments, key=lambda s: (s.start_ms, s.track, s.end_ms))

    max_orig_lines = 1
    max_tr_lines = 1
    for seg in segments:
        orig_lines = _text_width_lines(seg.text, seg.layout.orig_breaks)
        max_orig_lines = max(max_orig_lines, orig_lines)
        tr_text = seg.translations.get(lang, "")
        if tr_text:
            max_tr_lines = max(
                max_tr_lines,
                _text_width_lines(tr_text, seg.layout.tr_breaks.get(lang, [])),
            )
    metrics = _layout_metrics(
        plan,
        play_x,
        play_y,
        orig_lines=max_orig_lines,
        tr_lines=max_tr_lines if plan.display_mode == "bilingual" else 0,
    )

    families = [plan.font]
    if plan.translation_font:
        families.append(plan.translation_font)
    if font_families_out is not None:
        font_families_out.extend(f for f in families if f not in font_families_out)

    lines: list[str] = [
        ASS_HEADER.replace("{play_x}", str(play_x)).replace("{play_y}", str(play_y)),
        "[V4+ Styles]",
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding",
        _style_line(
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
        _style_line(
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
        _style_line(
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
        _style_line(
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
        "",
        "[Events]",
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
    ]

    stats = {"orig_lines": 0, "translation_lines": 0, "fx_lines": 0, "clip_strips": 0, "segments": len(segments)}
    segments_by_track: dict[int, list[Segment]] = {}
    for seg in segments:
        segments_by_track.setdefault(seg.track, []).append(seg)
    top_index_by_seg: dict[str, int] = {}
    for track, segs in segments_by_track.items():
        if track > 0:
            for idx, seg in enumerate(segs):
                top_index_by_seg[seg.id] = idx

    for seg in segments:
        fallback = _segment_fallback_colors(seg, ir.speakers)
        if not fallback:
            fallback = ["#FFFFFF"]
        speaker_name = " / ".join(
            ir.speakers[s].name for s in seg.speaker_ids if s in ir.speakers
        ) or "Default"
        is_top = seg.track > 0
        style_orig = "Top" if is_top else "Orig"
        style_tr = "Top" if is_top else "Trans"
        margin_v_orig = (
            metrics["top_margin_v"] + top_index_by_seg.get(seg.id, 0) * (metrics["orig_line_h"] * 2 + 16)
            if is_top
            else metrics["orig_margin_v"]
        )
        margin_v_tr = margin_v_orig + metrics["tr_line_h"] if is_top else metrics["tr_margin_v"]
        tr_pos_y = (
            margin_v_orig + metrics["orig_line_h"] + plan.translation_style.gap
            if is_top
            else play_y - margin_v_tr
        )
        orig_pos_tag = _pos_tag(play_x, play_y, margin_v_orig, top=is_top)
        tr_pos_tag = _pos_tag(play_x, play_y, margin_v_tr, top=is_top, y=tr_pos_y)
        orig_lines_n = _text_width_lines(seg.text, seg.layout.orig_breaks)
        y_block_top = (play_y - margin_v_orig - metrics["orig_line_h"] * orig_lines_n) if not is_top else margin_v_orig
        y_block_bottom = y_block_top + metrics["orig_line_h"] * orig_lines_n
        is_spoken = seg.kind in {"speech", "mc"}
        active_outline = (
            plan.mc_outline_color
            if (is_spoken and plan.mc_outline_color and plan.orig_style.outline_mode == "outline")
            else plan.orig_style.outline_color
        )
        fad_tag = (
            f"{{\\fad({plan.fade_in_ms},{plan.fade_out_ms})}}"
            if (not editable and (plan.fade_in_ms > 0 or plan.fade_out_ms > 0))
            else ""
        )
        blur_tag = f"{{\\blur{plan.text_blur:g}}}" if (not editable and plan.text_blur > 0) else ""
        use_karaoke = plan.karaoke and not editable and not is_spoken
        kf_centis = _grapheme_kf_durations(seg) if use_karaoke else None
        kf_prefix = f"{{\\2c&H00{ass_bgr(plan.karaoke_pre_color)}&}}" if use_karaoke else ""

        if plan.display_mode in {"bilingual", "original_only"}:
            primary, outline = _color_map_for_spans(
                seg.text,
                seg.color_spans,
                fallback,
                fallback[0],
                outline_mode=plan.orig_style.outline_mode,
                outline_color=active_outline,
            )
            if plan.render_mode == "clip" and not editable:
                gradient_full = _gradient_sequence(seg.color_spans, fallback, len(split_graphemes(seg.text)))
                if _has_multi_color(gradient_full):
                    plain_text = _wrap_runs(seg.text, ["#FFFFFF"] * len(primary), seg.layout.orig_breaks)
                    outline_color = (
                        contrast_color(gradient_full) if plan.orig_style.outline_mode == "fill" else active_outline
                    )
                    for x1, x2, color in _clip_strips(
                        play_x, max(0, y_block_top - 4), min(play_y, y_block_bottom + 4), gradient_full, plan.clip_steps
                    ):
                        text = (
                            orig_pos_tag
                            + fad_tag
                            + f"{{\\clip({x1},{max(0, y_block_top - 4)},{x2},{min(play_y, y_block_bottom + 4)})"
                            f"\\c&H{ass_bgr(color)}&\\3c&H{ass_bgr(outline_color)}&}}{plain_text}"
                        )
                        lines.append(
                            _dialogue(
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
                else:
                    text = (
                        orig_pos_tag
                        + fad_tag
                        + blur_tag
                        + kf_prefix
                        + _wrap_runs(
                            seg.text,
                            primary,
                            seg.layout.orig_breaks,
                            outline_colors=outline,
                            kf_centis=kf_centis,
                        )
                    )
                    lines.append(
                        _dialogue(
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
            else:
                text = (
                    orig_pos_tag
                    + fad_tag
                    + blur_tag
                    + kf_prefix
                    + _wrap_runs(
                        seg.text,
                        primary,
                        seg.layout.orig_breaks,
                        outline_colors=outline,
                        kf_centis=kf_centis,
                    )
                )
                lines.append(
                    _dialogue(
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
            if plan.glow_fx and not editable:
                blur_str = f"{plan.glow_blur:g}"
                glow_body = _wrap_runs(
                    seg.text,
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
                    + f"{{\\1a&HFF&\\3a&H50&\\bord{glow_bord:g}\\blur{blur_str}}}{glow_body}"
                )
                lines.append(
                    _dialogue(
                        plan.layer("fx"),
                        seg.start_ms,
                        seg.end_ms,
                        "Glow",
                        speaker_name,
                        margin_v_orig,
                        f"{seg.id}#fx",
                        text,
                        plan.orig_style.margin_h,
                    )
                )
                stats["fx_lines"] += 1

        tr_text = seg.translations.get(lang)
        if plan.display_mode in {"bilingual", "translated_only"} and tr_text:
            tr_spans = seg.translation_color_spans.get(lang, [])
            tr_breaks = seg.layout.tr_breaks.get(lang, [])
            if plan.translation_style.color_mode == "solid":
                tr_primary = [plan.translation_style.fallback_color] * len(split_graphemes(tr_text))
                tr_outline_hex = (
                    plan.mc_outline_color
                    if (is_spoken and plan.mc_outline_color)
                    else plan.translation_style.outline_color
                )
                tr_outline = [tr_outline_hex] * len(tr_primary)
            elif plan.translation_style.color_mode == "subtle_outline":
                primary = ["#FFFFFF"] * len(split_graphemes(tr_text))
                outline, _ = _color_map_for_spans(
                    tr_text, tr_spans, fallback, fallback[0], outline_mode="outline"
                )
                tr_primary = primary
                tr_outline = outline
            else:
                tr_primary, tr_outline = _color_map_for_spans(
                    tr_text,
                    tr_spans,
                    fallback,
                    fallback[0],
                    outline_mode="outline",
                )
                tr_outline_hex = (
                    plan.mc_outline_color
                    if (is_spoken and plan.mc_outline_color)
                    else plan.translation_style.outline_color
                )
                tr_outline = [tr_outline_hex] * len(tr_primary)
            tr_margin = margin_v_tr
            tr_style = style_tr
            tr_tag = tr_pos_tag
            if plan.display_mode == "translated_only" and not is_top:
                tr_style = "Orig"
                tr_margin = metrics["orig_margin_v"]
                tr_tag = _pos_tag(play_x, play_y, tr_margin, top=False)
            include_tr_outline = (
                plan.translation_style.color_mode in {"subtle_outline", "solid"}
                or plan.orig_style.outline_mode == "fill"
                or (is_spoken and plan.mc_outline_color is not None)
            )
            text = (
                tr_tag
                + fad_tag
                + blur_tag
                + _wrap_runs(
                    tr_text,
                    tr_primary,
                    tr_breaks,
                    outline_colors=tr_outline if include_tr_outline else None,
                )
            )
            tr_margin_h_raw = getattr(plan.translation_style, "margin_h", 40)
            tr_margin_h = tr_margin_h_raw if isinstance(tr_margin_h_raw, int) else 40
            lines.append(
                _dialogue(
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


def _gradient_sequence(
    spans: list[ColorSpan],
    fallback: list[str],
    grapheme_count: int,
) -> list[str]:
    seq: list[str] = []
    for idx in range(grapheme_count):
        color = None
        for span in spans:
            if span.start_grapheme <= idx < span.end_grapheme:
                length = max(span.end_grapheme - span.start_grapheme, 1)
                t = (idx - span.start_grapheme + 0.5) / length
                color = gradient_color(span.colors, t)
                break
        if color is None:
            if len(fallback) == 1:
                color = fallback[0]
            else:
                color = gradient_color(fallback, (idx + 0.5) / max(grapheme_count, 1))
        seq.append(color)
    return seq


def _has_multi_color(colors: list[str]) -> bool:
    return len({c.upper() for c in colors}) > 1
