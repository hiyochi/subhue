from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from fontTools.pens.boundsPen import BoundsPen
from fontTools.ttLib import TTFont

_SAMPLE_CHARS: dict[str, str] = {
    "jp": "あいうえお永遠夢空星心",
    "cn": "的一是在不了有和人这",
    "ko": "가나다라마바사아자차",
    "en": "Hamburgefonstiv",
}


def _select_samples(lang_hint: str | None) -> str:
    tag = (lang_hint or "").lower()
    if tag.startswith(("ja", "jp")):
        return _SAMPLE_CHARS["jp"]
    if tag.startswith("ko"):
        return _SAMPLE_CHARS["ko"]
    if tag.startswith("en"):
        return _SAMPLE_CHARS["en"]
    return _SAMPLE_CHARS["cn"]


def measure_font_ink_metrics(
    font_path: str | Path,
    font_number: int = 0,
    *,
    sample_text: str | None = None,
    lang_hint: str | None = None,
) -> dict[str, float]:
    """Measure normalized glyph ink box and WinMetrics scale using fontTools.

    Returns ratios normalized by libass's (usWinAscent + usWinDescent) scale so values
    can be multiplied directly by ASS ``Fontsize`` to get rendered pixel dimensions.
    """
    samples = sample_text or _select_samples(lang_hint)
    with TTFont(str(font_path), fontNumber=font_number) as tt:
        head = tt.get("head", None)
        upm = float(getattr(head, "unitsPerEm", 1000) or 1000)
        os2 = tt.get("OS/2", None)
        hhea = tt.get("hhea", None)
        win_h = 0.0
        if os2 is not None:
            win_h = float((getattr(os2, "usWinAscent", 0) or 0) + (getattr(os2, "usWinDescent", 0) or 0))
        if win_h <= 0 and hhea is not None:
            win_h = float((getattr(hhea, "ascent", 0) or 0) - (getattr(hhea, "descent", 0) or 0))
        if win_h <= 0:
            win_h = upm

        cmap = tt.getBestCmap() or {}
        glyph_set = tt.getGlyphSet()
        hmtx = tt.get("hmtx", None)
        widths: list[float] = []
        heights: list[float] = []
        advances: list[float] = []
        sidebearings: list[float] = []

        hmtx_metrics = getattr(hmtx, "metrics", None)
        for ch in samples:
            gname = cmap.get(ord(ch))
            if not gname or gname not in glyph_set:
                continue
            pen = BoundsPen(glyph_set)
            try:
                glyph_set[gname].draw(pen)
            except Exception:
                continue
            if pen.bounds is None:
                continue
            x0, y0, x1, y1 = pen.bounds
            bw = max(0.0, float(x1 - x0))
            bh = max(0.0, float(y1 - y0))
            if bw <= 0 or bh <= 0:
                continue
            widths.append(bw / win_h)
            heights.append(bh / win_h)
            if isinstance(hmtx_metrics, dict) and gname in hmtx_metrics:
                adv, lsb = hmtx_metrics[gname]
                adv_f = float(adv) / win_h
                rsb_f = max(0.0, adv_f - (float(lsb) / win_h + bw / win_h))
                advances.append(adv_f)
                sidebearings.append((max(0.0, float(lsb) / win_h) + rsb_f) * 0.5)

        if not widths:
            return {
                "win_scale": upm / win_h,
                "ink_w": 0.66,
                "ink_h": 0.66,
                "aspect": 1.0,
                "advance": 0.72,
                "sidebearing": 0.03,
                "measured_glyphs": 0.0,
            }
        avg_w = sum(widths) / len(widths)
        avg_h = sum(heights) / len(heights)
        avg_adv = sum(advances) / len(advances) if advances else avg_w
        avg_sb = sum(sidebearings) / len(sidebearings) if sidebearings else max(0.0, (avg_adv - avg_w) * 0.5)
        return {
            "win_scale": round(upm / win_h, 4),
            "ink_w": round(avg_w, 4),
            "ink_h": round(avg_h, 4),
            "aspect": round(avg_w / max(avg_h, 1e-6), 4),
            "advance": round(avg_adv, 4),
            "sidebearing": round(avg_sb, 4),
            "measured_glyphs": float(len(widths)),
        }


def visual_top_margin_compensation(margin_px: float, play_res_y: int) -> float:
    """Perceptual offset keeping bottom-edge vs top-edge margins visually balanced."""
    return round(min(max(0.0, margin_px) / 5.0, max(1.0, play_res_y) / 216.0), 2)


def match_bilingual_styles(
    ref_metrics: dict[str, float],
    target_metrics: dict[str, float],
    *,
    ref_font_size: int,
    ref_outline_width: float,
    ref_shadow: float,
    ref_spacing: float = 0.0,
    area_ratio: float = 1.0,
    play_res_y: int = 1080,
    opposing_edges: bool = False,
    ref_margin_v: int = 40,
) -> dict[str, Any]:
    """Compute optically balanced translation style parameters relative to reference style.

    Uses ink-box area ratio ``S`` (length ratio ``L = sqrt(S)``) and scales border/shadow
    by ``S ** (1/6) == L ** (1/3)`` so strokes look visually matched across font families.
    """
    safe_ratio = max(0.25, min(4.0, float(area_ratio)))
    ref_area_norm = max(1e-6, ref_metrics["ink_w"] * ref_metrics["ink_h"])
    tgt_area_norm = max(1e-6, target_metrics["ink_w"] * target_metrics["ink_h"])
    # Solve target_size so (target_size^2 * tgt_area_norm) / (ref_size^2 * ref_area_norm) == safe_ratio
    size_scale = math.sqrt(safe_ratio * ref_area_norm / tgt_area_norm)
    target_font_size = max(14, round(ref_font_size * size_scale))
    length_ratio = math.sqrt(safe_ratio)
    stroke_scale = safe_ratio ** (1.0 / 6.0)
    target_outline_width = round(max(0.0, ref_outline_width * stroke_scale), 2)
    target_shadow = round(max(0.0, ref_shadow * stroke_scale), 2)

    # Balance vertical aspect ratio gently (clamped so glyphs never look distorted).
    raw_scale_y = 100.0 * (target_metrics["aspect"] / max(ref_metrics["aspect"], 1e-6))
    target_scale_y = round(max(92.0, min(108.0, raw_scale_y)), 1)

    # Sidebearing-aware spacing with a small perceptual looseness bonus for secondary lines.
    ref_ink_w_px = ref_font_size * ref_metrics["ink_w"]
    ref_gap_px = ref_spacing + 2.0 * ref_font_size * ref_metrics["sidebearing"]
    tgt_sb_px = 2.0 * target_font_size * target_metrics["sidebearing"]
    perceptual_comp_px = 0.015 * ref_ink_w_px
    target_spacing = round(max(-2.0, min(12.0, (ref_gap_px + perceptual_comp_px) * length_ratio - tgt_sb_px)), 2)

    margin_comp = visual_top_margin_compensation(ref_margin_v, play_res_y) if opposing_edges else 0.0
    return {
        "font_size": target_font_size,
        "outline_width": target_outline_width,
        "shadow": target_shadow,
        "spacing": target_spacing,
        "scale_y": target_scale_y,
        "area_ratio": round(safe_ratio, 3),
        "stroke_scale": round(stroke_scale, 4),
        "opposing_margin_compensation_px": margin_comp,
    }


def apply_bilingual_match_to_plan(
    plan_data: dict[str, Any],
    ref_font_info: tuple[str | Path, int],
    target_font_info: tuple[str | Path, int],
    *,
    ref_lang: str | None = "jp",
    target_lang: str | None = "cn",
    area_ratio: float = 1.0,
    play_res_y: int = 1080,
) -> dict[str, Any]:
    """Return updated plan dict and diagnostics with optically matched secondary style.

    In ``orig_top`` mode (default), ``orig_style`` is the reference and ``translation_style``
    is balanced against it. In ``tr_top`` mode, ``translation_style`` is the primary line
    and ``orig_style`` is balanced against it so the primary translation is never shrunk.
    """
    orig = dict(plan_data.get("orig_style") or {})
    tr = dict(plan_data.get("translation_style") or {})
    tr_is_primary = plan_data.get("bilingual_order") == "tr_top"

    if tr_is_primary:
        primary_m = measure_font_ink_metrics(target_font_info[0], target_font_info[1], lang_hint=target_lang)
        secondary_m = measure_font_ink_metrics(ref_font_info[0], ref_font_info[1], lang_hint=ref_lang)
        primary_style = tr
        secondary_style = orig
        target_style_key = "orig_style"
    else:
        primary_m = measure_font_ink_metrics(ref_font_info[0], ref_font_info[1], lang_hint=ref_lang)
        secondary_m = measure_font_ink_metrics(target_font_info[0], target_font_info[1], lang_hint=target_lang)
        primary_style = orig
        secondary_style = tr
        target_style_key = "translation_style"

    matched = match_bilingual_styles(
        primary_m,
        secondary_m,
        ref_font_size=int(primary_style.get("font_size", 64)),
        ref_outline_width=float(primary_style.get("outline_width", 3.0)),
        ref_shadow=float(primary_style.get("shadow", 1.0)),
        ref_spacing=float(primary_style.get("spacing", 0.0)),
        area_ratio=area_ratio,
        play_res_y=play_res_y,
        ref_margin_v=int(primary_style.get("margin_v", 40)),
    )
    secondary_style["font_size"] = matched["font_size"]
    secondary_style["outline_width"] = matched["outline_width"]
    secondary_style["shadow"] = matched["shadow"]
    secondary_style["spacing"] = matched["spacing"]
    matched["target_style"] = target_style_key
    updated = dict(plan_data)
    updated[target_style_key] = secondary_style
    return {
        "plan": updated,
        "match": matched,
        "ref_metrics": primary_m,
        "target_metrics": secondary_m,
    }
