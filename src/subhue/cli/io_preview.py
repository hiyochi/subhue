from __future__ import annotations

from pathlib import Path
from typing import Any

from PIL import Image, ImageChops, ImageDraw

from ..media.burner import stage_subtitle_files
from ..media.ffmpeg import run_binary
from ..schema.fx_plan import FxPlan
from ..schema.response import SubhueError
from .common import parse_time_ms


def parse_scale(scale: str | None) -> int | None:
    if not scale or scale.lower() in {"none", "native", "original"}:
        return None
    text = scale.lower().rstrip("p")
    try:
        return int(text)
    except ValueError as exc:
        raise SubhueError("BAD_SCALE", f"invalid scale: {scale}") from exc


def parse_sheet(sheet: str | None) -> tuple[int, int] | None:
    if not sheet:
        return None
    m = sheet.lower().split("x")
    if len(m) != 2:
        raise SubhueError("BAD_CONTACT_SHEET", f"expected COLSxROWS, got {sheet}")
    try:
        cols, rows = int(m[0]), int(m[1])
    except ValueError as exc:
        raise SubhueError("BAD_CONTACT_SHEET", f"expected COLSxROWS, got {sheet}") from exc
    if cols < 1 or rows < 1 or cols * rows > 12:
        raise SubhueError("BAD_CONTACT_SHEET", f"invalid contact sheet layout: {sheet}")
    return cols, rows


def _frame_visual_lines(seg: Any, primary_lang: str | None, plan: FxPlan) -> list[str]:
    """Return top-to-bottom labeled subtitle lines using the frame's actual script/language."""
    from ..export.fx_suggest import _detect_script_lang

    orig_lang = primary_lang or "und"
    if seg is not None and getattr(seg, "text", "").strip():
        orig_lang = _detect_script_lang([seg.text], getattr(seg, "language", None) or primary_lang)
    tr_lang = str(plan.translation_language or "und")
    if plan.display_mode == "translated_only":
        return [f"translation ({tr_lang})"]
    if plan.display_mode == "original_only":
        return [f"orig ({orig_lang})"]
    if plan.bilingual_order == "tr_top":
        return [f"translation ({tr_lang})", f"orig ({orig_lang})"]
    return [f"orig ({orig_lang})", f"translation ({tr_lang})"]


def segment_at(ir, at_ms: int):
    for seg in ir.segments:
        if seg.track == 0 and seg.start_ms <= at_ms < seg.end_ms:
            return seg
    for seg in ir.segments:
        if seg.start_ms <= at_ms < seg.end_ms:
            return seg
    return None


def bbox_telemetry(
    with_png: Path,
    base_png: Path,
    plan: FxPlan,
    scale_factor: float,
    *,
    orig_lines: int | None = None,
    tr_lines: int | None = None,
) -> dict[str, Any]:
    with Image.open(with_png) as _wi, Image.open(base_png) as _bi:
        with_img = _wi.convert("RGB")
        base_img = _bi.convert("RGB")
    width, height = with_img.size
    diff = ImageChops.difference(with_img, base_img)
    mask = diff.convert("L").point(lambda v: 255 if v > 12 else 0)
    bbox = mask.getbbox()
    if bbox is None:
        return {
            "subtitle_present": False,
            "x_min": None,
            "x_max": None,
            "y_min": None,
            "y_max": None,
            "overflow_lines": False,
            "lines": 0,
            "orig_lines": 0,
            "translation_lines": 0,
            "min_margin_px": None,
            "safe_zone_violation": False,
            "font_fallback": False,
        }
    x1, y1, x2, y2 = bbox
    scaled_font = max(plan.orig_style.font_size * scale_factor, 1.0)
    if orig_lines is not None:
        lines = orig_lines + (tr_lines or 0)
    else:
        lines = max(1, round((y2 - y1) / (scaled_font * 1.1)))
    if orig_lines is not None:
        overflow = orig_lines > plan.orig_style.max_lines or (tr_lines or 0) > 2
    else:
        overflow = lines > 2
    margins = {
        "left": x1,
        "right": width - x2,
        "top": y1,
        "bottom": height - y2,
    }
    safe_bottom = int(plan.safe_zones.bottom * scale_factor)
    safe_top = int(plan.safe_zones.top * scale_factor)
    # Allow a small anti-aliasing / descender tolerance so 2-3px glyph overhang does not flag every frame.
    tol = max(2, round(3 * scale_factor)) if (safe_bottom > 0 or safe_top > 0) else 0
    # Sample base frame luminance inside subtitle bbox to catch white-on-white / manga-page readability risk.
    bg_crop = base_img.crop((x1, y1, x2, y2)).convert("L")
    luma_vals = bg_crop.tobytes()
    if luma_vals:
        bg_mean_luma = round(sum(luma_vals) / len(luma_vals), 1)
        sorted_luma = sorted(luma_vals)
        bg_p90_luma = float(sorted_luma[min(len(sorted_luma) - 1, int(len(sorted_luma) * 0.9))])
    else:
        bg_mean_luma = 0.0
        bg_p90_luma = 0.0
    low_contrast = bool((bg_mean_luma >= 185.0 or bg_p90_luma >= 230.0) and float(plan.orig_style.outline_width) < 2.8)
    return {
        "subtitle_present": True,
        "x_min": x1,
        "x_max": x2,
        "y_min": y1,
        "y_max": y2,
        "lines": lines,
        "orig_lines": orig_lines if orig_lines is not None else None,
        "translation_lines": tr_lines,
        "overflow_lines": overflow,
        "min_margin_px": min(margins.values()),
        "margins": margins,
        "safe_zone_tolerance_px": tol,
        "safe_zone_violation": margins["bottom"] < max(0, safe_bottom - tol) or margins["top"] < max(0, safe_top - tol),
        "bg_mean_luma": bg_mean_luma,
        "bg_p90_luma": bg_p90_luma,
        "low_contrast": low_contrast,
        "canvas": {"width": width, "height": height},
    }


def _select_sample_times(ir, at: str | None, times: str | None, sheet: tuple[int, int] | None) -> list[int]:
    explicit_times: list[int] = []
    if times:
        explicit_times = [parse_time_ms(t) for t in times.split(",") if t.strip()]
    elif at:
        explicit_times = [parse_time_ms(at)]
    if explicit_times:
        sample_times = explicit_times
    else:
        cell_count = (sheet[0] * sheet[1]) if sheet else (1 if at else 4)
        candidates = [s for s in sorted(ir.segments, key=lambda s: s.start_ms) if s.text.strip()]
        if candidates:
            if len(candidates) <= cell_count:
                sample_times = [(s.start_ms + s.end_ms) // 2 for s in candidates]
            else:
                step = (len(candidates) - 1) / max(cell_count - 1, 1)
                sample_times = [
                    (candidates[round(i * step)].start_ms + candidates[round(i * step)].end_ms) // 2
                    for i in range(cell_count)
                ]
        else:
            duration = ir.media.duration_ms or 1000
            sample_times = [int(duration * (i + 1) / (cell_count + 1)) for i in range(cell_count)]
    if sheet:
        cell_count = sheet[0] * sheet[1]
        if len(sample_times) < cell_count:
            extra = sample_times[-1] if sample_times else 0
            sample_times = sample_times + [extra] * (cell_count - len(sample_times))
        sample_times = sample_times[:cell_count]
    return sample_times


def _select_bright_sample_times(
    ir,
    cfg: dict[str, Any],
    src: str,
    count: int,
    *,
    pool_size: int | None = None,
) -> list[int]:
    """Probe a small pool of candidate frames at low res and pick the brightest bottom-band moments."""
    import tempfile

    candidates = [s for s in sorted(ir.segments, key=lambda s: s.start_ms) if s.text.strip()]
    if not candidates:
        return _select_sample_times(ir, None, None, (count, 1))
    if len(candidates) <= count:
        return [(s.start_ms + s.end_ms) // 2 for s in candidates]
    target_pool = min(len(candidates), pool_size or max(count * 3, 12))
    step = (len(candidates) - 1) / max(target_pool - 1, 1)
    pool_times = [
        (candidates[round(i * step)].start_ms + candidates[round(i * step)].end_ms) // 2 for i in range(target_pool)
    ]
    scored: list[tuple[float, int]] = []
    with tempfile.TemporaryDirectory(prefix="subhue_bright_") as tmp_dir:
        for idx, t_ms in enumerate(pool_times):
            probe_png = Path(tmp_dir) / f"p_{idx:02d}.png"
            try:
                run_binary(
                    cfg,
                    "ffmpeg",
                    [
                        "-y",
                        "-v",
                        "error",
                        "-ss",
                        f"{max(t_ms, 0) / 1000:.3f}",
                        "-i",
                        src,
                        "-frames:v",
                        "1",
                        "-vf",
                        "scale=160:-2,crop=iw:max(1\\,ih*0.35):0:ih*0.65",
                        str(probe_png),
                    ],
                    timeout=30.0,
                )
                with Image.open(probe_png) as img:
                    luma = img.convert("L").tobytes()
                mean_luma = (sum(luma) / len(luma)) if luma else 0.0
                scored.append((mean_luma, t_ms))
            except Exception:
                scored.append((0.0, t_ms))
    if not scored:
        return _select_sample_times(ir, None, None, (count, 1))
    top = sorted(scored, key=lambda pair: pair[0], reverse=True)[:count]
    return sorted(t_ms for _score, t_ms in top)


def run_preview_frame(
    ws,
    cfg: dict[str, Any],
    stage: str,
    ir,
    rendered_info: dict[str, Any],
    *,
    at: str | None = None,
    times: str | None = None,
    scale: str | None = None,
    contact_sheet: str | None = None,
    out: str | None = None,
    detect_safe_zones: bool | None = None,
    sample_strategy: str = "even",
) -> dict[str, Any]:
    rendered = rendered_info["rendered"]
    plan: FxPlan = rendered_info["plan"]
    height = parse_scale(scale)
    sheet = parse_sheet(contact_sheet)
    strategy = (sample_strategy or "even").strip().lower()
    if strategy not in {"even", "bright"}:
        raise SubhueError(
            "BAD_SAMPLE_STRATEGY",
            f"unsupported sample strategy: {sample_strategy!r}",
            details={"options": ["even", "bright"]},
        )
    src = str(Path(ws.manifest["video"]["path"]).resolve())
    if strategy == "bright" and not at and not times:
        cell_count = (sheet[0] * sheet[1]) if sheet else 4
        sample_times = _select_bright_sample_times(ir, cfg, src, cell_count)
    else:
        sample_times = _select_sample_times(ir, at, times, sheet)
    media_dur_ms = int(ir.media.duration_ms or 0)
    if media_dur_ms > 0:
        out_of_range = [t for t in sample_times if t < 0 or t >= media_dur_ms]
        if out_of_range:
            raise SubhueError(
                "BAD_RANGE",
                f"preview timestamp(s) out of media duration (0..{media_dur_ms - 1}ms): {out_of_range}",
                hint="use MM:SS, HH:MM:SS.mmm, 12.5s, or explicit 12500ms (bare numbers are seconds, not milliseconds)",
                details={
                    "sample_times_ms": sample_times,
                    "out_of_range_ms": out_of_range,
                    "duration_ms": media_dur_ms,
                },
            )

    preview_dir = ws.run_dir / "preview"
    preview_dir.mkdir(parents=True, exist_ok=True)
    import os
    import shutil
    import tempfile
    import time
    import uuid

    stage_parent = ws.run_dir / "burn_stage_preview"
    stage_dir = stage_parent / uuid.uuid4().hex[:8]
    stage_info = stage_subtitle_files(stage_dir, rendered["ass_text"], rendered_info["font_files"])
    frames: list[dict[str, Any]] = []
    cell_images: list[tuple[Path, int, str | None]] = []
    scale_filter = f"scale=-2:{height}" if height else None

    t_prev_start = time.perf_counter()
    extract_ms = 0
    compose_ms = 0
    sheet_path: Path | None = None
    tmp_dir_ctx = tempfile.TemporaryDirectory(prefix=".prev_", dir=preview_dir)
    try:
        tmp_dir = Path(tmp_dir_ctx.name)
        for idx, at_ms in enumerate(sample_times):
            with_png = preview_dir / f"frame_{idx:02d}.png"
            base_png = preview_dir / f"base_{idx:02d}.png"
            tmp_with = tmp_dir / f"frame_{idx:02d}.png"
            tmp_base = tmp_dir / f"base_{idx:02d}.png"
            pre = f"{scale_filter}," if scale_filter else ""
            filter_complex = f"[0:v]{pre}split=2[base_in][with_in];[base_in]setpts=PTS-STARTPTS[base];[with_in]ass=sub.ass:fontsdir=fonts,setpts=PTS-STARTPTS[with]"
            t_ff = time.perf_counter()
            proc_prev = run_binary(
                cfg,
                "ffmpeg",
                [
                    "-y",
                    "-v",
                    "verbose",
                    "-copyts",
                    "-ss",
                    f"{at_ms / 1000:.3f}",
                    "-i",
                    src,
                    "-filter_complex",
                    filter_complex,
                    "-map",
                    "[with]",
                    "-frames:v",
                    "1",
                    str(tmp_with),
                    "-map",
                    "[base]",
                    "-frames:v",
                    "1",
                    str(tmp_base),
                ],
                cwd=stage_info["stage_dir"],
            )
            extract_ms += round((time.perf_counter() - t_ff) * 1000)
            from ..export.ass_fonts import parse_fontselect_stderr

            fs_entries = parse_fontselect_stderr(proc_prev.stderr or "")
            libass_fallback_entries = [e for e in fs_entries if e["is_fallback"]]
            for entry in libass_fallback_entries:
                msg = f"font fallback: {entry['requested']!r} -> {entry['selected_postscript'] or entry['selected_font']!r}"
                if msg not in rendered_info["warnings"]:
                    rendered_info["warnings"].append(msg)
            if not tmp_with.is_file() or not tmp_base.is_file():
                raise SubhueError(
                    "PREVIEW_FRAME_FAILED",
                    f"ffmpeg did not produce preview frame at {at_ms}ms (duration={media_dur_ms}ms)",
                    hint="verify timestamps are within video duration (use MM:SS, 12.5s, or explicit 12500ms)",
                    details={"at_ms": at_ms, "duration_ms": media_dur_ms, "sample_times_ms": sample_times},
                )
            seg = segment_at(ir, at_ms)
            with Image.open(tmp_with) as img:
                _width, h = img.size
            scale_factor = h / max(int(rendered["play_res"]["y"]), 1)
            orig_line_count = None
            tr_line_count = 0
            expected_present: bool | None = False
            if seg is not None and seg.text.strip():
                orig_line_count = 1 + len([b for b in seg.layout.orig_breaks if b > 0])
                expected_present = True
                if plan.display_mode in {"bilingual", "translated_only"}:
                    tr_text = seg.translations.get(plan.translation_language)
                    if tr_text:
                        tr_line_count = 1 + len(
                            [b for b in seg.layout.tr_breaks.get(plan.translation_language, []) if b > 0]
                        )
                if plan.display_mode == "translated_only":
                    orig_line_count = 0
            elif seg is not None:
                expected_present = None
            telemetry = bbox_telemetry(
                tmp_with,
                tmp_base,
                plan,
                scale_factor,
                orig_lines=orig_line_count,
                tr_lines=tr_line_count,
            )
            os.replace(tmp_base, base_png)
            cell_path = tmp_with
            if sheet is None:
                os.replace(tmp_with, with_png)
                cell_path = with_png
            telemetry["expected_present"] = expected_present
            telemetry["font_fallback"] = bool(
                rendered_info["font_check"].get("missing_fonts")
                or rendered_info["font_check"].get("missing_glyphs")
                or rendered_info["font_check"].get("libass_fallbacks")
                or libass_fallback_entries
            )
            visual_order = (
                ["translation", "orig"]
                if plan.display_mode == "bilingual" and plan.bilingual_order == "tr_top"
                else (
                    ["orig", "translation"]
                    if plan.display_mode == "bilingual"
                    else (["translation"] if plan.display_mode == "translated_only" else ["orig"])
                )
            )
            telemetry["bilingual_order"] = plan.bilingual_order
            telemetry["visual_order"] = visual_order
            telemetry["visual_lines"] = _frame_visual_lines(seg, ir.source.primary_language, plan)
            frames.append(
                {
                    "at_ms": at_ms,
                    "seg_id": seg.id if seg else None,
                    "image_path": str(with_png),
                    "telemetry": telemetry,
                }
            )
            cell_images.append((cell_path, at_ms, seg.id if seg else None))

        if sheet:
            t_comp = time.perf_counter()
            cols, rows = sheet
            cells: list[Image.Image] = []
            for item in cell_images:
                with Image.open(item[0]) as _ci:
                    cells.append(_ci.convert("RGB"))
            cell_w = max(im.size[0] for im in cells)
            cell_h = max(im.size[1] for im in cells)
            pad = 8
            sheet_img = Image.new(
                "RGB",
                (cols * cell_w + (cols + 1) * pad, rows * cell_h + (rows + 1) * pad),
                (16, 16, 16),
            )
            draw = ImageDraw.Draw(sheet_img)
            for idx, (img, (_, at_ms, seg_id)) in enumerate(zip(cells, cell_images)):
                col = idx % cols
                row = idx // cols
                x = pad + col * (cell_w + pad)
                y = pad + row * (cell_h + pad)
                sheet_img.paste(img, (x, y))
                label = f"{at_ms / 1000:07.3f}s {seg_id or ''}".strip()
                draw.rectangle([x, y, x + len(label) * 7 + 8, y + 16], fill=(0, 0, 0))
                draw.text((x + 4, y + 3), label, fill=(255, 255, 255))
            sheet_path = Path(out).expanduser() if out else preview_dir / "contact_sheet.png"
            sheet_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_sheet = sheet_path.with_name(f".{sheet_path.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp.png")
            try:
                sheet_img.save(tmp_sheet)
                os.replace(tmp_sheet, sheet_path)
            except BaseException:
                tmp_sheet.unlink(missing_ok=True)
                raise
            for idx, item in enumerate(cell_images):
                os.replace(item[0], preview_dir / f"frame_{idx:02d}.png")
            compose_ms = round((time.perf_counter() - t_comp) * 1000)
    finally:
        tmp_dir_ctx.cleanup()
        shutil.rmtree(stage_dir, ignore_errors=True)
        try:
            if stage_parent.is_dir() and not any(stage_parent.iterdir()):
                stage_parent.rmdir()
        except OSError:
            pass

    top_visual_order = (
        ["translation", "orig"]
        if plan.display_mode == "bilingual" and plan.bilingual_order == "tr_top"
        else (
            ["orig", "translation"]
            if plan.display_mode == "bilingual"
            else (["translation"] if plan.display_mode == "translated_only" else ["orig"])
        )
    )
    result: dict[str, Any] = {
        "ok": True,
        "workspace": str(ws.run_dir),
        "stage": stage,
        "display_mode": plan.display_mode,
        "bilingual_order": plan.bilingual_order,
        "visual_order": top_visual_order,
        "sample_times_ms": sample_times,
        "play_res": rendered["play_res"],
        "frames": frames,
        "font_check": rendered_info["font_check"],
        "warnings": rendered_info["warnings"],
        "degraded": rendered_info["degraded"],
    }
    if sheet and sheet_path is not None:
        result["contact_sheet"] = str(sheet_path)
        result["contact_sheet_layout"] = {"cols": sheet[0], "rows": sheet[1]}
    total_prev_ms = round((time.perf_counter() - t_prev_start) * 1000)
    result["timing"] = {
        "extract_ms": extract_ms,
        "compose_ms": compose_ms,
        "telemetry_ms": max(0, total_prev_ms - extract_ms - compose_ms),
    }
    expected_frames = sum(1 for f in frames if f["telemetry"].get("expected_present") is True)
    present_frames = sum(1 for f in frames if f["telemetry"].get("subtitle_present"))
    missing_frames = sum(
        1
        for f in frames
        if f["telemetry"].get("expected_present") is True and not f["telemetry"].get("subtitle_present")
    )
    unknown_frames = sum(1 for f in frames if f["telemetry"].get("expected_present") is None)
    low_contrast_frames = sum(1 for f in frames if f["telemetry"].get("low_contrast"))
    result.update(
        {
            "single": [f["image_path"] for f in frames],
            "telemetry_summary": {
                "total_frames": len(frames),
                "expected_frames": expected_frames,
                "present_frames": present_frames,
                "missing_frames": missing_frames,
                "unknown_frames": unknown_frames,
                "low_contrast_frames": low_contrast_frames,
            },
            "telemetry_ok": missing_frames == 0
            and all(
                not f["telemetry"].get("overflow_lines") and not f["telemetry"].get("safe_zone_violation")
                for f in frames
                if f["telemetry"].get("subtitle_present")
            ),
        }
    )
    should_detect_sz = detect_safe_zones
    if should_detect_sz is None:
        manifest_profile = ws.load_manifest().get("profile")
        if manifest_profile:
            from ..core.config import resolve_profile

            _, resolved_prof = resolve_profile(cfg, str(manifest_profile))
            should_detect_sz = bool(resolved_prof.get("safe_zone_detect"))
    if should_detect_sz:
        try:
            from ..media.safe_zone import detect_safe_zones as run_safe_zone_detect

            sz_rec = run_safe_zone_detect(
                src,
                ir.media.model_dump(),
                cfg,
                ws.run_dir,
            )
            result["safe_zone_recommendation"] = sz_rec
            suggested_bottom = int((sz_rec or {}).get("suggested_bottom") or (sz_rec or {}).get("bottom") or 0)
            if suggested_bottom > int(plan.safe_zones.bottom or 0):
                result.setdefault("warnings", []).append(
                    f"detected possible bottom text/occlusion; consider `subhue suggest-fx --avoid-bottom {suggested_bottom}`"
                )
        except Exception as exc:
            result.setdefault("warnings", []).append(f"safe_zone_detect skipped: {exc}")
    try:
        from ..media.ffmpeg import detect_letterbox

        lb = detect_letterbox(src, cfg, media=ir.media.model_dump())
        if lb and lb.get("is_letterboxed"):
            result["letterbox"] = lb
            result.setdefault("warnings", []).append(
                f"letterbox detected: top={lb['top_px']}px bottom={lb['bottom_px']}px "
                f"(content y={lb['content_top']}..{lb['content_bottom']})"
            )
    except Exception:
        pass
    return result
