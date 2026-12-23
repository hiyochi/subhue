from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import typer
from PIL import Image, ImageChops, ImageDraw

from ..core.config import load_config
from ..core.workspace import read_json, write_json_atomic
from ..export.ass_renderer import render_ass
from ..export.fonts import (
    check_fonts,
    font_search_dirs,
    resolve_font_files,
    subset_font,
)
from ..export.fx_suggest import build_fx_suggestion
from ..export.importer import import_events, parse_subtitle_file
from ..export.srt_vtt import render_srt, render_vtt
from ..media.burner import QUALITY_CRF, stage_subtitle_files
from ..media.burner import burn as run_burn
from ..media.ffmpeg import probe_media, run_binary
from ..schema.fx_plan import FxPlan
from ..schema.response import EXIT_DEPENDENCY, SubhueError
from .common import (
    guarded,
    load_latest,
    parse_range_ms,
    parse_time_ms,
    project_dir,
    require_fresh,
    start_background,
    workspace_required,
)


def _load_plan(file: str | None) -> FxPlan:
    if not file:
        return FxPlan()
    path = Path(file).expanduser()
    if not path.is_file():
        raise SubhueError("FX_PLAN_NOT_FOUND", f"fx plan not found: {path}")
    try:
        return FxPlan.model_validate(read_json(path))
    except Exception as exc:
        raise SubhueError("FX_PLAN_INVALID", f"invalid fx plan: {exc}") from exc


def _all_text(ir) -> str:
    parts = []
    for seg in ir.segments:
        parts.append(seg.text)
        parts.extend(seg.translations.values())
    return "".join(parts)


def _check_plan_fonts(ir, plan: FxPlan, families: list[str], dirs: list[Path]) -> dict[str, Any]:
    if not plan.translation_font and not plan.accent_font:
        return check_fonts(families, _all_text(ir), dirs)
    lang = plan.translation_language
    orig_parts: list[str] = []
    accent_parts: list[str] = []
    if plan.title_card and plan.accent_font:
        accent_parts.append(plan.title_card.title)
        if plan.title_card.subtitle:
            orig_parts.append(plan.title_card.subtitle)
    for badge in plan.calls:
        if plan.accent_font:
            accent_parts.append(badge.text)
        else:
            orig_parts.append(badge.text)
    for seg in ir.segments:
        role = plan.segment_roles.get(seg.id) or (seg.fx.get("role") if isinstance(seg.fx, dict) else None)
        if plan.accent_font and role in {"hook", "call"}:
            accent_parts.append(seg.text)
        else:
            orig_parts.append(seg.text)
    orig_text = "".join(orig_parts)
    tr_text = "".join(seg.translations.get(lang, "") for seg in ir.segments)
    accent_text = "".join(accent_parts)
    checks: list[dict[str, Any]] = []
    if plan.display_mode in {"bilingual", "original_only"} and orig_text:
        checks.append(check_fonts([plan.font], orig_text, dirs))
    tr_font = plan.translation_font or plan.font
    if plan.display_mode in {"bilingual", "translated_only"} and tr_text:
        checks.append(check_fonts([tr_font], tr_text, dirs))
    if plan.accent_font and accent_text:
        checks.append(check_fonts([plan.accent_font], accent_text, dirs))
    if not checks:
        return check_fonts(families, _all_text(ir), dirs)
    resolved: dict[str, Any] = {}
    missing_fonts: list[str] = []
    missing_glyphs: list[str] = []
    for chk in checks:
        resolved.update(chk.get("resolved") or {})
        for mf in chk.get("missing_fonts") or []:
            if mf not in missing_fonts:
                missing_fonts.append(mf)
        for mg in chk.get("missing_glyphs") or []:
            if mg not in missing_glyphs:
                missing_glyphs.append(mg)
    return {
        "ok": not missing_fonts and not missing_glyphs,
        "resolved": resolved,
        "missing_fonts": missing_fonts,
        "missing_glyphs": missing_glyphs,
    }


def _render_with_font_check(
    ir,
    plan: FxPlan,
    cfg: dict[str, Any],
    project: Path,
    *,
    editable: bool = False,
) -> dict[str, Any]:
    families: list[str] = []
    rendered = render_ass(ir, plan, editable=editable, font_families_out=families)
    dirs = font_search_dirs(cfg, project)
    font_check = _check_plan_fonts(ir, plan, rendered["font_families"], dirs)
    warnings: list[str] = []
    degraded = False
    if (
        not editable
        and plan.render_mode == "clip"
        and (font_check.get("missing_fonts") or font_check.get("missing_glyphs"))
    ):
        plan = plan.model_copy(update={"render_mode": "char"})
        families = []
        rendered = render_ass(ir, plan, editable=editable, font_families_out=families)
        degraded = True
        warnings.append("clip render degraded to char due to missing font/glyph coverage")
    if font_check.get("missing_fonts"):
        warnings.append(f"missing fonts: {font_check['missing_fonts']}")
    if font_check.get("missing_glyphs"):
        warnings.append(f"missing glyphs: {len(font_check['missing_glyphs'])}")
    font_files = resolve_font_files(rendered["font_families"], dirs)
    return {
        "plan": plan,
        "rendered": rendered,
        "font_check": font_check,
        "font_files": font_files,
        "warnings": warnings,
        "degraded": degraded,
    }


def _impl_export(
    video: str | None,
    work_dir: str | None,
    format: str = "ass",
    fx_plan: str | None = None,
    editable: bool = False,
    out: str | None = None,
) -> dict[str, Any]:
    ws = workspace_required(video, work_dir)
    cfg = load_config(project_dir())
    stage, ir = load_latest(ws)
    require_fresh(ws, stage)
    plan = _load_plan(fx_plan)
    rendered_info = _render_with_font_check(ir, plan, cfg, ws.project_dir, editable=editable)
    fmt = format.lower()
    if fmt not in {"ass", "srt", "vtt", "all"}:
        raise SubhueError("BAD_FORMAT", f"unsupported format: {format}")
    formats = ["ass", "srt", "vtt"] if fmt == "all" else [fmt]
    video_stem = Path(ws.manifest["video"]["name"]).stem
    if out:
        out_path = Path(out).expanduser()
        if len(formats) == 1 and out_path.suffix.lower().lstrip(".") == formats[0]:
            out_dir = out_path.parent
            out_dir.mkdir(parents=True, exist_ok=True)
            targets = {formats[0]: out_path}
        else:
            out_dir = out_path
            out_dir.mkdir(parents=True, exist_ok=True)
            targets = {f: out_dir / f"{video_stem}.{f}" for f in formats}
    else:
        out_dir = ws.run_dir / "exports"
        out_dir.mkdir(parents=True, exist_ok=True)
        targets = {f: out_dir / f"{video_stem}.{f}" for f in formats}
    files: dict[str, str] = {}
    for f in formats:
        target = targets[f]
        if f == "ass":
            target.write_text(rendered_info["rendered"]["ass_text"], encoding="utf-8-sig")
        elif f == "srt":
            target.write_text(render_srt(ir, rendered_info["plan"]), encoding="utf-8")
        else:
            target.write_text(render_vtt(ir, rendered_info["plan"]), encoding="utf-8")
        files[f] = str(target)
    return {
        "ok": True,
        "workspace": str(ws.run_dir),
        "stage": stage,
        "files": files,
        "render_mode": rendered_info["plan"].render_mode,
        "editable": editable,
        "stats": rendered_info["rendered"]["stats"],
        "play_res": rendered_info["rendered"]["play_res"],
        "font_check": rendered_info["font_check"],
        "degraded": rendered_info["degraded"],
        "warnings": rendered_info["warnings"],
    }


def _impl_import_sub(
    video: str | None,
    work_dir: str | None,
    file: str,
) -> dict[str, Any]:
    ws = workspace_required(video, work_dir)
    path = Path(file).expanduser()
    if not path.is_file():
        raise SubhueError("SUBTITLE_NOT_FOUND", f"subtitle file not found: {path}")
    stage, ir = load_latest(ws)
    require_fresh(ws, stage)
    try:
        events = parse_subtitle_file(path)
    except Exception as exc:
        raise SubhueError("SUBTITLE_PARSE_ERROR", f"failed to parse subtitle: {exc}") from exc
    new_ir, report = import_events(ir, events)
    rev = len(ws.list_patch_revs()) + 1
    with ws.lock():
        ws.load_manifest()
        ws.record_patch(
            rev,
            {"mode": "import_sub", "base_revision": ir.revision, "operations": [], "source_file": str(path)},
            ir,
            new_ir,
            target_stage=stage,
        )
        ws.write_stage(stage, new_ir)
    return {
        "ok": True,
        "workspace": str(ws.run_dir),
        "stage": stage,
        "revision": new_ir.revision,
        "patch_rev": rev,
        "report": report,
        "hint": "re-run `subhue format-layout` or `subhue export` to bake final effects",
    }


def _parse_scale(scale: str | None) -> int | None:
    if not scale or scale.lower() in {"none", "native", "original"}:
        return None
    text = scale.lower().rstrip("p")
    try:
        return int(text)
    except ValueError as exc:
        raise SubhueError("BAD_SCALE", f"invalid scale: {scale}") from exc


def _parse_sheet(sheet: str | None) -> tuple[int, int] | None:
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


def _segment_at(ir, at_ms: int):
    for seg in ir.segments:
        if seg.track == 0 and seg.start_ms <= at_ms < seg.end_ms:
            return seg
    for seg in ir.segments:
        if seg.start_ms <= at_ms < seg.end_ms:
            return seg
    return None


def _bbox_telemetry(
    with_png: Path,
    base_png: Path,
    plan: FxPlan,
    scale_factor: float,
    *,
    orig_lines: int | None = None,
    tr_lines: int | None = None,
) -> dict[str, Any]:
    with_img = Image.open(with_png).convert("RGB")
    base_img = Image.open(base_png).convert("RGB")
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
    overflow = False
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
        "safe_zone_violation": margins["bottom"] < safe_bottom or margins["top"] < safe_top,
        "canvas": {"width": width, "height": height},
    }


def _impl_preview_frame(
    video: str | None,
    work_dir: str | None,
    fx_plan: str | None = None,
    at: str | None = None,
    times: str | None = None,
    scale: str | None = None,
    contact_sheet: str | None = None,
    out: str | None = None,
    detect_safe_zones: bool | None = None,
) -> dict[str, Any]:
    ws = workspace_required(video, work_dir)
    cfg = load_config(project_dir())
    stage, ir = load_latest(ws)
    require_fresh(ws, stage)
    if not ir.media.has_video:
        raise SubhueError(
            "AUDIO_ONLY",
            "preview-frame requires a video stream; audio-only source needs a cover",
        )
    plan = _load_plan(fx_plan)
    rendered_info = _render_with_font_check(ir, plan, cfg, ws.project_dir)
    rendered = rendered_info["rendered"]
    plan = rendered_info["plan"]
    height = _parse_scale(scale)
    sheet = _parse_sheet(contact_sheet)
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
    preview_dir = ws.run_dir / "preview"
    preview_dir.mkdir(parents=True, exist_ok=True)
    stage_info = stage_subtitle_files(
        ws.run_dir / "burn_stage_preview", rendered["ass_text"], rendered_info["font_files"]
    )
    src = str(Path(ws.manifest["video"]["path"]).resolve())
    frames: list[dict[str, Any]] = []
    cell_images: list[tuple[Path, int, str | None]] = []
    scale_filter = f"scale=-2:{height}" if height else None
    for idx, at_ms in enumerate(sample_times):
        with_png = preview_dir / f"frame_{idx:02d}.png"
        base_png = preview_dir / f"base_{idx:02d}.png"
        filters_with = ",".join(x for x in [scale_filter, "ass=sub.ass:fontsdir=fonts", "setpts=PTS-STARTPTS"] if x)
        run_binary(
            cfg,
            "ffmpeg",
            [
                "-y",
                "-v",
                "error",
                "-copyts",
                "-ss",
                f"{at_ms / 1000:.3f}",
                "-i",
                src,
                "-frames:v",
                "1",
                "-vf",
                filters_with,
                str(with_png),
            ],
            cwd=stage_info["stage_dir"],
        )
        base_filters = ",".join(x for x in [scale_filter, "setpts=PTS-STARTPTS"] if x)
        run_binary(
            cfg,
            "ffmpeg",
            [
                "-y",
                "-v",
                "error",
                "-copyts",
                "-ss",
                f"{at_ms / 1000:.3f}",
                "-i",
                src,
                "-frames:v",
                "1",
                "-vf",
                base_filters,
                str(base_png),
            ],
            cwd=stage_info["stage_dir"],
        )
        seg = _segment_at(ir, at_ms)
        with Image.open(with_png) as img:
            _width, h = img.size
        scale_factor = h / max(int(rendered["play_res"]["y"]), 1)
        orig_line_count = None
        tr_line_count = 0
        if seg is not None:
            orig_line_count = 1 + len([b for b in seg.layout.orig_breaks if b > 0])
            if plan.display_mode in {"bilingual", "translated_only"}:
                tr_text = seg.translations.get(plan.translation_language)
                if tr_text:
                    tr_line_count = 1 + len(
                        [b for b in seg.layout.tr_breaks.get(plan.translation_language, []) if b > 0]
                    )
            if plan.display_mode == "translated_only":
                orig_line_count = 0
        telemetry = _bbox_telemetry(
            with_png,
            base_png,
            plan,
            scale_factor,
            orig_lines=orig_line_count,
            tr_lines=tr_line_count,
        )
        telemetry["font_fallback"] = bool(
            rendered_info["font_check"].get("missing_fonts") or rendered_info["font_check"].get("missing_glyphs")
        )
        frames.append(
            {
                "at_ms": at_ms,
                "seg_id": seg.id if seg else None,
                "image_path": str(with_png),
                "telemetry": telemetry,
            }
        )
        cell_images.append((with_png, at_ms, seg.id if seg else None))
    result: dict[str, Any] = {
        "ok": True,
        "workspace": str(ws.run_dir),
        "stage": stage,
        "play_res": rendered["play_res"],
        "frames": frames,
        "font_check": rendered_info["font_check"],
        "warnings": rendered_info["warnings"],
        "degraded": rendered_info["degraded"],
    }
    if sheet:
        cols, rows = sheet
        cells = [Image.open(item[0]).convert("RGB") for item in cell_images]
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
        sheet_img.save(sheet_path)
        result["contact_sheet"] = str(sheet_path)
        result["contact_sheet_layout"] = {"cols": cols, "rows": rows}
    out_json = {
        "single": [f["image_path"] for f in frames],
        "telemetry_ok": all(
            not f["telemetry"].get("overflow_lines") and not f["telemetry"].get("safe_zone_violation")
            for f in frames
            if f["telemetry"].get("subtitle_present")
        ),
    }
    result.update(out_json)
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

            result["safe_zone_recommendation"] = run_safe_zone_detect(
                src,
                ir.media.model_dump(),
                cfg,
                ws.run_dir,
            )
        except Exception as exc:
            result.setdefault("warnings", []).append(f"safe_zone_detect skipped: {exc}")
    return result


def _impl_burn(
    video: str | None,
    work_dir: str | None,
    fx_plan: str | None = None,
    quality: str | None = None,
    hwaccel: str | None = None,
    range_: str | None = None,
    hdr_tonemap: bool = False,
    preserve_hdr: bool = False,
    allow_font_fallback: bool = False,
    cover: str | None = None,
    cfr: float | None = None,
    container: str | None = None,
    editable: bool = False,
    out: str | None = None,
    async_: bool = False,
) -> dict[str, Any]:
    ws = workspace_required(video, work_dir)
    cfg = load_config(project_dir())
    if async_:
        args = ["burn"]
        if video:
            args += ["--for", video]
        if work_dir:
            args += ["-w", work_dir]
        if fx_plan:
            args += ["--fx-plan", fx_plan]
        if quality:
            args += ["--quality", quality]
        if hwaccel:
            args += ["--hwaccel", hwaccel]
        if range_:
            args += ["--range", range_]
        if hdr_tonemap:
            args.append("--hdr-tonemap")
        if preserve_hdr:
            args.append("--preserve-hdr")
        if allow_font_fallback:
            args.append("--allow-font-fallback")
        if cover:
            args += ["--cover", cover]
        if cfr:
            args += ["--cfr", str(cfr)]
        if container:
            args += ["--container", container]
        if editable:
            args.append("--editable")
        if out:
            args += ["--out", out]
        return start_background(args, workspace=ws, description=f"burn {ws.manifest.get('video', {}).get('name')}")
    if hdr_tonemap and preserve_hdr:
        raise SubhueError("BAD_HDR_OPTIONS", "choose either --hdr-tonemap or --preserve-hdr, not both")
    stage, ir = load_latest(ws)
    require_fresh(ws, stage)
    media = ir.media.model_dump(mode="json")
    media["video_path"] = ws.manifest["video"]["path"]
    if media.get("is_hdr") and not hdr_tonemap and not preserve_hdr:
        raise SubhueError(
            "HDR_DECISION_REQUIRED",
            "source is HDR; choose an explicit processing mode",
            hint="use --hdr-tonemap for SDR or --preserve-hdr to keep 10-bit HDR",
            options=[
                {"id": "hdr_tonemap", "label": "tone map to BT.709 SDR", "flag": "--hdr-tonemap"},
                {
                    "id": "preserve_hdr",
                    "label": "preserve HDR with 203-nit subtitle adaptation",
                    "flag": "--preserve-hdr",
                },
            ],
        )
    has_video = bool(media.get("has_video"))
    if not has_video and not cover:
        raise SubhueError(
            "AUDIO_ONLY_REQUIRES_COVER",
            "audio-only source requires --cover IMAGE_PATH for burn",
            hint="provide a cover image or use `subhue mux`",
        )
    plan = _load_plan(fx_plan)
    rendered_info = _render_with_font_check(ir, plan, cfg, ws.project_dir, editable=editable)
    font_check = rendered_info["font_check"]
    if (font_check.get("missing_fonts") or font_check.get("missing_glyphs")) and not allow_font_fallback:
        raise SubhueError(
            "FONT_MISSING",
            "required fonts or glyphs are missing",
            exit_code=EXIT_DEPENDENCY,
            hint="install fonts / use an available --font, or pass --allow-font-fallback",
            details={"font_check": font_check},
            options=[
                {"id": "allow", "label": "burn with font fallback", "flag": "--allow-font-fallback"},
                {"id": "switch", "label": "switch to char gradient with installed font", "flag": "--fx-plan"},
            ],
        )
    profile_quality = None
    manifest_profile = ws.load_manifest().get("profile")
    if manifest_profile:
        from ..core.config import resolve_profile

        _, resolved_prof = resolve_profile(cfg, str(manifest_profile))
        profile_quality = resolved_prof.get("burn_quality")
    quality_name = quality or profile_quality or cfg["burn"].get("default_quality", "high")
    if quality_name not in QUALITY_CRF:
        raise SubhueError("BAD_QUALITY", f"unknown quality: {quality_name}")
    hwaccel_name = hwaccel or cfg["burn"].get("default_hwaccel", "auto")
    container_name = (container or cfg["burn"].get("default_container", "mp4")).lower()
    if container_name not in {"mp4", "mkv"}:
        raise SubhueError("BAD_CONTAINER", f"unsupported container: {container_name}")
    range_ms = parse_range_ms(range_) if range_ else None
    from ..media.ffmpeg import check_capabilities

    caps = check_capabilities(cfg)
    if not caps["ffmpeg"]["available"]:
        raise SubhueError(
            "BINARY_MISSING",
            "ffmpeg not available",
            exit_code=EXIT_DEPENDENCY,
            hint="run `subhue env install ffmpeg`",
        )
    out_path = (
        Path(out).expanduser()
        if out
        else (ws.project_dir / f"{Path(ws.manifest['video']['name']).stem}.subhue.{container_name}")
    )
    hdr_mode = "tonemap" if hdr_tonemap else ("preserve" if preserve_hdr else None)
    result = run_burn(
        src_video=ws.manifest["video"]["path"],
        out_file=out_path,
        workspace_dir=ws.run_dir,
        ass_text=rendered_info["rendered"]["ass_text"],
        font_files=rendered_info["font_files"],
        cfg=cfg,
        media=media,
        capabilities=caps,
        quality=quality_name,
        hwaccel=hwaccel_name,
        container=container_name,
        hdr_mode=hdr_mode,
        cfr=cfr,
        range_ms=range_ms,
        cover_image=cover,
    )
    warnings = list(rendered_info["warnings"])
    if media.get("is_vfr") and not cfr:
        warnings.append("VFR source: fps passthrough enabled")
    if media.get("audio_codec") and container_name == "mp4":
        from ..media.ffmpeg import is_incompatible_mp4_audio

        if is_incompatible_mp4_audio(media.get("audio_codec")):
            warnings.append(f"audio {media.get('audio_codec')} incompatible with mp4; transcoded to AAC 320k")
    return {
        "ok": True,
        "workspace": str(ws.run_dir),
        "stage": stage,
        "warnings": warnings,
        "hdr_reference_white_nits": cfg["burn"].get("hdr_reference_white_nits", 203) if preserve_hdr else None,
        **result,
    }


def _impl_mux(
    video: str | None,
    work_dir: str | None,
    fx_plan: str | None = None,
    editable: bool = False,
    out: str | None = None,
) -> dict[str, Any]:
    ws = workspace_required(video, work_dir)
    cfg = load_config(project_dir())
    stage, ir = load_latest(ws)
    require_fresh(ws, stage)
    plan = _load_plan(fx_plan)
    rendered_info = _render_with_font_check(ir, plan, cfg, ws.project_dir, editable=editable)
    font_check = rendered_info["font_check"]
    if font_check.get("missing_fonts"):
        raise SubhueError(
            "FONT_MISSING",
            f"required fonts missing: {font_check['missing_fonts']}",
            exit_code=EXIT_DEPENDENCY,
            hint="install fonts or specify an available font in fx_plan.json",
        )
    text = _all_text(ir)
    subset_dir = ws.run_dir / "mux_fonts"
    subset_dir.mkdir(parents=True, exist_ok=True)
    attachments: list[Path] = []
    families_meta = font_check.get("resolved", {})
    for family, meta in families_meta.items():
        safe_name = "".join(ch if ch.isalnum() else "_" for ch in family)
        target = subset_font(
            meta["path"],
            text,
            subset_dir / f"{safe_name}.ttf",
            font_number=meta.get("font_number", 0),
            family_hint=family,
        )
        attachments.append(target)
    sub_path = subset_dir / "sub.ass"
    sub_path.write_text(rendered_info["rendered"]["ass_text"], encoding="utf-8-sig")
    src = str(Path(ws.manifest["video"]["path"]).resolve())
    out_path = (
        Path(out).expanduser() if out else (ws.project_dir / f"{Path(ws.manifest['video']['name']).stem}.subhue.mkv")
    )
    if out_path.resolve() == Path(src).resolve():
        raise SubhueError("OUTPUT_OVERWRITES_SOURCE", "refusing to overwrite source")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    part = out_path.with_name(out_path.name + ".part.mkv")
    args: list[str] = ["-y", "-v", "error", "-i", src, "-i", str(sub_path)]
    args += ["-map", "0", "-map", "1:0", "-c", "copy", "-c:s", "ass"]
    args += ["-metadata:s:s:0", "language=und"]
    for att in attachments:
        args += [
            "-attach",
            str(att),
            "-metadata:s:t",
            "mimetype=font/ttf",
            "-metadata:s:t",
            f"filename={att.name}",
        ]
    args += ["-map_chapters", "0", "-map_metadata", "0", str(part)]
    run_binary(cfg, "ffmpeg", args, timeout=7200)
    if not part.is_file():
        raise SubhueError("MUX_FAILED", "ffmpeg produced no output")
    probed = probe_media(part, cfg)
    if probed.get("duration_ms", 0) <= 0:
        part.unlink(missing_ok=True)
        raise SubhueError("MUX_VERIFY_FAILED", "muxed output has zero duration")
    os.replace(part, out_path)
    return {
        "ok": True,
        "workspace": str(ws.run_dir),
        "stage": stage,
        "output": str(out_path),
        "size_bytes": out_path.stat().st_size,
        "attachments": [str(a) for a in attachments],
        "subtitle_streams": 1,
        "font_check": font_check,
        "warnings": rendered_info["warnings"],
    }


def export_cmd(
    video: str | None = typer.Option(None, "--for"),
    work_dir: str | None = typer.Option(None, "-w"),
    format: str = typer.Option("ass", "--format"),
    fx_plan: str | None = typer.Option(None, "--fx-plan"),
    editable: bool = typer.Option(False, "--editable"),
    out: str | None = typer.Option(None, "--out"),
) -> None:
    return guarded(_impl_export)(video, work_dir, format, fx_plan, editable, out)


def import_sub_cmd(
    video: str | None = typer.Option(None, "--for"),
    work_dir: str | None = typer.Option(None, "-w"),
    file: str = typer.Option(..., "--file"),
) -> None:
    return guarded(_impl_import_sub)(video, work_dir, file)


def preview_frame_cmd(
    video: str | None = typer.Option(None, "--for"),
    work_dir: str | None = typer.Option(None, "-w"),
    fx_plan: str | None = typer.Option(None, "--fx-plan"),
    at: str | None = typer.Option(None, "--at"),
    times: str | None = typer.Option(None, "--times"),
    scale: str | None = typer.Option(None, "--scale"),
    contact_sheet: str | None = typer.Option(None, "--contact-sheet"),
    out: str | None = typer.Option(None, "--out"),
    detect_safe_zones: bool | None = typer.Option(None, "--detect-safe-zones/--no-detect-safe-zones"),
) -> None:
    return guarded(_impl_preview_frame)(
        video, work_dir, fx_plan, at, times, scale, contact_sheet, out, detect_safe_zones
    )


def burn_cmd(
    video: str | None = typer.Option(None, "--for"),
    work_dir: str | None = typer.Option(None, "-w"),
    fx_plan: str | None = typer.Option(None, "--fx-plan"),
    quality: str | None = typer.Option(None, "--quality"),
    hwaccel: str | None = typer.Option(None, "--hwaccel"),
    range_: str | None = typer.Option(None, "--range"),
    hdr_tonemap: bool = typer.Option(False, "--hdr-tonemap"),
    preserve_hdr: bool = typer.Option(False, "--preserve-hdr"),
    allow_font_fallback: bool = typer.Option(False, "--allow-font-fallback"),
    cover: str | None = typer.Option(None, "--cover"),
    cfr: float | None = typer.Option(None, "--cfr"),
    container: str | None = typer.Option(None, "--container"),
    editable: bool = typer.Option(False, "--editable"),
    out: str | None = typer.Option(None, "--out"),
    async_: bool = typer.Option(False, "--async"),
) -> None:
    return guarded(_impl_burn)(
        video,
        work_dir,
        fx_plan,
        quality,
        hwaccel,
        range_,
        hdr_tonemap,
        preserve_hdr,
        allow_font_fallback,
        cover,
        cfr,
        container,
        editable,
        out,
        async_,
    )


def mux_cmd(
    video: str | None = typer.Option(None, "--for"),
    work_dir: str | None = typer.Option(None, "-w"),
    fx_plan: str | None = typer.Option(None, "--fx-plan"),
    editable: bool = typer.Option(False, "--editable"),
    out: str | None = typer.Option(None, "--out"),
) -> None:
    return guarded(_impl_mux)(video, work_dir, fx_plan, editable, out)


def _impl_suggest_fx(
    video: str | None,
    work_dir: str | None,
    sample_frames: bool = True,
    samples: int = 6,
    out: str | None = None,
) -> dict[str, Any]:
    ws = workspace_required(video, work_dir)
    cfg = load_config(project_dir())
    stage, ir = load_latest(ws)
    require_fresh(ws, stage)
    raw_vpath = (ws.manifest.get("video") or {}).get("path")
    video_path = Path(raw_vpath) if raw_vpath else None
    result = build_fx_suggestion(
        ir,
        cfg,
        video_path,
        sample_frames=sample_frames,
        sample_count=samples,
    )
    plan = FxPlan.model_validate(result["fx_plan"])
    dirs = font_search_dirs(cfg, ws.project_dir)
    families = [plan.font]
    if plan.translation_font and plan.translation_font not in families:
        families.append(plan.translation_font)
    if plan.accent_font and plan.accent_font not in families:
        families.append(plan.accent_font)
    font_check = _check_plan_fonts(ir, plan, families, dirs)
    warnings = list(result["warnings"])
    if font_check.get("missing_fonts") or font_check.get("missing_glyphs"):
        warnings.append("recommended preset has missing fonts/glyphs; update font fields before burn")
    out_path_str: str | None = None
    if out:
        out_path = Path(out).expanduser()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        write_json_atomic(out_path, result["fx_plan"])
        out_path_str = str(out_path)
    return {
        "ok": True,
        "workspace": str(ws.run_dir),
        "stage": stage,
        "recommended_preset": result["recommended_preset"],
        "preset_path": result["preset_path"],
        "reason": result["reason"],
        "palette": result["palette"],
        "segment_roles": result["segment_roles"],
        "role_stats": result["role_stats"],
        "font_check": font_check,
        "output": out_path_str,
        "fx_plan": result["fx_plan"],
        "warnings": warnings,
    }


def suggest_fx_cmd(
    video: str | None = typer.Option(None, "--for"),
    work_dir: str | None = typer.Option(None, "-w"),
    sample_frames: bool = typer.Option(True, "--sample/--no-sample"),
    samples: int = typer.Option(6, "--samples", min=1, max=24),
    out: str | None = typer.Option(None, "--out"),
) -> None:
    return guarded(_impl_suggest_fx)(video, work_dir, sample_frames, samples, out)


def register(app: typer.Typer) -> None:
    app.command("export")(export_cmd)
    app.command("import-sub")(import_sub_cmd)
    app.command("preview-frame")(preview_frame_cmd)
    app.command("burn")(burn_cmd)
    app.command("mux")(mux_cmd)
    app.command("suggest-fx")(suggest_fx_cmd)
