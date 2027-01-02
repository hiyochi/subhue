"""External ASS previewing and rendering (re-exports font/parse/lint helpers for compatibility)."""

from __future__ import annotations

import os
import tempfile
import uuid
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw

from ..media.burner import burn, estimate_burn_output, retime_ass, stage_subtitle_files
from ..media.ffmpeg import check_capabilities, probe_media, run_binary
from ..schema.response import SubhueError
from .ass_fonts import (
    _suggest_legacy_names,
    check_ass_fonts,
    is_font_fallback,
    parse_fontselect_stderr,
    probe_libass_fontselect,
    summarize_font_check_brief,
)
from .ass_lint import lint_ass_file, slim_ass_floats
from .ass_parse import parse_ass_document

__all__ = [
    "_suggest_legacy_names",
    "check_ass_fonts",
    "is_font_fallback",
    "lint_ass_file",
    "parse_ass_document",
    "parse_fontselect_stderr",
    "preview_ass_file",
    "probe_libass_fontselect",
    "render_ass_file",
    "slim_ass_floats",
    "summarize_font_check_brief",
]


def preview_ass_file(
    ass_path: Path,
    video_path: Path,
    cfg: dict[str, Any],
    project_dir: Path,
    *,
    at: str | None = None,
    times: str | None = None,
    scale: str | None = None,
    contact_sheet: str | None = None,
    out: str | None = None,
    fonts_dir: Path | None = None,
    strict_fonts: bool = False,
) -> dict[str, Any]:
    """Render accurate preview frame(s) or a contact sheet for any standalone ASS file without a workspace."""
    from ..cli.common import parse_time_ms
    from ..cli.io_preview import parse_scale, parse_sheet

    if not ass_path.is_file():
        raise SubhueError("SUBTITLE_NOT_FOUND", f"ASS file not found: {ass_path}")
    if not video_path.is_file():
        raise SubhueError("VIDEO_NOT_FOUND", f"video file not found: {video_path}")

    ass_text = ass_path.read_text(encoding="utf-8-sig", errors="replace")
    parsed = parse_ass_document(ass_text)
    media = probe_media(video_path, cfg)
    dur_ms = int(media.get("duration_ms") or 0)
    extra_dirs = [fonts_dir] if fonts_dir and fonts_dir.is_dir() else []
    font_check = check_ass_fonts(ass_path, cfg, project_dir, extra_font_dirs=extra_dirs, use_libass=True)
    if strict_fonts and not font_check["ok"]:
        raise SubhueError(
            "FONT_FALLBACK",
            f"font preflight failed for {ass_path.name}: {'; '.join(font_check['warnings'][:3])}",
            hint="fix Style Fontname/Bold (see `subhue fonts check-ass`) or drop --strict-fonts",
            details=font_check,
        )

    sheet = parse_sheet(contact_sheet)
    height = parse_scale(scale)
    sample_times: list[int] = []
    if times:
        sample_times = [parse_time_ms(t) for t in times.split(",") if t.strip()]
    elif at:
        sample_times = [parse_time_ms(at)]
    else:
        cell_count = (sheet[0] * sheet[1]) if sheet else 4
        dialogue_spans = sorted(
            (ev["start_ms"], ev["end_ms"])
            for ev in parsed["events"]
            if not ev.get("is_comment") and not ev.get("malformed") and ev["end_ms"] > ev["start_ms"]
        )
        if dialogue_spans:
            if len(dialogue_spans) <= cell_count:
                sample_times = [(s + e) // 2 for s, e in dialogue_spans]
            else:
                step = (len(dialogue_spans) - 1) / max(cell_count - 1, 1)
                sample_times = [
                    (dialogue_spans[round(i * step)][0] + dialogue_spans[round(i * step)][1]) // 2
                    for i in range(cell_count)
                ]
        elif dur_ms > 0:
            sample_times = [int(dur_ms * (i + 1) / (cell_count + 1)) for i in range(cell_count)]
        else:
            sample_times = [0]

    out_dir = (
        Path(out).expanduser().parent
        if (out and Path(out).suffix.lower() == ".png")
        else (Path(out).expanduser() if out else ass_path.parent / f"{ass_path.stem}_preview")
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    font_paths = [Path(p) for p in font_check.get("font_files") or []]
    scale_filter = f"scale=-2:{height}," if height else ""
    frames: list[dict[str, Any]] = []
    cell_images: list[tuple[Path, int]] = []
    warnings = list(font_check.get("warnings") or [])
    letterbox: dict[str, Any] | None = None
    try:
        from ..media.ffmpeg import detect_letterbox

        letterbox = detect_letterbox(video_path, cfg, media=media)
        if letterbox and letterbox.get("is_letterboxed"):
            warnings.append(
                f"letterbox detected: top={letterbox['top_px']}px bottom={letterbox['bottom_px']}px "
                f"(content y={letterbox['content_top']}..{letterbox['content_bottom']}); "
                "verify subtitles sit cleanly inside bars or content area"
            )
    except Exception:
        letterbox = None

    with tempfile.TemporaryDirectory(prefix="subhue_assprev_") as tmp:
        tmp_root = Path(tmp)
        for idx, at_ms in enumerate(sample_times):
            # Retime ASS relative to at_ms so fast input seeking (-ss before -i) never zeroes out subtitle timestamps.
            shifted_ass = retime_ass(ass_text, at_ms, at_ms + 1000)
            stage = stage_subtitle_files(tmp_root / f"f_{idx:02d}", shifted_ass, font_paths)
            png_path = out_dir / f"ass_frame_{idx:02d}_{at_ms}ms.png"
            tmp_png = out_dir / f".{png_path.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp.png"
            proc = run_binary(
                cfg,
                "ffmpeg",
                [
                    "-y",
                    "-v",
                    "verbose",
                    "-ss",
                    f"{at_ms / 1000:.3f}",
                    "-i",
                    str(video_path.resolve()),
                    "-vf",
                    f"{scale_filter}ass=sub.ass:fontsdir=fonts",
                    "-frames:v",
                    "1",
                    str(tmp_png.resolve()),
                ],
                cwd=stage["stage_dir"],
            )
            fs_entries = parse_fontselect_stderr(proc.stderr or "")
            for entry in fs_entries:
                if entry["is_fallback"]:
                    msg = f"libass font fallback at {at_ms}ms: {entry['requested']!r} -> {entry['selected_postscript'] or entry['selected_font']!r}"
                    if msg not in warnings:
                        warnings.append(msg)
            if tmp_png.is_file():
                os.replace(tmp_png, png_path)
            else:
                tmp_png.unlink(missing_ok=True)
            frames.append({"at_ms": at_ms, "image_path": str(png_path)})
            cell_images.append((png_path, at_ms))

    sheet_path: str | None = None
    if sheet and cell_images:
        cols, rows_n = sheet
        imgs: list[Image.Image] = []
        for p, _t in cell_images:
            with Image.open(p) as im:
                imgs.append(im.convert("RGB"))
        cw = max(i.size[0] for i in imgs)
        ch = max(i.size[1] for i in imgs)
        pad = 8
        canvas = Image.new("RGB", (cols * cw + (cols + 1) * pad, rows_n * ch + (rows_n + 1) * pad), (16, 16, 16))
        draw = ImageDraw.Draw(canvas)
        for idx, (im, (_p, at_ms)) in enumerate(zip(imgs, cell_images)):
            col = idx % cols
            row = idx // cols
            if row >= rows_n:
                break
            x = pad + col * (cw + pad)
            y = pad + row * (ch + pad)
            canvas.paste(im, (x, y))
            label = f"{at_ms / 1000:07.3f}s"
            draw.rectangle([x, y, x + len(label) * 7 + 8, y + 16], fill=(0, 0, 0))
            draw.text((x + 4, y + 3), label, fill=(255, 255, 255))
        target_sheet = (
            Path(out).expanduser() if (out and Path(out).suffix.lower() == ".png") else out_dir / "contact_sheet.png"
        )
        target_sheet.parent.mkdir(parents=True, exist_ok=True)
        tmp_sheet = target_sheet.with_name(f".{target_sheet.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp.png")
        try:
            canvas.save(tmp_sheet)
            os.replace(tmp_sheet, target_sheet)
        except BaseException:
            tmp_sheet.unlink(missing_ok=True)
            raise
        sheet_path = str(target_sheet)

    return {
        "ok": True,
        "ass_file": str(ass_path),
        "video": str(video_path),
        "sample_times_ms": sample_times,
        "frames": frames,
        **(
            {"contact_sheet": sheet_path, "contact_sheet_layout": {"cols": sheet[0], "rows": sheet[1]}}
            if sheet_path and sheet
            else {}
        ),
        **({"letterbox": letterbox} if letterbox is not None else {}),
        "font_check": font_check,
        "warnings": warnings,
    }


def render_ass_file(
    ass_path: Path,
    video_path: Path,
    out_file: Path | None,
    cfg: dict[str, Any],
    project_dir: Path,
    *,
    quality: str = "high",
    codec: str = "auto",
    crf: int | None = None,
    range_ms: tuple[int, int] | None = None,
    fonts_dir: Path | None = None,
    overwrite: bool = False,
    dry_run: bool = False,
    strict_fonts: bool = False,
) -> dict[str, Any]:
    """Burn any standalone ASS file onto a video without requiring a .subwork workspace."""
    if not ass_path.is_file():
        raise SubhueError("SUBTITLE_NOT_FOUND", f"ASS file not found: {ass_path}")
    if not video_path.is_file():
        raise SubhueError("VIDEO_NOT_FOUND", f"video file not found: {video_path}")
    media = probe_media(video_path, cfg)
    caps = check_capabilities(cfg)
    extra_dirs = [fonts_dir] if fonts_dir and fonts_dir.is_dir() else []
    font_check = check_ass_fonts(ass_path, cfg, project_dir, extra_font_dirs=extra_dirs, use_libass=True)
    if strict_fonts and not font_check["ok"]:
        raise SubhueError(
            "FONT_FALLBACK",
            f"font preflight failed for {ass_path.name}: {'; '.join(font_check['warnings'][:3])}",
            hint="fix Style Fontname/Bold (see `subhue fonts check-ass`) or drop --strict-fonts",
            details=font_check,
        )

    target = out_file or video_path.with_name(f"{video_path.stem}.{ass_path.stem}.mp4")
    est = estimate_burn_output(
        video_path,
        media,
        quality=quality,
        range_ms=range_ms,
        codec=codec,
        encoders=caps.get("encoders", {}),
        crf_override=crf,
    )
    if dry_run:
        warnings = list(font_check.get("warnings") or [])
        warnings.extend(est.get("warnings") or [])
        return {
            "ok": True,
            "dry_run": True,
            "ass_file": str(ass_path),
            "video": str(video_path),
            "output": str(target),
            "estimate": est,
            "font_check": font_check,
            "warnings": warnings,
        }

    ass_text = ass_path.read_text(encoding="utf-8-sig", errors="replace")
    font_paths = [Path(p) for p in font_check.get("font_files") or []]
    with tempfile.TemporaryDirectory(prefix=f"subhue_render_{uuid.uuid4().hex[:6]}_") as tmp:
        res = burn(
            src_video=video_path,
            out_file=target,
            workspace_dir=Path(tmp),
            ass_text=ass_text,
            font_files=font_paths,
            cfg=cfg,
            media=media,
            capabilities=caps,
            quality=quality,
            container=target.suffix.lstrip(".").lower() or "mp4",
            range_ms=range_ms,
            overwrite=overwrite,
            codec=codec,
            crf_override=crf,
        )
    return {
        "ok": True,
        "ass_file": str(ass_path),
        "video": str(video_path),
        **res,
        "font_check": font_check,
        "warnings": font_check.get("warnings") or [],
    }
