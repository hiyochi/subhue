from __future__ import annotations

from pathlib import Path
from typing import Any

import typer

from ..core.config import load_config
from ..schema.response import SubhueError
from .common import guarded, parse_range_ms, project_dir


def _impl_lint_ass(
    file: str,
    audio: str | None = None,
    energy_qa: bool = False,
    energy_report: bool = False,
    fonts: bool = True,
    fonts_dir: str | None = None,
    no_libass: bool = False,
    fail_on_warning: bool = False,
    fix_floats: bool = False,
    out: str | None = None,
    verbose_fonts: bool = False,
) -> dict[str, Any]:
    from ..export.ass_fonts import check_ass_fonts, summarize_font_check_brief
    from ..export.ass_lint import lint_ass_file, slim_ass_floats
    from ..media.ffmpeg import extract_audio

    pdir = project_dir()
    cfg = load_config(pdir)
    ass_path = Path(file).expanduser()
    tmp_wav: Path | None = None
    audio_path: Path | None = None
    if audio:
        cand = Path(audio).expanduser()
        if not cand.is_file():
            raise SubhueError("MEDIA_NOT_FOUND", f"audio/media file not found: {cand}")
        if cand.suffix.lower() == ".wav":
            audio_path = cand
        else:
            import tempfile

            with tempfile.NamedTemporaryFile(prefix="subhue_ass_qa_", suffix=".wav", delete=False) as tmp_fd:
                tmp_wav = Path(tmp_fd.name)
            extract_audio(cand, tmp_wav, cfg, sample_rate=16000, mono=True, dynaudnorm=False)
            audio_path = tmp_wav
    try:
        result = lint_ass_file(
            ass_path,
            audio_path=audio_path,
            energy_qa=bool(energy_qa or energy_report or audio_path is not None),
            include_timeline=energy_report,
        )
    finally:
        if tmp_wav is not None:
            tmp_wav.unlink(missing_ok=True)
    if fonts:
        extra_dirs = [Path(fonts_dir).expanduser()] if fonts_dir else []
        fc = check_ass_fonts(ass_path, cfg, pdir, extra_font_dirs=extra_dirs, use_libass=not no_libass)
        result["font_check"] = fc if verbose_fonts else summarize_font_check_brief(fc)
        for fb in fc.get("fallbacks") or []:
            sug = fb.get("suggestion")
            hint = ""
            if isinstance(sug, dict):
                if sug.get("suggested_fontname"):
                    hint = f" (try {sug['suggested_fontname']!r}" + (
                        " with Bold=0)" if sug.get("suggested_bold") == 0 else ")"
                    )
                elif sug.get("command"):
                    hint = f" (variable font {sug.get('variable_file')!r}; run `{sug['command']}`)"
                elif sug.get("variable_file"):
                    hint = f" (variable font {sug.get('variable_file')!r}; install static TTFs)"
            result["issues"].append(
                {
                    "severity": "warning",
                    "code": "FONT_FALLBACK",
                    "style": fb.get("style"),
                    "message": f"font fallback: {fb.get('requested')!r} -> {fb.get('selected')!r}{hint}",
                }
            )
            result["counts"]["warning"] = result["counts"].get("warning", 0) + 1
        for mf in fc.get("missing_fonts") or []:
            result["issues"].append(
                {
                    "severity": "warning",
                    "code": "MISSING_FONT",
                    "message": f"font not found: {mf!r}",
                }
            )
            result["counts"]["warning"] = result["counts"].get("warning", 0) + 1
    if fix_floats:
        raw_ass = ass_path.read_text(encoding="utf-8-sig", errors="replace")
        slimmed, n_repl = slim_ass_floats(raw_ass, decimals=2)
        target_slim = Path(out).expanduser() if out else ass_path.with_name(f"{ass_path.stem}.slim.ass")
        target_slim.parent.mkdir(parents=True, exist_ok=True)
        target_slim.write_text(slimmed, encoding="utf-8-sig")
        result["fix_floats"] = {
            "output": str(target_slim),
            "replacements": n_repl,
            "original_bytes": len(raw_ass.encode("utf-8-sig")),
            "slimmed_bytes": len(slimmed.encode("utf-8-sig")),
        }
    if fail_on_warning and (result["counts"]["error"] > 0 or result["counts"]["warning"] > 0):
        raise SubhueError("LINT_FAILED", "ASS lint failed with errors/warnings", details=result)
    return result


def lint_ass_cmd(
    file: str = typer.Argument(..., help="external .ass subtitle file to lint"),
    audio: str | None = typer.Option(None, "--audio", help="optional WAV or video/audio path for RMS energy QA"),
    energy_qa: bool = typer.Option(False, "--energy-qa", help="check silent starts & truncated vocal tails"),
    energy_report: bool = typer.Option(False, "--energy-report", help="include ASCII RMS timeline report"),
    fonts: bool = typer.Option(True, "--fonts/--no-fonts", help="run font fallback preflight"),
    fonts_dir: str | None = typer.Option(None, "--fonts-dir", help="extra directory for font search"),
    no_libass: bool = typer.Option(False, "--no-libass", help="skip FFmpeg libass fontselect probe"),
    fail_on_warning: bool = typer.Option(False, "--fail-on-warning", help="exit non-zero on any warning or error"),
    fix_floats: bool = typer.Option(
        False, "--fix-floats", help="round 4+ decimal floats in override tags and write a slimmed copy"
    ),
    out: str | None = typer.Option(None, "--out", help="output path for --fix-floats (defaults to <stem>.slim.ass)"),
    verbose_fonts: bool = typer.Option(
        False, "--verbose-fonts", help="embed full per-style font_check array instead of deduplicated brief summary"
    ),
) -> None:
    return guarded(_impl_lint_ass)(
        file,
        audio,
        energy_qa,
        energy_report,
        fonts,
        fonts_dir,
        no_libass,
        fail_on_warning,
        fix_floats,
        out,
        verbose_fonts,
    )


def preview_ass_cmd(
    video: str = typer.Option(..., "--for", help="source video file"),
    ass: str = typer.Option(..., "--ass", help="external .ass subtitle file"),
    at: str | None = typer.Option(None, "--at", help="single timestamp (MM:SS, 12.5s, or 12500ms)"),
    times: str | None = typer.Option(None, "--times", help="comma-separated timestamps"),
    scale: str | None = typer.Option(None, "--scale", help="output height e.g. 720p"),
    contact_sheet: str | None = typer.Option(None, "--contact-sheet", help="grid layout e.g. 2x2"),
    out: str | None = typer.Option(None, "--out", help="output directory or contact sheet PNG path"),
    fonts_dir: str | None = typer.Option(None, "--fonts-dir", help="extra directory for font search"),
    strict_fonts: bool = typer.Option(False, "--strict-fonts", help="exit non-zero on any font fallback"),
) -> None:
    from ..export.ass_qa import preview_ass_file

    def _run() -> dict[str, Any]:
        pdir = project_dir()
        cfg = load_config(pdir)
        return preview_ass_file(
            Path(ass).expanduser(),
            Path(video).expanduser(),
            cfg,
            pdir,
            at=at,
            times=times,
            scale=scale,
            contact_sheet=contact_sheet,
            out=out,
            fonts_dir=Path(fonts_dir).expanduser() if fonts_dir else None,
            strict_fonts=strict_fonts,
        )

    return guarded(_run)()


def render_ass_cmd(
    video: str = typer.Option(..., "--for", help="source video file"),
    ass: str = typer.Option(..., "--ass", help="external .ass subtitle file"),
    out: str | None = typer.Option(None, "--out", help="output video path"),
    quality: str = typer.Option("high", "--quality", help="archival | high | balanced | web"),
    codec: str = typer.Option("auto", "--codec", help="auto | h264 | hevc | av1"),
    crf: int | None = typer.Option(None, "--crf", min=0, max=51, help="explicit CRF/CQ/QP override"),
    time_range: str | None = typer.Option(None, "--range", help="trial burn range e.g. 00:40-00:55"),
    fonts_dir: str | None = typer.Option(None, "--fonts-dir", help="extra directory for font search"),
    overwrite: bool = typer.Option(False, "--overwrite", help="replace existing output file"),
    dry_run: bool = typer.Option(False, "--dry-run", help="run font check and size estimate without encoding"),
    strict_fonts: bool = typer.Option(False, "--strict-fonts", help="abort if any font is missing or falls back"),
) -> None:
    from ..export.ass_qa import render_ass_file

    def _run() -> dict[str, Any]:
        pdir = project_dir()
        cfg = load_config(pdir)
        range_ms = parse_range_ms(time_range) if time_range else None
        return render_ass_file(
            Path(ass).expanduser(),
            Path(video).expanduser(),
            Path(out).expanduser() if out else None,
            cfg,
            pdir,
            quality=quality,
            codec=codec,
            crf=crf,
            range_ms=range_ms,
            fonts_dir=Path(fonts_dir).expanduser() if fonts_dir else None,
            overwrite=overwrite,
            dry_run=dry_run,
            strict_fonts=strict_fonts,
        )

    return guarded(_run)()


def register(app: typer.Typer) -> None:
    app.command("lint-ass")(lint_ass_cmd)
    app.command("preview-ass")(preview_ass_cmd)
    app.command("render-ass")(render_ass_cmd)
