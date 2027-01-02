from __future__ import annotations

import os
import sys
import time
from typing import Annotated, Any, TextIO

import typer

from ..core.config import load_config
from ..core.font_manager import (
    ProgressCallback,
    fonts_status,
    install_managed_fonts_to_system,
    list_catalog_fonts,
    load_catalog,
    managed_fonts_dir,
    pull_fonts,
    remove_managed_fonts,
    system_user_font_dir,
)
from ..core.jobs import update_job_progress_from_env
from .common import guarded, project_dir, start_background
from .output import get_output_format

fonts_app = typer.Typer(add_completion=False, no_args_is_help=True, help="Manage curated open-source subtitle fonts")


def _fmt_bytes(num_bytes: int) -> str:
    if num_bytes < 1024:
        return f"{num_bytes} B"
    if num_bytes < 1024 * 1024:
        return f"{num_bytes / 1024:.1f} KB"
    return f"{num_bytes / (1024 * 1024):.1f} MB"


def _fmt_speed(bps: float) -> str:
    if bps <= 0:
        return "--"
    if bps < 1024 * 1024:
        return f"{bps / 1024:.0f} KB/s"
    return f"{bps / (1024 * 1024):.1f} MB/s"


class _HumanFontProgress:
    """Render concise font download progress to stderr for `--human` mode."""

    def __init__(self, stream: TextIO | None = None, *, is_tty: bool | None = None, bar_width: int = 20) -> None:
        self._stream = stream if stream is not None else sys.stderr
        if is_tty is None:
            isatty = getattr(self._stream, "isatty", None)
            self._is_tty = bool(callable(isatty) and isatty())
        else:
            self._is_tty = is_tty
        enc = str(getattr(self._stream, "encoding", "") or "").lower()
        self._fill, self._empty = ("█", "░") if "utf" in enc else ("#", "-")
        self._bar_width = bar_width
        self._last_draw = 0.0
        self._last_len = 0
        self._active_line = False
        self._file_started = 0.0
        self._last_milestone = -1
        self._font_label = ""

    def _finish_line(self) -> None:
        if self._active_line:
            self._stream.write("\n")
            self._stream.flush()
            self._active_line = False
            self._last_len = 0

    def _write_line(self, text: str) -> None:
        self._finish_line()
        self._stream.write(text + "\n")
        self._stream.flush()

    def _draw_bar(self, text: str, *, final: bool = False) -> None:
        pad = max(0, self._last_len - len(text))
        self._stream.write(f"\r{text}{' ' * pad}")
        if final:
            self._stream.write("\n")
            self._active_line = False
            self._last_len = 0
        else:
            self._active_line = True
            self._last_len = len(text)
        self._stream.flush()

    def __call__(self, event: dict[str, Any]) -> None:
        kind = event.get("event")
        if kind == "font_start":
            idx = event.get("index", 1)
            total = event.get("total_fonts", 1)
            self._font_label = f"[{idx}/{total}] {event.get('font_id', '')}"
            self._write_line(self._font_label)
        elif kind == "font_skip":
            self._write_line("  cached (use --force to refresh)")
        elif kind == "font_resolve":
            ver = event.get("version") or "latest"
            self._write_line(f"  resolved {event.get('repo', '')} @ {ver}")
        elif kind == "file_start":
            self._file_started = time.monotonic()
            self._last_draw = 0.0
            self._last_milestone = -1
            filename = str(event.get("filename") or "")
            total = int(event.get("total_bytes") or 0)
            if self._is_tty:
                bar = self._render_bar(filename, 0, total, 0.0)
                self._draw_bar(bar, final=False)
            else:
                size_part = f" ({_fmt_bytes(total)})" if total > 0 else ""
                self._write_line(f"  downloading {filename}{size_part}...")
        elif kind == "file_progress":
            now = time.monotonic()
            cur = int(event.get("downloaded_bytes") or 0)
            total = int(event.get("total_bytes") or 0)
            filename = str(event.get("filename") or "")
            if self._is_tty:
                if (now - self._last_draw) < 0.08 and (total <= 0 or cur < total):
                    return
                self._last_draw = now
                elapsed = max(now - self._file_started, 1e-3)
                bar = self._render_bar(filename, cur, total, cur / elapsed)
                self._draw_bar(bar, final=False)
            elif total > 0:
                pct = min(100, int(cur * 100 / total))
                milestone = pct // 25
                if 1 <= milestone <= 3 and milestone > self._last_milestone:
                    self._last_milestone = milestone
                    self._write_line(f"  {filename}: {pct}% ({_fmt_bytes(cur)}/{_fmt_bytes(total)})")
        elif kind == "file_done":
            now = time.monotonic()
            cur = int(event.get("downloaded_bytes") or 0)
            total = int(event.get("total_bytes") or 0) or cur
            filename = str(event.get("filename") or "")
            elapsed = max(now - self._file_started, 1e-3)
            if self._is_tty:
                bar = self._render_bar(filename, cur, total, cur / elapsed)
                self._draw_bar(bar, final=True)
            else:
                self._write_line(f"  done {filename} ({_fmt_bytes(cur)})")
        elif kind == "archive_extract":
            self._write_line(f"  extracting {event.get('filename', '')}...")
        elif kind == "system_install":
            self._write_line(f"  installing {event.get('file_count', 0)} file(s) to system font dir...")
        elif kind == "font_error":
            self._write_line(f"  error: {event.get('message', '')}")

    def _render_bar(self, filename: str, cur: int, total: int, bps: float) -> str:
        speed = _fmt_speed(bps)
        if total > 0:
            ratio = min(1.0, max(0.0, cur / total))
            filled = round(ratio * self._bar_width)
            bar = self._fill * filled + self._empty * (self._bar_width - filled)
            pct = int(ratio * 100)
            return f"  {filename}  [{bar}] {pct:3d}%  {_fmt_bytes(cur)}/{_fmt_bytes(total)}  {speed}"
        return f"  {filename}  {_fmt_bytes(cur)}  {speed}"


class _JobFontProgress:
    """Persist throttled font download progress into the active async job JSON."""

    def __init__(self, *, min_interval_s: float = 0.5) -> None:
        self._min_interval_s = min_interval_s
        self._last_write = 0.0
        self._state: dict[str, Any] = {
            "phase": "starting",
            "index": 0,
            "total_fonts": 0,
            "font_id": None,
            "filename": None,
            "downloaded_bytes": 0,
            "total_bytes": 0,
            "percent": None,
        }

    def __call__(self, event: dict[str, Any]) -> None:
        kind = event.get("event")
        force = True
        if kind == "font_start":
            self._state.update(
                {
                    "phase": "font_start",
                    "index": event.get("index", 0),
                    "total_fonts": event.get("total_fonts", 0),
                    "font_id": event.get("font_id"),
                    "filename": None,
                    "downloaded_bytes": 0,
                    "total_bytes": 0,
                    "percent": None,
                }
            )
        elif kind == "font_skip":
            self._state.update({"phase": "skipped", "font_id": event.get("font_id")})
        elif kind == "file_start":
            total = int(event.get("total_bytes") or 0)
            self._state.update(
                {
                    "phase": "downloading",
                    "font_id": event.get("font_id"),
                    "filename": event.get("filename"),
                    "downloaded_bytes": 0,
                    "total_bytes": total,
                    "percent": 0 if total > 0 else None,
                }
            )
        elif kind == "file_progress":
            now = time.monotonic()
            cur = int(event.get("downloaded_bytes") or 0)
            total = int(event.get("total_bytes") or 0)
            pct = min(100, int(cur * 100 / total)) if total > 0 else None
            self._state.update(
                {
                    "phase": "downloading",
                    "downloaded_bytes": cur,
                    "total_bytes": total,
                    "percent": pct,
                }
            )
            if (now - self._last_write) < self._min_interval_s and (total <= 0 or cur < total):
                return
            force = False
        elif kind == "file_done":
            cur = int(event.get("downloaded_bytes") or 0)
            total = int(event.get("total_bytes") or 0) or cur
            self._state.update(
                {
                    "phase": "downloaded",
                    "downloaded_bytes": cur,
                    "total_bytes": total,
                    "percent": 100 if total > 0 else None,
                }
            )
        elif kind == "archive_extract":
            self._state.update({"phase": "extracting", "filename": event.get("filename")})
        elif kind == "system_install":
            self._state.update({"phase": "installing_system", "font_id": event.get("font_id")})
        elif kind == "font_error":
            self._state.update({"phase": "error", "font_id": event.get("font_id"), "error": event.get("message")})
        else:
            return
        now = time.monotonic()
        if force or (now - self._last_write) >= self._min_interval_s:
            self._last_write = now
            update_job_progress_from_env(dict(self._state))


def _build_font_progress_callback(*, dry_run: bool) -> ProgressCallback | None:
    if dry_run:
        return None
    callbacks: list[ProgressCallback] = []
    if get_output_format() == "human":
        callbacks.append(_HumanFontProgress())
    if os.environ.get("SUBHUE_JOB_ID") and os.environ.get("SUBHUE_PROJECT_ROOT"):
        callbacks.append(_JobFontProgress())
    if not callbacks:
        return None
    if len(callbacks) == 1:
        return callbacks[0]

    def _fanout(event: dict[str, Any]) -> None:
        for cb in callbacks:
            cb(event)

    return _fanout


def _impl_fonts_list(
    lang: str | None = None,
    category: str | None = None,
    pack: str | None = None,
    source: str | None = None,
) -> dict[str, Any]:
    cat = load_catalog()
    cfg = load_config(project_dir())
    items = list_catalog_fonts(lang=lang, category=category, pack=pack, source_mode=source, catalog=cat)
    return {
        "ok": True,
        "managed_dir": str(managed_fonts_dir(cfg)),
        "system_font_dir": str(system_user_font_dir()),
        "packs": cat.get("packs") or {},
        "count": len(items),
        "fonts": [
            {
                "id": item["id"],
                "display_name": item.get("display_name"),
                "lang": item.get("lang"),
                "category": item.get("category"),
                "license": item.get("license"),
                "source_mode": item.get("source_mode"),
                "variable": bool(item.get("variable")),
                "packs": item.get("packs") or [],
                "family_names": item.get("family_names") or [],
                "estimated_mb": round(sum(float(f.get("size_mb") or 0.0) for f in (item.get("files") or [])), 2),
                "homepage_url": item.get("homepage_url"),
                "notes": item.get("notes"),
            }
            for item in items
        ],
    }


def _impl_fonts_status() -> dict[str, Any]:
    pdir = project_dir()
    cfg = load_config(pdir)
    return fonts_status(cfg, pdir)


def _impl_fonts_pull(
    ids: list[str] | None = None,
    pack: str | None = None,
    dest: str = "global",
    install_system: bool = False,
    dry_run: bool = False,
    force: bool = False,
    mirror: str | None = None,
    async_: bool = False,
) -> dict[str, Any]:
    if async_ and not dry_run:
        argv = ["fonts", "pull"]
        if pack:
            argv.extend(["--pack", pack])
        if dest != "global":
            argv.extend(["--dest", dest])
        if install_system:
            argv.append("--install-system")
        if force:
            argv.append("--force")
        if mirror:
            argv.extend(["--mirror", mirror])
        argv.extend(ids or [])
        label = pack or ",".join(ids or ["starter"])
        return start_background(argv, description=f"fonts pull {label}")
    pdir = project_dir()
    cfg = load_config(pdir)
    progress = _build_font_progress_callback(dry_run=dry_run)
    return pull_fonts(
        ids,
        pack,
        cfg,
        pdir,
        dest=dest,
        install_system=install_system,
        dry_run=dry_run,
        force=force,
        mirror=mirror,
        on_progress=progress,
    )


def _impl_fonts_install_system(
    ids: list[str] | None = None,
    pack: str | None = None,
) -> dict[str, Any]:
    cfg = load_config(project_dir())
    return install_managed_fonts_to_system(ids, pack, cfg)


def _impl_fonts_remove(
    ids: list[str],
    keep_system: bool = False,
    system_only: bool = False,
) -> dict[str, Any]:
    cfg = load_config(project_dir())
    return remove_managed_fonts(ids, cfg, keep_system=keep_system, system_only=system_only)


@fonts_app.command("list")
def fonts_list_cmd(
    lang: str | None = typer.Option(None, "--lang", help="filter by language: zh | ja | en"),
    category: str | None = typer.Option(None, "--category", help="filter by style: sans | rounded | serif | display"),
    pack: str | None = typer.Option(
        None, "--pack", help="filter by pack: starter | rounded | lyric | variety | complete | all-direct"
    ),
    source: str | None = typer.Option(None, "--source", help="filter by source_mode: direct | manual"),
) -> None:
    return guarded(_impl_fonts_list)(lang=lang, category=category, pack=pack, source=source)


@fonts_app.command("status")
def fonts_status_cmd() -> None:
    return guarded(_impl_fonts_status)()


@fonts_app.command("pull")
def fonts_pull_cmd(
    ids: Annotated[list[str] | None, typer.Argument(help="font ids from `subhue fonts list`")] = None,
    pack: str | None = typer.Option(
        None, "--pack", help="download a curated pack: starter | rounded | lyric | variety | complete | all-direct"
    ),
    dest: str = typer.Option(
        "global", "--dest", help="target directory: global (~/.local/share/subhue/fonts) | project"
    ),
    install_system: bool = typer.Option(
        False,
        "--install-system",
        help="also copy and register downloaded fonts into the current user's OS font directory (no admin required)",
    ),
    dry_run: bool = typer.Option(False, "--dry-run", help="preview files, estimated size, and manual-only entries"),
    force: bool = typer.Option(
        False, "--force", help="re-download and replace already installed fonts (resolves latest upstream release)"
    ),
    mirror: str | None = typer.Option(None, "--mirror", help="optional download mirror prefix"),
    async_: bool = typer.Option(False, "--async", help="run download in background"),
) -> None:
    return guarded(_impl_fonts_pull)(
        ids=list(ids or []),
        pack=pack,
        dest=dest,
        install_system=install_system,
        dry_run=dry_run,
        force=force,
        mirror=mirror,
        async_=async_,
    )


@fonts_app.command("install-system")
def fonts_install_system_cmd(
    ids: Annotated[
        list[str] | None, typer.Argument(help="managed font ids to copy into the user's OS font directory")
    ] = None,
    pack: str | None = typer.Option(None, "--pack", help="install managed fonts belonging to a pack"),
) -> None:
    return guarded(_impl_fonts_install_system)(ids=list(ids or []), pack=pack)


@fonts_app.command("remove")
def fonts_remove_cmd(
    ids: Annotated[list[str], typer.Argument(help="managed font ids to remove")],
    keep_system: bool = typer.Option(False, "--keep-system", help="keep copies installed in the OS user font dir"),
    system_only: bool = typer.Option(False, "--system-only", help="remove only OS user font dir copies"),
) -> None:
    return guarded(_impl_fonts_remove)(ids=list(ids), keep_system=keep_system, system_only=system_only)


def _impl_fonts_check_ass(
    file: str,
    fonts_dir: str | None = None,
    no_libass: bool = False,
    strict: bool = False,
    brief: bool = False,
) -> dict[str, Any]:
    from pathlib import Path

    from ..export.ass_fonts import check_ass_fonts, summarize_font_check_brief
    from ..schema.response import EXIT_DEPENDENCY, SubhueError

    pdir = project_dir()
    cfg = load_config(pdir)
    extra_dirs = [Path(fonts_dir).expanduser()] if fonts_dir else []
    result = check_ass_fonts(
        Path(file).expanduser(),
        cfg,
        pdir,
        extra_font_dirs=extra_dirs,
        use_libass=not no_libass,
    )
    if brief:
        result = summarize_font_check_brief(result)
    if strict and not result["ok"]:
        raise SubhueError(
            "FONT_FALLBACK",
            f"font check failed: {'; '.join(result['warnings'][:3])}",
            exit_code=EXIT_DEPENDENCY,
            hint="update ASS Style Fontname/Bold (try legacy family name with Bold=0) or install missing fonts",
            details=result,
        )
    return result


@fonts_app.command("check-ass")
def fonts_check_ass_cmd(
    file: str = typer.Argument(..., help="ASS subtitle file to verify font resolution"),
    fonts_dir: str | None = typer.Option(None, "--fonts-dir", help="extra directory to include in font search"),
    no_libass: bool = typer.Option(False, "--no-libass", help="skip FFmpeg libass fontselect probe (index only)"),
    strict: bool = typer.Option(False, "--strict", help="exit non-zero if any font is missing or falls back"),
    brief: bool = typer.Option(False, "--brief", help="deduplicate styles into a compact per-font summary"),
) -> None:
    return guarded(_impl_fonts_check_ass)(
        file=file, fonts_dir=fonts_dir, no_libass=no_libass, strict=strict, brief=brief
    )


def register(app: typer.Typer) -> None:
    app.add_typer(fonts_app, name="fonts")
