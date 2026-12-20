from __future__ import annotations

import functools
import re
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import typer

from ..core.config import load_config
from ..core.jobs import finish_job_from_env, start_async
from ..core.workspace import Workspace
from ..schema.response import EXIT_USAGE, SubcliError, emit_json


def _configure_streams() -> None:
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            try:
                reconfigure(encoding="utf-8")
            except Exception:
                pass


def guarded(fn: Callable[..., Any]) -> Callable[..., Any]:
    @functools.wraps(fn)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        _configure_streams()
        try:
            result = fn(*args, **kwargs)
        except typer.Exit:
            raise
        except typer.Abort:
            raise
        except SubcliError as exc:
            payload = exc.to_dict()
            emit_json(payload)
            finish_job_from_env(exc.exit_code, payload)
            raise typer.Exit(exc.exit_code)
        except Exception as exc:  # pragma: no cover - defensive
            err = SubcliError(
                "INTERNAL_ERROR", f"{type(exc).__name__}: {exc}", exit_code=EXIT_USAGE
            )
            payload = err.to_dict()
            emit_json(payload)
            finish_job_from_env(EXIT_USAGE, payload)
            raise typer.Exit(EXIT_USAGE)
        emit_json(result)
        finish_job_from_env(0, result if isinstance(result, dict) else {"result": result})
        return result

    return wrapper


def project_dir() -> Path:
    return Path.cwd()


def find_workspace(
    video: str | None,
    work_dir: str | None,
) -> Workspace:
    return Workspace.find(project_dir(), video_path=video, work_dir=work_dir)


def parse_time_ms(value: str | float) -> int:
    if isinstance(value, (int, float)):
        return round(float(value))
    text = str(value).strip()
    if not text:
        return 0
    if ":" not in text:
        return round(float(text.rstrip("s")) * 1000)
    parts = text.split(":")
    try:
        if len(parts) == 2:
            minutes, secs = parts
            return round((int(minutes) * 60 + float(secs)) * 1000)
        if len(parts) == 3:
            hours, minutes, secs = parts
            return round((int(hours) * 3600 + int(minutes) * 60 + float(secs)) * 1000)
    except ValueError as exc:
        raise SubcliError("BAD_TIME", f"invalid time value: {value!r}") from exc
    raise SubcliError("BAD_TIME", f"invalid time value: {value!r}")


def parse_range_ms(value: str) -> tuple[int, int]:
    m = re.match(r"^\s*(.+?)\s*[-–~]\s*(.+?)\s*$", value)
    if not m:
        raise SubcliError("BAD_RANGE", f"range must be START-END, got {value!r}")
    start = parse_time_ms(m.group(1))
    end = parse_time_ms(m.group(2))
    if end <= start:
        raise SubcliError("BAD_RANGE", f"range end must be after start: {value!r}")
    return start, end


def build_async_args(command: str, **options: Any) -> list[str]:
    args = [command]
    for key, value in options.items():
        if value is None or value is False:
            continue
        flag = "--" + key.replace("_", "-")
        if value is True:
            args.append(flag)
        elif isinstance(value, (list, tuple)):
            for item in value:
                args.extend([flag, str(item)])
        else:
            args.extend([flag, str(value)])
    return args


def start_background(args: list[str], workspace: Workspace | None = None, description: str = "") -> dict[str, Any]:
    job = start_async(project_dir(), args, workspace=workspace.run_dir if workspace else None, description=description)
    return {
        "ok": True,
        "async": True,
        "job": job,
        "hint": f"poll with `subcli status --job {job['job_id']}` or wait with `subcli wait --job {job['job_id']}`",
    }


def workspace_required(video: str | None, work_dir: str | None) -> Workspace:
    ws = find_workspace(video, work_dir)
    ws.refresh_stale()
    return ws


def require_fresh(ws: Workspace, stage: str) -> None:
    ws.refresh_stale()
    info = ws.manifest.get("stages", {}).get(stage, {})
    if info.get("stale"):
        raise SubcliError(
            "STALE_SNAPSHOT",
            f"stage {stage} is stale relative to upstream",
            hint="re-run the affected stages or rollback upstream changes",
            details={"stage": stage},
        )


def load_latest(ws: Workspace, candidates: list[str] | None = None) -> tuple[str, Any]:
    stage = ws.latest_stage(candidates)
    if not stage:
        raise SubcliError(
            "STAGE_MISSING",
            "no transcript snapshots found in workspace",
            hint="run `subcli transcribe` first",
        )
    return stage, ws.load_stage(stage)


def load_glossary(project: Path) -> dict[str, Any]:
    path = project / "glossary.json"
    if not path.is_file():
        return {}
    from ..core.workspace import read_json

    try:
        data = read_json(path)
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def ensure_cfg() -> dict[str, Any]:
    return load_config(project_dir())


def stale_summary(ws: Workspace) -> list[str]:
    ws.refresh_stale()
    return [
        stage
        for stage, info in ws.manifest.get("stages", {}).items()
        if info.get("stale")
    ]
