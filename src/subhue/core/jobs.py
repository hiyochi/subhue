from __future__ import annotations

import os
import re
import signal
import subprocess
import sys
import time
import uuid
from pathlib import Path
from typing import Any

from .cache import path_lock
from .workspace import now_iso, read_json, write_json_atomic

TERMINAL_STATUSES = {"succeeded", "failed", "crashed", "cancelled"}
_JOB_ID_RE = re.compile(r"^job_[A-Za-z0-9_]{4,32}$")


def validate_job_id(job_id: str) -> str:
    if not _JOB_ID_RE.fullmatch(job_id or ""):
        from ..schema.response import EXIT_USAGE, SubhueError

        raise SubhueError(
            "BAD_JOB_ID",
            f"invalid job id: {job_id!r}",
            exit_code=EXIT_USAGE,
        )
    return job_id


def jobs_dir(project_dir: str | Path) -> Path:
    from .config import workspace_root

    path = workspace_root(project_dir) / "jobs"
    path.mkdir(parents=True, exist_ok=True)
    return path


def job_path(project_dir: str | Path, job_id: str) -> Path:
    validate_job_id(job_id)
    base = jobs_dir(project_dir).resolve()
    target = (base / f"{job_id}.json").resolve()
    if not target.is_relative_to(base):
        from ..schema.response import EXIT_USAGE, SubhueError

        raise SubhueError("BAD_JOB_ID", f"invalid job id path: {job_id!r}", exit_code=EXIT_USAGE)
    return target


def pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if os.name == "nt":
        try:
            import ctypes

            SYNCHRONIZE = 0x00100000
            PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
            kernel32 = ctypes.windll.kernel32
            kernel32.OpenProcess.argtypes = [ctypes.c_uint32, ctypes.c_int, ctypes.c_uint32]
            kernel32.OpenProcess.restype = ctypes.c_void_p
            kernel32.GetExitCodeProcess.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_ulong)]
            kernel32.GetExitCodeProcess.restype = ctypes.c_int
            kernel32.CloseHandle.argtypes = [ctypes.c_void_p]
            kernel32.CloseHandle.restype = ctypes.c_int
            handle = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION | SYNCHRONIZE, False, int(pid))
            if not handle:
                return False
            try:
                exit_code = ctypes.c_ulong(0)
                if not kernel32.GetExitCodeProcess(handle, ctypes.byref(exit_code)):
                    return False
                STILL_ACTIVE = 259
                return exit_code.value == STILL_ACTIVE
            finally:
                kernel32.CloseHandle(handle)
        except Exception:
            return False
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False


def _read_log_tail(log_path: str | None, limit: int = 2000) -> str:
    if not log_path:
        return ""
    path = Path(log_path)
    if not path.is_file():
        return ""
    try:
        from .sanitize import redact_text

        data = path.read_text(encoding="utf-8", errors="replace")
        return redact_text(data[-limit:])
    except OSError:
        return ""


def _extract_error_summary(log_tail: str) -> str:
    """Derive a concise error summary from a crashed job's log tail."""
    import json

    cleaned = log_tail.strip()
    if not cleaned:
        return (
            "process exited without writing stdout/stderr (log is empty); "
            "possible startup failure, native crash/OOM, or Windows process-group/job termination"
        )
    lines = [ln.strip() for ln in cleaned.splitlines() if ln.strip()]
    for ln in reversed(lines):
        if ln.startswith("{") and ln.endswith("}"):
            try:
                obj = json.loads(ln)
            except Exception:
                continue
            if isinstance(obj, dict) and isinstance(obj.get("error"), dict):
                err = obj["error"]
                code = str(err.get("code") or "ERROR")
                msg = str(err.get("message") or "").strip()
                return f"{code}: {msg}" if msg else code
    return lines[-1][:400]


def refresh_job(project_dir: str | Path, job_id: str) -> dict[str, Any]:
    path = job_path(project_dir, job_id)
    if not path.is_file():
        from ..schema.response import EXIT_USAGE, SubhueError

        raise SubhueError("JOB_NOT_FOUND", f"job not found: {job_id}", exit_code=EXIT_USAGE)
    job = read_json(path)
    if job.get("status") == "running" and not pid_alive(int(job.get("pid", 0))):
        with path_lock(path, timeout=10.0):
            job = read_json(path)
            if job.get("status") == "running" and not pid_alive(int(job.get("pid", 0))):
                job["status"] = "crashed"
                job["finished_at"] = now_iso()
                job["pid_alive"] = False
                tail = _read_log_tail(job.get("log_path"))
                if tail:
                    job["log_tail"] = tail
                progress = job.get("progress")
                if isinstance(progress, dict) and progress.get("phase") and not job.get("last_phase"):
                    job["last_phase"] = str(progress["phase"])
                if not job.get("error_summary"):
                    job["error_summary"] = _extract_error_summary(tail)
                write_json_atomic(path, job)
    elif job.get("status") == "running":
        job["pid_alive"] = True
    return job


def list_jobs(project_dir: str | Path) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for path in sorted(jobs_dir(project_dir).glob("job_*.json")):
        try:
            out.append(refresh_job(project_dir, path.stem))
        except Exception:
            continue
    return out


def start_async(
    project_dir: str | Path,
    args: list[str],
    *,
    workspace: Path | None = None,
    description: str = "",
) -> dict[str, Any]:
    from .config import workspace_root

    root = Path(project_dir).resolve()
    job_id = f"job_{uuid.uuid4().hex[:8]}"
    log_dir = workspace_root(root) / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"{job_id}.log"
    env = os.environ.copy()
    env["SUBHUE_JOB_ID"] = job_id
    env["SUBHUE_PROJECT_ROOT"] = str(root)
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONFAULTHANDLER"] = "1"
    cmd = [sys.executable, "-m", "subhue", *args]
    creationflags = 0
    if os.name == "nt":
        creationflags = subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW
    # Write job metadata before spawning so fast-exiting children do not race finish_job_from_env.
    job = {
        "job_id": job_id,
        "pid": 0,
        "pgid": 0,
        "command": args,
        "description": description,
        "workspace": str(workspace) if workspace else None,
        "status": "running",
        "exit_code": None,
        "started_at": now_iso(),
        "heartbeat_at": now_iso(),
        "finished_at": None,
        "log_path": str(log_path),
        "last_phase": "spawning",
        "python_executable": sys.executable,
        "result": None,
    }
    path = job_path(root, job_id)
    write_json_atomic(path, job)
    with log_path.open("ab") as log_fh:
        proc = subprocess.Popen(
            cmd,
            cwd=str(root),
            env=env,
            stdout=log_fh,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            creationflags=creationflags,
            start_new_session=os.name != "nt",
        )
    with path_lock(path, timeout=10.0):
        latest = read_json(path)
        latest["pid"] = proc.pid
        latest["pgid"] = proc.pid
        write_json_atomic(path, latest)
    return latest


def update_job_progress_from_env(progress: dict[str, Any]) -> None:
    job_id = os.environ.get("SUBHUE_JOB_ID")
    root = os.environ.get("SUBHUE_PROJECT_ROOT")
    if not job_id or not root:
        return
    try:
        path = job_path(root, job_id)
        if not path.is_file():
            return
        with path_lock(path, timeout=10.0):
            job = read_json(path)
            if job.get("status") != "running":
                return
            job["heartbeat_at"] = now_iso()
            job["progress"] = progress
            if isinstance(progress, dict) and progress.get("phase"):
                job["last_phase"] = str(progress["phase"])
            write_json_atomic(path, job)
    except Exception:
        return


def finish_job_from_env(
    exit_code: int,
    result: dict[str, Any] | None = None,
    *,
    error_summary: str | None = None,
) -> None:
    job_id = os.environ.get("SUBHUE_JOB_ID")
    root = os.environ.get("SUBHUE_PROJECT_ROOT")
    if not job_id or not root:
        return
    path = job_path(root, job_id)
    if not path.is_file():
        return
    with path_lock(path, timeout=10.0):
        try:
            job = read_json(path)
        except Exception:
            return
        if job.get("status") != "running":
            return
        job["exit_code"] = exit_code
        job["status"] = "succeeded" if exit_code == 0 else "failed"
        job["finished_at"] = now_iso()
        job["heartbeat_at"] = now_iso()
        job["result"] = result
        if exit_code != 0:
            if error_summary:
                job["error_summary"] = error_summary
            elif isinstance(result, dict) and isinstance(result.get("error"), dict):
                err = result["error"]
                code = str(err.get("code") or "ERROR")
                msg = str(err.get("message") or "").strip()
                job["error_summary"] = f"{code}: {msg}" if msg else code
            else:
                tail = _read_log_tail(job.get("log_path"))
                if tail:
                    job["log_tail"] = tail
                    job["error_summary"] = _extract_error_summary(tail)
        write_json_atomic(path, job)


def cancel_job(project_dir: str | Path, job_id: str) -> dict[str, Any]:
    job = refresh_job(project_dir, job_id)
    pid = int(job.get("pid", 0) or 0)
    if job.get("status") not in TERMINAL_STATUSES and pid:
        if os.name == "nt":
            try:
                subprocess.run(
                    ["taskkill", "/PID", str(pid), "/T", "/F"],
                    capture_output=True,
                    check=False,
                    timeout=15,
                )
            except subprocess.TimeoutExpired:
                pass
        else:

            def _send(sig: int) -> None:
                try:
                    pgid = os.getpgid(pid)
                    if pgid != os.getpgrp():
                        os.killpg(pgid, sig)
                    else:
                        os.kill(pid, sig)
                except Exception:
                    try:
                        os.kill(pid, sig)
                    except Exception:
                        pass

            _send(signal.SIGTERM)
            time.sleep(0.3)
            if pid_alive(pid):
                _send(signal.SIGKILL)
        path = job_path(project_dir, job_id)
        with path_lock(path, timeout=10.0):
            latest = read_json(path)
            if latest.get("status") not in TERMINAL_STATUSES:
                latest["status"] = "cancelled"
                latest["finished_at"] = now_iso()
                write_json_atomic(path, latest)
            job = latest
    removed: list[str] = []
    ws = job.get("workspace")
    project_root = Path(project_dir).resolve()
    if ws and Path(ws).is_dir():
        from .config import workspace_root

        ws_path = Path(ws).resolve()
        ws_root = workspace_root(project_root).resolve()
        if ws_path.is_relative_to(project_root) or ws_path.is_relative_to(ws_root):
            for pattern in ("**/*.part", "**/*.tmp*"):
                for f in ws_path.glob(pattern):
                    if f.is_file():
                        try:
                            f.unlink()
                            removed.append(str(f))
                        except OSError:
                            pass
    job["cleaned_part_files"] = removed
    return job


def wait_job(project_dir: str | Path, job_id: str, timeout: float = 0.0) -> dict[str, Any]:
    deadline = time.monotonic() + timeout if timeout > 0 else None
    interval = 0.1
    while True:
        job = refresh_job(project_dir, job_id)
        if job.get("status") in TERMINAL_STATUSES:
            return job
        if deadline is not None and time.monotonic() >= deadline:
            job["timed_out"] = True
            return job
        time.sleep(interval)
        interval = min(interval * 1.25, 0.5)
