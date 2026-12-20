from __future__ import annotations

import os
import signal
import subprocess
import sys
import time
import uuid
from pathlib import Path
from typing import Any

from .workspace import now_iso, read_json, write_json_atomic

TERMINAL_STATUSES = {"succeeded", "failed", "crashed", "cancelled"}


def jobs_dir(project_dir: str | Path) -> Path:
    path = Path(project_dir) / ".subwork" / "jobs"
    path.mkdir(parents=True, exist_ok=True)
    return path


def job_path(project_dir: str | Path, job_id: str) -> Path:
    return jobs_dir(project_dir) / f"{job_id}.json"


def pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if os.name == "nt":
        try:
            import ctypes

            SYNCHRONIZE = 0x00100000
            PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
            kernel32 = ctypes.windll.kernel32
            handle = kernel32.OpenProcess(
                PROCESS_QUERY_LIMITED_INFORMATION | SYNCHRONIZE, False, int(pid)
            )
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


def refresh_job(project_dir: str | Path, job_id: str) -> dict[str, Any]:
    path = job_path(project_dir, job_id)
    if not path.is_file():
        from ..schema.response import EXIT_USAGE, SubcliError

        raise SubcliError("JOB_NOT_FOUND", f"job not found: {job_id}", exit_code=EXIT_USAGE)
    job = read_json(path)
    if job.get("status") == "running" and not pid_alive(int(job.get("pid", 0))):
        job["status"] = "crashed"
        job["finished_at"] = now_iso()
        job["pid_alive"] = False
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
    root = Path(project_dir).resolve()
    job_id = f"job_{uuid.uuid4().hex[:8]}"
    log_dir = root / ".subwork" / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"{job_id}.log"
    env = os.environ.copy()
    env["SUBCLI_JOB_ID"] = job_id
    env["SUBCLI_PROJECT_ROOT"] = str(root)
    env["PYTHONIOENCODING"] = "utf-8"
    cmd = [sys.executable, "-m", "subcli", *args]
    creationflags = 0
    if os.name == "nt":
        creationflags = subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW
    log_fh = log_path.open("ab")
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
    log_fh.close()
    job = {
        "job_id": job_id,
        "pid": proc.pid,
        "pgid": proc.pid,
        "command": args,
        "description": description,
        "workspace": str(workspace) if workspace else None,
        "status": "running",
        "exit_code": None,
        "started_at": now_iso(),
        "heartbeat_at": now_iso(),
        "finished_at": None,
        "log_path": str(log_path),
        "result": None,
    }
    write_json_atomic(job_path(root, job_id), job)
    return job


def finish_job_from_env(exit_code: int, result: dict[str, Any] | None = None) -> None:
    job_id = os.environ.get("SUBCLI_JOB_ID")
    root = os.environ.get("SUBCLI_PROJECT_ROOT")
    if not job_id or not root:
        return
    path = job_path(root, job_id)
    if not path.is_file():
        return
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
    write_json_atomic(path, job)


def cancel_job(project_dir: str | Path, job_id: str) -> dict[str, Any]:
    job = refresh_job(project_dir, job_id)
    pid = int(job.get("pid", 0) or 0)
    if job.get("status") not in TERMINAL_STATUSES and pid:
        if os.name == "nt":
            subprocess.run(
                ["taskkill", "/PID", str(pid), "/T", "/F"],
                capture_output=True,
                check=False,
            )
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
        job["status"] = "cancelled"
        job["finished_at"] = now_iso()
        path = job_path(project_dir, job_id)
        write_json_atomic(path, job)
    removed: list[str] = []
    ws = job.get("workspace")
    if ws and Path(ws).is_dir():
        for pattern in ("**/*.part", "**/*.tmp*"):
            for f in Path(ws).glob(pattern):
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
    while True:
        job = refresh_job(project_dir, job_id)
        if job.get("status") in TERMINAL_STATUSES:
            return job
        if deadline is not None and time.monotonic() >= deadline:
            job["timed_out"] = True
            return job
        time.sleep(0.1)
