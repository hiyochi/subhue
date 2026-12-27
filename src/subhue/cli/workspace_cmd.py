from __future__ import annotations

import re
from pathlib import Path

import typer

from ..core.config import get_secret, load_config
from ..core.jobs import cancel_job, list_jobs, refresh_job, wait_job
from ..core.workspace import STAGE_ORDER, Workspace
from ..media.ffmpeg import probe_media
from ..schema.response import SubhueError
from .common import guarded, project_dir


def _suggest_next(ws: Workspace, stages: dict) -> list[str]:
    hints: list[str] = []
    if not ws.has_stage("01_raw") and not ws.has_stage("05_timed"):
        return ["run `subhue transcribe --for <video>` or `subhue import-sub --for <video> --file <sub.srt> --init`"]
    if ws.has_stage("01_raw"):
        if not ws.has_stage("02_proposed") and not ws.has_stage("03_resolved") and not ws.has_stage("05_timed"):
            hints.append("optionally run `subhue reconcile --for <video> --ref <lyrics>`")
        if ws.has_stage("02_proposed") and not ws.has_stage("03_resolved"):
            hints.append(
                'run `subhue view --for <video> --with-ref` then `subhue patch --for <video> --file <patch.json>` (with "mode": "reconcile_resolve")'
            )
        if not ws.has_stage("04_aligned") and not ws.has_stage("05_timed"):
            hints.append("run `subhue align --for <video>`")
        if not ws.has_stage("05_timed"):
            hints.append(
                "run `subhue refine-timing --for <video>` (complete any `reconcile`/`resegment`/split edits first)"
            )
    if ws.has_stage("05_timed") and not ws.has_stage("06_translated"):
        hints.append(
            'run `subhue view --for <video> --compact` then `subhue patch --for <video> --file <patch.json>` (with "mode": "translate_only", "base_revision": <rev>)'
        )
    if ws.has_stage("06_translated") and not ws.has_stage("07_formatted"):
        hints.append("run `subhue format-layout --for <video>`")
    if ws.has_stage("07_formatted"):
        hints.append(
            "run `subhue lint --for <video>`, `subhue preview-frame --for <video>`, then `subhue burn` or `subhue mux`"
        )
    stale = [s for s, info in stages.items() if info.get("stale")]
    if stale:
        hints.insert(0, f"stale stages detected ({', '.join(stale)}); re-run them before export/burn")
    return hints


def _ws_brief(ws: Workspace) -> dict:
    ws.refresh_stale()
    manifest = ws.manifest
    stages = manifest.get("stages", {})
    latest = ws.latest_stage()
    ir = None
    if latest:
        try:
            ir = ws.load_stage(latest)
        except SubhueError:
            ir = None
    jobs = [j for j in list_jobs(ws.project_dir) if j.get("workspace") == str(ws.run_dir)]
    from ..providers.host_agent import host_agent_progress

    latest_info = stages.get(latest, {}) if latest else {}
    translated_count = latest_info.get("translated_count")
    if translated_count is None and ir is not None:
        translated_count = sum(1 for s in ir.segments if any(v.strip() for v in s.translations.values()))
    total_count = latest_info.get("total_count")
    if total_count is None and ir is not None:
        total_count = len(ir.segments)
    stale_stages = [s for s in STAGE_ORDER if stages.get(s, {}).get("stale")]
    missing_inputs: list[str] = []
    if not ws.has_stage("01_raw") and not ws.has_stage("05_timed"):
        missing_inputs.append("transcript (01_raw via transcribe or 05_timed via import-sub --init)")
    running_jobs = [j for j in jobs if j.get("status") == "running"]
    return {
        "workspace": str(ws.run_dir),
        "video": manifest.get("video"),
        "run_name": manifest.get("run_name"),
        "revision": manifest.get("current_revision"),
        "frozen": manifest.get("frozen", False),
        "latest_stage": latest,
        "stale_stages": stale_stages,
        "missing_inputs": missing_inputs,
        "can_retry_safely": not running_jobs,
        "segments": len(ir.segments) if ir else 0,
        "translated_count": translated_count if translated_count is not None else 0,
        "total_count": total_count if total_count is not None else 0,
        "proposals": len(ir.reconcile_proposals) if ir else 0,
        "host_agent": host_agent_progress(ws.run_dir),
        "stages": {
            stage: {
                "exists": stage in stages and ws.has_stage(stage),
                "stale": stages.get(stage, {}).get("stale", False),
                "revision": stages.get(stage, {}).get("revision"),
                "translated_count": stages.get(stage, {}).get("translated_count"),
                "total_count": stages.get(stage, {}).get("total_count"),
            }
            for stage in STAGE_ORDER
        },
        "jobs": [{"job_id": j["job_id"], "status": j["status"], "description": j.get("description")} for j in jobs],
        "reconcile_summary": manifest.get("reconcile_summary"),
        "next": _suggest_next(ws, stages),
    }


def _impl_probe(video: str, run_name: str | None = None) -> dict:
    cfg = load_config(project_dir())
    media = probe_media(video, cfg)
    ws = Workspace.create(project_dir(), video, run_name=run_name)
    ws.load_manifest()
    fingerprint = ws.manifest["video"]["fingerprint"]
    media["fingerprint"] = fingerprint
    media["video_path"] = str(Path(video).expanduser().resolve())
    ws.set_media(media)
    ws.refresh_stale()
    return {
        "ok": True,
        "workspace": str(ws.run_dir),
        "video": ws.manifest["video"],
        "media": media,
        "warnings": (
            ["HDR detected; choose --hdr-tonemap or --preserve-hdr when burning"] if media.get("is_hdr") else []
        )
        + (["VFR detected; passthrough fps mode will be used"] if media.get("is_vfr") else [])
        + (["audio-only source; burn requires --cover"] if not media.get("has_video") else []),
    }


def _impl_resume_brief(video: str | None = None, work_dir: str | None = None) -> dict:
    if video or work_dir:
        ws = Workspace.find(project_dir(), video_path=video, work_dir=work_dir)
        return {"ok": True, **_ws_brief(ws)}
    runs_dir = project_dir() / ".subwork" / "runs"
    entries = []
    if runs_dir.is_dir():
        for candidate in sorted(runs_dir.iterdir()):
            if (candidate / "manifest.json").is_file():
                ws = Workspace(project_dir(), candidate)
                try:
                    entries.append(_ws_brief(ws))
                except Exception:
                    continue
    active_jobs = list_jobs(project_dir())
    return {
        "ok": True,
        "workspaces": entries,
        "jobs": [
            {
                "job_id": j["job_id"],
                "status": j["status"],
                "workspace": j.get("workspace"),
                "description": j.get("description"),
            }
            for j in active_jobs
        ],
        "count": len(entries),
    }


def _impl_status(job: str | None = None) -> dict:
    if job:
        return {"ok": True, "job": refresh_job(project_dir(), job)}
    jobs = list_jobs(project_dir())
    runs_dir = project_dir() / ".subwork" / "runs"
    workspaces = []
    if runs_dir.is_dir():
        for candidate in sorted(runs_dir.iterdir()):
            if (candidate / "manifest.json").is_file():
                ws = Workspace(project_dir(), candidate)
                ws.refresh_stale()
                workspaces.append(
                    {
                        "workspace": str(candidate),
                        "video": ws.manifest.get("video", {}).get("name"),
                        "latest_stage": ws.latest_stage(),
                        "stale": [s for s, i in ws.manifest.get("stages", {}).items() if i.get("stale")],
                    }
                )
    return {"ok": True, "jobs": jobs, "workspaces": workspaces}


def _impl_wait(job: str | None = None, timeout: float = 0.0, check: bool = False) -> dict:
    from ..schema.response import EXIT_USAGE

    jobs = list_jobs(project_dir())
    if job is None:
        running = [j for j in jobs if j.get("status") == "running"]
        if not running:
            return {"ok": True, "job": None, "job_ok": True, "message": "no running jobs"}
        job = running[-1]["job_id"]
    result = wait_job(project_dir(), job, timeout=timeout)
    status = result.get("status")
    job_exit = result.get("exit_code")
    job_ok = status == "succeeded" and not result.get("timed_out")
    if check:
        if result.get("timed_out"):
            raise SubhueError(
                "JOB_TIMEOUT",
                f"job {job} did not finish within {timeout}s",
                exit_code=EXIT_USAGE,
                hint=f"check status with `subhue status --job {job}` before retrying",
                details={"job": result},
            )
        if status != "succeeded":
            code = int(job_exit) if isinstance(job_exit, int) and job_exit > 0 else EXIT_USAGE
            raise SubhueError(
                "JOB_FAILED",
                f"job {job} finished with status {status}",
                exit_code=code,
                details={"job": result},
            )
    return {
        "ok": True,
        "job_ok": job_ok,
        "job_status": status,
        "job_exit_code": job_exit,
        "job": result,
    }


def _impl_cancel(job: str) -> dict:
    return {
        "ok": True,
        "job": cancel_job(
            project_dir(),
            job,
        ),
    }


def _impl_relink(work_dir: str, video: str, force: bool = False) -> dict:
    from ..core.workspace import file_fingerprint, now_iso

    ws = Workspace.find(project_dir(), work_dir=work_dir)
    new_path = Path(video).expanduser().resolve()
    if not new_path.is_file():
        raise SubhueError("MEDIA_NOT_FOUND", f"media file not found: {new_path}")
    old_video = ws.manifest.get("video") or {}
    old_fp = old_video.get("fingerprint")
    new_fp = file_fingerprint(new_path)
    if old_fp and new_fp != old_fp and not force:
        raise SubhueError(
            "FINGERPRINT_MISMATCH",
            f"new file fingerprint ({new_fp}) does not match workspace ({old_fp})",
            hint="verify this is the same source media, or pass --force to relink anyway",
            details={"expected_fingerprint": old_fp, "actual_fingerprint": new_fp, "path": str(new_path)},
        )
    old_path = old_video.get("path")
    with ws.lock():
        ws.load_manifest()
        vinfo = ws.manifest.setdefault("video", {})
        vinfo["path"] = str(new_path)
        vinfo["name"] = new_path.name
        vinfo["fingerprint"] = new_fp
        if isinstance(ws.manifest.get("media"), dict):
            ws.manifest["media"]["video_path"] = str(new_path)
            ws.manifest["media"]["fingerprint"] = new_fp
        ws.manifest["updated_at"] = now_iso()
        ws.save_manifest()
    return {
        "ok": True,
        "workspace": str(ws.run_dir),
        "old_path": old_path,
        "new_path": str(new_path),
        "fingerprint": new_fp,
        "fingerprint_matched": (old_fp == new_fp) if old_fp else None,
        "forced": bool(force and old_fp and new_fp != old_fp),
    }


def _impl_cleanup(video: str | None, work_dir: str | None, include_remote: bool = False) -> dict:
    ws = Workspace.find(project_dir(), video_path=video, work_dir=work_dir)
    removed: list[str] = []
    for sub in ("burn_stage", "burn_stage_preview", "chunks"):
        target = ws.run_dir / sub
        if target.is_dir():
            import shutil

            shutil.rmtree(target)
            removed.append(str(target))
    removed.extend(ws.cleanup_part_files())
    remote_removed: list = []
    if include_remote:
        remote_path = ws.run_dir / "remote_files.json"
        if remote_path.is_file():
            from ..core.workspace import read_json, write_json_atomic

            entries = read_json(remote_path)
            if not isinstance(entries, list):
                entries = []
            key = get_secret("GEMINI_API_KEY", ws.project_dir)
            remaining: list = []
            if key:
                import httpx

                for entry in entries:
                    if not isinstance(entry, dict):
                        continue
                    uri = entry.get("uri")
                    target_name = entry.get("name")
                    m = re.search(r"(files/[A-Za-z0-9_-]+)", str(target_name or uri or ""))
                    if not m:
                        remaining.append(entry)
                        remote_removed.append({"uri": uri, "deleted": False, "reason": "unrecognized resource name"})
                        continue
                    try:
                        resp = httpx.delete(
                            f"https://generativelanguage.googleapis.com/v1beta/{m.group(1)}",
                            headers={"x-goog-api-key": key},
                            timeout=30.0,
                        )
                        ok = resp.status_code < 400 or resp.status_code == 404
                        remote_removed.append({"uri": uri, "name": m.group(1), "deleted": ok})
                        if not ok:
                            remaining.append(entry)
                    except Exception:
                        remote_removed.append({"uri": uri, "name": m.group(1), "deleted": False})
                        remaining.append(entry)
                write_json_atomic(remote_path, remaining)
            else:
                remote_removed = [
                    {"uri": e.get("uri"), "deleted": False, "reason": "no GEMINI_API_KEY"}
                    for e in entries
                    if isinstance(e, dict)
                ]
    return {
        "ok": True,
        "workspace": str(ws.run_dir),
        "removed": removed,
        "remote_removed": remote_removed,
    }


def probe_cmd(
    video: str = typer.Argument(..., help="source video/audio path"),
    run_name: str | None = typer.Option(None, "--run-name"),
) -> None:
    return guarded(_impl_probe)(video, run_name)


def resume_brief_cmd(
    video: str | None = typer.Option(None, "--for"),
    work_dir: str | None = typer.Option(None, "-w"),
) -> None:
    return guarded(_impl_resume_brief)(video, work_dir)


def status_cmd(job: str | None = typer.Option(None, "--job")) -> None:
    return guarded(_impl_status)(job)


def wait_cmd(
    job: str | None = typer.Option(None, "--job"),
    timeout: float = typer.Option(0.0, "--timeout", help="seconds; 0 waits forever"),
    check: bool = typer.Option(
        False, "--check", help="exit non-zero if job fails, crashes, is cancelled, or times out"
    ),
) -> None:
    return guarded(_impl_wait)(job, timeout, check)


def cancel_cmd(job: str = typer.Argument(...)) -> None:
    return guarded(_impl_cancel)(job)


def relink_cmd(
    work_dir: str = typer.Option(..., "-w", "--work-dir", help="workspace directory (.subwork/runs/...)"),
    video: str = typer.Option(..., "--video", help="new path to the source media file"),
    force: bool = typer.Option(False, "--force", help="allow relinking even when content fingerprint differs"),
) -> None:
    return guarded(_impl_relink)(work_dir, video, force)


def cleanup_cmd(
    video: str | None = typer.Option(None, "--for"),
    work_dir: str | None = typer.Option(None, "-w"),
    include_remote: bool = typer.Option(False, "--include-remote"),
) -> None:
    return guarded(_impl_cleanup)(video, work_dir, include_remote)


def register(app: typer.Typer) -> None:
    app.command("probe")(probe_cmd)
    app.command("resume-brief")(resume_brief_cmd)
    app.command("status")(status_cmd)
    app.command("wait")(wait_cmd)
    app.command("cancel")(cancel_cmd)
    app.command("relink")(relink_cmd)
    app.command("cleanup")(cleanup_cmd)
