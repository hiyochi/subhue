from __future__ import annotations

import re
import shutil
import time
from pathlib import Path

import typer

from ..core.config import get_secret, load_config, retention_policy
from ..core.config import runs_dir as configured_runs_dir
from ..core.jobs import cancel_job, list_jobs, refresh_job, wait_job
from ..core.workspace import STAGE_ORDER, Workspace, newest_mtime, path_size_bytes
from ..media.ffmpeg import probe_media
from ..schema.response import EXIT_USAGE, SubhueError
from .common import guarded, project_dir

VALID_CLEANUP_LEVELS = ("scratch", "media", "stems", "all")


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
    ws_fx_plan = ws.fx_plan_path
    fx_meta = manifest.get("fx_plan") if isinstance(manifest.get("fx_plan"), dict) else None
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
        "fx_plan": {
            "path": str(ws_fx_plan) if ws_fx_plan.is_file() else (fx_meta.get("path") if fx_meta else None),
            "workspace_path": str(ws_fx_plan),
            "exists": ws_fx_plan.is_file(),
            "last_used": fx_meta,
        },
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
        "storage": ws.storage_breakdown(),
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
    runs_dir = configured_runs_dir(project_dir())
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
    runs_dir = configured_runs_dir(project_dir())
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


def _delete_path(path: Path) -> None:
    if path.is_dir():
        shutil.rmtree(path)
    elif path.is_file() or path.is_symlink():
        path.unlink(missing_ok=True)


def _cleanup_remote_files(ws: Workspace, *, dry_run: bool = False) -> list[dict]:
    remote_path = ws.run_dir / "remote_files.json"
    if not remote_path.is_file():
        return []
    from ..core.workspace import read_json, write_json_atomic

    entries = read_json(remote_path)
    if not isinstance(entries, list):
        return []
    if dry_run:
        return [
            {
                "uri": e.get("uri"),
                "name": e.get("name"),
                "deleted": False,
                "dry_run": True,
            }
            for e in entries
            if isinstance(e, dict)
        ]
    key = get_secret("GEMINI_API_KEY", ws.project_dir)
    if not key:
        return [
            {"uri": e.get("uri"), "deleted": False, "reason": "no GEMINI_API_KEY"}
            for e in entries
            if isinstance(e, dict)
        ]
    import httpx

    remote_removed: list[dict] = []
    remaining: list[dict] = []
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
    return remote_removed


def _impl_cleanup(
    video: str | None,
    work_dir: str | None,
    include_remote: bool = False,
    level: str = "scratch",
    dry_run: bool = False,
    include_previews: bool = False,
) -> dict:
    import time

    t0_cleanup = time.perf_counter()
    chosen_level = str(level or "scratch").strip().lower()
    if chosen_level not in VALID_CLEANUP_LEVELS:
        raise SubhueError(
            "BAD_CLEANUP_LEVEL",
            f"unsupported cleanup level: {chosen_level!r}",
            exit_code=EXIT_USAGE,
            details={"options": list(VALID_CLEANUP_LEVELS)},
        )
    ws = Workspace.find(project_dir(), video_path=video, work_dir=work_dir)
    ws_resolved = ws.run_dir.resolve()
    running_jobs = [
        j
        for j in list_jobs(ws.project_dir)
        if j.get("workspace") and Path(str(j["workspace"])).resolve() == ws_resolved and j.get("status") == "running"
    ]
    if running_jobs:
        raise SubhueError(
            "WORKSPACE_BUSY",
            f"cannot clean workspace with running job(s): {[j['job_id'] for j in running_jobs]}",
            exit_code=EXIT_USAGE,
            hint="wait for or cancel running jobs first",
        )
    if not dry_run and ws.is_locked():
        raise SubhueError(
            "WORKSPACE_BUSY",
            f"workspace is currently locked by another process: {ws.run_dir}",
            exit_code=EXIT_USAGE,
            hint="wait for the active command to finish before running cleanup",
        )

    removed_levels: set[str] = set()
    targets: list[Path] = []
    if chosen_level == "all":
        removed_levels = {"scratch", "media", "stems", "all"}
        targets = [ws.run_dir]
    else:
        removed_levels.add("scratch")
        targets.extend(ws.scratch_targets())
        if chosen_level in {"media", "stems"}:
            removed_levels.add("media")
            targets.extend(ws.media_cache_targets())
        if chosen_level == "stems":
            removed_levels.add("stems")
            stems_dir = ws.run_dir / "stems"
            if stems_dir.exists():
                targets.append(stems_dir)

    if include_previews and ws.project_dir.is_dir():
        video_stem = Path(ws.manifest.get("video", {}).get("name") or "").stem
        if video_stem:
            for ext in ("mp4", "mkv"):
                for pf in sorted(ws.project_dir.glob(f"{video_stem}.preview.*.{ext}")):
                    if pf.is_file():
                        targets.append(pf)

    # Deduplicate while preserving order.
    deduped: list[Path] = []
    seen: set[Path] = set()
    for t in targets:
        resolved = t.resolve()
        if resolved not in seen:
            seen.add(resolved)
            deduped.append(t)

    would_free_bytes = sum(path_size_bytes(t) for t in deduped)
    removed: list[str] = []
    freed_bytes = 0
    remote_removed: list[dict] = []

    if include_remote:
        remote_removed = _cleanup_remote_files(ws, dry_run=dry_run)

    if not dry_run:
        for target in deduped:
            size = path_size_bytes(target)
            if target.exists():
                _delete_path(target)
                removed.append(str(target))
                freed_bytes += size
        if chosen_level != "all":
            ws.prune_empty_chunk_dirs()

    remaining_bytes = 0 if (chosen_level == "all" and not dry_run) else path_size_bytes(ws.run_dir)
    if dry_run:
        remaining_bytes = max(0, path_size_bytes(ws.run_dir) - would_free_bytes)

    preserved = ws.preserved_capabilities(removed_levels)
    minimal_retention: dict[str, str] = {
        "rerun_refine_without_video_decode": "keep chunks/meta/refine_cache.json and .subwork/cache/shots/",
        "realign_without_audio_extract": "keep chunks/media/analysis_16k*.wav or align_16k*.wav",
        "retranslate_or_restyle_only": "keep stage JSONs (05_timed/06_translated) and fx_plan.json",
    }
    if dry_run or chosen_level != "all":
        from .common import record_stage_metric

        record_stage_metric(
            ws,
            "cleanup",
            duration_ms=round((time.perf_counter() - t0_cleanup) * 1000),
            extra={"level": chosen_level, "dry_run": dry_run, "freed_bytes": freed_bytes},
        )
    return {
        "ok": True,
        "workspace": str(ws.run_dir),
        "level": chosen_level,
        "dry_run": dry_run,
        "targets": [str(t) for t in deduped],
        "removed": removed,
        "would_free_bytes": would_free_bytes,
        "freed_bytes": freed_bytes,
        "remaining_bytes": remaining_bytes,
        "preserved_capabilities": preserved,
        "minimal_retention": minimal_retention,
        "remote_removed": remote_removed,
    }


def _impl_gc(
    dry_run: bool = False,
    media_ttl_days: float | None = None,
    stems_ttl_days: float | None = None,
    max_cache_gb: float | None = None,
    include_remote: bool = False,
) -> dict:
    cfg = load_config(project_dir())
    policy = retention_policy(cfg)
    eff_media_ttl = policy["media_ttl_days"] if media_ttl_days is None else max(0.0, float(media_ttl_days))
    eff_stems_ttl = policy["stems_ttl_days"] if stems_ttl_days is None else max(0.0, float(stems_ttl_days))
    eff_max_gb = policy["max_cache_gb"] if max_cache_gb is None else max(0.0, float(max_cache_gb))
    max_cache_bytes = int(eff_max_gb * (1024**3))

    rdir = configured_runs_dir(project_dir(), cfg)
    active_ws = {
        str(Path(j["workspace"]).resolve())
        for j in list_jobs(project_dir())
        if j.get("status") == "running" and j.get("workspace")
    }

    now = time.time()
    media_cutoff = now - eff_media_ttl * 86400.0
    stems_cutoff = now - eff_stems_ttl * 86400.0

    runs: list[Workspace] = []
    if rdir.is_dir():
        for candidate in sorted(rdir.iterdir()):
            if (candidate / "manifest.json").is_file():
                runs.append(Workspace(project_dir(), candidate))

    skipped_active: list[str] = []
    planned: list[tuple[str, Workspace, Path, int, float]] = []
    seen_targets: set[Path] = set()
    kept_media: list[tuple[Workspace, Path, int, float]] = []
    kept_stems: list[tuple[Workspace, Path, int, float]] = []
    remote_removed: list[dict] = []

    for ws in runs:
        if str(ws.run_dir.resolve()) in active_ws or ws.is_locked():
            skipped_active.append(str(ws.run_dir))
            continue

        if policy["auto_clean_scratch"]:
            for t in ws.scratch_targets():
                rt = t.resolve()
                if rt not in seen_targets:
                    seen_targets.add(rt)
                    planned.append(("scratch", ws, t, path_size_bytes(t), newest_mtime(t)))

        for t in ws.media_cache_targets():
            size = path_size_bytes(t)
            mt = newest_mtime(t)
            if eff_media_ttl > 0 and mt < media_cutoff:
                rt = t.resolve()
                if rt not in seen_targets:
                    seen_targets.add(rt)
                    planned.append(("media", ws, t, size, mt))
            elif size > 0:
                kept_media.append((ws, t, size, mt))

        stems_dir = ws.run_dir / "stems"
        if stems_dir.exists():
            size = path_size_bytes(stems_dir)
            mt = newest_mtime(stems_dir)
            if eff_stems_ttl > 0 and mt < stems_cutoff:
                rt = stems_dir.resolve()
                if rt not in seen_targets:
                    seen_targets.add(rt)
                    planned.append(("stems", ws, stems_dir, size, mt))
            elif size > 0:
                kept_stems.append((ws, stems_dir, size, mt))

        if include_remote:
            remote_removed.extend(_cleanup_remote_files(ws, dry_run=dry_run))

    # Phase 4: enforce total L1+L2 cache budget via LRU (evict L1 media first, then L2 stems).
    remaining_cache_bytes = sum(i[2] for i in kept_media) + sum(i[2] for i in kept_stems)
    if max_cache_bytes > 0 and remaining_cache_bytes > max_cache_bytes:
        for tier_name, bucket in (("media_lru", kept_media), ("stems_lru", kept_stems)):
            bucket.sort(key=lambda item: item[3])
            for ws, t, size, mt in bucket:
                if remaining_cache_bytes <= max_cache_bytes:
                    break
                rt = t.resolve()
                if rt in seen_targets:
                    continue
                seen_targets.add(rt)
                planned.append((tier_name, ws, t, size, mt))
                remaining_cache_bytes = max(0, remaining_cache_bytes - size)

    by_tier: dict[str, dict[str, int]] = {}
    would_free_bytes = 0
    freed_bytes = 0
    removed: list[str] = []
    touched_ws: set[Path] = set()

    for tier, ws, target, size, _mt in planned:
        would_free_bytes += size
        bucket = by_tier.setdefault(tier, {"count": 0, "bytes": 0})
        bucket["count"] += 1
        bucket["bytes"] += size
        if not dry_run and target.exists():
            _delete_path(target)
            removed.append(str(target))
            freed_bytes += size
            touched_ws.add(ws.run_dir)

    if not dry_run:
        for ws in runs:
            if ws.run_dir in touched_ws:
                ws.prune_empty_chunk_dirs()

    remaining_total = sum(path_size_bytes(ws.run_dir) for ws in runs)
    if dry_run:
        remaining_total = max(0, remaining_total - would_free_bytes)

    shots_cache_dir = rdir.parent / "cache" / "shots"
    shots_cache_files = list(shots_cache_dir.glob("*.json")) if shots_cache_dir.is_dir() else []
    shots_cache_bytes = sum(path_size_bytes(p) for p in shots_cache_files)
    return {
        "ok": True,
        "runs_dir": str(rdir),
        "dry_run": dry_run,
        "policy": {
            "auto_clean_scratch": policy["auto_clean_scratch"],
            "media_ttl_days": eff_media_ttl,
            "stems_ttl_days": eff_stems_ttl,
            "max_cache_gb": eff_max_gb,
        },
        "runs_scanned": len(runs),
        "skipped_active": skipped_active,
        "targets": [str(item[2]) for item in planned],
        "removed": removed,
        "by_tier": by_tier,
        "shared_cache": {
            "shots_dir": str(shots_cache_dir),
            "shots_files": len(shots_cache_files),
            "shots_bytes": shots_cache_bytes,
        },
        "would_free_bytes": would_free_bytes,
        "freed_bytes": freed_bytes,
        "remaining_cache_bytes": remaining_cache_bytes,
        "remaining_total_bytes": remaining_total,
        "remote_removed": remote_removed,
    }


def probe_cmd(
    video: str | None = typer.Argument(None, help="source video/audio path"),
    video_opt: str | None = typer.Option(None, "--for", help="alias for positional video path"),
    run_name: str | None = typer.Option(None, "--run-name"),
) -> None:
    target = video_opt or video
    if not target:
        return guarded(
            lambda: (_ for _ in ()).throw(SubhueError("USAGE", "video path is required (positional or --for)"))
        )()
    return guarded(_impl_probe)(target, run_name)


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
    level: str = typer.Option("scratch", "--level", help="scratch | media | stems | all"),
    dry_run: bool = typer.Option(False, "--dry-run", help="preview files to delete without removing anything"),
    include_remote: bool = typer.Option(False, "--include-remote"),
    include_previews: bool = typer.Option(
        False, "--include-previews", help="also remove `<video>.preview.*.mp4/mkv` trial-burn files in project dir"
    ),
) -> None:
    return guarded(_impl_cleanup)(video, work_dir, include_remote, level, dry_run, include_previews)


def gc_cmd(
    dry_run: bool = typer.Option(False, "--dry-run", help="preview expired/over-budget caches without deleting"),
    media_ttl_days: float | None = typer.Option(None, "--media-ttl-days", help="override retention.media_ttl_days"),
    stems_ttl_days: float | None = typer.Option(None, "--stems-ttl-days", help="override retention.stems_ttl_days"),
    max_cache_gb: float | None = typer.Option(None, "--max-cache-gb", help="override retention.max_cache_gb"),
    include_remote: bool = typer.Option(False, "--include-remote", help="also delete tracked remote Gemini files"),
) -> None:
    return guarded(_impl_gc)(dry_run, media_ttl_days, stems_ttl_days, max_cache_gb, include_remote)


def _parse_iso_epoch(value: str | None) -> float | None:
    if not value:
        return None
    from datetime import datetime

    try:
        return datetime.fromisoformat(str(value)).timestamp()
    except ValueError:
        return None


def _build_stats_diagnostics(
    *,
    cli_total_ms: int,
    workflow_elapsed_ms: int | None,
    by_stage: dict[str, dict],
    worker_summary: dict,
    cache_summary: dict,
) -> list[dict]:
    diagnostics: list[dict] = []
    if cli_total_ms > 0:
        for stage_name, agg in sorted(by_stage.items(), key=lambda kv: kv[1]["total_ms"], reverse=True):
            share = agg["total_ms"] / cli_total_ms
            if (
                stage_name == "refine-timing"
                and share >= 0.30
                and agg["total_ms"] >= 5000
                and not cache_summary.get("shots_cached")
            ):
                diagnostics.append(
                    {
                        "severity": "warning",
                        "code": "REFINE_SHOTS_BOTTLENECK",
                        "stage": stage_name,
                        "share_pct": round(share * 100, 1),
                        "message": (
                            f"refine-timing accounts for {share * 100:.0f}% of recorded CLI time "
                            f"({agg['total_ms']}ms) and shot cache missed"
                        ),
                        "suggestion": "use `subhue prefetch-shots --async` during transcription or keep default `--shots-fps 10`",
                    }
                )
            if stage_name == "align":
                ml = int(agg.get("model_load_ms") or 0)
                if ml >= 5000 and agg["total_ms"] > 0 and (ml / agg["total_ms"]) >= 0.30:
                    diagnostics.append(
                        {
                            "severity": "warning",
                            "code": "ALIGN_MODEL_LOAD_OVERHEAD",
                            "stage": stage_name,
                            "share_pct": round((ml / agg["total_ms"]) * 100, 1),
                            "message": f"align model loading took {ml}ms ({ml / agg['total_ms'] * 100:.0f}% of align time)",
                            "suggestion": "batch stale segments into one `--only-stale` call or enable `models.worker_keepalive = true`",
                        }
                    )
                if int(agg.get("audio_extract_ms") or 0) >= 3000 and not cache_summary.get("align_audio_reused"):
                    diagnostics.append(
                        {
                            "severity": "info",
                            "code": "ALIGN_AUDIO_REEXTRACTED",
                            "stage": stage_name,
                            "message": f"align spent {int(agg['audio_extract_ms'])}ms extracting 16 kHz audio",
                            "suggestion": "keep analysis_16k*.wav until after alignment so align reuses it",
                        }
                    )
            if stage_name == "transcribe":
                inf_ms = int(agg.get("inference_ms") or 0)
                dur_ms = int(agg.get("total_ms") or 0)
                if inf_ms > 0 and dur_ms > inf_ms:
                    overhead = dur_ms - inf_ms
                    if overhead / dur_ms >= 0.30 and overhead >= 10_000:
                        diagnostics.append(
                            {
                                "severity": "info",
                                "code": "TRANSCRIBE_NON_INFERENCE_OVERHEAD",
                                "stage": stage_name,
                                "share_pct": round((overhead / dur_ms) * 100, 1),
                                "message": (
                                    f"transcribe non-inference overhead is {overhead}ms "
                                    f"({overhead / dur_ms * 100:.0f}% of transcribe time)"
                                ),
                                "suggestion": "check audio extraction, model load, and chunking overhead",
                            }
                        )
    if workflow_elapsed_ms is not None and workflow_elapsed_ms > cli_total_ms:
        gap = workflow_elapsed_ms - cli_total_ms
        if gap >= 60_000 and (cli_total_ms == 0 or gap / workflow_elapsed_ms >= 0.40):
            diagnostics.append(
                {
                    "severity": "info",
                    "code": "HIGH_UNRECORDED_OR_WAIT_TIME",
                    "message": (
                        f"unrecorded commands / agent wait time is {gap}ms "
                        f"({gap / max(workflow_elapsed_ms, 1) * 100:.0f}% of workflow elapsed time)"
                    ),
                    "suggestion": "use `subhue translate export/import` and batch edits to reduce round trips",
                }
            )
    return diagnostics


def _collect_ws_stats(ws: Workspace, *, diagnose: bool = False) -> dict:
    manifest = ws.load_manifest()
    created_ts = _parse_iso_epoch(manifest.get("created_at"))
    updated_ts = _parse_iso_epoch(manifest.get("updated_at"))
    workflow_elapsed_ms = (
        max(0, round((updated_ts - created_ts) * 1000)) if (created_ts is not None and updated_ts is not None) else None
    )
    events = list((manifest.get("metrics") or {}).get("events") or [])
    by_stage: dict[str, dict] = {}
    cli_total_ms = 0
    model_load_total_ms = 0
    inference_total_ms = 0
    audio_extract_total_ms = 0
    worker_total_ms = 0
    peak_vram_mb: float | None = None
    inter_command_gaps_ms: list[dict] = []
    cache_summary: dict[str, object] = {
        "shots_cached": None,
        "shots_cache_scope": None,
        "vad_cached": None,
        "align_audio_reused": None,
    }
    prev_end_ts: float | None = None
    prev_stage: str | None = None
    sum_keys = ("shots_ms", "vad_ms", "refine_ms", "extract_ms", "compose_ms", "telemetry_ms")
    for ev in events:
        stage = str(ev.get("stage") or "unknown")
        dur_ms = int(ev.get("duration_ms") or 0)
        cli_total_ms += dur_ms
        agg = by_stage.setdefault(stage, {"count": 0, "total_ms": 0, "last_ms": 0, "last_rtf": None})
        agg["count"] += 1
        agg["total_ms"] += dur_ms
        agg["last_ms"] = dur_ms
        if ev.get("rtf") is not None:
            agg["last_rtf"] = ev["rtf"]
        extra = ev.get("extra") if isinstance(ev.get("extra"), dict) else {}
        if extra.get("model_load_ms") is not None:
            ml = int(extra["model_load_ms"])
            model_load_total_ms += ml
            agg["model_load_ms"] = int(agg.get("model_load_ms") or 0) + ml
        if extra.get("inference_ms") is not None:
            inf = int(extra["inference_ms"])
            inference_total_ms += inf
            agg["inference_ms"] = int(agg.get("inference_ms") or 0) + inf
        if extra.get("audio_extract_ms") is not None:
            ae = int(extra["audio_extract_ms"])
            audio_extract_total_ms += ae
            agg["audio_extract_ms"] = int(agg.get("audio_extract_ms") or 0) + ae
        if extra.get("worker_ms") is not None:
            wm = int(extra["worker_ms"])
            worker_total_ms += wm
            agg["worker_ms"] = int(agg.get("worker_ms") or 0) + wm
        if extra.get("peak_vram_mb") is not None:
            pv = float(extra["peak_vram_mb"])
            peak_vram_mb = pv if peak_vram_mb is None else max(peak_vram_mb, pv)
            prev_pv = agg.get("peak_vram_mb")
            agg["peak_vram_mb"] = pv if prev_pv is None else max(float(prev_pv), pv)
        for sk in sum_keys:
            if extra.get(sk) is not None:
                agg[sk] = int(agg.get(sk) or 0) + int(extra[sk])
        if extra.get("shots_cached") is not None:
            agg["shots_cached"] = bool(extra["shots_cached"])
            cache_summary["shots_cached"] = bool(extra["shots_cached"])
        if extra.get("shots_cache_scope") is not None:
            agg["shots_cache_scope"] = str(extra["shots_cache_scope"])
            cache_summary["shots_cache_scope"] = str(extra["shots_cache_scope"])
        if extra.get("vad_cached") is not None:
            agg["vad_cached"] = bool(extra["vad_cached"])
            cache_summary["vad_cached"] = bool(extra["vad_cached"])
        if extra.get("audio_reused") is not None:
            agg["audio_reused"] = bool(extra["audio_reused"])
            if stage == "align":
                cache_summary["align_audio_reused"] = bool(extra["audio_reused"])
        ev_end_ts = _parse_iso_epoch(ev.get("ts"))
        if ev_end_ts is not None:
            ev_start_ts = ev_end_ts - dur_ms / 1000.0
            if prev_end_ts is not None and prev_stage is not None:
                gap_ms = max(0, round((ev_start_ts - prev_end_ts) * 1000))
                inter_command_gaps_ms.append({"from": prev_stage, "to": stage, "gap_ms": gap_ms})
            prev_end_ts = ev_end_ts
            prev_stage = stage
    for agg in by_stage.values():
        agg["avg_ms"] = round(agg["total_ms"] / agg["count"]) if agg["count"] else 0
        agg["share_pct"] = round(agg["total_ms"] / cli_total_ms * 100, 1) if cli_total_ms > 0 else 0.0

    patch_dir = ws.run_dir / "patches"
    patch_files = sorted(patch_dir.glob("rev_*.json")) if patch_dir.is_dir() else []
    patch_count = sum(1 for p in patch_files if not p.name.endswith(".before.json"))
    worker_summary = {
        "model_load_ms": model_load_total_ms,
        "inference_ms": inference_total_ms,
        "audio_extract_ms": audio_extract_total_ms,
        "worker_ms": worker_total_ms,
        "peak_vram_mb": peak_vram_mb,
    }
    unrecorded_or_wait_ms = max(0, workflow_elapsed_ms - cli_total_ms) if workflow_elapsed_ms is not None else None
    out = {
        "ok": True,
        "workspace": str(ws.run_dir),
        "video_name": (manifest.get("video") or {}).get("name"),
        "profile": manifest.get("profile"),
        "provider": manifest.get("provider"),
        "media_duration_ms": (manifest.get("media") or {}).get("duration_ms"),
        "revisions": manifest.get("current_revision", 0),
        "patch_count": patch_count,
        "frozen": bool(manifest.get("frozen", False)),
        "created_at": manifest.get("created_at"),
        "updated_at": manifest.get("updated_at"),
        "workflow_elapsed_ms": workflow_elapsed_ms,
        "cli_total_ms": cli_total_ms,
        "unrecorded_or_wait_ms": unrecorded_or_wait_ms,
        "events_recorded": len(events),
        "worker_summary": worker_summary,
        "cache_summary": cache_summary,
        "stages": by_stage,
        "inter_command_gaps_ms": inter_command_gaps_ms,
        "fx_plan": manifest.get("fx_plan"),
        "storage": ws.storage_breakdown(),
    }
    if diagnose:
        out["diagnostics"] = _build_stats_diagnostics(
            cli_total_ms=cli_total_ms,
            workflow_elapsed_ms=workflow_elapsed_ms,
            by_stage=by_stage,
            worker_summary=worker_summary,
            cache_summary=cache_summary,
        )
    return out


def _impl_stats(
    video: str | None = None,
    work_dir: str | None = None,
    diagnose: bool = False,
    all_runs: bool = False,
) -> dict:
    from .common import workspace_required

    if all_runs:
        rdir = configured_runs_dir(project_dir())
        runs: list[dict] = []
        total_cli_ms = 0
        total_media_ms = 0
        total_storage_bytes = 0
        stage_totals: dict[str, int] = {}
        if rdir.is_dir():
            for candidate in sorted(rdir.iterdir()):
                if not (candidate / "manifest.json").is_file():
                    continue
                ws = Workspace(project_dir(), candidate)
                entry = _collect_ws_stats(ws, diagnose=diagnose)
                total_cli_ms += int(entry["cli_total_ms"] or 0)
                total_media_ms += int(entry.get("media_duration_ms") or 0)
                total_storage_bytes += int((entry.get("storage") or {}).get("total_bytes") or 0)
                for sname, sagg in (entry.get("stages") or {}).items():
                    stage_totals[sname] = stage_totals.get(sname, 0) + int(sagg.get("total_ms") or 0)
                runs.append(entry)
        return {
            "ok": True,
            "runs_dir": str(rdir),
            "run_count": len(runs),
            "totals": {
                "cli_total_ms": total_cli_ms,
                "media_duration_ms": total_media_ms,
                "overall_rtf": round(total_cli_ms / total_media_ms, 4) if total_media_ms > 0 else None,
                "storage_bytes": total_storage_bytes,
                "by_stage_ms": stage_totals,
            },
            "runs": runs,
        }

    ws = workspace_required(video, work_dir)
    return _collect_ws_stats(ws, diagnose=diagnose)


def stats_cmd(
    video: str | None = typer.Option(None, "--for"),
    work_dir: str | None = typer.Option(None, "-w"),
    diagnose: bool = typer.Option(False, "--diagnose", help="emit automatic bottleneck diagnostics and hints"),
    all_runs: bool = typer.Option(False, "--all", help="aggregate stats across all runs in .subwork/runs/"),
) -> None:
    return guarded(_impl_stats)(video, work_dir, diagnose, all_runs)


def register(app: typer.Typer) -> None:
    app.command("probe")(probe_cmd)
    app.command("resume-brief")(resume_brief_cmd)
    app.command("stats")(stats_cmd)
    app.command("status")(status_cmd)
    app.command("wait")(wait_cmd)
    app.command("cancel")(cancel_cmd)
    app.command("relink")(relink_cmd)
    app.command("cleanup")(cleanup_cmd)
    app.command("gc")(gc_cmd)
