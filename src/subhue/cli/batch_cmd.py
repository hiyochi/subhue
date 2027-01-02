from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path
from typing import Annotated, Any

import typer
from filelock import FileLock, Timeout

from ..core.config import configured_display_mode, load_config
from ..core.workspace import Workspace, now_iso, read_json, write_json_atomic
from ..schema.response import EXIT_POLICY, EXIT_USAGE, SubhueError
from . import align_cmd, io_cmd, pipeline_cmd, pipeline_stages, plan_cmd
from .common import guarded, project_dir, start_background

VALID_BATCH_ACTIONS = {"mux", "burn", "export_only", "none"}
COMPLETED_STATUSES = {"ready", "needs_review", "draft", "skipped"}


def _default_batch_state_path(
    ws_root: Path,
    *,
    manifest: str | None,
    videos: list[str] | None,
) -> Path:
    key_obj: dict[str, Any] = {}
    if manifest:
        key_obj["manifest"] = os.path.normcase(str(Path(manifest).expanduser().resolve()))
    if videos:
        key_obj["videos"] = sorted({os.path.normcase(str(Path(v).expanduser().resolve())) for v in videos})
    digest = hashlib.sha256(
        json.dumps(key_obj, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()[:12]
    return ws_root / "batches" / f"batch_{digest}.json"


def _load_manifest(manifest_path: str) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    path = Path(manifest_path).expanduser()
    if not path.is_file():
        raise SubhueError("BATCH_MANIFEST_NOT_FOUND", f"batch manifest not found: {path}", exit_code=EXIT_USAGE)
    try:
        raw = read_json(path)
    except Exception as exc:
        raise SubhueError(
            "BATCH_MANIFEST_INVALID", f"failed to parse batch manifest: {exc}", exit_code=EXIT_USAGE
        ) from exc
    if isinstance(raw, list):
        defaults: dict[str, Any] = {}
        jobs = raw
    elif isinstance(raw, dict) and isinstance(raw.get("jobs"), list):
        defaults = raw.get("defaults") if isinstance(raw.get("defaults"), dict) else {}
        jobs = raw["jobs"]
    else:
        raise SubhueError(
            "BATCH_MANIFEST_INVALID",
            "batch manifest must be a JSON array or an object with a `jobs` list",
            exit_code=EXIT_USAGE,
        )
    normalized: list[dict[str, Any]] = []
    for idx, item in enumerate(jobs):
        if isinstance(item, str):
            normalized.append({"video": item})
        elif isinstance(item, dict) and item.get("video"):
            normalized.append(dict(item))
        else:
            raise SubhueError(
                "BATCH_MANIFEST_INVALID",
                f"job entry #{idx} must be a path string or an object with `video`",
                exit_code=EXIT_USAGE,
            )
    return defaults, normalized


def _job_key(job: dict[str, Any], index: int) -> str:
    explicit = str(job.get("id") or "").strip()
    if explicit:
        return explicit
    return f"{index:03d}:{Path(str(job['video'])).name}"


def _load_state(path: Path) -> dict[str, dict[str, Any]]:
    if not path.is_file():
        return {}
    try:
        data = read_json(path)
    except Exception:
        return {}
    jobs = data.get("jobs") if isinstance(data, dict) else None
    if not isinstance(jobs, list):
        return {}
    out: dict[str, dict[str, Any]] = {}
    for entry in jobs:
        if isinstance(entry, dict) and entry.get("id"):
            out[str(entry["id"])] = entry
    return out


def _summarize(results: list[dict[str, Any]]) -> dict[str, int]:
    counts = {"total": len(results), "ready": 0, "needs_review": 0, "draft": 0, "blocked": 0, "skipped": 0}
    for entry in results:
        status = str(entry.get("status") or "blocked")
        if status in counts:
            counts[status] += 1
        else:
            counts["blocked"] += 1
    return counts


def _collect_decisions(work_dir: str | None, video: str) -> list[dict[str, Any]]:
    try:
        ws = Workspace.find(project_dir(), video_path=video, work_dir=work_dir)
        decs = ws.load_manifest().get("decisions")
        return decs if isinstance(decs, list) else []
    except Exception:
        return []


def _impl_batch(
    videos: list[str] | None = None,
    manifest: str | None = None,
    profile_arg: str | None = None,
    offline: bool = False,
    display_mode: str | None = None,
    fx_plan: str | None = None,
    action: str | None = None,
    aligner: str | None = None,
    language: str | None = None,
    degrade: bool = False,
    check_only: bool = False,
    resume: bool = False,
    continue_on_error: bool = True,
    state: str | None = None,
    async_: bool = False,
) -> dict[str, Any]:
    if not videos and not manifest:
        raise SubhueError(
            "BATCH_INPUT_REQUIRED",
            "provide one or more video paths or --manifest <jobs.json>",
            exit_code=EXIT_USAGE,
        )
    if action is not None and action not in VALID_BATCH_ACTIONS:
        raise SubhueError(
            "BAD_BATCH_ACTION",
            f"unsupported batch action: {action!r}",
            exit_code=EXIT_USAGE,
            details={"options": sorted(VALID_BATCH_ACTIONS)},
        )
    if async_:
        argv = ["batch"]
        if videos:
            argv.extend(videos)
        if manifest:
            argv.extend(["--manifest", manifest])
        if profile_arg:
            argv.extend(["--profile", profile_arg])
        if offline:
            argv.append("--offline")
        if display_mode:
            argv.extend(["--display-mode", display_mode])
        if fx_plan:
            argv.extend(["--fx-plan", fx_plan])
        if action:
            argv.extend(["--action", action])
        if aligner:
            argv.extend(["--aligner", aligner])
        if language:
            argv.extend(["--language", language])
        if degrade:
            argv.append("--degrade")
        if check_only:
            argv.append("--check-only")
        if resume:
            argv.append("--resume")
        if not continue_on_error:
            argv.append("--fail-fast")
        if state:
            argv.extend(["--state", state])
        return start_background(argv, description="batch subtitle queue")

    cfg = load_config(project_dir())
    defaults: dict[str, Any] = {}
    jobs: list[dict[str, Any]] = []
    if manifest:
        defaults, m_jobs = _load_manifest(manifest)
        jobs.extend(m_jobs)
    for v in videos or []:
        jobs.append({"video": v})

    from ..core.cache import path_lock
    from ..core.config import workspace_root

    ws_root = workspace_root(project_dir(), cfg)
    state_path = (
        Path(state).expanduser() if state else _default_batch_state_path(ws_root, manifest=manifest, videos=videos)
    )
    state_path.parent.mkdir(parents=True, exist_ok=True)
    run_lock = FileLock(str(state_path.with_name(f".{state_path.name}.run.lock")), timeout=0.0)
    try:
        run_lock.acquire(timeout=0.0)
    except Timeout as exc:
        raise SubhueError(
            "BATCH_BUSY",
            f"another batch process is already running with state file: {state_path}",
            exit_code=EXIT_USAGE,
            hint="wait for the active batch run to finish or pass a different --state path",
            details={"state_file": str(state_path)},
        ) from exc

    try:
        if resume:
            resume_source = state_path
            if not state and not state_path.is_file():
                legacy_path = ws_root / "batch_report.json"
                if legacy_path.is_file():
                    resume_source = legacy_path
            prior = _load_state(resume_source)
        else:
            prior = {}
        default_action = str((cfg.get("burn") or {}).get("output_action") or "mux").strip().lower()
        if default_action not in VALID_BATCH_ACTIONS:
            default_action = "mux"

        results: list[dict[str, Any]] = []
        started_at = now_iso()

        def _persist_state() -> None:
            with path_lock(state_path, timeout=15.0):
                write_json_atomic(
                    state_path,
                    {
                        "started_at": started_at,
                        "updated_at": now_iso(),
                        "check_only": check_only,
                        "summary": _summarize(results),
                        "jobs": results,
                    },
                )

        prev_env = os.environ.get("SUBHUE_NON_INTERACTIVE")
        os.environ["SUBHUE_NON_INTERACTIVE"] = "1"
        try:
            for idx, job in enumerate(jobs):
                job_id = _job_key(job, idx)
                video = str(job["video"])
                if job.get("skip"):
                    results.append(
                        {"id": job_id, "video": video, "status": "skipped", "reason": "marked skip in manifest"}
                    )
                    continue
                if resume and job_id in prior and str(prior[job_id].get("status")) in COMPLETED_STATUSES:
                    resumed = dict(prior[job_id])
                    resumed["resumed"] = True
                    results.append(resumed)
                    continue

                eff_profile = str(job.get("profile") or profile_arg or defaults.get("profile") or "auto")
                eff_tier = job.get("tier") or defaults.get("tier")
                eff_provider = job.get("provider") or defaults.get("provider")
                eff_model = job.get("model") or defaults.get("model")
                eff_no_host_audio = bool(
                    job.get("no_host_audio") if "no_host_audio" in job else defaults.get("no_host_audio", False)
                )
                eff_decided_by = job.get("decided_by") or defaults.get("decided_by")
                eff_decision_reason = job.get("decision_reason") or defaults.get("decision_reason")
                eff_offline = bool(
                    job.get("offline") if "offline" in job else (offline or defaults.get("offline", False))
                )
                eff_display_mode = (
                    job.get("display_mode")
                    or display_mode
                    or defaults.get("display_mode")
                    or configured_display_mode(cfg)
                )
                eff_fx_plan = job.get("fx_plan") or fx_plan or defaults.get("fx_plan")
                eff_aligner = str(job.get("aligner") or aligner or defaults.get("aligner") or "auto")
                eff_language = job.get("language") or language or defaults.get("language")
                eff_ref = job.get("ref") or defaults.get("ref")
                eff_ref_format = str(job.get("ref_format") or defaults.get("ref_format") or "inline")
                eff_degrade = bool(
                    job.get("degrade") if "degrade" in job else (degrade or defaults.get("degrade", False))
                )
                eff_action = (
                    str(action or job.get("action") or defaults.get("action") or default_action).strip().lower()
                )
                eff_format = str(job.get("format") or defaults.get("format") or "ass")
                eff_quality = job.get("quality") or defaults.get("quality")
                eff_keyterms = job.get("keyterms") or defaults.get("keyterms")
                eff_out = job.get("out")
                work_dir = job.get("work_dir")

                t0 = time.monotonic()
                entry: dict[str, Any] = {
                    "id": job_id,
                    "video": video,
                    "profile": eff_profile,
                    "display_mode": eff_display_mode,
                    "action": eff_action,
                }
                try:
                    if eff_action not in VALID_BATCH_ACTIONS:
                        raise SubhueError(
                            "BAD_BATCH_ACTION",
                            f"unsupported batch action: {eff_action!r}",
                            exit_code=EXIT_USAGE,
                            details={"options": sorted(VALID_BATCH_ACTIONS)},
                        )
                    plan_res = plan_cmd._impl_plan(
                        video=video,
                        work_dir=work_dir,
                        profile_arg=eff_profile,
                        provider=eff_provider,
                        model=eff_model,
                        offline=eff_offline,
                        display_mode=eff_display_mode,
                        fx_plan=eff_fx_plan,
                        check=True,
                        non_interactive=True,
                        no_host_audio=eff_no_host_audio,
                        tier=eff_tier,
                        language=eff_language,
                    )
                    entry["tier"] = plan_res.get("tier")
                    entry["provider"] = plan_res["provider"]
                    entry["display_mode"] = plan_res["display_mode"]
                    if check_only:
                        entry["status"] = "ready"
                        entry["check_only"] = True
                        entry["duration_s"] = round(time.monotonic() - t0, 3)
                        results.append(entry)
                        continue

                    skip_transcribe = False
                    if resume:
                        try:
                            existing_ws = Workspace.find(project_dir(), video_path=video, work_dir=work_dir)
                            skip_transcribe = existing_ws.has_stage("01_raw")
                            work_dir = str(existing_ws.run_dir)
                        except SubhueError:
                            skip_transcribe = False

                    if not skip_transcribe:
                        tr_res = pipeline_cmd._impl_transcribe(
                            video=video,
                            work_dir=work_dir,
                            profile_arg=eff_profile,
                            provider=eff_provider,
                            model=eff_model,
                            language=eff_language,
                            offline=eff_offline,
                            ref=eff_ref,
                            ref_format=eff_ref_format,
                            keyterms=eff_keyterms,
                            no_host_audio=eff_no_host_audio,
                            tier=eff_tier,
                            decided_by=eff_decided_by,
                            decision_reason=eff_decision_reason,
                        )
                        work_dir = tr_res["workspace"]
                        entry["workspace"] = work_dir
                        entry["segments"] = tr_res["segments"]
                    else:
                        entry["workspace"] = work_dir
                        entry["transcribe_skipped"] = True

                    align_cmd._impl_align(
                        video=video,
                        work_dir=work_dir,
                        aligner=eff_aligner,
                        degrade=eff_degrade,
                    )
                    pipeline_stages.impl_refine_timing(video, work_dir)
                    pipeline_stages.impl_format_layout(video, work_dir, fx_plan=eff_fx_plan)

                    artifact_path: str | None = None
                    if eff_action == "export_only":
                        exp_res = io_cmd._impl_export(
                            video,
                            work_dir,
                            format=eff_format,
                            fx_plan=eff_fx_plan,
                            out=eff_out,
                            display_mode=eff_display_mode,
                        )
                        files = exp_res.get("files") or {}
                        artifact_path = next(iter(files.values()), None)
                    elif eff_action == "mux":
                        mux_res = io_cmd._impl_mux(
                            video,
                            work_dir,
                            fx_plan=eff_fx_plan,
                            out=eff_out,
                            display_mode=eff_display_mode,
                        )
                        artifact_path = mux_res.get("output")
                    elif eff_action == "burn":
                        burn_res = io_cmd._impl_burn(
                            video,
                            work_dir,
                            fx_plan=eff_fx_plan,
                            quality=eff_quality,
                            out=eff_out,
                            display_mode=eff_display_mode,
                        )
                        artifact_path = burn_res.get("output")

                    verify_res = plan_cmd._impl_verify(
                        video=video,
                        work_dir=work_dir,
                        file=artifact_path,
                        fx_plan=eff_fx_plan,
                        display_mode=eff_display_mode,
                        strict=False,
                    )
                    entry["status"] = verify_res["delivery_status"]
                    entry["artifact"] = artifact_path
                    entry["blockers"] = verify_res["blockers"]
                    entry["review_item_count"] = len(verify_res["review_items"])
                    entry["auto_decisions"] = _collect_decisions(work_dir, video)
                except SubhueError as exc:
                    entry["status"] = "blocked"
                    entry["error"] = {
                        "code": exc.error_code,
                        "message": exc.message,
                        "hint": exc.hint,
                    }
                    if exc.error_code == "UNATTENDED_GATE_BLOCKED":
                        entry["blockers"] = exc.details.get("blockers") or []
                    entry["auto_decisions"] = _collect_decisions(work_dir, video)
                    entry["duration_s"] = round(time.monotonic() - t0, 3)
                    results.append(entry)
                    _persist_state()
                    if not continue_on_error:
                        break
                    continue
                except Exception as exc:
                    entry["status"] = "blocked"
                    entry["error"] = {"code": "INTERNAL_ERROR", "message": f"{type(exc).__name__}: {exc}"}
                    entry["duration_s"] = round(time.monotonic() - t0, 3)
                    results.append(entry)
                    _persist_state()
                    if not continue_on_error:
                        break
                    continue

                entry["duration_s"] = round(time.monotonic() - t0, 3)
                results.append(entry)
                _persist_state()
        finally:
            if prev_env is None:
                os.environ.pop("SUBHUE_NON_INTERACTIVE", None)
            else:
                os.environ["SUBHUE_NON_INTERACTIVE"] = prev_env

        summary = _summarize(results)
        payload: dict[str, Any] = {
            "ok": summary["blocked"] == 0,
            "started_at": started_at,
            "finished_at": now_iso(),
            "check_only": check_only,
            "state_file": str(state_path),
            "summary": summary,
            "jobs": results,
        }
        with path_lock(state_path, timeout=15.0):
            write_json_atomic(state_path, payload)
        if summary["blocked"] > 0:
            raise SubhueError(
                "BATCH_PARTIAL_FAILURE",
                f"batch finished with {summary['blocked']}/{summary['total']} blocked job(s)",
                exit_code=EXIT_POLICY,
                hint=f"inspect {state_path} and fix blockers before re-running with --resume",
                details=payload,
            )
        return payload
    finally:
        run_lock.release()


def batch_cmd(
    videos: Annotated[list[str] | None, typer.Argument(help="video paths to process in unattended mode")] = None,
    manifest: str | None = typer.Option(None, "--manifest", help="JSON manifest file describing batch jobs"),
    profile_arg: str | None = typer.Option(None, "--profile", help="default scene profile"),
    offline: bool = typer.Option(False, "--offline", help="force local providers"),
    display_mode: str | None = typer.Option(None, "--display-mode", help="bilingual | original_only | translated_only"),
    fx_plan: str | None = typer.Option(None, "--fx-plan", help="shared fx_plan.json path"),
    action: str | None = typer.Option(None, "--action", help="delivery action: mux | burn | export_only | none"),
    aligner: str | None = typer.Option(None, "--aligner", help="default aligner"),
    language: str | None = typer.Option(None, "--language", help="default source language hint"),
    degrade: bool = typer.Option(False, "--degrade", help="allow linear interpolation fallback in align"),
    check_only: bool = typer.Option(False, "--check-only", help="run `plan --check` preflight only"),
    resume: bool = typer.Option(False, "--resume", help="skip completed jobs recorded in state file"),
    continue_on_error: bool = typer.Option(
        True, "--continue-on-error/--fail-fast", help="isolate per-job failures or abort on first failure"
    ),
    state: str | None = typer.Option(
        None, "--state", help="path to batch state/report JSON (default: .subwork/batches/batch_<hash>.json)"
    ),
    async_: bool = typer.Option(False, "--async", help="run batch queue in the background"),
) -> None:
    return guarded(_impl_batch)(
        videos,
        manifest,
        profile_arg,
        offline,
        display_mode,
        fx_plan,
        action,
        aligner,
        language,
        degrade,
        check_only,
        resume,
        continue_on_error,
        state,
        async_,
    )


def register(app: typer.Typer) -> None:
    app.command("batch")(batch_cmd)
