from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import typer

from ..core.config import (
    CLOUD_PROVIDERS,
    load_config,
    resolve_align_mode,
    resolve_vocal_sep_stage,
)
from ..core.workspace import Workspace
from ..media.ffmpeg import probe_media, run_binary
from ..postprocess.linter import compute_translation_coverage, lint_ir
from ..schema.response import SubhueError
from .common import (
    guarded,
    load_fx_plan,
    load_latest,
    project_dir,
    stale_summary,
    workspace_required,
)
from .io_cmd import _probe_streams_summary
from .pipeline_cmd import _resolve_profile_cfg

PROVIDER_TIERS: dict[str, str] = {
    "gemini": "stable",
    "host_agent": "stable",
    "qwen3-asr": "stable",
    "faster-whisper": "stable",
    "whisper": "stable",
    "funasr": "beta",
    "funasr-nano": "beta",
    "cohere-asr": "beta",
    "cohere": "beta",
    "cohere-transcribe": "beta",
    "deepgram": "beta",
    "assemblyai": "beta",
    "moss": "experimental",
    "moss-local": "experimental",
    "kanaria": "experimental",
    "haas-ja": "experimental",
}

PROVIDER_RECIPIENTS: dict[str, str] = {
    "gemini": "Google Gemini API (cloud upload)",
    "deepgram": "Deepgram API (cloud upload)",
    "assemblyai": "AssemblyAI API (cloud upload)",
    "moss": "MOSS API (cloud upload)",
    "host_agent": "Host Agent (local session / model provider)",
}


def _impl_plan(
    video: str | None = None,
    work_dir: str | None = None,
    profile_arg: str = "auto",
    provider: str | None = None,
    model: str | None = None,
    offline: bool = False,
    display_mode: str | None = None,
    fx_plan: str | None = None,
) -> dict[str, Any]:
    cfg = load_config(project_dir())
    plan = load_fx_plan(fx_plan, display_mode=display_mode)
    profile_name, profile, skipped = _resolve_profile_cfg(cfg, profile_arg, provider, model, offline=offline)
    chosen = str(profile.get("provider") or "")
    allow_cloud = bool(cfg.get("policies", {}).get("allow_cloud_upload", True))
    is_cloud = chosen in CLOUD_PROVIDERS
    will_upload = is_cloud or chosen == "host_agent"
    recipient = PROVIDER_RECIPIENTS.get(chosen, "local (no media upload)")
    sep_stage = resolve_vocal_sep_stage(profile, chosen)
    align_mode = resolve_align_mode(profile, chosen)
    aligner = str(profile.get("aligner") or cfg.get("defaults", {}).get("aligner") or "auto")

    media_summary: dict[str, Any] | None = None
    existing_sub_tracks = 0
    if video or work_dir:
        target_path: Path | None = None
        if work_dir:
            ws = Workspace.find(project_dir(), work_dir=work_dir)
            raw_v = (ws.manifest.get("video") or {}).get("path")
            target_path = Path(raw_v) if raw_v else None
        elif video:
            p = Path(video).expanduser()
            if p.is_file():
                target_path = p
        if target_path is not None and target_path.is_file():
            try:
                media = probe_media(target_path, cfg)
                streams = _probe_streams_summary(target_path, cfg)
                existing_sub_tracks = sum(1 for s in streams if s.get("codec_type") == "subtitle")
                media_summary = {
                    "path": str(target_path.resolve()),
                    "duration_ms": media.get("duration_ms"),
                    "has_video": media.get("has_video"),
                    "display_width": media.get("display_width"),
                    "display_height": media.get("display_height"),
                    "aspect_profile": media.get("aspect_profile"),
                    "is_hdr": media.get("is_hdr"),
                    "is_vfr": media.get("is_vfr"),
                    "audio_channels": media.get("audio_channels"),
                    "audio_codec": media.get("audio_codec"),
                    "existing_subtitle_streams": existing_sub_tracks,
                }
            except SubhueError:
                media_summary = {"path": str(target_path.resolve()), "probe_unavailable": True}

    licenses: list[dict[str, str]] = []
    if aligner == "ctc" or (aligner == "auto" and profile_name in {"live_concert", "studio_mv"}):
        licenses.append(
            {
                "component": "MMS_FA (ctc aligner default weights)",
                "license": "CC BY-NC 4.0",
                "note": "verify non-commercial restrictions before commercial delivery",
            }
        )

    policies = cfg.get("policies", {})
    auth_notes: list[dict[str, Any]] = []
    if is_cloud:
        auth_notes.append(
            {
                "kind": "cloud_upload",
                "required": True,
                "message": f"media will be uploaded to {recipient}",
            }
        )
    if chosen == "host_agent":
        auth_notes.append(
            {
                "kind": "host_agent_protocol",
                "required": True,
                "message": "host_agent requires the 3-step subcommands: prepare, ingest, assemble",
            }
        )
    duration_min = (media_summary.get("duration_ms") or 0) / 60_000.0 if media_summary else 0.0
    if is_cloud and duration_min > float(policies.get("confirm_cloud_over_minutes", 10)):
        auth_notes.append(
            {
                "kind": "duration_threshold",
                "advisory_only": True,
                "message": f"source ({duration_min:.1f}m) exceeds confirm_cloud_over_minutes ({policies.get('confirm_cloud_over_minutes', 10)}m)",
            }
        )

    return {
        "ok": True,
        "profile": profile_name,
        "provider": chosen,
        "provider_tier": PROVIDER_TIERS.get(chosen, "experimental"),
        "skipped_providers": skipped,
        "modality": profile.get("modality", "audio"),
        "vocal_sep": bool(profile.get("vocal_sep")),
        "vocal_sep_stage": sep_stage,
        "align_mode": align_mode,
        "aligner": aligner,
        "display_mode": plan.display_mode,
        "translation_language": plan.translation_language,
        "data_policy": {
            "allow_cloud_upload": allow_cloud,
            "offline": offline,
            "will_upload_media": will_upload,
            "recipient": recipient,
        },
        "licenses": licenses,
        "cost_estimate": {"status": "unknown", "basis": "depends on provider billing and media length"},
        "media_summary": media_summary,
        "authorization_notes": auth_notes,
        "policy_thresholds": {
            "advisory_only": True,
            "confirm_cloud_over_minutes": policies.get("confirm_cloud_over_minutes"),
            "confirm_local_over_minutes": policies.get("confirm_local_over_minutes"),
            "confirm_burn_over_minutes": policies.get("confirm_burn_over_minutes"),
        },
    }


def _verify_artifact(path: Path, cfg: dict[str, Any], expected_segments: int) -> tuple[dict[str, Any], list[str]]:
    blockers: list[str] = []
    if not path.is_file():
        return {"path": str(path), "exists": False}, [f"artifact not found: {path}"]
    size_bytes = path.stat().st_size
    info: dict[str, Any] = {"path": str(path), "exists": True, "size_bytes": size_bytes}
    if size_bytes <= 0:
        blockers.append(f"artifact is empty (0 bytes): {path}")
        return info, blockers
    suffix = path.suffix.lower()
    if suffix in {".ass", ".ssa"}:
        text = path.read_text(encoding="utf-8-sig", errors="replace")
        dialogue_count = sum(1 for line in text.splitlines() if line.startswith("Dialogue: "))
        info["format"] = suffix.lstrip(".")
        info["dialogue_events"] = dialogue_count
        if expected_segments > 0 and dialogue_count == 0:
            blockers.append(f"ASS file contains 0 Dialogue events (expected >= 1 for {expected_segments} segments)")
        return info, blockers
    if suffix in {".srt", ".vtt"}:
        info["format"] = suffix.lstrip(".")
        try:
            proc = run_binary(
                cfg,
                "ffprobe",
                [
                    "-v",
                    "error",
                    "-count_packets",
                    "-show_entries",
                    "stream=codec_name,nb_read_packets",
                    "-of",
                    "json",
                    str(path.resolve()),
                ],
            )
            streams = json.loads(proc.stdout or "{}").get("streams", [])
            packets = int(streams[0].get("nb_read_packets") or 0) if streams else 0
            info["codec_name"] = streams[0].get("codec_name") if streams else None
            info["packets"] = packets
            if expected_segments > 0 and packets == 0:
                blockers.append(f"{suffix.upper()} file contains 0 readable subtitle packets")
            elif expected_segments > 1 and packets == 1:
                blockers.append(
                    f"{suffix.upper()} file parsed as only 1 packet for {expected_segments} segments (check cue separators)"
                )
        except SubhueError as exc:
            blockers.append(f"ffprobe failed to read {suffix.upper()} artifact: {exc.message}")
        return info, blockers
    # Media container (mp4, mkv, etc.)
    try:
        media = probe_media(path, cfg)
        tracks = _probe_streams_summary(path, cfg)
        info["format"] = suffix.lstrip(".")
        info["duration_ms"] = media.get("duration_ms")
        info["has_video"] = media.get("has_video")
        info["subtitle_streams"] = sum(1 for t in tracks if t.get("codec_type") == "subtitle")
        info["tracks"] = tracks
        if int(media.get("duration_ms") or 0) <= 0:
            blockers.append(f"media artifact has zero duration: {path}")
    except SubhueError as exc:
        blockers.append(f"ffprobe failed to verify media artifact: {exc.message}")
    return info, blockers


def _impl_verify(
    video: str | None = None,
    work_dir: str | None = None,
    file: str | None = None,
    fx_plan: str | None = None,
    display_mode: str | None = None,
    strict: bool = False,
) -> dict[str, Any]:
    ws = workspace_required(video, work_dir)
    cfg = load_config(project_dir())
    stage, ir = load_latest(ws)
    plan = load_fx_plan(fx_plan, display_mode=display_mode)
    stale_stages = stale_summary(ws)
    coverage = compute_translation_coverage(
        ir,
        display_mode=plan.display_mode,
        target_language=plan.translation_language,
    )
    lint = lint_ir(
        ir,
        manifest_stages=ws.manifest.get("stages"),
        display_mode=plan.display_mode,
        target_language=plan.translation_language,
    )
    blockers: list[str] = []
    review_items: list[dict[str, Any]] = []
    if stale_stages:
        blockers.append(f"stale stages: {', '.join(stale_stages)}")
    for iss in lint["issues"]:
        if iss["severity"] == "error":
            blockers.append(f"{iss['code']}: {iss['message']}" + (f" ({iss['seg_id']})" if iss.get("seg_id") else ""))
        elif iss["severity"] == "warning":
            review_items.append(iss)

    artifact_info: dict[str, Any] | None = None
    if file:
        expected_segs = (
            int(coverage["translated_segments"])
            if plan.display_mode == "translated_only"
            else int(coverage["total_segments"])
        )
        artifact_info, art_blockers = _verify_artifact(Path(file).expanduser(), cfg, expected_segs)
        blockers.extend(art_blockers)

    if blockers:
        delivery_status = "blocked"
    elif plan.display_mode == "bilingual" and coverage["missing_segments"] > 0:
        delivery_status = "draft"
    elif review_items:
        delivery_status = "needs_review"
    else:
        delivery_status = "ready"

    payload: dict[str, Any] = {
        "ok": True,
        "workspace": str(ws.run_dir),
        "stage": stage,
        "revision": ir.revision,
        "display_mode": plan.display_mode,
        "translation_language": plan.translation_language,
        "delivery_status": delivery_status,
        "deliverable": delivery_status == "ready",
        "blockers": blockers,
        "review_items": review_items,
        "stale": stale_stages,
        "coverage": coverage,
        "lint": {"ok": lint["ok"], "counts": lint["counts"]},
        "artifact": artifact_info,
    }
    if strict and delivery_status == "blocked":
        raise SubhueError(
            "VERIFY_FAILED",
            f"delivery verification blocked ({len(blockers)} blocker(s))",
            details=payload,
        )
    return payload


def plan_cmd(
    video: str | None = typer.Option(None, "--for"),
    work_dir: str | None = typer.Option(None, "-w"),
    profile_arg: str = typer.Option("auto", "--profile"),
    provider: str | None = typer.Option(None, "--provider"),
    model: str | None = typer.Option(None, "--model"),
    offline: bool = typer.Option(False, "--offline"),
    display_mode: str | None = typer.Option(None, "--display-mode", help="bilingual | original_only | translated_only"),
    fx_plan: str | None = typer.Option(None, "--fx-plan"),
) -> None:
    return guarded(_impl_plan)(video, work_dir, profile_arg, provider, model, offline, display_mode, fx_plan)


def verify_cmd(
    video: str | None = typer.Option(None, "--for"),
    work_dir: str | None = typer.Option(None, "-w"),
    file: str | None = typer.Option(
        None, "--file", help="exported subtitle or burned/muxed media artifact to read back"
    ),
    fx_plan: str | None = typer.Option(None, "--fx-plan"),
    display_mode: str | None = typer.Option(None, "--display-mode", help="bilingual | original_only | translated_only"),
    strict: bool = typer.Option(False, "--strict", help="exit non-zero when delivery_status is blocked"),
) -> None:
    return guarded(_impl_verify)(video, work_dir, file, fx_plan, display_mode, strict)


def register(app: typer.Typer) -> None:
    app.command("plan")(plan_cmd)
    app.command("verify")(verify_cmd)
