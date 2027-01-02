from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import typer

from ..core.config import (
    CLOUD_PROVIDERS,
    LOCAL_PROVIDER_ENVS,
    MULTIMODAL_PROVIDERS,
    _local_env_installed,
    build_cloud_asr_recommendations,
    configured_display_mode,
    configured_hdr_mode,
    effective_auto_install_policy,
    host_agent_audio_capability,
    is_unattended,
    load_config,
    resolve_align_mode,
    resolve_vocal_sep_stage,
)
from ..core.decision_matrix import build_aligner_options, build_decision_matrix, provider_tier_of
from ..core.env_manager import models_status
from ..core.local_select import local_provider_has_cached_model
from ..core.workspace import Workspace
from ..media.ffmpeg import probe_media, run_binary
from ..postprocess.linter import compute_translation_coverage, lint_ir
from ..providers.qwen_asr import select_qwen_asr_model
from ..providers.registry import provider_recipients_map, provider_stability_map
from ..schema.response import EXIT_POLICY, SubhueError
from .common import (
    guarded,
    load_fx_plan_with_source,
    load_latest,
    project_dir,
    stale_summary,
    workspace_required,
)
from .io_cmd import _probe_streams_summary
from .pipeline_cmd import _resolve_profile_cfg

PROVIDER_TIERS: dict[str, str] = provider_stability_map()
PROVIDER_RECIPIENTS: dict[str, str] = provider_recipients_map()


def _build_host_agent_estimate(
    *,
    profile_name: str,
    profile: dict[str, Any],
    media_summary: dict[str, Any] | None,
) -> dict[str, Any]:
    modality = str(profile.get("modality") or "video")
    chunk_minutes = max(1, int(profile.get("chunk_minutes") or 4))
    fps = float(profile.get("fps") or 1.0)
    duration_ms = int(media_summary.get("duration_ms") or 0) if media_summary else 0
    has_video = bool(media_summary.get("has_video")) if media_summary else True
    estimated_chunks = max(1, math.ceil((duration_ms / 1000.0) / (chunk_minutes * 60.0))) if duration_ms > 0 else None
    estimated_video_frames = round((duration_ms / 1000.0) * fps) if duration_ms > 0 and has_video else None
    lower_fps = min(fps, 0.5)
    return {
        "modality": modality,
        "chunk_minutes": chunk_minutes,
        "fps": fps,
        "estimated_chunks": estimated_chunks,
        "estimated_video_frames": estimated_video_frames,
        "estimated_keyframe_sheets": estimated_chunks if has_video else 0,
        "modality_options": [
            {
                "modality": "audio",
                "token_cost": "low",
                "command": (
                    f"subhue transcribe prepare --for <video> --profile {profile_name} "
                    "--provider host_agent --modality audio"
                ),
                "note": "lowest Token cost; best for pure speech/dialogue or separated vocals",
            },
            {
                "modality": "audio+keyframes",
                "token_cost": "medium",
                "command": (
                    f"subhue transcribe prepare --for <video> --profile {profile_name} "
                    "--provider host_agent --modality audio+keyframes"
                ),
                "note": "1 timestamped contact sheet per chunk + capped .m4a; preserves speaker/screen cues cheaply",
            },
            {
                "modality": "video",
                "token_cost": "high",
                "command": (
                    f"subhue transcribe prepare --for <video> --profile {profile_name} "
                    f"--provider host_agent --modality video --fps {lower_fps:g}"
                ),
                "note": "highest Token cost (continuous frames); use only when continuous visual motion matters",
            },
        ],
        "recommended_hybrid_workflow": (
            "run local ASR first (zero Tokens), then export short flagged clips with "
            "`subhue review-clips --for <video>` for targeted host_agent verification"
        ),
    }


def _build_model_guidance(
    *,
    cfg: dict[str, Any],
    provider: str,
    profile: dict[str, Any],
    media_summary: dict[str, Any] | None,
) -> dict[str, Any] | None:
    duration_ms = int(media_summary.get("duration_ms") or 0) if media_summary else 0
    duration_min = duration_ms / 60_000.0 if duration_ms > 0 else 0.0
    if provider == "qwen3-asr":
        selected = select_qwen_asr_model(profile)
        is_06b = "0.6b" in selected.lower()
        chunked = duration_ms > 60_000
        asr_chunk_count = max(1, math.ceil(duration_ms / 15_000.0)) if chunked else 1
        needs_resegment = chunked or duration_ms == 0 or duration_ms > 7_000
        aligner_opt = str(profile.get("aligner") or "qwen3").strip()
        if not aligner_opt or aligner_opt == "auto":
            aligner_opt = "qwen3"
        recommended_next = (
            f"align --aligner {aligner_opt} --resegment" if needs_resegment else f"align --aligner {aligner_opt}"
        )
        try:
            ms = models_status(cfg)
            qwen_17b_cached = bool(((ms.get("models") or {}).get("qwen3-asr-1.7b") or {}).get("cached"))
        except Exception:
            qwen_17b_cached = False
        notes: list[str] = []
        if chunked:
            notes.append(
                f"qwen3-asr outputs chunk-level segments (~15s, ~{asr_chunk_count} raw chunks); "
                f"run `subhue {recommended_next}` or `subhue resegment --pause-ms 700 --max-duration-ms 7500 --merge-short` after alignment to get subtitle-length cues"
            )
        elif needs_resegment:
            notes.append(
                "qwen3-asr infers <=60s audio in a single pass without word timestamps; "
                f"run `subhue {recommended_next}` (or `subhue resegment` after alignment) to get subtitle-length cues"
            )
        recommended_model = selected
        if is_06b and duration_min >= 5.0:
            recommended_model = "Qwen/Qwen3-ASR-1.7B"
            notes.append(
                "qwen3-asr-0.6b prioritizes speed and is best for drafts; for >=5 min or proper-noun-dense "
                "English speech/commentary, prefer `qwen3-asr-1.7b` (or `cohere-asr` / `faster-whisper --model large-v3`)"
            )
        elif is_06b:
            notes.append(
                "qwen3-asr-0.6b prioritizes speed (good for drafts); pass `--model qwen3-asr-1.7b` for higher term accuracy"
            )
        return {
            "provider": provider,
            "selected_model": selected,
            "recommended_model": recommended_model,
            "qwen_1_7b_cached": qwen_17b_cached,
            "asr_chunk_count": asr_chunk_count,
            "segmentation_level": "chunk" if chunked else ("utterance" if needs_resegment else "segment"),
            "requires_word_alignment": True,
            "needs_resegment": needs_resegment,
            "estimated_raw_chunks": asr_chunk_count if chunked else None,
            "recommended_next": recommended_next,
            "notes": notes,
        }
    if provider == "funasr-nano":
        chunked = duration_ms > 25_000
        asr_chunk_count = max(1, math.ceil(duration_ms / 25_000.0)) if chunked else 1
        needs_resegment = chunked or duration_ms == 0 or duration_ms > 7_000
        aligner_opt = str(profile.get("aligner") or "qwen3").strip()
        if not aligner_opt or aligner_opt == "auto":
            aligner_opt = "qwen3"
        recommended_next = (
            f"align --aligner {aligner_opt} --resegment" if needs_resegment else f"align --aligner {aligner_opt}"
        )
        notes = []
        if chunked:
            notes.append(
                f"funasr-nano outputs chunk-level segments (~25s); run `subhue {recommended_next}` for subtitle cues"
            )
        elif needs_resegment:
            notes.append(
                f"funasr-nano outputs utterance-level text without word timestamps; run `subhue {recommended_next}` for subtitle cues"
            )
        return {
            "provider": provider,
            "selected_model": str(profile.get("model") or "Fun-ASR-Nano-2512-hf"),
            "asr_chunk_count": asr_chunk_count,
            "segmentation_level": "chunk" if chunked else ("utterance" if needs_resegment else "segment"),
            "requires_word_alignment": True,
            "needs_resegment": needs_resegment,
            "estimated_raw_chunks": asr_chunk_count if chunked else None,
            "recommended_next": recommended_next,
            "notes": notes,
        }
    return None


def _build_short_video_guidance(
    *,
    profile_name: str,
    media_summary: dict[str, Any] | None,
    offline: bool,
    no_host_audio: bool,
    allow_cloud_upload: bool,
) -> dict[str, Any] | None:
    duration_ms = int(media_summary.get("duration_ms") or 0) if media_summary else 0
    if duration_ms <= 0 or duration_ms > 60_000:
        return None
    visual_profiles = {"commentary", "short_clip", "variety_drama", "screencast"}
    speech_profiles = {"speech", "podcast", "fast_draft"}
    if offline or not allow_cloud_upload:
        tier = "local"
        modality = "audio"
        reason = "offline or cloud upload disabled; use local ASR with optional review-clips --range spot-check"
    elif no_host_audio:
        tier = "local"
        modality = "keyframes"
        reason = "host agent lacks audio input; use local ASR + timestamped keyframe review with `review-clips --modality keyframes --range`"
    elif profile_name in visual_profiles:
        tier = "host_agent"
        modality = "audio+keyframes"
        reason = (
            f"short video ({duration_ms / 1000:.1f}s) with visual context ({profile_name}); "
            "evaluate `host_agent` with `--modality audio+keyframes` for accurate proper-noun disambiguation"
        )
    elif profile_name in speech_profiles:
        tier = "host_agent"
        modality = "audio"
        reason = (
            f"short speech video ({duration_ms / 1000:.1f}s); "
            "evaluate `host_agent` with `--modality audio` for low-token single-pass transcription"
        )
    else:
        tier = "local"
        modality = "audio+keyframes"
        reason = (
            f"short singing/mixed clip ({duration_ms / 1000:.1f}s); "
            "prefer local/cloud ASR + forced alignment, then spot-check ambiguous ranges with `review-clips --range`"
        )
    return {
        "is_short_video": True,
        "duration_ms": duration_ms,
        "profile": profile_name,
        "recommended_tier": tier,
        "recommended_modality": modality,
        "reason": reason,
        "hybrid_alternative": (
            "run local ASR + align first, then export ambiguous windows with "
            f"`subhue review-clips --for <video> --range MM:SS-MM:SS --modality {'keyframes' if no_host_audio else 'audio+keyframes'} --fps 3`"
        ),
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
    check: bool = False,
    non_interactive: bool = False,
    no_host_audio: bool = False,
    tier: str | None = None,
    language: str | None = None,
    brief: bool = False,
) -> dict[str, Any]:
    cfg = load_config(project_dir())
    unattended, unattended_source = is_unattended(cfg, cli_flag=non_interactive)
    effective_profile_arg = profile_arg
    profile_fallback = str((cfg.get("defaults") or {}).get("profile_fallback") or "").strip()
    if profile_arg == "auto" and unattended and profile_fallback:
        effective_profile_arg = profile_fallback
    plan_ws: Workspace | None = None
    if work_dir:
        try:
            plan_ws = Workspace.find(project_dir(), work_dir=work_dir)
        except SubhueError:
            plan_ws = None
    plan, _, fx_plan_source = load_fx_plan_with_source(fx_plan, ws=plan_ws, display_mode=display_mode, cfg=cfg)
    display_mode_source = (
        "cli"
        if display_mode is not None
        else (
            "fx_plan"
            if fx_plan_source != "default"
            else ("config" if configured_display_mode(cfg) is not None else "default")
        )
    )
    profile_name, profile, skipped = _resolve_profile_cfg(
        cfg,
        effective_profile_arg,
        provider,
        model,
        offline=offline,
        language=language,
        no_host_audio=no_host_audio,
        tier=tier,
    )
    chosen = str(profile.get("provider") or "")
    policies = cfg.get("policies", {})
    allow_cloud = bool(policies.get("allow_cloud_upload", True))
    allow_noncommercial = bool(policies.get("allow_noncommercial_models", True))
    auto_install_policy = effective_auto_install_policy(cfg, unattended=unattended)
    hdr_mode_cfg = configured_hdr_mode(cfg)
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
    uses_mms_fa = aligner == "ctc" or (aligner == "auto" and profile_name in {"live_concert", "studio_mv"})
    if uses_mms_fa:
        licenses.append(
            {
                "component": "MMS_FA (ctc aligner default weights)",
                "license": "CC BY-NC 4.0",
                "note": "verify non-commercial restrictions before commercial delivery",
            }
        )

    enforce_gates = unattended or check
    gate_checks: list[dict[str, Any]] = []
    blockers: list[dict[str, Any]] = []
    auth_notes: list[dict[str, Any]] = []

    def _add_gate(
        gate: str, status: str, message: str, *, config_key: str | None = None, fix: str | None = None
    ) -> None:
        entry: dict[str, Any] = {"gate": gate, "status": status, "message": message}
        if config_key:
            entry["config_key"] = config_key
        if fix:
            entry["fix"] = fix
        gate_checks.append(entry)
        if status == "blocked":
            blockers.append(entry)

    if is_cloud:
        if not allow_cloud:
            msg = f"cloud upload is disabled while provider {chosen!r} requires uploading to {recipient}"
            _add_gate(
                "cloud_upload",
                "blocked",
                msg,
                config_key="policies.allow_cloud_upload",
                fix="enable policies.allow_cloud_upload or pass --offline / choose a local provider",
            )
            auth_notes.append({"kind": "cloud_upload", "required": True, "message": msg})
        else:
            _add_gate(
                "cloud_upload",
                "ok" if unattended else "confirm",
                f"media will be uploaded to {recipient}",
                config_key="policies.allow_cloud_upload",
            )
            auth_notes.append(
                {
                    "kind": "cloud_upload",
                    "required": True,
                    "message": f"media will be uploaded to {recipient}",
                }
            )
    if chosen == "host_agent":
        _add_gate(
            "host_agent_protocol",
            "blocked" if enforce_gates else "confirm",
            "host_agent requires the 3-step subcommands: prepare, ingest, assemble (not standalone unattended CLI)",
            config_key="defaults.profile",
            fix="select a cloud or local provider profile for unattended CLI runs",
        )
        auth_notes.append(
            {
                "kind": "host_agent_protocol",
                "required": True,
                "message": "host_agent requires the 3-step subcommands: prepare, ingest, assemble",
            }
        )
    if chosen in LOCAL_PROVIDER_ENVS:
        env_name = LOCAL_PROVIDER_ENVS[chosen]
        if not _local_env_installed(cfg, chosen):
            _add_gate(
                "local_asr_ready",
                "blocked" if enforce_gates else "confirm",
                f"local ASR provider {chosen!r} requires environment {env_name!r}, which is not installed",
                config_key="models.env_root",
                fix=(
                    f"run `subhue env install {env_name} --cuda auto --async`, provide a cloud API key, "
                    "or use `--skip-transcribe --ref` / `subhue import-transcript`"
                ),
            )
        elif not local_provider_has_cached_model(cfg, chosen, profile):
            _add_gate(
                "local_model_cached",
                "blocked" if enforce_gates else "confirm",
                f"local ASR provider {chosen!r} environment is installed, but no cached model weights were found",
                config_key="models.cache_dir",
                fix=(
                    "download model weights with `subhue models pull <model>`, provide a cloud API key, "
                    "or use `--skip-transcribe --ref` / `subhue import-transcript`"
                ),
            )
    duration_min = (media_summary.get("duration_ms") or 0) / 60_000.0 if media_summary else 0.0
    cloud_limit = float(policies.get("confirm_cloud_over_minutes", 10))
    local_limit = float(policies.get("confirm_local_over_minutes", 30))
    burn_limit = float(policies.get("confirm_burn_over_minutes", 5))
    if is_cloud and duration_min > cloud_limit:
        msg = f"source ({duration_min:.1f}m) exceeds confirm_cloud_over_minutes ({cloud_limit:g}m)"
        _add_gate(
            "cloud_duration_threshold",
            "blocked" if enforce_gates else "advisory",
            msg,
            config_key="policies.confirm_cloud_over_minutes",
            fix="raise policies.confirm_cloud_over_minutes or switch to a local provider",
        )
        auth_notes.append({"kind": "duration_threshold", "advisory_only": not enforce_gates, "message": msg})
    if not will_upload and duration_min > local_limit:
        msg = f"source ({duration_min:.1f}m) exceeds confirm_local_over_minutes ({local_limit:g}m)"
        _add_gate(
            "local_duration_threshold",
            "blocked" if enforce_gates else "advisory",
            msg,
            config_key="policies.confirm_local_over_minutes",
            fix="raise policies.confirm_local_over_minutes or use a lighter profile",
        )
        auth_notes.append({"kind": "duration_threshold", "advisory_only": not enforce_gates, "message": msg})
    output_action = str((cfg.get("burn") or {}).get("output_action") or "mux").strip().lower()
    if output_action == "burn" and duration_min > burn_limit:
        msg = f"source ({duration_min:.1f}m) exceeds confirm_burn_over_minutes ({burn_limit:g}m)"
        _add_gate(
            "burn_duration_threshold",
            "blocked" if enforce_gates else "advisory",
            msg,
            config_key="policies.confirm_burn_over_minutes",
            fix="raise policies.confirm_burn_over_minutes or switch burn.output_action to mux",
        )
    if uses_mms_fa and not allow_noncommercial:
        _add_gate(
            "noncommercial_model",
            "blocked" if enforce_gates else "confirm",
            "MMS_FA (ctc aligner default weights) is licensed CC BY-NC 4.0 while allow_noncommercial_models=false",
            config_key="policies.allow_noncommercial_models",
            fix="set defaults.aligner to 'cohere' or 'qwen3', or allow non-commercial models",
        )
    if media_summary and media_summary.get("is_hdr"):
        if hdr_mode_cfg in {"tonemap", "preserve"}:
            _add_gate(
                "hdr_mode",
                "ok",
                f"HDR source will use configured burn.hdr_mode={hdr_mode_cfg!r}",
                config_key="burn.hdr_mode",
            )
        else:
            _add_gate(
                "hdr_mode",
                "blocked" if enforce_gates else "confirm",
                "HDR source requires an explicit processing mode (tonemap or preserve)",
                config_key="burn.hdr_mode",
                fix="set burn.hdr_mode = 'tonemap' or 'preserve' (or pass --hdr-tonemap / --preserve-hdr to burn)",
            )
    _add_gate(
        "auto_install_policy",
        "ok",
        f"effective auto_install_policy={auto_install_policy!r}",
        config_key="policies.auto_install_policy",
    )

    matrix = build_decision_matrix(
        cfg,
        profile,
        project_dir=project_dir(),
        offline=offline,
        language=language,
        no_host_audio=no_host_audio,
        recommended_provider=chosen,
    )
    rec_aligner = (
        ("ctc" if profile_name in {"live_concert", "studio_mv"} else "qwen3") if aligner == "auto" else aligner
    )
    aligner_options = build_aligner_options(cfg, language=language, recommended_aligner=rec_aligner)
    selected_tier = profile.get("selected_tier") or provider_tier_of(chosen) or "local"
    payload: dict[str, Any] = {
        "ok": True,
        "unattended": unattended,
        "unattended_source": unattended_source,
        "ready": len(blockers) == 0,
        "profile": profile_name,
        "tier": selected_tier,
        "provider": chosen,
        "selected_model": profile.get("selected_model"),
        "selection_reason": profile.get("selection_reason"),
        "provider_tier": PROVIDER_TIERS.get(chosen, "experimental"),
        "recommendation": {
            "tier": selected_tier,
            "provider": chosen,
            "model": profile.get("selected_model"),
            "reason": profile.get("selection_reason"),
        },
        "tier_options": matrix["tier_options"],
        "candidate_options": matrix["candidate_options"],
        "aligner_options": aligner_options,
        "skipped_providers": skipped,
        "modality": str(profile.get("modality", "audio")) if chosen in MULTIMODAL_PROVIDERS else "audio",
        "vocal_sep": bool(profile.get("vocal_sep")),
        "vocal_sep_stage": sep_stage,
        "align_mode": align_mode,
        "aligner": aligner,
        "display_mode": plan.display_mode,
        "translation_language": plan.translation_language,
        "data_policy": {
            "allow_cloud_upload": allow_cloud,
            "allow_keyterms_upload": bool(policies.get("allow_keyterms_upload", True)),
            "allow_policy_local_fallback": bool(policies.get("allow_policy_local_fallback", True)),
            "allow_noncommercial_models": allow_noncommercial,
            "offline": offline,
            "will_upload_media": will_upload,
            "recipient": recipient,
        },
        "resolved_defaults": {
            "display_mode": plan.display_mode,
            "display_mode_source": display_mode_source,
            "translation_language": plan.translation_language,
            "profile_fallback": profile_fallback or None,
            "style_preset": str((cfg.get("defaults") or {}).get("style_preset") or "").strip() or None,
            "auto_install_policy": auto_install_policy,
            "font_pack": str((cfg.get("fonts") or {}).get("default_pack") or "starter"),
            "install_system_fonts": bool((cfg.get("fonts") or {}).get("install_system", False)),
            "hdr_mode": hdr_mode_cfg or None,
            "output_action": output_action,
            "allow_overwrite": bool(policies.get("allow_overwrite", False)),
            "allow_incomplete_delivery": bool(policies.get("allow_incomplete_delivery", False)),
        },
        "gate_checks": gate_checks,
        "blockers": blockers,
        "licenses": licenses,
        "recommendations": build_cloud_asr_recommendations(
            cfg,
            project_dir=project_dir(),
            profile_name=profile_name,
            chosen_provider=chosen,
            skipped_providers=skipped,
            offline=offline,
        ),
        **(
            {"model_guidance": mg}
            if (
                mg := _build_model_guidance(
                    cfg=cfg,
                    provider=chosen,
                    profile=profile,
                    media_summary=media_summary,
                )
            )
            is not None
            else {}
        ),
        **(
            {
                "host_agent_estimate": _build_host_agent_estimate(
                    profile_name=profile_name,
                    profile=profile,
                    media_summary=media_summary,
                )
            }
            if chosen == "host_agent"
            else {}
        ),
        **(
            {
                "short_video_guidance": svg,
            }
            if (
                svg := _build_short_video_guidance(
                    profile_name=profile_name,
                    media_summary=media_summary,
                    offline=offline,
                    no_host_audio=no_host_audio,
                    allow_cloud_upload=bool(policies.get("allow_cloud_upload", True)),
                )
            )
            is not None
            else {}
        ),
        "cost_estimate": {"status": "unknown", "basis": "depends on provider billing and media length"},
        "media_summary": media_summary,
        "authorization_notes": auth_notes,
        "policy_thresholds": {
            "advisory_only": not enforce_gates,
            "confirm_cloud_over_minutes": policies.get("confirm_cloud_over_minutes"),
            "confirm_local_over_minutes": policies.get("confirm_local_over_minutes"),
            "confirm_burn_over_minutes": policies.get("confirm_burn_over_minutes"),
        },
    }
    ha_supported, ha_source = host_agent_audio_capability(cfg, cli_no_host_audio=no_host_audio)
    if not offline and ha_supported and ha_source == "assumed":
        if chosen == "host_agent":
            msg = (
                "host_agent was selected under the default assumption that the host supports raw audio tracks; "
                "verify audio-track input (not just images or muted video frames), container support (.m4a/.mp4), "
                "and sub-agent capability if delegating, or pass `--no-host-audio` / set "
                "SUBHUE_HOST_AGENT_SUPPORTS_AUDIO=0 / policies.host_agent_supports_audio=false when unsure"
            )
        else:
            msg = (
                "host_agent is listed as ready under the default assumption that the host supports raw audio tracks; "
                "verify audio-track support before selecting `--tier host_agent`, or pass `--no-host-audio` if unsure"
            )
        auth_notes.append({"kind": "host_agent_audio_assumed", "message": msg})
    if check and blockers:
        raise SubhueError(
            "UNATTENDED_GATE_BLOCKED",
            f"plan preflight check blocked by {len(blockers)} gate(s)",
            exit_code=EXIT_POLICY,
            hint="resolve the listed config_key / CLI options before running unattended",
            details=payload,
        )
    if brief:
        return {
            "ok": True,
            "brief": True,
            "ready": payload["ready"],
            "profile": payload["profile"],
            "tier": payload["tier"],
            "provider": payload["provider"],
            "selected_model": payload["selected_model"],
            "aligner": payload["aligner"],
            "vocal_sep": payload["vocal_sep"],
            "display_mode": payload["display_mode"],
            "will_upload_media": payload["data_policy"]["will_upload_media"],
            "recipient": payload["data_policy"]["recipient"],
            "blockers": [
                {"gate": b.get("gate"), "message": b.get("message"), "fix": b.get("fix")} for b in payload["blockers"]
            ],
            "licenses": [f"{lic.get('component')}: {lic.get('license')}" for lic in payload["licenses"]],
            "media_duration_ms": media_summary.get("duration_ms") if media_summary else None,
            "aspect_profile": media_summary.get("aspect_profile") if media_summary else None,
            "is_hdr": media_summary.get("is_hdr") if media_summary else None,
        }
    return payload


def _parse_ass_time_ms(value: str) -> int | None:
    parts = value.strip().split(":")
    if len(parts) != 3:
        return None
    try:
        hours = int(parts[0])
        minutes = int(parts[1])
        sec_str = parts[2]
        if "." in sec_str:
            secs_s, frac_s = sec_str.split(".", 1)
            secs = int(secs_s)
            ms = round(float(f"0.{frac_s}") * 1000)
        else:
            secs = int(sec_str)
            ms = 0
        return (hours * 3600 + minutes * 60 + secs) * 1000 + ms
    except ValueError:
        return None


def _strip_ass_tags(text: str) -> str:
    import re

    cleaned = re.sub(r"\{[^}]*\}", "", text)
    return cleaned.replace("\\N", " ").replace("\\n", " ").strip()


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
        dialogue_count = 0
        zero_duration_events = 0
        repeat_loop_events = 0
        last_key: tuple[int | None, int | None, str, str] | None = None
        last_layer: str | None = None
        repeat_runs: dict[str, int] = {}
        last_text_by_style: dict[str, str] = {}
        for line in text.splitlines():
            if not line.startswith("Dialogue: "):
                continue
            dialogue_count += 1
            fields = line[len("Dialogue: ") :].split(",", 9)
            if len(fields) < 10:
                continue
            layer = fields[0].strip()
            start_ms = _parse_ass_time_ms(fields[1])
            end_ms = _parse_ass_time_ms(fields[2])
            if start_ms is not None and end_ms is not None and end_ms <= start_ms:
                zero_duration_events += 1
            style = fields[3].strip()
            plain = _strip_ass_tags(fields[9])
            if not plain:
                continue
            key = (start_ms, end_ms, style, plain)
            # Skip multi-layer FX duplicates (e.g. glow + fill on different layers at the same span).
            if key == last_key and layer != last_layer:
                continue
            if last_text_by_style.get(style) == plain:
                repeat_runs[style] = repeat_runs.get(style, 0) + 1
            else:
                repeat_runs[style] = 0
                last_text_by_style[style] = plain
            if repeat_runs[style] >= 2:
                repeat_loop_events += 1
            last_key = key
            last_layer = layer
        info["format"] = suffix.lstrip(".")
        info["dialogue_events"] = dialogue_count
        info["zero_duration_events"] = zero_duration_events
        info["repeat_loop_events"] = repeat_loop_events
        try:
            from ..export.ass_fonts import check_ass_fonts

            fc = check_ass_fonts(path, cfg, project_dir(), use_libass=True)
            info["font_check"] = {
                "ok": fc["ok"],
                "libass_probed": fc["libass_probed"],
                "fallbacks": fc["fallbacks"],
                "missing_fonts": fc["missing_fonts"],
                "warnings": fc["warnings"],
            }
        except Exception:
            pass
        if expected_segments > 0 and dialogue_count == 0:
            blockers.append(f"ASS file contains 0 Dialogue events (expected >= 1 for {expected_segments} segments)")
        if zero_duration_events > 0:
            blockers.append(f"ASS file contains {zero_duration_events} zero-duration Dialogue event(s) (end <= start)")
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
    require_ready: bool = False,
    bilingual_order: str | None = None,
    energy_qa: bool = False,
    energy_report: bool = False,
) -> dict[str, Any]:
    import time

    from .common import record_stage_metric

    t0_verify = time.perf_counter()
    ws = workspace_required(video, work_dir)
    cfg = load_config(project_dir())
    stage, ir = load_latest(ws)
    plan, resolved_fx_plan, fx_plan_source = load_fx_plan_with_source(
        fx_plan,
        ws=ws,
        display_mode=display_mode,
        bilingual_order=bilingual_order,
    )
    stale_stages = stale_summary(ws)
    coverage = compute_translation_coverage(
        ir,
        display_mode=plan.display_mode,
        target_language=plan.translation_language,
    )
    from .common import load_glossary, translated_glossary_terms

    glossary_data = load_glossary(ws.project_dir, ws=ws)
    transcribe_report = ws.manifest.get("transcribe_report") or {}
    echo_seg_ids = {
        str(e["seg_id"])
        for e in (transcribe_report.get("keyterms_echoes") or [])
        if isinstance(e, dict) and e.get("seg_id")
    }
    lint = lint_ir(
        ir,
        manifest_stages=ws.manifest.get("stages"),
        display_mode=plan.display_mode,
        target_language=plan.translation_language,
        strip_trailing_punct=bool(getattr(plan, "strip_trailing_punct", True)),
        replace_inner_cjk_punct=bool(getattr(plan, "replace_inner_cjk_punct", True)),
        glossary_terms=translated_glossary_terms(glossary_data),
        echo_seg_ids=echo_seg_ids or None,
    )
    if resolved_fx_plan:
        from ..postprocess.linter import lint_fx_plan

        ignore_fields: set[str] = set()
        if display_mode is not None:
            ignore_fields.add("display_mode")
        if bilingual_order is not None:
            ignore_fields.add("bilingual_order")
        fx_issues = lint_fx_plan(
            ir,
            plan,
            baseline=ws.manifest.get("fx_plan_baseline"),
            ignore_fields=ignore_fields or None,
        )
        if fx_issues:
            lint["issues"].extend(fx_issues)
            for item in fx_issues:
                sev = item["severity"]
                lint["counts"][sev] = lint["counts"].get(sev, 0) + 1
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
        if artifact_info and isinstance(artifact_info.get("font_check"), dict):
            fc = artifact_info["font_check"]
            for warn_msg in fc.get("warnings") or []:
                review_items.append(
                    {
                        "severity": "warning",
                        "code": "FONT_FALLBACK" if warn_msg.startswith("font fallback:") else "MISSING_FONT",
                        "message": warn_msg,
                        "seg_id": None,
                    }
                )

    energy_qa_result: dict[str, Any] | None = None
    if energy_qa or energy_report:
        from ..align.energy_qa import analyze_energy_qa
        from ..core.cache import find_media_chunk_file

        wav_cand = find_media_chunk_file(
            ws.run_dir,
            "align_16k_vocals.wav",
            "align_16k_center.wav",
            "align_16k.wav",
            "analysis_16k_vocals.wav",
            "analysis_16k_center.wav",
            "analysis_16k.wav",
        )
        if wav_cand is not None and wav_cand.is_file():
            energy_qa_result = analyze_energy_qa(ir.segments, wav_cand, include_timeline=energy_report)
            for iss in energy_qa_result.get("issues") or []:
                if iss.get("code") in {"START_IN_SILENCE", "TAIL_TRUNCATED"}:
                    review_items.append(iss)

    if blockers:
        delivery_status = "blocked"
    elif plan.display_mode == "bilingual" and coverage["missing_segments"] > 0:
        delivery_status = "draft"
    elif review_items:
        delivery_status = "needs_review"
    else:
        delivery_status = "ready"

    import itertools

    from ..schema.ir import grapheme_len as _grapheme_len

    max_orig_cps = 0.0
    max_tr_cps = 0.0
    loose_bound_seg_ids: list[str] = []
    by_track_qa: dict[int, list[Any]] = {}
    for seg in ir.segments:
        by_track_qa.setdefault(seg.track, []).append(seg)
        dur = max(0, seg.end_ms - seg.start_ms)
        if dur > 0 and seg.text.strip():
            o_cps = _grapheme_len(seg.text) / (dur / 1000.0)
            max_orig_cps = max(max_orig_cps, o_cps)
            tr_txt = seg.translations.get(plan.translation_language or "", "")
            if tr_txt and tr_txt.strip():
                t_cps = _grapheme_len(tr_txt) / (dur / 1000.0)
                max_tr_cps = max(max_tr_cps, t_cps)
        if seg.words:
            lead = seg.words[0].start_ms - seg.start_ms
            trail = seg.end_ms - seg.words[-1].end_ms
            if lead > 800 or trail > 800:
                loose_bound_seg_ids.append(seg.id)
    adjacent_dup_seg_ids: list[str] = []
    for track_segs in by_track_qa.values():
        track_segs.sort(key=lambda s: (s.start_ms, s.end_ms, s.id))
        for a, b in itertools.pairwise(track_segs):
            if a.text.strip() and a.text.strip().lower() == b.text.strip().lower():
                adjacent_dup_seg_ids.append(b.id)

    active_issues = [i for i in lint["issues"] if not i.get("accepted")]
    waived_issues = [i for i in lint["issues"] if i.get("accepted")]

    def _active_seg_ids(code: str, *, require_lang: bool = False) -> list[str]:
        out_ids: list[str] = []
        for item in active_issues:
            if str(item.get("code") or "") != code:
                continue
            if require_lang and not item.get("lang"):
                continue
            sid = item.get("seg_id")
            if sid:
                s_str = str(sid)
                if s_str not in out_ids:
                    out_ids.append(s_str)
        return out_ids

    tr_high_cps_ids = _active_seg_ids("HIGH_CPS", require_lang=True)
    stretched_word_ids = _active_seg_ids("STRETCHED_WORD")
    collapsed_span_ids = _active_seg_ids("ALIGN_COLLAPSED")
    internal_gap_ids = _active_seg_ids("INTERNAL_WORD_GAP")
    timing_squeeze_ids = _active_seg_ids("TIMING_SQUEEZE")
    glossary_leak_ids = _active_seg_ids("GLOSSARY_TERM_LEAK")
    split_tr_imbalance_ids = _active_seg_ids("SPLIT_TR_IMBALANCE")

    waived_by_code: dict[str, int] = {}
    waived_seg_ids: dict[str, list[str]] = {}
    for w_item in waived_issues:
        w_code = str(w_item.get("waived_code") or w_item.get("code") or "")
        if not w_code:
            continue
        waived_by_code[w_code] = waived_by_code.get(w_code, 0) + 1
        sid = w_item.get("seg_id")
        if sid:
            s_list = waived_seg_ids.setdefault(w_code, [])
            if str(sid) not in s_list:
                s_list.append(str(sid))

    issue_seg_ids = {
        k: v
        for k, v in {
            "HIGH_CPS": tr_high_cps_ids,
            "STRETCHED_WORD": stretched_word_ids,
            "ALIGN_COLLAPSED": collapsed_span_ids,
            "INTERNAL_WORD_GAP": internal_gap_ids,
            "TIMING_SQUEEZE": timing_squeeze_ids,
            "GLOSSARY_TERM_LEAK": glossary_leak_ids,
            "SPLIT_TR_IMBALANCE": split_tr_imbalance_ids,
            "LOOSE_BOUND": loose_bound_seg_ids,
            "ADJACENT_DUP": adjacent_dup_seg_ids,
        }.items()
        if v
    }

    qa_summary: dict[str, Any] = {
        "max_orig_cps": round(max_orig_cps, 2),
        "max_tr_cps": round(max_tr_cps, 2),
        "tr_high_cps_count": len(tr_high_cps_ids),
        "stretched_word_count": len(stretched_word_ids),
        "collapsed_span_count": len(collapsed_span_ids),
        "internal_gap_count": len(internal_gap_ids),
        "timing_squeeze_count": len(timing_squeeze_ids),
        "glossary_leak_count": len(glossary_leak_ids),
        "split_tr_imbalance_count": len(split_tr_imbalance_ids),
        "loose_bound_count": len(loose_bound_seg_ids),
        "adjacent_dup_count": len(adjacent_dup_seg_ids),
        "waived_count": len(waived_issues),
    }
    if waived_by_code:
        qa_summary["waived_by_code"] = waived_by_code
        qa_summary["waived_seg_ids"] = waived_seg_ids
    if issue_seg_ids:
        qa_summary["issue_seg_ids"] = issue_seg_ids

    payload: dict[str, Any] = {
        "ok": True,
        "workspace": str(ws.run_dir),
        "stage": stage,
        "revision": ir.revision,
        "display_mode": plan.display_mode,
        "bilingual_order": plan.bilingual_order,
        "translation_language": plan.translation_language,
        "fx_plan": resolved_fx_plan,
        "fx_plan_source": fx_plan_source,
        "delivery_status": delivery_status,
        "deliverable": not blockers,
        "blockers": blockers,
        "review_items": review_items,
        "stale": stale_stages,
        "coverage": coverage,
        "lint": {"ok": lint["ok"], "counts": lint["counts"]},
        "qa_summary": qa_summary,
        "storage": ws.storage_breakdown(),
        "artifact": artifact_info,
        **({"energy_qa": energy_qa_result} if energy_qa_result is not None else {}),
    }
    record_stage_metric(
        ws,
        "verify",
        duration_ms=round((time.perf_counter() - t0_verify) * 1000),
        extra={"delivery_status": delivery_status, "blockers": len(blockers)},
    )
    if strict and delivery_status == "blocked":
        raise SubhueError(
            "VERIFY_FAILED",
            f"delivery verification blocked ({len(blockers)} blocker(s))",
            details=payload,
        )
    if require_ready and delivery_status != "ready":
        raise SubhueError(
            "VERIFY_NOT_READY",
            f"delivery status is {delivery_status!r} (expected 'ready')",
            hint="resolve review_items or accept intentional FX calibration with `subhue fx-plan accept-baseline --reason ...`",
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
    check: bool = typer.Option(False, "--check", help="enforce all policy gates and exit non-zero when blocked"),
    non_interactive: bool = typer.Option(False, "--non-interactive", help="evaluate gates using unattended mode rules"),
    no_host_audio: bool = typer.Option(
        False, "--no-host-audio", help="declare that the host agent lacks audio/video modality (skip host_agent)"
    ),
    tier: str | None = typer.Option(
        None, "--tier", help="constrain ASR selection to a tier: cloud | host_agent | local"
    ),
    language: str | None = typer.Option(
        None, "--language", help="optional source language hint for candidate filtering"
    ),
    brief: bool = typer.Option(False, "--brief", help="emit a compact single-screen summary of key decisions"),
) -> None:
    return guarded(_impl_plan)(
        video,
        work_dir,
        profile_arg,
        provider,
        model,
        offline,
        display_mode,
        fx_plan,
        check,
        non_interactive,
        no_host_audio,
        tier,
        language,
        brief,
    )


def verify_cmd(
    video: str | None = typer.Option(None, "--for"),
    work_dir: str | None = typer.Option(None, "-w"),
    file: str | None = typer.Option(
        None, "--file", help="exported subtitle or burned/muxed media artifact to read back"
    ),
    fx_plan: str | None = typer.Option(None, "--fx-plan"),
    display_mode: str | None = typer.Option(None, "--display-mode", help="bilingual | original_only | translated_only"),
    bilingual_order: str | None = typer.Option(
        None,
        "--bilingual-order",
        help="tr_top (translation above source) | orig_top (source above translation); CLI override ignored for FX_BASELINE_DRIFT",
    ),
    strict: bool = typer.Option(
        False, "--strict", help="exit non-zero when delivery_status is blocked (needs_review stays exit 0)"
    ),
    require_ready: bool = typer.Option(False, "--require-ready", help="exit non-zero unless delivery_status is ready"),
    energy_qa: bool = typer.Option(False, "--energy-qa", help="check silent starts & truncated tails vs cached WAV"),
    energy_report: bool = typer.Option(False, "--energy-report", help="include ASCII RMS timeline report"),
) -> None:
    return guarded(_impl_verify)(
        video, work_dir, file, fx_plan, display_mode, strict, require_ready, bilingual_order, energy_qa, energy_report
    )


def register(app: typer.Typer) -> None:
    app.command("plan")(plan_cmd)
    app.command("verify")(verify_cmd)
