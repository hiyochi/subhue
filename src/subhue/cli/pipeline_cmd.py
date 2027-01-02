from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import typer

from ..core.config import (
    CLOUD_PROVIDERS,
    eligible_cloud_failover_providers,
    is_unattended,
    load_config,
    resolve_align_mode,
    resolve_profile,
    resolve_vocal_sep_stage,
    select_provider_from_chain,
)
from ..core.decision_matrix import normalize_decided_by, provider_tier_of
from ..core.local_select import (
    apply_explicit_model_override,
    is_valid_faster_whisper_model,
    is_valid_funasr_model,
    resolve_local_model_selection,
)
from ..core.workspace import STAGE_ORDER
from ..media.vocal_sep import separate_vocals
from ..providers.base import (
    ProviderContext,
    detect_keyterm_echoes,
    evaluate_keyterms,
)
from ..providers.cloud_asr import CloudAsrProvider
from ..providers.cohere_asr import CohereAsrProvider, resolve_cohere_asr_model
from ..providers.funasr import FunAsrProvider
from ..providers.funasr_nano import FunAsrNanoProvider
from ..providers.gemini import GeminiProvider
from ..providers.gemini import fill_blocked_chunks as _fill_blocked_chunks
from ..providers.gemini_transcribe import GeminiTranscribeProvider
from ..providers.haas_ja import HaasJaProvider
from ..providers.kanaria import KanariaProvider
from ..providers.moss_local import MossLocalProvider
from ..providers.qwen_asr import QwenAsrProvider, resolve_qwen_asr_model
from ..providers.whisper import WhisperProvider
from ..schema.ir import TranscriptIR
from ..schema.response import EXIT_DEPENDENCY, EXIT_POLICY, SubhueError
from .common import (
    guarded,
    project_dir,
    record_decision,
    record_stage_metric,
    seed_workspace_glossary,
    start_background,
    workspace_required,
)
from .compare_helpers import (
    _build_compare_windows,
    _is_proper_noun_variant,
    _normalize_compare_text,
)
from .host_agent_cmd import make_transcribe_subcommands
from .ir_builders import (
    apply_default_qwen_asr_model as _apply_default_qwen_asr_model,
)
from .ir_builders import (
    build_ir_from_output as _build_ir_from_output,
)
from .ir_builders import (
    build_ir_from_reference as _build_ir_from_reference,
)
from .ir_builders import (
    ensure_media as _ensure_media,
)
from .ir_builders import (
    resolve_center_channel as _resolve_center_channel,
)
from .ir_builders import (
    resolve_vocal_sep_engine as _resolve_vocal_sep_engine,
)
from .pipeline_stages import (
    impl_diarize as _impl_diarize,
)
from .pipeline_stages import (
    impl_format_layout as _impl_format_layout,
)
from .pipeline_stages import (
    impl_reconcile as _impl_reconcile,
)
from .pipeline_stages import (
    impl_refine_timing as _impl_refine_timing,
)
from .pipeline_stages import (
    impl_shift as _impl_shift,
)
from .pipeline_stages import (
    parse_keyterms as _parse_keyterms,
)
from .pipeline_stages import (
    workspace_for_transcribe as _workspace_for_transcribe,
)

_PROVIDER_FACTORIES = {
    "gemini": GeminiProvider,
    "gemini-transcribe": GeminiTranscribeProvider,
    "qwen3-asr": QwenAsrProvider,
    "faster-whisper": WhisperProvider,
    "funasr": FunAsrProvider,
    "funasr-nano": FunAsrNanoProvider,
    "kanaria": KanariaProvider,
    "haas-ja": HaasJaProvider,
    "moss-local": MossLocalProvider,
    "cohere-asr": CohereAsrProvider,
}


def _provider_for(name: str, cfg: dict[str, Any]):
    from ..providers.registry import all_provider_names, canonical_provider_name

    canonical = canonical_provider_name(name)
    if canonical == "host_agent":
        raise SubhueError(
            "HOST_AGENT_REQUIRES_SUBCOMMANDS",
            "host_agent uses the three-step protocol: prepare, ingest, assemble",
            hint="run `subhue transcribe prepare --for <video> --provider host_agent`",
        )
    factory = _PROVIDER_FACTORIES.get(canonical)
    if factory is not None:
        return factory()
    if canonical in {"deepgram", "assemblyai", "moss"}:
        return CloudAsrProvider(canonical)
    raise SubhueError(
        "UNKNOWN_PROVIDER",
        f"unknown provider: {name}",
        details={"options": list(all_provider_names(include_host=False))},
    )


def _resolve_profile_cfg(
    cfg: dict[str, Any],
    profile_arg: str,
    provider: str | None,
    model: str | None,
    *,
    offline: bool = False,
    language: str | None = None,
    no_host_audio: bool = False,
    tier: str | None = None,
) -> tuple[str, dict[str, Any], list[dict[str, str]]]:
    name, profile = resolve_profile(cfg, profile_arg)
    if not profile:
        available = sorted(cfg.get("profiles", {}).keys())
        raise SubhueError(
            "UNKNOWN_PROFILE",
            f"unknown profile: {profile_arg!r}",
            hint=f"choose one of: {', '.join(available)}",
            details={"profile": profile_arg, "options": available},
        )
    if model:
        profile["model"] = model
    _apply_default_qwen_asr_model(profile, cfg)
    if offline and provider and (provider in CLOUD_PROVIDERS or provider == "host_agent"):
        raise SubhueError(
            "OFFLINE_CONFLICT",
            f"--offline cannot be combined with explicit --provider {provider!r}",
            hint="remove --offline or pick a local provider (qwen3-asr, faster-whisper, funasr, cohere-asr)",
        )
    chosen, skipped = select_provider_from_chain(
        cfg,
        profile,
        project_dir=project_dir(),
        offline=offline,
        explicit_provider=provider,
        language=language,
        no_host_audio=no_host_audio,
        tier=tier,
    )
    if model:
        apply_explicit_model_override(profile, chosen, model)
    if chosen == "qwen3-asr" and model and resolve_qwen_asr_model(model) is None:
        raise SubhueError(
            "UNKNOWN_MODEL",
            f"unknown qwen3-asr model: {model!r}",
            hint="use qwen3-asr-0.6b, qwen3-asr-1.7b, a Hugging Face Qwen/* repo, or an existing local path",
            details={"options": ["qwen3-asr-0.6b", "qwen3-asr-1.7b"]},
        )
    if chosen in {"cohere-asr", "cohere", "cohere-transcribe"} and model and resolve_cohere_asr_model(model) is None:
        raise SubhueError(
            "UNKNOWN_MODEL",
            f"unknown cohere-asr model: {model!r}",
            hint="use cohere-transcribe-2.0 (2b), cohere-transcribe-2.0-nano (nano), a Hugging Face CohereLabs/* repo, or an existing local path",
            details={"options": ["cohere-transcribe-2.0", "cohere-transcribe-2.0-nano"]},
        )
    if chosen in {"faster-whisper", "whisper"} and model and not is_valid_faster_whisper_model(model):
        raise SubhueError(
            "UNKNOWN_MODEL",
            f"unknown faster-whisper model: {model!r}",
            hint="use tiny, base, small, medium, large-v2, large-v3, large-v3-turbo, distil-large-v3, a Hugging Face repo, or a local path",
            details={"options": ["small", "medium", "large-v3", "large-v3-turbo"]},
        )
    if chosen == "funasr" and model and not is_valid_funasr_model(model):
        raise SubhueError(
            "UNKNOWN_MODEL",
            f"unknown funasr model: {model!r}",
            hint="use paraformer-zh, paraformer-en, a funasr/* repo, or a local path",
            details={"options": ["paraformer-zh", "paraformer-en"]},
        )
    if chosen in {"gemini", "gemini-transcribe"} and model:
        from ..providers.registry import is_deprecated_gemini_model

        if is_deprecated_gemini_model(model):
            raise SubhueError(
                "DEPRECATED_MODEL",
                f"model {model!r} is deprecated by the Gemini API",
                hint=("use `gemini-helium` (multimodal) or `gemini-transcribe-1` (dedicated audio ASR) instead"),
            )
    selection = resolve_local_model_selection(cfg, profile, chosen, explicit_model=model)
    if selection.get("model"):
        profile["selected_model"] = selection["model"]
    profile["selection_reason"] = (
        selection["reason"]
        if (model or selection["reason"] != "provider_default" or not provider)
        else "explicit_provider"
    )
    profile["provider"] = chosen
    profile["selected_tier"] = provider_tier_of(chosen) or "local"
    return name, profile, skipped


def _impl_transcribe(
    video: str | None,
    work_dir: str | None,
    profile_arg: str = "auto",
    provider: str | None = None,
    model: str | None = None,
    language: str | None = None,
    resume: bool = False,
    vocal_sep: bool | None = None,
    fill_blocked_chunks: bool = False,
    center_channel: bool | None = None,
    offline: bool = False,
    skip_transcribe: bool = False,
    ref: str | None = None,
    ref_format: str = "inline",
    async_: bool = False,
    vocal_sep_engine: str | None = None,
    vocal_sep_model: str | None = None,
    keyterms: str | None = None,
    diarize: bool | None = None,
    num_speakers: int | None = None,
    auto_color: bool = False,
    diarize_model: str | None = None,
    cluster_method: str | None = None,
    no_host_audio: bool = False,
    tier: str | None = None,
    decided_by: str | None = None,
    decision_reason: str | None = None,
    overwrite: bool = False,
    run_name: str | None = None,
    compare: str | None = None,
    prefetch_shots: bool = False,
) -> dict[str, Any]:
    ws = (
        _workspace_for_transcribe(video, work_dir, run_name=run_name)
        if run_name
        else _workspace_for_transcribe(video, work_dir)
    )
    cfg = load_config(project_dir())
    t0 = time.perf_counter()
    if compare:
        if not ws.has_stage("01_raw"):
            raise SubhueError(
                "STAGE_MISSING",
                "01_raw not found; run `subhue transcribe` first before `--compare`",
            )
        provider = compare
        if profile_arg == "auto" and ws.manifest.get("profile"):
            profile_arg = str(ws.manifest["profile"])
        if vocal_sep is None and not ws.manifest.get("vocal_sep_engine"):
            vocal_sep = False
    if async_:
        return start_background(
            [
                "transcribe",
                *(["--for", video] if video else []),
                *(["-w", work_dir] if work_dir else []),
                "--profile",
                profile_arg,
                *(["--provider", provider] if provider else []),
                *(["--model", model] if model else []),
                *(["--language", language] if language else []),
                *(["--resume"] if resume else []),
                *(["--vocal-sep"] if vocal_sep is True else (["--no-vocal-sep"] if vocal_sep is False else [])),
                *(["--fill-blocked-chunks"] if fill_blocked_chunks else []),
                *(
                    ["--center-channel"]
                    if center_channel is True
                    else (["--no-center-channel"] if center_channel is False else [])
                ),
                *(["--offline"] if offline else []),
                *(["--skip-transcribe"] if skip_transcribe else []),
                *(["--ref", ref] if ref else []),
                *(["--ref-format", ref_format] if ref and ref_format != "inline" else []),
                *(["--vocal-sep-engine", vocal_sep_engine] if vocal_sep_engine else []),
                *(["--vocal-sep-model", vocal_sep_model] if vocal_sep_model else []),
                *(["--keyterms", keyterms] if keyterms else []),
                *(["--diarize"] if diarize is True else (["--no-diarize"] if diarize is False else [])),
                *(["--num-speakers", str(num_speakers)] if num_speakers is not None else []),
                *(["--auto-color"] if auto_color else []),
                *(["--diarize-model", diarize_model] if diarize_model else []),
                *(["--cluster-method", cluster_method] if cluster_method else []),
                *(["--no-host-audio"] if no_host_audio else []),
                *(["--tier", tier] if tier else []),
                *(["--decided-by", decided_by] if decided_by else []),
                *(["--decision-reason", decision_reason] if decision_reason else []),
                *(["--overwrite"] if overwrite else []),
                *(["--run-name", run_name] if run_name else []),
                *(["--compare", compare] if compare else []),
                *(["--prefetch-shots"] if prefetch_shots else []),
            ],
            workspace=ws,
            description=f"transcribe {ws.manifest.get('video', {}).get('name')}",
        )
    effective_overwrite = overwrite or bool(cfg.get("policies", {}).get("allow_overwrite", False))
    if not compare and not resume and not fill_blocked_chunks and ws.has_stage("01_raw") and not effective_overwrite:
        existing_raw = ws.load_stage("01_raw")
        raise SubhueError(
            "STAGE_EXISTS",
            f"01_raw already exists ({len(existing_raw.segments)} segment(s), provider={existing_raw.source.provider})",
            hint="pass `--overwrite` to replace 01_raw (a backup snapshot is saved), `--run-name <name>` for a separate workspace, or `--compare <provider>` to cross-check without overwriting",
            details={
                "stage": "01_raw",
                "existing_segments": len(existing_raw.segments),
                "existing_provider": existing_raw.source.provider,
            },
        )
    media = _ensure_media(ws, cfg)
    unattended, unattended_source = is_unattended(cfg)
    policies = cfg.get("policies", {})
    effective_profile_arg = profile_arg
    profile_fallback = str((cfg.get("defaults") or {}).get("profile_fallback") or "").strip()
    auto_decisions: list[dict[str, Any]] = []
    if profile_arg == "auto" and unattended and profile_fallback:
        effective_profile_arg = profile_fallback
        auto_decisions.append(
            {
                "kind": "profile_fallback",
                "value": profile_fallback,
                "source": unattended_source,
                "reason": "auto profile resolved to defaults.profile_fallback in unattended mode",
            }
        )
    profile_name, profile, skipped_providers = _resolve_profile_cfg(
        cfg,
        effective_profile_arg,
        provider,
        model,
        offline=offline,
        language=language,
        no_host_audio=no_host_audio,
        tier=tier,
    )
    use_center = _resolve_center_channel(media, profile, center_channel)
    prov_name = str(profile.get("provider") or "gemini")
    duration_min = (media.get("duration_ms") or 0) / 60_000.0
    if fill_blocked_chunks and not bool(policies.get("allow_policy_local_fallback", True)):
        raise SubhueError(
            "POLICY_LOCAL_FALLBACK_DISABLED",
            "local backfill for policy-blocked chunks is disabled by policies.allow_policy_local_fallback",
            exit_code=EXIT_POLICY,
            hint="enable policies.allow_policy_local_fallback in config.toml to backfill blocked chunks locally",
        )
    if unattended:
        if prov_name in CLOUD_PROVIDERS:
            cloud_limit = float(policies.get("confirm_cloud_over_minutes", 10))
            if duration_min > cloud_limit:
                raise SubhueError(
                    "DURATION_THRESHOLD_EXCEEDED",
                    f"source ({duration_min:.1f}m) exceeds confirm_cloud_over_minutes ({cloud_limit:g}m) in unattended mode",
                    exit_code=EXIT_POLICY,
                    hint="raise policies.confirm_cloud_over_minutes or switch to a local provider",
                    details={"duration_minutes": round(duration_min, 2), "limit_minutes": cloud_limit},
                )
        elif prov_name != "host_agent":
            local_limit = float(policies.get("confirm_local_over_minutes", 30))
            if duration_min > local_limit:
                raise SubhueError(
                    "DURATION_THRESHOLD_EXCEEDED",
                    f"source ({duration_min:.1f}m) exceeds confirm_local_over_minutes ({local_limit:g}m) in unattended mode",
                    exit_code=EXIT_POLICY,
                    hint="raise policies.confirm_local_over_minutes or choose a lighter profile",
                    details={"duration_minutes": round(duration_min, 2), "limit_minutes": local_limit},
                )
    sep_stage = resolve_vocal_sep_stage(profile, prov_name)
    sep_engine = _resolve_vocal_sep_engine(cfg, profile, vocal_sep_engine)
    sep_model = vocal_sep_model or profile.get("vocal_sep_model") or cfg.get("defaults", {}).get("vocal_sep_model")
    align_mode = resolve_align_mode(profile, prov_name)
    video_path = Path(ws.manifest["video"]["path"])
    if skip_transcribe:
        if not ref:
            raise SubhueError(
                "REFERENCE_REQUIRED",
                "--skip-transcribe requires --ref <lyrics>",
                hint="provide a reference lyrics file or remove --skip-transcribe",
            )
        ref_path = Path(ref).expanduser()
        if not ref_path.is_file():
            raise SubhueError("REFERENCE_NOT_FOUND", f"reference file not found: {ref_path}")
        ir, ref_warnings = _build_ir_from_reference(ws, media, ref_path, language=language, ref_format=ref_format)
        with ws.lock():
            ws.load_manifest()
            ws.write_stage("01_raw", ir)
            ws.manifest["profile"] = profile_name
            ws.manifest["provider"] = "reference"
            ws.manifest["align_mode"] = "direct"
            ws.manifest["reference_file"] = str(ref_path)
            ws.manifest["ref_format"] = ref_format
            ws.manifest["vocal_sep_engine"] = sep_engine
            if sep_model:
                ws.manifest["vocal_sep_model"] = str(sep_model)
            ws.manifest["transcribe_report"] = {
                "skipped": True,
                "reference_file": str(ref_path),
                "ref_format": ref_format,
            }
            ws.save_manifest()
        result: dict[str, Any] = {
            "ok": True,
            "workspace": str(ws.run_dir),
            "stage": "01_raw",
            "profile": profile_name,
            "provider": "reference",
            "align_mode": "direct",
            "ref_format": ref_format,
            "skipped_transcribe": True,
            "segments": len(ir.segments),
            "next": "run `subhue align` to refine word/line boundaries from audio",
        }
        warnings = list(ref_warnings)
        if not profile.get("skip_transcribe_if_ref"):
            warnings.append(
                f"profile {profile_name!r} does not set skip_transcribe_if_ref=true; "
                + "ensure source is pure studio audio with complete lyrics"
            )
        if warnings:
            result["warnings"] = warnings
        return result
    explicit_keyterms = _parse_keyterms(keyterms, None)
    keyterms_warnings: list[str] = []
    if (
        ref
        and not explicit_keyterms
        and prov_name in {"qwen3-asr", "faster-whisper", "funasr-nano", "kanaria", "haas-ja"}
    ):
        resolved_keyterms = []
        keyterms_warnings.append(
            f"skipped auto-extracting keyterms from --ref for {prov_name} to prevent prompt-echo hallucinations on "
            "instrumental intro/outro; pass explicit `--keyterms` if needed, or use "
            "`subhue align-lyrics --for <video> --ref <lyrics.txt>` for lyrics-first alignment"
        )
    else:
        resolved_keyterms = _parse_keyterms(keyterms, ref)
        if ref and prov_name in CLOUD_PROVIDERS:
            keyterms_warnings.append(
                "--ref only biases ASR keyterms and does not lock output to the reference lyrics; "
                "for known complete lyrics, use `subhue align-lyrics --for <video> --ref <lyrics.txt>`"
            )
    if resolved_keyterms and prov_name in CLOUD_PROVIDERS and not bool(policies.get("allow_keyterms_upload", True)):
        auto_decisions.append(
            {
                "kind": "keyterms_upload",
                "value": "stripped",
                "source": "config",
                "reason": f"omitted {len(resolved_keyterms)} keyterm(s) because policies.allow_keyterms_upload=false",
            }
        )
        keyterms_warnings.append(
            f"omitted {len(resolved_keyterms)} keyterm(s) because policies.allow_keyterms_upload=false"
        )
        resolved_keyterms = []
    ctx_extra: dict[str, Any] = {"language": language, "center_channel": use_center}
    if resolved_keyterms:
        ctx_extra["keyterms"] = resolved_keyterms
    if diarize is not None:
        ctx_extra["diarize"] = diarize
    if num_speakers is not None:
        ctx_extra["num_speakers"] = num_speakers
    if auto_color:
        ctx_extra["auto_color"] = True
    if diarize_model:
        ctx_extra["diarize_model"] = diarize_model
    if cluster_method:
        ctx_extra["cluster_method"] = cluster_method
    ctx = ProviderContext(
        cfg=cfg,
        profile=profile,
        workspace_dir=ws.run_dir,
        media_path=video_path,
        media=media,
        profile_name=profile_name,
        project_dir=ws.project_dir,
        resume=resume,
        extra=ctx_extra,
    )
    want_vocal_sep = vocal_sep if vocal_sep is not None else bool(profile.get("vocal_sep"))
    ctx.profile["vocal_sep"] = bool(want_vocal_sep)
    stems_info = None
    if not fill_blocked_chunks and want_vocal_sep and sep_stage == "pre_transcribe":
        stems_info = separate_vocals(
            ws.run_dir,
            video_path,
            cfg,
            offset_ms=int(media.get("audio_start_offset_ms") or 0),
            audio_stream_index=media.get("audio_stream_index"),
            engine=sep_engine,
            model_filename=str(sep_model) if sep_model else None,
        )
        ctx.media = {**media, "audio_start_offset_ms": 0}
    prefetch_job: dict[str, Any] | None = None
    if prefetch_shots and not compare and not skip_transcribe and media.get("has_video") and not media.get("is_vfr"):
        try:
            prefetch_job = start_background(
                ["prefetch-shots", "-w", str(ws.run_dir)],
                workspace=ws,
                description=f"prefetch-shots {ws.manifest.get('video', {}).get('name')}",
            ).get("job")
        except Exception:
            prefetch_job = None
    if fill_blocked_chunks:
        output = _fill_blocked_chunks(ctx)
        has_word_ts = bool(getattr(output, "capabilities", {}).get("has_word_timestamps", False))
    else:
        from ..providers.registry import get_provider_spec

        allow_failover = bool(policies.get("allow_cloud_failover", False))
        attempted: list[str] = [prov_name]
        failed_envs: set[str] = set()
        current_name = prov_name
        while True:
            prov = _provider_for(current_name, cfg)
            try:
                output = prov.transcribe(ctx)
                break
            except SubhueError as exc:
                if (
                    exc.error_code == "API_KEY_INVALID"
                    and exc.exit_code == EXIT_DEPENDENCY
                    and current_name in CLOUD_PROVIDERS
                ):
                    spec = get_provider_spec(current_name)
                    if spec and spec.env_var:
                        failed_envs.add(spec.env_var)
                    fallbacks = eligible_cloud_failover_providers(
                        cfg,
                        exclude=set(attempted),
                        exclude_env_vars=failed_envs,
                        project_dir=ws.project_dir,
                    )
                    if allow_failover and not provider and not compare and fallbacks:
                        nxt = fallbacks[0]
                        attempted.append(nxt)
                        auto_decisions.append(
                            {
                                "kind": "cloud_failover",
                                "value": {"from": current_name, "to": nxt},
                                "from": current_name,
                                "to": nxt,
                                "source": "policy",
                                "reason": f"{current_name} returned API_KEY_INVALID; switched to {nxt} (allow_cloud_failover=true)",
                            }
                        )
                        current_name = nxt
                        prov_name = nxt
                        ctx.profile = {**ctx.profile, "provider": nxt}
                        continue
                    if fallbacks and "fallback_options" not in exc.details:
                        exc.details["fallback_options"] = fallbacks
                raise
        out_caps = getattr(output, "capabilities", None)
        if isinstance(out_caps, dict) and "has_word_timestamps" in out_caps:
            has_word_ts = bool(out_caps["has_word_timestamps"])
        else:
            has_word_ts = bool(getattr(prov, "capabilities", {}).get("has_word_timestamps", False))
    if compare:
        import difflib

        base_ir = ws.load_stage("01_raw")
        cmp_ir = _build_ir_from_output(ws, media, output)
        base_text = " ".join(s.text.strip() for s in base_ir.segments if s.text.strip())
        cmp_text = " ".join(s.text.strip() for s in cmp_ir.segments if s.text.strip())
        similarity = round(difflib.SequenceMatcher(None, base_text.lower(), cmp_text.lower()).ratio(), 4)
        base_norm_text = _normalize_compare_text(base_text)
        cmp_norm_text = _normalize_compare_text(cmp_text)
        norm_similarity = round(difflib.SequenceMatcher(None, base_norm_text, cmp_norm_text).ratio(), 4)
        base_words = sum(len(s.words) for s in base_ir.segments)
        cmp_words = sum(len(s.words) for s in cmp_ir.segments)
        base_first = min((w.start_ms for s in base_ir.segments for w in s.words), default=None)
        cmp_first = min((w.start_ms for s in cmp_ir.segments for w in s.words), default=None)
        base_last = max((w.end_ms for s in base_ir.segments for w in s.words), default=None)
        cmp_last = max((w.end_ms for s in cmp_ir.segments for w in s.words), default=None)
        base_toks = base_text.split()
        cmp_toks = cmp_text.split()
        base_norms = ["".join(ch.lower() for ch in t if ch.isalnum()) for t in base_toks]
        cmp_norms = ["".join(ch.lower() for ch in t if ch.isalnum()) for t in cmp_toks]
        raw_diff_count = 0
        formatting_diffs: list[dict[str, Any]] = []
        proper_noun_diffs: list[dict[str, Any]] = []
        word_diffs: list[dict[str, Any]] = []
        for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, base_norms, cmp_norms).get_opcodes():
            if tag != "equal":
                raw_diff_count += 1
                b_slice = " ".join(base_toks[i1:i2])
                c_slice = " ".join(cmp_toks[j1:j2])
                b_joined = "".join(base_norms[i1:i2])
                c_joined = "".join(cmp_norms[j1:j2])
                if base_norms[i1:i2] == cmp_norms[j1:j2]:
                    continue
                item = {
                    "op": tag,
                    "baseline": b_slice,
                    "candidate": c_slice,
                }
                if b_joined == c_joined:
                    formatting_diffs.append(item)
                elif tag == "replace" and _is_proper_noun_variant(b_slice, c_slice):
                    proper_noun_diffs.append({**item, "diff_kind": "proper_noun_variant"})
                else:
                    word_diffs.append(item)
        final_ir_cmp: TranscriptIR | None = None
        for cand_stage in reversed(STAGE_ORDER):
            if cand_stage != "01_raw" and ws.has_stage(cand_stage):
                try:
                    final_ir_cmp = ws.load_stage(cand_stage)
                    break
                except Exception:
                    continue
        window_diffs = _build_compare_windows(base_ir, cmp_ir, final_ir=final_ir_cmp)
        candidate_dir = ws.run_dir / "compare"
        candidate_dir.mkdir(parents=True, exist_ok=True)
        safe_prov = "".join(ch if ch.isalnum() or ch in {"-", "_"} else "_" for ch in str(output.provider))
        candidate_path = candidate_dir / f"{safe_prov}.json"
        from ..core.workspace import write_json_atomic

        write_json_atomic(candidate_path, cmp_ir.model_dump(mode="json"))
        return {
            "ok": True,
            "mode": "compare",
            "workspace": str(ws.run_dir),
            "baseline_unchanged": True,
            "candidate_path": str(candidate_path),
            "baseline": {
                "provider": base_ir.source.provider,
                "segments": len(base_ir.segments),
                "word_count": base_words,
                "first_word_ms": base_first,
                "last_word_ms": base_last,
            },
            "candidate": {
                "provider": output.provider,
                "model": output.model,
                "segments": len(cmp_ir.segments),
                "word_count": cmp_words,
                "first_word_ms": cmp_first,
                "last_word_ms": cmp_last,
            },
            "text_similarity": similarity,
            "normalized_similarity": norm_similarity,
            "timing_delta_ms": {
                "first_word": (cmp_first - base_first) if (cmp_first is not None and base_first is not None) else None,
                "last_word": (cmp_last - base_last) if (cmp_last is not None and base_last is not None) else None,
            },
            "raw_diff_count": raw_diff_count,
            "formatting_diff_count": len(formatting_diffs),
            "formatting_diffs": formatting_diffs[:50],
            "proper_noun_diff_count": len(proper_noun_diffs),
            "proper_noun_diffs": proper_noun_diffs[:50],
            "window_diff_count": len(window_diffs),
            "window_diffs_truncated": len(window_diffs) > 50,
            "content_window_diff_count": sum(1 for r in window_diffs if r["diff_kind"] == "content"),
            "window_diffs": window_diffs[:50],
            "diff_count": len(word_diffs),
            "diffs": word_diffs[:50],
            "next": (
                "01_raw was NOT modified; inspect full side-by-side timeline diffs via "
                "`subhue view --with-compare --window START:END`, or pass `--overwrite`/`--run-name` to keep candidate"
                if len(window_diffs) > 50
                else "01_raw was NOT modified; run `subhue view --with-compare` to inspect side-by-side, or pass `--overwrite`/`--run-name` to keep candidate"
            ),
        }
    replaced_stage: dict[str, Any] | None = None
    with ws.lock():
        ws.load_manifest()
        ir = _build_ir_from_output(ws, media, output)
        if ws.has_stage("01_raw"):
            prev_raw = ws.load_stage("01_raw")
            backup = ws.backup_stage("01_raw", "transcribe_overwrite")
            replaced_stage = {
                "previous_segments": len(prev_raw.segments),
                "new_segments": len(ir.segments),
                "previous_provider": prev_raw.source.provider,
                "new_provider": output.provider,
                "backup": backup,
            }
        ws.write_stage("01_raw", ir)
        ws.manifest["profile"] = profile_name
        ws.manifest["provider"] = output.provider
        ws.manifest["align_mode"] = align_mode
        if profile.get("vocal_sep"):
            ws.manifest["vocal_sep_engine"] = sep_engine
            if sep_model:
                ws.manifest["vocal_sep_model"] = str(sep_model)
        else:
            ws.manifest.pop("vocal_sep_engine", None)
            ws.manifest.pop("vocal_sep_model", None)
        if output.provider == "qwen3-asr" and output.model:
            ws.manifest["qwen_asr_model"] = output.model
        else:
            ws.manifest.pop("qwen_asr_model", None)
        ws.manifest["transcribe_report"] = output.report
        ws.save_manifest()
        prefetch_job: dict[str, Any] | None = None
    if prefetch_shots and not compare and not skip_transcribe and media.get("has_video") and not media.get("is_vfr"):
        try:
            prefetch_job = start_background(
                ["prefetch-shots", "-w", str(ws.run_dir)],
                workspace=ws,
                description=f"prefetch-shots {ws.manifest.get('video', {}).get('name')}",
            ).get("job")
        except Exception:
            prefetch_job = None
    if fill_blocked_chunks:
        (ws.run_dir / "chunks" / "meta" / "gemini_state.json").unlink(missing_ok=True)
        (ws.run_dir / "chunks" / "gemini_state.json").unlink(missing_ok=True)
    from ..providers.registry import provider_recipients_map

    recipient_map = provider_recipients_map()
    data_policy = {
        "allow_cloud_upload": bool(cfg.get("policies", {}).get("allow_cloud_upload", True)),
        "offline": bool(offline),
        "will_upload_media": output.provider in CLOUD_PROVIDERS or output.provider == "host_agent",
        "recipient": recipient_map.get(output.provider, "local (no media upload)"),
    }
    default_source = "human" if (provider or model or tier) else ("policy" if unattended else "default")
    decided_by_val = normalize_decided_by(decided_by, fallback=default_source)
    decision_reason_val = str(decision_reason or profile.get("selection_reason") or "").strip()
    decision_summary = {
        "tier": profile.get("selected_tier") or provider_tier_of(output.provider) or "local",
        "provider": output.provider,
        "model": output.model,
        "decided_by": decided_by_val,
        "reason": decision_reason_val,
    }
    record_decision(
        ws,
        "transcribe",
        "asr_selection",
        {"tier": decision_summary["tier"], "provider": output.provider, "model": output.model},
        source=decided_by_val,
        reason=decision_reason_val,
    )
    has_long_seg = any((s.end_ms - s.start_ms) > 7000 for s in ir.segments if s.text.strip())
    single_long_seg = len([s for s in ir.segments if s.text.strip()]) == 1 and has_long_seg
    needs_resegment_after = has_long_seg and (not has_word_ts or output.provider in {"qwen3-asr", "funasr-nano"})
    raw_aligner = str(profile.get("aligner") or "").strip()
    if raw_aligner and raw_aligner != "auto":
        target_aligner = raw_aligner
    elif output.provider == "moss" or profile_name in {
        "live_concert",
        "live_concert_local",
        "live_concert_agent",
        "studio_mv",
    }:
        target_aligner = "ctc"
    else:
        target_aligner = raw_aligner or "auto"
    if not has_word_ts:
        align_args: dict[str, Any] = {"aligner": target_aligner}
        if needs_resegment_after:
            align_args["resegment"] = True
        reason = (
            "single_long_segment_without_word_timestamps"
            if single_long_seg
            else (
                "chunk_level_segments_without_word_timestamps" if needs_resegment_after else "missing_word_timestamps"
            )
        )
        next_cmd_hint = (
            f"subhue align --aligner {target_aligner} --resegment"
            if needs_resegment_after
            else f"subhue align --aligner {target_aligner}"
        )
        next_text = (
            f"merge speakers / reconcile reference if needed, then run `{next_cmd_hint}` "
            "before `subhue refine-timing` (which freezes structure)"
        )
        next_action: dict[str, Any] = {"command": "align", "args": align_args, "reason": reason}
    elif needs_resegment_after:
        next_text = "run `subhue resegment` / `subhue reconcile --ref <file> --propose` before `subhue refine-timing`"
        next_action = {"command": "resegment", "args": {}, "reason": "long_segments_need_splitting"}
    else:
        next_text = (
            "if you need sentence splitting or reference reconcile, run `subhue resegment` / "
            "`subhue reconcile --ref <file> --propose` before `subhue refine-timing`"
        )
        next_action = {"command": "refine-timing", "args": {}, "reason": "ready_for_timing_refinement"}
    result_payload: dict[str, Any] = {
        "ok": True,
        "workspace": str(ws.run_dir),
        "stage": "01_raw",
        "profile": profile_name,
        "tier": decision_summary["tier"],
        "provider": output.provider,
        "model": output.model,
        "selection_reason": profile.get("selection_reason"),
        "decision": decision_summary,
        "align_mode": align_mode,
        "vocal_sep_stage": sep_stage,
        "vocal_sep_engine": sep_engine if profile.get("vocal_sep") else None,
        "skipped_providers": skipped_providers,
        "data_policy": data_policy,
        "segments": len(ir.segments),
        "speakers": list(ir.speakers),
        "report": output.report,
        "stems": stems_info,
        "keyterms_used": len(resolved_keyterms),
        "keyterms_applied": (
            int(output.report["keyterms_applied"])
            if isinstance(output.report, dict) and output.report.get("keyterms_applied") is not None
            else 0
        ),
        "next": next_text,
        "next_action": next_action,
    }
    if resolved_keyterms:
        glossary_seeded = seed_workspace_glossary(ws, resolved_keyterms)
        if glossary_seeded > 0:
            result_payload["glossary_seeded"] = glossary_seeded
            result_payload["glossary_path"] = str(ws.run_dir / "glossary.json")
    if isinstance(output.report, dict) and output.report.get("keyterms_ignored_reason"):
        result_payload["keyterms_ignored_reason"] = output.report["keyterms_ignored_reason"]
    if resolved_keyterms and not (isinstance(output.report, dict) and output.report.get("keyterms_ignored_reason")):
        kt_echoes = detect_keyterm_echoes(
            resolved_keyterms,
            [(s.id, s.text, s.start_ms, s.end_ms, s.confidence) for s in ir.segments],
            media_duration_ms=int(media.get("duration_ms") or 0) or None,
        )
        echo_ids = {str(e["seg_id"]) for e in kt_echoes if e.get("seg_id")}
        non_echo_segs = [(s.id, s.text) for s in ir.segments if s.id not in echo_ids]
        kt_eval = evaluate_keyterms(resolved_keyterms, non_echo_segs)
        if kt_echoes:
            kt_eval["keyterms_echoes"] = kt_echoes
            kt_eval["keyterms_excluded_echo_seg_ids"] = sorted(echo_ids)
            result_payload.setdefault("warnings", []).append(
                f"{len(kt_echoes)} possible keyterm prompt-echo segment(s) detected and excluded from keyterms_hit "
                f"({', '.join(e['seg_id'] for e in kt_echoes[:5])}); inspect and delete via `proofread` if hallucinated"
            )
        result_payload.update(kt_eval)
        with ws.lock():
            ws.load_manifest()
            rep = dict(ws.manifest.get("transcribe_report") or {})
            rep.update(kt_eval)
            ws.manifest["transcribe_report"] = rep
            ws.save_manifest()
    if isinstance(output.report, dict) and output.report.get("diarization"):
        result_payload["diarization"] = output.report["diarization"]
    for dec in auto_decisions:
        record_decision(ws, "transcribe", dec["kind"], dec["value"], source=dec["source"], reason=dec["reason"])
    if auto_decisions:
        result_payload["auto_decisions"] = auto_decisions
    if prefetch_job is not None:
        result_payload["prefetch_shots_job"] = prefetch_job
    if replaced_stage is not None:
        result_payload["replaced_stage"] = replaced_stage
        result_payload.setdefault("warnings", []).append(
            f"replaced 01_raw: {replaced_stage['previous_segments']} -> {replaced_stage['new_segments']} segment(s) "
            f"(backup saved to {replaced_stage['backup']})"
        )
    if keyterms_warnings:
        result_payload.setdefault("warnings", []).extend(keyterms_warnings)
    if isinstance(output.report, dict) and output.report.get("repeated_chunks"):
        rep_chunks = output.report["repeated_chunks"]
        result_payload.setdefault("warnings", []).append(
            f"{len(rep_chunks)} chunk(s) still contain ASR repetition loops; inspect 01_raw before running `align`/`resegment` "
            "(or clean them with `proofread` `delete_segment`)"
        )
        result_payload["repeated_chunks"] = rep_chunks
    transcribe_extra: dict[str, Any] = {"provider": output.provider, "model": output.model}
    if ctx.extra.get("_audio_extract_ms") is not None:
        transcribe_extra["audio_extract_ms"] = int(ctx.extra["_audio_extract_ms"])
    if ctx.extra.get("_audio_reused") is not None:
        transcribe_extra["audio_reused"] = bool(ctx.extra["_audio_reused"])
    if isinstance(output.report, dict) and isinstance(output.report.get("worker_metrics"), dict):
        transcribe_extra.update(output.report["worker_metrics"])
    record_stage_metric(
        ws,
        "transcribe",
        duration_ms=round((time.perf_counter() - t0) * 1000),
        media_duration_ms=int(media.get("duration_ms") or 0) or None,
        extra=transcribe_extra,
    )
    return result_payload


def reconcile_cmd(
    video: str | None = typer.Option(None, "--for"),
    work_dir: str | None = typer.Option(None, "-w"),
    ref: str = typer.Option(..., "--ref", help="reference lyrics / script file"),
    ref_format: str = typer.Option("inline", "--ref-format", help="inline | interleaved | monolingual"),
    ref_kind: str = typer.Option("auto", "--ref-kind", help="auto | speech | singing"),
    propose: bool = typer.Option(True, "--propose/--no-propose"),
) -> None:
    if not propose:
        raise typer.BadParameter("only --propose is supported in this release")
    return guarded(_impl_reconcile)(video, work_dir, ref, ref_format, ref_kind)


def refine_timing_cmd(
    video: str | None = typer.Option(None, "--for"),
    work_dir: str | None = typer.Option(None, "-w"),
    lock_singing: bool | None = typer.Option(None, "--lock-singing/--no-lock-singing"),
    shots: bool = typer.Option(True, "--shots/--no-shots"),
    freeze: bool = typer.Option(True, "--freeze/--no-freeze", help="lock segment structure after refine-timing"),
    preserve_cues: bool = typer.Option(
        False,
        "--preserve-cues",
        "--no-resplit",
        help="lock existing cue boundaries and skip automatic pause-based splitting",
    ),
    pause_ms: int = typer.Option(
        300, "--pause-ms", min=50, help="inter-word pause threshold for speech splitting (ms)"
    ),
    resplit: bool = typer.Option(
        False,
        "--resplit",
        help="allow pause-based splitting even on agent-grouped or manually timed cues",
    ),
    async_: bool = typer.Option(False, "--async", help="run refine-timing in the background"),
    shots_fps: float = typer.Option(
        10.0,
        "--shots-fps",
        min=0.0,
        help="frame rate for shot-cut detection (default 10.0; 0 decodes every frame)",
    ),
) -> None:
    return guarded(_impl_refine_timing)(
        video, work_dir, lock_singing, shots, freeze, preserve_cues, pause_ms, async_, resplit, shots_fps
    )


def prefetch_shots_cmd(
    video: str | None = typer.Option(None, "--for"),
    work_dir: str | None = typer.Option(None, "-w"),
    threshold: float = typer.Option(5.0, "--threshold", min=0.1, help="scdet threshold"),
    scale_width: int = typer.Option(320, "--scale-width", min=0, help="downscale width before scdet (0 = native)"),
    fps: float = typer.Option(10.0, "--fps", min=0.0, help="sampling fps for scdet (default 10.0; 0 = full fps)"),
    async_: bool = typer.Option(False, "--async", help="run shot detection in the background"),
) -> None:
    from .pipeline_stages import impl_prefetch_shots

    return guarded(impl_prefetch_shots)(
        video,
        work_dir,
        threshold=threshold,
        scale_width=scale_width,
        fps=fps,
        async_=async_,
    )


def unfreeze_cmd(
    video: str | None = typer.Option(None, "--for"),
    work_dir: str | None = typer.Option(None, "-w"),
) -> None:
    from .pipeline_stages import impl_unfreeze

    return guarded(impl_unfreeze)(video, work_dir)


def resegment_cmd(
    video: str | None = typer.Option(None, "--for"),
    work_dir: str | None = typer.Option(None, "-w"),
    max_duration_ms: int = typer.Option(5500, "--max-duration-ms", min=1000, help="target max cue duration in ms"),
    pause_ms: int = typer.Option(450, "--pause-ms", min=50, help="split on inter-word pause >= this threshold (ms)"),
    min_duration_ms: int = typer.Option(
        600, "--min-duration-ms", min=0, help="min cue duration before hard-punct split"
    ),
    max_chars: int = typer.Option(0, "--max-chars", min=0, help="max chars per cue (0 = auto: 24 CJK / 68 Latin)"),
    include_singing: bool = typer.Option(False, "--include-singing/--speech-only", help="also split singing segments"),
    use_sbd: bool = typer.Option(
        False, "--sbd/--no-sbd", help="optionally split overlong punctuation-sparse cues with an ONNX SBD model"
    ),
    sbd_model: str | None = typer.Option(None, "--sbd-model", help="path to optional ONNX sentence-boundary model"),
    strategy: str = typer.Option("auto", "--strategy", help="auto | agent"),
    prepare: bool = typer.Option(False, "--prepare", help="export word-indexed segments JSON for agent splitting"),
    apply_path: str | None = typer.Option(None, "--apply", help="path to agent boundaries JSON"),
    fx_plan: str | None = typer.Option(None, "--fx-plan", help="optional fx_plan.json for bilingual max_chars budget"),
    only_long: bool = typer.Option(
        False,
        "--only-long",
        help="with --strategy agent --prepare, emit only speech/singing segments longer than 7s",
    ),
    dry_run: bool = typer.Option(
        False,
        "--dry-run",
        help="preview segment count and diff without writing changes (works even when frozen)",
    ),
    merge_short: bool = typer.Option(
        True,
        "--merge-short/--no-merge-short",
        help="automatically absorb ultra-short or 1-word fragments into adjacent cues",
    ),
    from_aligned: bool = typer.Option(
        False,
        "--from-aligned",
        "--reset",
        help="restore and resegment from the saved pre-resegment 04_aligned backup without re-running `align --force`",
    ),
    style: str | None = typer.Option(
        None,
        "--style",
        help="optional preset for auto resegment: default | commentary (pause_ms=700, max_duration_ms=7500, merge_short=True, regroup=True)",
    ),
    use_boundary_model: bool = typer.Option(
        True,
        "--use-boundary-model/--no-boundary-model",
        help="auto-use cached multilingual ONNX boundary/punctuation model (punct-multilingual-small) when available",
    ),
    boundary_model: str | None = typer.Option(
        None,
        "--boundary-model",
        help="explicit path to a multilingual ONNX punctuation/boundary model directory",
    ),
    regroup: bool | None = typer.Option(
        None,
        "--regroup/--no-regroup",
        help="regroup words across existing segment boundaries via global DP (defaults to true for --style commentary)",
    ),
    use_prosody: bool = typer.Option(
        True,
        "--use-prosody/--no-prosody",
        help="fuse acoustic energy-valley and voiced pitch-reset cues from cached 16 kHz WAV into DP boundary scores",
    ),
) -> None:
    from .pipeline_stages import impl_resegment

    return guarded(impl_resegment)(
        video,
        work_dir,
        max_duration_ms,
        pause_ms,
        min_duration_ms,
        max_chars,
        include_singing,
        use_sbd,
        sbd_model,
        strategy,
        prepare,
        apply_path,
        fx_plan,
        only_long,
        dry_run,
        merge_short,
        from_aligned,
        style,
        use_boundary_model,
        boundary_model,
        regroup,
        use_prosody,
    )


def format_layout_cmd(
    video: str | None = typer.Option(None, "--for"),
    work_dir: str | None = typer.Option(None, "-w"),
    aspect: str | None = typer.Option(None, "--aspect", help="landscape | portrait | square"),
    max_units: float | None = typer.Option(
        None, "--max-units", help="override max line width units for both orig and translation"
    ),
    orig_max_units: float | None = typer.Option(
        None, "--orig-max-units", help="override max line width units for original text"
    ),
    tr_max_units: float | None = typer.Option(
        None, "--tr-max-units", help="override max line width units for translation text"
    ),
    fx_plan: str | None = typer.Option(
        None, "--fx-plan", help="derive max line width units from real pixel budget and font sizes in fx_plan.json"
    ),
    lint: bool = typer.Option(False, "--lint", help="chain `lint` immediately after format-layout"),
    cps_relief: bool = typer.Option(
        False,
        "--cps-relief",
        help="extend cue end_ms into trailing silence (without changing text) to reduce rendered HIGH_CPS",
    ),
    cps_relief_max_ms: int = typer.Option(
        1200,
        "--cps-relief-max-ms",
        min=100,
        max=5000,
        help="maximum trailing extension per cue in ms for --cps-relief",
    ),
) -> None:
    return guarded(_impl_format_layout)(
        video, work_dir, aspect, max_units, orig_max_units, tr_max_units, lint, fx_plan, cps_relief, cps_relief_max_ms
    )


def diarize_cmd(
    video: str | None = typer.Option(None, "--for"),
    work_dir: str | None = typer.Option(None, "-w"),
    num_speakers: int | None = typer.Option(None, "--num-speakers", min=1, help="expected number of speakers"),
    threshold: float = typer.Option(0.55, "--threshold", help="cosine similarity threshold for auto clustering"),
    max_speakers: int = typer.Option(12, "--max-speakers", min=1, help="upper bound when auto-counting speakers"),
    auto_color: bool = typer.Option(
        False, "--auto-color/--no-auto-color", help="assign default high-contrast colors to uncolored speakers"
    ),
    diarize_model: str = typer.Option(
        "cam++", "--diarize-model", help="campplus | wespeaker-resnet293 | nemotron-3-diarization"
    ),
    cluster_method: str = typer.Option("ward", "--cluster-method", help="ward | spectral | kmeans | agglomerative"),
    async_: bool = typer.Option(False, "--async"),
) -> None:
    if async_:
        ws = workspace_required(video, work_dir)
        guarded(start_background)(
            [
                "diarize",
                *(["--for", video] if video else []),
                *(["-w", work_dir] if work_dir else []),
                *(["--num-speakers", str(num_speakers)] if num_speakers is not None else []),
                "--threshold",
                str(threshold),
                "--max-speakers",
                str(max_speakers),
                "--diarize-model",
                diarize_model,
                "--cluster-method",
                cluster_method,
                *(["--auto-color"] if auto_color else []),
            ],
            workspace=ws,
            description=f"diarize {ws.manifest.get('video', {}).get('name')}",
        )
        return
    return guarded(_impl_diarize)(
        video,
        work_dir,
        num_speakers=num_speakers,
        threshold=threshold,
        max_speakers=max_speakers,
        auto_color=auto_color,
        diarize_model=diarize_model,
        cluster_method=cluster_method,
    )


def shift_cmd(
    video: str | None = typer.Option(None, "--for"),
    work_dir: str | None = typer.Option(None, "-w"),
    offset_ms: int = typer.Option(0, "--offset-ms"),
    section: str | None = typer.Option(None, "--section"),
) -> None:
    if offset_ms == 0:
        raise typer.BadParameter("--offset-ms must be non-zero")
    return guarded(_impl_shift)(video, work_dir, offset_ms, section)


def _build_transcribe_app() -> typer.Typer:
    sub = typer.Typer(add_completion=False, pretty_exceptions_enable=False)

    @sub.callback(invoke_without_command=True)
    def _callback(
        ctx: typer.Context,
        video: str | None = typer.Option(None, "--for"),
        work_dir: str | None = typer.Option(None, "-w"),
        profile_arg: str = typer.Option("auto", "--profile"),
        provider: str | None = typer.Option(None, "--provider"),
        model: str | None = typer.Option(None, "--model"),
        language: str | None = typer.Option(None, "--language"),
        resume: bool = typer.Option(False, "--resume"),
        vocal_sep: bool | None = typer.Option(None, "--vocal-sep/--no-vocal-sep"),
        fill_blocked_chunks: bool = typer.Option(False, "--fill-blocked-chunks"),
        center_channel: bool | None = typer.Option(None, "--center-channel/--no-center-channel"),
        offline: bool = typer.Option(False, "--offline"),
        skip_transcribe: bool = typer.Option(False, "--skip-transcribe"),
        ref: str | None = typer.Option(None, "--ref"),
        ref_format: str = typer.Option("inline", "--ref-format", help="inline | interleaved | monolingual"),
        async_: bool = typer.Option(False, "--async"),
        vocal_sep_engine: str | None = typer.Option(None, "--vocal-sep-engine", help="demucs | audio-separator"),
        vocal_sep_model: str | None = typer.Option(
            None, "--vocal-sep-model", help="model filename for audio-separator"
        ),
        keyterms: str | None = typer.Option(None, "--keyterms", help="comma-separated hotwords for ASR (e.g. MOSS)"),
        diarize: bool | None = typer.Option(
            None, "--diarize/--no-diarize", help="enable local offline speaker diarization (funasr/campplus)"
        ),
        num_speakers: int | None = typer.Option(
            None, "--num-speakers", min=1, help="expected number of speakers for diarization"
        ),
        auto_color: bool = typer.Option(
            False, "--auto-color/--no-auto-color", help="assign default high-contrast colors to uncolored speakers"
        ),
        diarize_model: str | None = typer.Option(
            None,
            "--diarize-model",
            help="campplus | wespeaker-resnet293 | nemotron-3-diarization (defaults to campplus)",
        ),
        cluster_method: str | None = typer.Option(
            None, "--cluster-method", help="ward | spectral | kmeans | agglomerative (defaults to ward)"
        ),
        no_host_audio: bool = typer.Option(
            False, "--no-host-audio", help="declare that the host agent lacks audio/video modality (skip host_agent)"
        ),
        tier: str | None = typer.Option(
            None, "--tier", help="constrain ASR selection to a tier: cloud | host_agent | local"
        ),
        decided_by: str | None = typer.Option(
            None, "--decided-by", help="decision actor for manifest audit: human | agent | policy | default"
        ),
        decision_reason: str | None = typer.Option(
            None, "--decision-reason", help="optional short reason recorded with the ASR selection decision"
        ),
        overwrite: bool = typer.Option(
            False, "--overwrite", help="allow replacing an existing 01_raw (creates a backup snapshot first)"
        ),
        run_name: str | None = typer.Option(
            None, "--run-name", help="create/use a separate named workspace run instead of overwriting 01_raw"
        ),
        compare: str | None = typer.Option(
            None,
            "--compare",
            help="cross-check existing 01_raw against another provider without overwriting 01_raw",
        ),
        prefetch_shots: bool = typer.Option(
            False,
            "--prefetch-shots",
            help="start CPU shot-cut detection in the background while transcription runs",
        ),
    ) -> None:
        if ctx.invoked_subcommand is not None:
            return
        guarded(_impl_transcribe)(
            video,
            work_dir,
            profile_arg,
            provider,
            model,
            language,
            resume,
            vocal_sep,
            fill_blocked_chunks,
            center_channel,
            offline,
            skip_transcribe,
            ref,
            ref_format,
            async_,
            vocal_sep_engine,
            vocal_sep_model,
            keyterms,
            diarize,
            num_speakers,
            auto_color,
            diarize_model,
            cluster_method,
            no_host_audio,
            tier,
            decided_by,
            decision_reason,
            overwrite,
            run_name,
            compare,
            prefetch_shots,
        )

    make_transcribe_subcommands(sub, _resolve_profile_cfg)
    return sub


def register(app: typer.Typer) -> None:
    app.add_typer(_build_transcribe_app(), name="transcribe")
    app.command("reconcile")(reconcile_cmd)
    app.command("resegment")(resegment_cmd)
    app.command("prefetch-shots")(prefetch_shots_cmd)
    app.command("refine-timing")(refine_timing_cmd)
    app.command("unfreeze")(unfreeze_cmd)
    app.command("format-layout")(format_layout_cmd)
    app.command("diarize")(diarize_cmd)
    app.command("shift")(shift_cmd)
