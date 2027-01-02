from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import typer

from ..align import resolve_aligner, run_alignment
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
from ..core.workspace import STAGE_ORDER, Workspace
from ..media.chunker import detect_speech_intervals_auto
from ..media.ffmpeg import extract_audio
from ..media.vocal_sep import separate_vocals
from ..providers.base import (
    ProviderContext,
    _audio_cache_matches,
    _write_audio_cache_sig,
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
from ..providers.qwen_asr import QwenAsrProvider, resolve_qwen_asr_model, select_qwen_asr_model
from ..providers.whisper import WhisperProvider
from ..schema.ir import TranscriptIR
from ..schema.response import EXIT_DEPENDENCY, EXIT_POLICY, SubhueError
from .common import (
    guarded,
    project_dir,
    record_decision,
    record_stage_metric,
    require_fresh,
    seed_workspace_glossary,
    start_background,
    workspace_required,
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


_COMPARE_CONTRACTIONS: dict[str, str] = {
    "don't": "do not",
    "doesn't": "does not",
    "didn't": "did not",
    "can't": "can not",
    "cannot": "can not",
    "won't": "will not",
    "isn't": "is not",
    "aren't": "are not",
    "wasn't": "was not",
    "weren't": "were not",
    "i'm": "i am",
    "you're": "you are",
    "we're": "we are",
    "they're": "they are",
    "it's": "it is",
    "that's": "that is",
    "there's": "there is",
    "gonna": "going to",
    "wanna": "want to",
    "gotta": "got to",
    "kinda": "kind of",
}
_COMPARE_NUM_WORDS: dict[str, str] = {
    "zero": "0",
    "one": "1",
    "two": "2",
    "three": "3",
    "four": "4",
    "five": "5",
    "six": "6",
    "seven": "7",
    "eight": "8",
    "nine": "9",
    "ten": "10",
    "eleven": "11",
    "twelve": "12",
    "thirteen": "13",
    "fourteen": "14",
    "fifteen": "15",
    "sixteen": "16",
    "seventeen": "17",
    "eighteen": "18",
    "nineteen": "19",
    "twenty": "20",
    "thirty": "30",
    "forty": "40",
    "fifty": "50",
    "sixty": "60",
    "seventy": "70",
    "eighty": "80",
    "ninety": "90",
}


def _normalize_compare_text(text: str) -> str:
    """Normalize punctuation, thousands commas, contractions, and simple number words for ASR comparison."""
    import re

    s = (text or "").lower().replace("’", "'")
    s = re.sub(r"(?<=\d),(?=\d{3}\b)", "", s)
    raw_toks = s.split()
    out: list[str] = []
    for tok in raw_toks:
        clean = tok.strip('.,!?;:"()[]{}—–-')
        if not clean:
            continue
        if clean in _COMPARE_CONTRACTIONS:
            out.extend(_COMPARE_CONTRACTIONS[clean].split())
            continue
        alnum = "".join(ch for ch in clean if ch.isalnum())
        if not alnum:
            continue
        out.append(_COMPARE_NUM_WORDS.get(alnum, alnum))
    return " ".join(out)


def _is_proper_noun_variant(left: str, right: str) -> bool:
    """Detect likely proper-noun or spelling variants (e.g. SoreMachi vs Sorimachi)."""
    import difflib

    l_clean = left.strip()
    r_clean = right.strip()
    if not l_clean or not r_clean:
        return False
    if len(l_clean.split()) > 3 or len(r_clean.split()) > 3:
        return False
    if not (any(ch.isupper() for ch in l_clean) or any(ch.isupper() for ch in r_clean)):
        return False
    l_norm = "".join(ch.lower() for ch in l_clean if ch.isalnum())
    r_norm = "".join(ch.lower() for ch in r_clean if ch.isalnum())
    if not l_norm or not r_norm or len(l_norm) < 4 or len(r_norm) < 4:
        return False
    if l_norm == r_norm:
        return True
    return difflib.SequenceMatcher(None, l_norm, r_norm).ratio() >= 0.72


def _build_compare_windows(
    base_ir: TranscriptIR,
    cmp_ir: TranscriptIR,
    *,
    final_ir: TranscriptIR | None = None,
) -> list[dict[str, Any]]:
    """Build time-aligned baseline / candidate / final comparison rows."""
    import difflib

    final_by_id: dict[str, str] = {}
    if final_ir is not None:
        final_by_id = {s.id: s.text for s in final_ir.segments if s.text.strip()}
    cmp_segs = [s for s in cmp_ir.segments if s.text.strip()]
    rows: list[dict[str, Any]] = []
    for bseg in base_ir.segments:
        if not bseg.text.strip():
            continue
        overlapping = [cseg for cseg in cmp_segs if min(bseg.end_ms, cseg.end_ms) > max(bseg.start_ms, cseg.start_ms)]
        if not overlapping:
            overlapping = [
                cseg for cseg in cmp_segs if cseg.end_ms >= bseg.start_ms - 500 and cseg.start_ms <= bseg.end_ms + 500
            ]
        cand_text = " ".join(c.text.strip() for c in overlapping if c.text.strip())
        b_norm = _normalize_compare_text(bseg.text)
        c_norm = _normalize_compare_text(cand_text)
        if b_norm == c_norm:
            continue
        b_joined = "".join(ch for ch in b_norm if ch.isalnum())
        c_joined = "".join(ch for ch in c_norm if ch.isalnum())
        if b_joined == c_joined:
            diff_kind = "formatting"
        else:
            b_toks = bseg.text.split()
            c_toks = cand_text.split()
            b_n = ["".join(ch.lower() for ch in t if ch.isalnum()) for t in b_toks]
            c_n = ["".join(ch.lower() for ch in t if ch.isalnum()) for t in c_toks]
            op_pairs = [
                (" ".join(b_toks[i1:i2]), " ".join(c_toks[j1:j2]))
                for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, b_n, c_n).get_opcodes()
                if tag != "equal" and b_n[i1:i2] != c_n[j1:j2]
            ]
            if op_pairs and all(_is_proper_noun_variant(bl, cl) for bl, cl in op_pairs):
                diff_kind = "proper_noun_variant"
            else:
                diff_kind = "content"
        row: dict[str, Any] = {
            "seg_id": bseg.id,
            "start_ms": bseg.start_ms,
            "end_ms": bseg.end_ms,
            "baseline": bseg.text,
            "candidate": cand_text,
            "diff_kind": diff_kind,
        }
        if bseg.id in final_by_id:
            row["final_text"] = final_by_id[bseg.id]
        rows.append(row)
    return rows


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


def _prepare_align_audio(
    ws: Workspace,
    media: dict[str, Any],
    cfg: dict[str, Any],
    *,
    want_vocal_sep: bool,
    center: bool = False,
    dynaudnorm: bool | None = None,
    vocal_sep_engine: str | None = None,
    vocal_sep_model: str | None = None,
) -> dict[str, Any]:
    video_path = Path(ws.manifest["video"]["path"])
    source = video_path
    offset_ms = int(media.get("audio_start_offset_ms") or 0)
    stems_info = None
    if want_vocal_sep:
        sep_kwargs: dict[str, Any] = {
            "offset_ms": offset_ms,
            "audio_stream_index": media.get("audio_stream_index"),
        }
        if vocal_sep_engine is not None:
            sep_kwargs["engine"] = vocal_sep_engine
        if vocal_sep_model is not None:
            sep_kwargs["model_filename"] = vocal_sep_model
        stems_info = separate_vocals(ws.run_dir, video_path, cfg, **sep_kwargs)
        source = Path(stems_info["path"])
        offset_ms = 0
        center = False
    if want_vocal_sep:
        wav_name = "align_16k_vocals.wav"
        analysis_wav_name = "analysis_16k_vocals.wav"
    elif center:
        wav_name = "align_16k_center.wav"
        analysis_wav_name = "analysis_16k_center.wav"
    else:
        wav_name = "align_16k.wav"
        analysis_wav_name = "analysis_16k.wav"
    from ..core.cache import atomic_media_output, find_media_chunk_file, media_chunks_dir, merge_json_locked, path_lock

    align_wav = media_chunks_dir(ws.run_dir) / wav_name
    use_dynaudnorm = (not want_vocal_sep) if dynaudnorm is None else (dynaudnorm and not want_vocal_sep)
    stream_index = media.get("audio_stream_index") if source == video_path else None
    st = source.stat() if source.is_file() else None
    sig = {
        "source": str(source.resolve()),
        "size": st.st_size if st else 0,
        "mtime_ns": st.st_mtime_ns if st else 0,
        "audio_stream_index": stream_index,
        "offset_ms": offset_ms,
        "center": center,
        "dynaudnorm": use_dynaudnorm,
    }
    audio_extract_ms = 0
    audio_reused = False
    existing_wav = find_media_chunk_file(ws.run_dir, wav_name, analysis_wav_name)
    if existing_wav is not None and _audio_cache_matches(existing_wav, sig, require_newer_than_source=want_vocal_sep):
        align_wav = existing_wav
        audio_reused = True
    elif not _audio_cache_matches(align_wav, sig, require_newer_than_source=want_vocal_sep):
        with path_lock(align_wav, timeout=1800):
            existing_wav = find_media_chunk_file(ws.run_dir, wav_name, analysis_wav_name)
            if existing_wav is not None and _audio_cache_matches(
                existing_wav, sig, require_newer_than_source=want_vocal_sep
            ):
                align_wav = existing_wav
                audio_reused = True
            elif not _audio_cache_matches(align_wav, sig, require_newer_than_source=want_vocal_sep):
                t_extract = time.perf_counter()
                with atomic_media_output(align_wav) as staged:
                    extract_audio(
                        source,
                        staged,
                        cfg,
                        sample_rate=16000,
                        mono=True,
                        audio_stream_index=stream_index,
                        offset_ms=offset_ms,
                        center=center,
                        dynaudnorm=use_dynaudnorm,
                    )
                audio_extract_ms = round((time.perf_counter() - t_extract) * 1000)
                _write_audio_cache_sig(align_wav, sig)
            else:
                audio_reused = True
    else:
        audio_reused = True
    from ..core.workspace import read_json
    from .pipeline_stages import _file_sig

    cache_path = ws.run_dir / "chunks" / "meta" / "refine_cache.json"
    cache_data: dict[str, Any] = {}
    if cache_path.is_file():
        try:
            raw_cache = read_json(cache_path)
            if isinstance(raw_cache, dict):
                cache_data = raw_cache
        except Exception:
            cache_data = {}
    wsig = _file_sig(align_wav)
    cached_vad = cache_data.get("vad")
    vad_cached = False
    vad_ms = 0
    t_vad = time.perf_counter()
    if isinstance(cached_vad, dict) and cached_vad.get("sig") == wsig and isinstance(cached_vad.get("intervals"), list):
        intervals = [(int(pair[0]), int(pair[1])) for pair in cached_vad["intervals"]]
        vad_cached = True
    else:
        intervals = detect_speech_intervals_auto(align_wav, cfg)
        vad_entry = {"sig": wsig, "intervals": [[s, e] for s, e in intervals]}
        cache_data["vad"] = vad_entry
        try:
            merge_json_locked(cache_path, {"vad": vad_entry})
        except Exception:
            pass
    vad_ms = round((time.perf_counter() - t_vad) * 1000)
    return {
        "wav": align_wav,
        "intervals": intervals,
        "stems": stems_info,
        "center_channel": center,
        "audio_extract_ms": audio_extract_ms,
        "audio_reused": audio_reused,
        "vad_cached": vad_cached,
        "vad_ms": vad_ms,
    }


def _impl_align(
    video: str | None,
    work_dir: str | None,
    aligner: str = "auto",
    scoped: bool = False,
    section: str | None = None,
    degrade: bool = False,
    vocal_sep: bool | None = None,
    center_channel: bool | None = None,
    async_: bool = False,
    vocal_sep_engine: str | None = None,
    vocal_sep_model: str | None = None,
    refine_timing: bool = False,
    aligner_model: str | None = None,
    resegment: bool = False,
    decided_by: str | None = None,
    decision_reason: str | None = None,
    only_stale: bool = False,
    seg_ids: str | None = None,
    force: bool = False,
    stage: str | None = None,
    allow_invalidate_downstream: bool = False,
    auto_retry_anomalies: bool = False,
) -> dict[str, Any]:
    from ..core.workspace import STAGE_ORDER

    ws = workspace_required(video, work_dir)
    cfg = load_config(project_dir())
    t0_align = time.perf_counter()
    parsed_seg_ids = {s.strip() for s in seg_ids.split(",") if s.strip()} if seg_ids else None
    is_partial = bool(scoped or section or only_stale or parsed_seg_ids)
    if stage is not None and stage not in STAGE_ORDER:
        raise SubhueError(
            "BAD_STAGE",
            f"unknown stage: {stage!r}",
            details={"options": list(STAGE_ORDER)},
        )
    if async_:
        return start_background(
            [
                "align",
                *(["--for", video] if video else []),
                *(["-w", work_dir] if work_dir else []),
                "--aligner",
                aligner,
                *(["--scoped"] if scoped else []),
                *(["--section", section] if section else []),
                *(["--degrade"] if degrade else []),
                *(["--vocal-sep"] if vocal_sep is True else (["--no-vocal-sep"] if vocal_sep is False else [])),
                *(
                    ["--center-channel"]
                    if center_channel is True
                    else (["--no-center-channel"] if center_channel is False else [])
                ),
                *(["--vocal-sep-engine", vocal_sep_engine] if vocal_sep_engine else []),
                *(["--vocal-sep-model", vocal_sep_model] if vocal_sep_model else []),
                *(["--resegment"] if resegment else []),
                *(["--refine-timing"] if refine_timing else []),
                *(["--aligner-model", aligner_model] if aligner_model else []),
                *(["--decided-by", decided_by] if decided_by else []),
                *(["--decision-reason", decision_reason] if decision_reason else []),
                *(["--only-stale"] if only_stale else []),
                *(["--seg-ids", seg_ids] if seg_ids else []),
                *(["--stage", stage] if stage else []),
                *(["--allow-invalidate-downstream"] if allow_invalidate_downstream else []),
                *(["--auto-retry-anomalies"] if auto_retry_anomalies else []),
                *(["--force"] if force else []),
            ],
            workspace=ws,
            description=f"align {ws.manifest.get('video', {}).get('name')}",
        )
    ws.refresh_stale()
    stages_meta = ws.manifest.get("stages", {})
    if stage is not None:
        if not ws.has_stage(stage):
            raise SubhueError("STAGE_MISSING", f"stage {stage} not found in workspace")
        base_stage = stage
    elif is_partial:
        active_stage = None
        for cand in reversed(STAGE_ORDER):
            if ws.has_stage(cand) and not stages_meta.get(cand, {}).get("stale"):
                active_stage = cand
                break
        if active_stage is None:
            raise SubhueError("STAGE_MISSING", "no transcript found; run transcribe first")
        base_stage = active_stage
    elif ws.has_stage("03_resolved"):
        base_stage = "03_resolved"
    elif ws.has_stage("02_proposed"):
        base_stage = "02_proposed"
    elif ws.has_stage("01_raw"):
        base_stage = "01_raw"
    else:
        raise SubhueError("STAGE_MISSING", "no transcript found; run transcribe first")
    target_stage = base_stage if is_partial else "04_aligned"
    if is_partial:
        stage_idx = STAGE_ORDER.index(target_stage)
        fresh_downstream = [
            ds for ds in STAGE_ORDER[stage_idx + 1 :] if ws.has_stage(ds) and not stages_meta.get(ds, {}).get("stale")
        ]
        if fresh_downstream and not (allow_invalidate_downstream or force):
            latest_active = fresh_downstream[-1]
            raise SubhueError(
                "ALIGN_WOULD_INVALIDATE_DOWNSTREAM",
                f"scoped align on {target_stage} would mark downstream stage(s) stale: {', '.join(fresh_downstream)}",
                hint=(
                    f"pass `--stage {latest_active}` to re-align in place without invalidating downstream, "
                    "or pass `--allow-invalidate-downstream` to proceed"
                ),
                details={
                    "target_stage": target_stage,
                    "downstream_stages": fresh_downstream,
                },
            )
    require_fresh(ws, base_stage)
    media = _ensure_media(ws, cfg)
    ir = ws.load_stage(base_stage)
    manifest = ws.load_manifest()
    # Guard against accidental non-scoped overwrite of an edited/translated 04_aligned stage.
    overwrote_backup: str | None = None
    overwrote_segments: int | None = None
    if not is_partial and ws.has_stage("04_aligned") and base_stage != "04_aligned":
        existing_aligned = ws.load_stage("04_aligned")
        existing_ids = [s.id for s in existing_aligned.segments]
        base_ids = [s.id for s in ir.segments]
        has_translations = any(any(v.strip() for v in s.translations.values()) for s in existing_aligned.segments)
        structure_differs = existing_ids != base_ids
        has_edits = existing_aligned.revision > ir.revision
        if (structure_differs or has_translations or has_edits or manifest.get("frozen")) and not force:
            reasons: list[str] = []
            if structure_differs:
                reasons.append(f"segment count/ids differ ({len(existing_aligned.segments)} vs {len(ir.segments)})")
            if has_translations:
                reasons.append("existing 04_aligned has translations")
            if has_edits:
                reasons.append(f"revision would regress ({existing_aligned.revision} -> {ir.revision})")
            if manifest.get("frozen"):
                reasons.append("workspace is frozen")
            raise SubhueError(
                "ALIGN_WOULD_OVERWRITE",
                f"non-scoped align from {base_stage} would overwrite 04_aligned ({'; '.join(reasons)})",
                hint="use `subhue align --scoped --only-stale` (or `--seg-ids seg_XXXX`) to preserve existing segments and translations, or pass `--force` to rebuild and overwrite 04_aligned",
                details={
                    "base_stage": base_stage,
                    "existing_segments": len(existing_aligned.segments),
                    "base_segments": len(ir.segments),
                    "existing_revision": existing_aligned.revision,
                    "base_revision": ir.revision,
                    "has_translations": has_translations,
                    "reasons": reasons,
                },
            )
        overwrote_segments = len(existing_aligned.segments)
    manifest_profile = manifest.get("profile") or "auto"
    manifest_align_mode = manifest.get("align_mode")
    _profile_name, profile = resolve_profile(cfg, str(manifest_profile))
    if manifest.get("qwen_asr_model"):
        profile["qwen_asr_model"] = manifest["qwen_asr_model"]
    _apply_default_qwen_asr_model(profile, cfg)
    allow_noncommercial = bool(cfg.get("policies", {}).get("allow_noncommercial_models", True))
    align_decisions: list[dict[str, Any]] = []
    explicit_aligner = aligner
    if aligner == "auto":
        default_aligner = cfg["defaults"].get("aligner", "auto")
        if default_aligner != "auto":
            aligner = default_aligner
        elif profile.get("aligner"):
            aligner = str(profile["aligner"])
            if aligner == "ctc" and ir.source.provider == "reference":
                # Equal-weight reference lyrics need qwen3-asr anchor chunking before forced alignment.
                aligner = "qwen3"
        elif manifest_align_mode == "anchor":
            aligner = "anchor"
        elif ir.source.provider == "reference":
            aligner = "qwen3"
        else:
            aligner = "auto"
    resolved_aligner = resolve_aligner(ir, aligner)
    if not allow_noncommercial and resolved_aligner == "ctc":
        if explicit_aligner == "ctc":
            raise SubhueError(
                "NONCOMMERCIAL_MODEL_BLOCKED",
                "MMS_FA (ctc aligner default weights) is licensed CC BY-NC 4.0 while policies.allow_noncommercial_models=false",
                exit_code=EXIT_POLICY,
                hint="pass --aligner qwen3 or --aligner cohere, or enable policies.allow_noncommercial_models",
            )
        aligner = "qwen3"
        resolved_aligner = "qwen3"
        align_decisions.append(
            {
                "kind": "aligner_license_switch",
                "value": "qwen3",
                "source": "config",
                "reason": "avoided ctc (MMS_FA CC BY-NC 4.0) because policies.allow_noncommercial_models=false",
            }
        )
    if vocal_sep is None:
        cached_stem = ws.run_dir / "stems" / "vocals_stereo.wav"
        has_audio = bool(media.get("has_video") or media.get("audio_stream_index") is not None)
        if cached_stem.is_file() and cached_stem.stat().st_size > 0:
            vocal_sep = True
        else:
            vocal_sep = bool(profile.get("vocal_sep")) and has_audio
    sep_engine = _resolve_vocal_sep_engine(cfg, profile, vocal_sep_engine or manifest.get("vocal_sep_engine"))
    sep_model = (
        vocal_sep_model
        or manifest.get("vocal_sep_model")
        or profile.get("vocal_sep_model")
        or cfg.get("defaults", {}).get("vocal_sep_model")
    )
    use_center = _resolve_center_channel(media, profile, center_channel)
    use_dynaudnorm = profile.get("dynaudnorm") if isinstance(profile.get("dynaudnorm"), bool) else None
    prep = None
    wav_path: Path | None = None
    intervals: list[tuple[int, int]] = []
    if media.get("has_video") or media.get("audio_stream_index") is not None:
        try:
            prep_kwargs: dict[str, Any] = {
                "want_vocal_sep": bool(vocal_sep),
                "center": use_center,
                "dynaudnorm": use_dynaudnorm,
            }
            if vocal_sep_engine is not None or vocal_sep_model is not None or sep_engine != "demucs" or sep_model:
                prep_kwargs["vocal_sep_engine"] = sep_engine
                prep_kwargs["vocal_sep_model"] = str(sep_model) if sep_model else None
            prep = _prepare_align_audio(ws, media, cfg, **prep_kwargs)
            wav_path = prep["wav"]
            intervals = prep["intervals"]
        except SubhueError as exc:
            if exc.error_code not in {"BINARY_MISSING"}:
                raise
    effective_align_model = aligner_model or (
        str(profile["model"]) if profile.get("model") and resolved_aligner in {"anchor", "dtw"} else None
    )
    from ..schema.ir import is_segment_alignment_dirty

    subset_ids: set[str] | None = None
    realigned_segments: list[str] = []
    interpolated_segments: list[str] = []
    if parsed_seg_ids is not None or only_stale:
        subset_ids = set()
        for seg in ir.segments:
            match_id = parsed_seg_ids is None or seg.id in parsed_seg_ids
            match_stale = (not only_stale) or is_segment_alignment_dirty(seg)
            if match_id and match_stale:
                subset_ids.add(seg.id)
        if not subset_ids:
            other_stale_stages: dict[str, list[str]] = {}
            if only_stale:
                for cand in STAGE_ORDER:
                    if cand == base_stage or not ws.has_stage(cand):
                        continue
                    if stages_meta.get(cand, {}).get("stale"):
                        continue
                    cand_ir = ws.load_stage(cand)
                    sids = [s.id for s in cand_ir.segments if is_segment_alignment_dirty(s)]
                    if sids:
                        other_stale_stages[cand] = sids
            out_skip: dict[str, Any] = {
                "ok": True,
                "workspace": str(ws.run_dir),
                "base_stage": base_stage,
                "stage": target_stage,
                "target_stage": target_stage,
                "aligner": aligner,
                "aligned": 0,
                "interpolated": 0,
                "targeted_segments": [],
                "realigned_segments": [],
                "interpolated_segments": [],
                "skipped_segments": [],
                "skipped": "no_matching_segments" if parsed_seg_ids else "no_stale_segments",
                "next": (
                    f"no stale segments in {base_stage}, but found stale segments in "
                    + ", ".join(f"{st} ({len(ids)})" for st, ids in other_stale_stages.items())
                    if other_stale_stages
                    else "no segments required re-alignment (already aligned or diff-remapped)"
                ),
            }
            if other_stale_stages:
                out_skip["stale_in_other_stages"] = other_stale_stages
            return out_skip
    if subset_ids is not None:
        subset_ir = ir.model_copy(
            update={"segments": [s.model_copy(deep=True) for s in ir.segments if s.id in subset_ids]}
        )
        report = run_alignment(
            subset_ir,
            cfg,
            aligner=aligner,
            audio_path=wav_path,
            speech_intervals=intervals,
            scoped=True,
            section=section,
            degrade=degrade,
            model=effective_align_model,
            qwen_asr_model=select_qwen_asr_model(profile),
        )
        updated_by_id = {s.id: s for s in subset_ir.segments}
        for orig_seg in ir.segments:
            upd = updated_by_id.get(orig_seg.id)
            if upd is None:
                continue
            orig_seg.words = upd.words
            orig_seg.start_ms = upd.start_ms
            orig_seg.end_ms = upd.end_ms
            for k in ("alignment_status", "align_note", "aligner", "words_dirty"):
                if k in upd.ext:
                    orig_seg.ext[k] = upd.ext[k]
                elif k in {"words_dirty", "align_note"}:
                    orig_seg.ext.pop(k, None)
            if orig_seg.ext.get("alignment_status") == "aligned":
                orig_seg.ext.pop("words_dirty", None)
                realigned_segments.append(orig_seg.id)
            elif orig_seg.ext.get("alignment_status") == "interpolated":
                interpolated_segments.append(orig_seg.id)
    else:
        report = run_alignment(
            ir,
            cfg,
            aligner=aligner,
            audio_path=wav_path,
            speech_intervals=intervals,
            scoped=scoped,
            section=section,
            degrade=degrade,
            model=effective_align_model,
            qwen_asr_model=select_qwen_asr_model(profile),
        )
    with ws.lock():
        ws.load_manifest()
        if not is_partial and ws.has_stage("04_aligned") and base_stage != "04_aligned":
            overwrote_backup = ws.backup_stage("04_aligned", "align_overwrite")
        ws.write_stage(target_stage, ir)
        chosen_aligner_name = str(report.get("aligner") or resolved_aligner)
        if not is_partial and target_stage == "04_aligned":
            ws.manifest.pop("pre_resegment_backup", None)
        if chosen_aligner_name:
            ws.manifest["aligner"] = chosen_aligner_name
            ws.save_manifest()
        elif not is_partial and target_stage == "04_aligned":
            ws.save_manifest()
    durations = [max(0, s.end_ms - s.start_ms) for s in ir.segments if s.text.strip()]
    speech_durations = [max(0, s.end_ms - s.start_ms) for s in ir.segments if s.text.strip() and s.kind == "speech"]
    avg_segment_ms = round(sum(durations) / len(durations)) if durations else 0
    max_segment_ms = max(durations) if durations else 0
    avg_speech_ms = round(sum(speech_durations) / len(speech_durations)) if speech_durations else 0
    max_speech_ms = max(speech_durations) if speech_durations else 0
    long_speech_count = sum(1 for d in speech_durations if d > 7000)
    needs_resegment = long_speech_count > 0 and (avg_speech_ms > 7000 or max_speech_ms > 10000)

    align_chosen = str(report.get("aligner") or resolved_aligner)
    align_default_source = "policy" if (explicit_aligner != "auto" or align_decisions) else "default"
    align_decided_by = normalize_decided_by(decided_by, fallback=align_default_source)
    align_reason = str(
        decision_reason or (align_decisions[0]["reason"] if align_decisions else f"aligner={align_chosen}")
    ).strip()
    align_license_map = {
        "ctc": ("CC-BY-NC-4.0", False),
        "qwen3": ("Apache-2.0", True),
        "cohere": ("Apache-2.0", True),
        "sofa": ("MIT", True),
        "dtw": ("MIT", True),
        "anchor": ("MIT", True),
    }
    lic_name, comm_ok = align_license_map.get(align_chosen, ("unknown", True))
    align_decision_summary = {
        "aligner": align_chosen,
        "license": lic_name,
        "commercial_ok": comm_ok,
        "decided_by": align_decided_by,
        "reason": align_reason,
    }
    record_decision(
        ws,
        "align",
        "aligner_selection",
        {"aligner": align_chosen, "license": lic_name, "commercial_ok": comm_ok},
        source=align_decided_by,
        reason=align_reason,
    )
    preserved_downstream = is_partial and STAGE_ORDER.index(target_stage) >= STAGE_ORDER.index("05_timed")
    _recommended_reseg_hint = "subhue resegment --pause-ms 700 --max-duration-ms 7500 --merge-short"
    _reseg_args: dict[str, Any] = {"pause_ms": 700, "max_duration_ms": 7500, "merge_short": True}
    align_result: dict[str, Any] = {
        "ok": True,
        "workspace": str(ws.run_dir),
        "base_stage": base_stage,
        "stage": target_stage,
        "target_stage": target_stage,
        "preserved_downstream": preserved_downstream,
        "aligner": report.get("aligner"),
        "decision": align_decision_summary,
        "align_mode": manifest_align_mode,
        "aligned": report.get("aligned"),
        "interpolated": report.get("interpolated"),
        "tracks": report.get("tracks"),
        "windows": report.get("windows"),
        "anchored_chunks": report.get("anchored_chunks"),
        "bridged_singing_gaps": report.get("bridged_singing_gaps"),
        "trimmed_tail_ms": report.get("trimmed_tail_ms"),
        "tightened_segments": report.get("tightened_segments"),
        "overlapping_tracks": report.get("overlapping_tracks"),
        "center_channel": bool(prep.get("center_channel")) if prep else False,
        "stems": prep.get("stems") if prep else None,
        "degraded": report.get("degraded", False),
        "segment_stats": {
            "count": len(durations),
            "avg_segment_ms": avg_segment_ms,
            "max_segment_ms": max_segment_ms,
            "avg_speech_ms": avg_speech_ms,
            "long_speech_count": long_speech_count,
            "needs_resegment": needs_resegment,
        },
        "next": (
            f"segments look chunk-level (avg {avg_speech_ms / 1000:.1f}s, {long_speech_count} speech cues > 7s); "
            f"run `{_recommended_reseg_hint}` before `subhue refine-timing --preserve-cues`"
            if needs_resegment and not resegment
            else "if you need sentence splitting / reconcile / merge / split, do it before `subhue refine-timing` (which freezes structure unless `--no-freeze` is passed)"
        ),
        "next_action": (
            {"command": "resegment", "args": _reseg_args, "reason": "chunk_level_speech_segments"}
            if needs_resegment and not resegment
            else {"command": "refine-timing", "args": {}, "reason": "ready_for_timing_refinement"}
        ),
    }
    if report.get("unaligned_words"):
        align_result["unaligned_word_count"] = len(report["unaligned_words"])
        align_result["unaligned_words"] = report["unaligned_words"]
    if subset_ids is not None:
        align_result["targeted_segments"] = sorted(subset_ids)
        align_result["realigned_segments"] = sorted(realigned_segments)
        align_result["interpolated_segments"] = sorted(interpolated_segments)
        handled = set(realigned_segments) | set(interpolated_segments)
        align_result["skipped_segments"] = sorted(subset_ids - handled)
    warnings = list(report.get("warnings") or [])
    if overwrote_backup is not None:
        align_result["overwrote_backup"] = overwrote_backup
        warnings.append(
            f"overwrote 04_aligned (previously {overwrote_segments} segment(s)); backup saved to {overwrote_backup}"
        )
    if needs_resegment and not resegment:
        warnings.append(
            f"chunk-level speech segments detected (avg {avg_speech_ms / 1000:.1f}s, max {max_speech_ms / 1000:.1f}s, "
            f"{long_speech_count} > 7s); run `{_recommended_reseg_hint}` (or pass `align --resegment`) before translating"
        )
    if ws.load_manifest().get("frozen") and STAGE_ORDER.index(target_stage) <= STAGE_ORDER.index("04_aligned"):
        warnings.append(
            "workspace structure is frozen; downstream 05_timed may be stale. Run `subhue unfreeze` to unlock structural edits."
        )
    if warnings:
        align_result["warnings"] = warnings
    from ..postprocess.linter import has_repetition_loop, lint_ir

    anomaly_lint = lint_ir(ir)
    anomaly_codes = {
        "STRETCHED_WORD",
        "ALIGN_COLLAPSED",
        "INTERNAL_WORD_GAP",
        "TIMING_SQUEEZE",
        "ZERO_DURATION_WORD",
    }
    anomaly_seg_ids = sorted(
        {str(i["seg_id"]) for i in anomaly_lint["issues"] if i.get("seg_id") and i.get("code") in anomaly_codes}
    )
    if anomaly_seg_ids:
        has_singing_anom = any(s.id in set(anomaly_seg_ids) and s.kind == "singing" for s in ir.segments)
        fallback_aligner = "ctc" if has_singing_anom else "cohere"
        if auto_retry_anomalies and not report.get("degraded") and align_chosen != fallback_aligner:
            try:
                retry_ir = ir.model_copy(
                    update={"segments": [s.model_copy(deep=True) for s in ir.segments if s.id in set(anomaly_seg_ids)]}
                )
                retry_report = run_alignment(
                    retry_ir,
                    cfg,
                    aligner=fallback_aligner,
                    audio_path=wav_path,
                    speech_intervals=intervals,
                    scoped=True,
                    section=section,
                    degrade=False,
                    model=effective_align_model,
                    qwen_asr_model=select_qwen_asr_model(profile),
                )
                retry_by_id = {s.id: s for s in retry_ir.segments}
                for orig_seg in ir.segments:
                    upd = retry_by_id.get(orig_seg.id)
                    if upd is None:
                        continue
                    orig_seg.words = upd.words
                    orig_seg.start_ms = upd.start_ms
                    orig_seg.end_ms = upd.end_ms
                    for k in ("alignment_status", "align_note", "aligner", "words_dirty"):
                        if k in upd.ext:
                            orig_seg.ext[k] = upd.ext[k]
                        elif k in {"words_dirty", "align_note"}:
                            orig_seg.ext.pop(k, None)
                with ws.lock():
                    ws.load_manifest()
                    ws.write_stage(target_stage, ir)
                align_result["anomaly_auto_retry"] = {
                    "aligner": fallback_aligner,
                    "attempted_seg_ids": anomaly_seg_ids,
                    "aligned": retry_report.get("aligned"),
                    "interpolated": retry_report.get("interpolated"),
                }
                anomaly_lint = lint_ir(ir)
                anomaly_seg_ids = sorted(
                    {
                        str(i["seg_id"])
                        for i in anomaly_lint["issues"]
                        if i.get("seg_id") and i.get("code") in anomaly_codes
                    }
                )
            except Exception as exc:
                align_result.setdefault("warnings", []).append(
                    f"anomaly auto-retry with {fallback_aligner} skipped ({type(exc).__name__}): {exc}"
                )
        if anomaly_seg_ids:
            retry_cmd = (
                f"subhue align --scoped --seg-ids {','.join(anomaly_seg_ids[:20])} "
                f"--stage {target_stage} --aligner {fallback_aligner}"
            )
            align_result["anomaly_seg_ids"] = anomaly_seg_ids
            align_result["anomaly_retry_command"] = retry_cmd
            align_result.setdefault("warnings", []).append(
                f"{len(anomaly_seg_ids)} alignment anomaly segment(s) detected ({', '.join(anomaly_seg_ids[:8])}); "
                f"run `{retry_cmd}` or verify with `review-clips`"
            )

    loop_seg_ids = [s.id for s in ir.segments if has_repetition_loop(s.text)]
    if loop_seg_ids:
        align_result.setdefault("warnings", []).append(
            f"{len(loop_seg_ids)} input segment(s) contain repetition loops (e.g. {', '.join(loop_seg_ids[:5])}); "
            "review or delete before `refine-timing` to avoid collapsed duplicates"
        )
    for dec in align_decisions:
        record_decision(ws, "align", dec["kind"], dec["value"], source=dec["source"], reason=dec["reason"])
    if align_decisions:
        align_result["auto_decisions"] = align_decisions
    align_extra: dict[str, Any] = {"aligner": align_chosen}
    if prep:
        if prep.get("audio_extract_ms") is not None:
            align_extra["audio_extract_ms"] = int(prep["audio_extract_ms"])
        if prep.get("audio_reused") is not None:
            align_extra["audio_reused"] = bool(prep["audio_reused"])
        if prep.get("vad_cached") is not None:
            align_extra["vad_cached"] = bool(prep["vad_cached"])
        if prep.get("vad_ms") is not None:
            align_extra["vad_ms"] = int(prep["vad_ms"])
    if isinstance(report.get("worker_metrics"), dict):
        align_extra.update(report["worker_metrics"])
    record_stage_metric(
        ws,
        "align",
        duration_ms=round((time.perf_counter() - t0_align) * 1000),
        media_duration_ms=int((ws.manifest.get("media") or {}).get("duration_ms") or 0) or None,
        extra=align_extra,
    )
    if resegment:
        from .pipeline_stages import impl_resegment

        reseg_res = impl_resegment(
            video,
            str(ws.run_dir),
            max_duration_ms=7500,
            pause_ms=700,
            merge_short=True,
        )
        align_result["resegment"] = reseg_res
        align_result["next"] = reseg_res["next"]
        # Refresh segment_stats to reflect the resegmented 04_aligned stage.
        reseg_ir = ws.load_stage("04_aligned")
        r_durs = [max(0, s.end_ms - s.start_ms) for s in reseg_ir.segments if s.text.strip()]
        r_speech = [max(0, s.end_ms - s.start_ms) for s in reseg_ir.segments if s.text.strip() and s.kind == "speech"]
        r_avg_speech = round(sum(r_speech) / len(r_speech)) if r_speech else 0
        r_max_speech = max(r_speech) if r_speech else 0
        r_long = sum(1 for d in r_speech if d > 7000)
        align_result["segment_stats"] = {
            "count": len(r_durs),
            "avg_segment_ms": round(sum(r_durs) / len(r_durs)) if r_durs else 0,
            "max_segment_ms": max(r_durs) if r_durs else 0,
            "avg_speech_ms": r_avg_speech,
            "long_speech_count": r_long,
            "needs_resegment": r_long > 0 and (r_avg_speech > 7000 or r_max_speech > 10000),
        }
    if refine_timing:
        refine_res = _impl_refine_timing(video, str(ws.run_dir))
        align_result["refine_timing"] = refine_res
        align_result["next"] = refine_res["next"]
    return align_result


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


def align_cmd(
    video: str | None = typer.Option(None, "--for"),
    work_dir: str | None = typer.Option(None, "-w"),
    aligner: str = typer.Option("auto", "--aligner"),
    scoped: bool = typer.Option(False, "--scoped"),
    section: str | None = typer.Option(None, "--section"),
    degrade: bool = typer.Option(False, "--degrade"),
    vocal_sep: bool | None = typer.Option(None, "--vocal-sep/--no-vocal-sep"),
    center_channel: bool | None = typer.Option(None, "--center-channel/--no-center-channel"),
    async_: bool = typer.Option(False, "--async"),
    vocal_sep_engine: str | None = typer.Option(None, "--vocal-sep-engine", help="demucs | audio-separator"),
    vocal_sep_model: str | None = typer.Option(None, "--vocal-sep-model", help="model filename for audio-separator"),
    refine_timing: bool = typer.Option(False, "--refine-timing", help="chain `refine-timing` immediately after align"),
    resegment: bool = typer.Option(
        False, "--resegment", help="chain `resegment` immediately after align (before `refine-timing`)"
    ),
    aligner_model: str | None = typer.Option(
        None, "--aligner-model", help="optional model override for cohere/anchor/dtw aligners"
    ),
    decided_by: str | None = typer.Option(
        None, "--decided-by", help="decision actor for manifest audit: human | agent | policy | default"
    ),
    decision_reason: str | None = typer.Option(
        None, "--decision-reason", help="optional short reason recorded with the aligner selection decision"
    ),
    only_stale: bool = typer.Option(
        False, "--only-stale", help="only re-align segments marked stale/words_dirty (preserves all other segments)"
    ),
    seg_ids: str | None = typer.Option(
        None, "--seg-ids", help="comma-separated segment IDs to re-align in place (e.g. seg_0014,seg_0015)"
    ),
    force: bool = typer.Option(
        False, "--force", help="allow non-scoped align to rebuild and overwrite an edited/translated 04_aligned"
    ),
    stage: str | None = typer.Option(
        None,
        "--stage",
        help="explicit stage snapshot for scoped align (defaults to the latest fresh active stage)",
    ),
    allow_invalidate_downstream: bool = typer.Option(
        False,
        "--allow-invalidate-downstream",
        help="allow scoped align on an upstream stage to mark downstream stages stale",
    ),
    auto_retry_anomalies: bool = typer.Option(
        False,
        "--auto-retry-anomalies",
        help="automatically retry stretched/collapsed/squeezed anomaly segments once with a fallback aligner (cohere/ctc)",
    ),
) -> None:
    return guarded(_impl_align)(
        video,
        work_dir,
        aligner,
        scoped,
        section,
        degrade,
        vocal_sep,
        center_channel,
        async_,
        vocal_sep_engine,
        vocal_sep_model,
        refine_timing,
        aligner_model,
        resegment,
        decided_by,
        decision_reason,
        only_stale,
        seg_ids,
        force,
        stage,
        allow_invalidate_downstream,
        auto_retry_anomalies,
    )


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


def _distribute_segments_over_regions(
    segments: list[Any],
    regions: list[tuple[int, int]],
) -> None:
    """Assign coarse initial boundaries across active vocal regions weighted by grapheme length."""
    from ..schema.ir import grapheme_len

    if not segments or not regions:
        return
    total_active = sum(max(0, e - s) for s, e in regions)
    if total_active <= 0:
        return
    # Only distribute segments that lack explicit timestamps from LRC/SRT/etc.
    weights = [max(grapheme_len(str(s.text)), 1) for s in segments]
    total_w = sum(weights) or 1

    def _map_pos(pos: float) -> int:
        rem = max(0.0, pos)
        for idx, (rs, re_) in enumerate(regions):
            span = float(max(0, re_ - rs))
            if rem < span or idx == len(regions) - 1:
                return min(re_, round(rs + rem))
            rem -= span
        return regions[-1][1]

    cum = 0.0
    for idx, (seg, w) in enumerate(zip(segments, weights)):
        p_start = total_active * (cum / total_w)
        cum += w
        p_end = total_active if idx == len(segments) - 1 else total_active * (cum / total_w)
        s_ms = _map_pos(p_start)
        e_ms = _map_pos(p_end)
        seg.start_ms = max(0, s_ms)
        seg.end_ms = max(seg.start_ms + 1, e_ms)


def _resolve_scan_unmatched_provider(
    cfg: dict[str, Any],
    requested: str,
) -> str | None:
    """Resolve --scan-unmatched provider name; 'auto' picks the best ready local ASR backend."""
    raw = requested.strip().lower()
    if not raw or raw in {"none", "off", "false"}:
        return None
    if raw != "auto":
        return raw
    from ..core.config import LOCAL_PROVIDER_ENVS, _local_env_installed
    from ..core.local_select import local_provider_has_cached_model

    for cand in ("qwen3-asr", "faster-whisper", "funasr-nano", "cohere-asr", "funasr", "kanaria", "haas-ja"):
        if (
            cand in LOCAL_PROVIDER_ENVS
            and _local_env_installed(cfg, cand)
            and local_provider_has_cached_model(cfg, cand, {})
        ):
            return cand
    return None


def _scan_unmatched_vocal_regions(
    *,
    ws: Workspace,
    cfg: dict[str, Any],
    media: dict[str, Any],
    wav_path: Path,
    lyric_segments: list[Any],
    raw_regions: list[dict[str, Any]],
    requested_provider: str,
    language: str | None = None,
    pad_ms: int = 250,
    min_ms: int = 500,
) -> dict[str, Any]:
    """Slice unmatched vocal regions, optionally filter via Silero VAD, and run keyterm-free local ASR proposals."""
    from ..align.energy_qa import filter_regions_with_vad, is_likely_asr_hallucination, slice_wav_range
    from ..core.workspace import write_json_atomic
    from ..media.chunker import detect_speech_intervals_silero

    if requested_provider.strip().lower() in CLOUD_PROVIDERS and not bool(
        cfg.get("policies", {}).get("allow_cloud_upload", True)
    ):
        raise SubhueError(
            "CLOUD_UPLOAD_DISABLED",
            f"--scan-unmatched {requested_provider!r} requires cloud upload, which is disabled",
            exit_code=EXIT_POLICY,
            hint="use a local provider (e.g. qwen3-asr, faster-whisper) or enable policies.allow_cloud_upload",
        )

    chosen = _resolve_scan_unmatched_provider(cfg, requested_provider)
    if not chosen:
        return {
            "enabled": True,
            "provider": None,
            "vad_filter": "skipped",
            "regions_total": len(raw_regions),
            "regions_scanned": 0,
            "candidates": [],
            "dropped_hallucinations": [],
            "warnings": [
                "no ready local ASR backend found for `--scan-unmatched auto`; install/pull one or specify --scan-unmatched <provider>"
            ],
        }

    if chosen in CLOUD_PROVIDERS and not bool(cfg.get("policies", {}).get("allow_cloud_upload", True)):
        raise SubhueError(
            "CLOUD_UPLOAD_DISABLED",
            f"--scan-unmatched {chosen!r} requires cloud upload, which is disabled",
            exit_code=EXIT_POLICY,
        )

    eligible = [r for r in raw_regions if int(r.get("duration_ms") or 0) >= min_ms]
    if not eligible:
        return {
            "enabled": True,
            "provider": chosen,
            "vad_filter": "skipped",
            "regions_total": len(raw_regions),
            "regions_scanned": 0,
            "candidates": [],
            "dropped_hallucinations": [],
            "warnings": [],
        }

    silero_intervals = detect_speech_intervals_silero(wav_path, cfg)
    if silero_intervals:
        to_scan, vad_rejected = filter_regions_with_vad(
            eligible, silero_intervals, min_overlap_ms=min(200, min_ms // 2)
        )
        vad_mode = "silero"
    else:
        to_scan = [{**r, "vad_overlap_ms": None, "vad_passed": None} for r in eligible]
        vad_rejected = []
        vad_mode = "skipped_unavailable"

    clips_dir = ws.run_dir / "unmatched_clips"
    prov = _provider_for(chosen, cfg)
    candidates: list[dict[str, Any]] = []
    dropped: list[dict[str, Any]] = []
    warnings: list[str] = []

    for idx, reg in enumerate(to_scan, start=1):
        r_start = int(reg.get("start_ms") or 0)
        r_end = int(reg.get("end_ms") or 0)
        clip_wav = clips_dir / f"unmatched_{idx:02d}_{r_start}_{r_end}.wav"
        clip_start_ms, clip_end_ms = slice_wav_range(wav_path, clip_wav, r_start, r_end, pad_ms=pad_ms)
        clip_dur = max(1, clip_end_ms - clip_start_ms)
        ctx = ProviderContext(
            cfg=cfg,
            profile={"provider": chosen, "vocal_sep": False},
            workspace_dir=ws.run_dir,
            media_path=clip_wav,
            media={**media, "duration_ms": clip_dur, "audio_start_offset_ms": 0},
            profile_name="unmatched_scan",
            project_dir=ws.project_dir,
            # Explicitly omit keyterms to prevent lyrics prompt-echo hallucinations on short clips.
            extra={"language": language, "audio_path_override": str(clip_wav), "center_channel": False},
        )
        try:
            out = prov.transcribe(ctx)
        except Exception as exc:
            warnings.append(f"unmatched clip {r_start}-{r_end}ms scan failed ({type(exc).__name__}): {exc}")
            continue
        for seg in out.segments:
            txt = (seg.text or "").strip()
            s_ms = clip_start_ms + max(0, int(seg.start_ms))
            e_ms = min(clip_end_ms, clip_start_ms + max(0, int(seg.end_ms)))
            if e_ms <= s_ms:
                e_ms = min(clip_end_ms, s_ms + 200)
            if is_likely_asr_hallucination(txt):
                dropped.append(
                    {
                        "start_ms": s_ms,
                        "end_ms": e_ms,
                        "text": txt,
                        "clip_path": str(clip_wav),
                        "reason": "hallucination_or_noise_filter",
                    }
                )
                continue
            overlaps_lyric = any(
                min(e_ms, ls.end_ms) > max(s_ms, ls.start_ms)
                for ls in lyric_segments
                if getattr(ls, "text", "").strip()
            )
            candidates.append(
                {
                    "id": f"unm_{len(candidates) + 1:03d}",
                    "start_ms": s_ms,
                    "end_ms": e_ms,
                    "duration_ms": max(0, e_ms - s_ms),
                    "text": txt,
                    "provider": chosen,
                    "clip_path": str(clip_wav),
                    "vad_overlap_ms": reg.get("vad_overlap_ms"),
                    "suggested_kind": "speech",
                    "suggested_track": 1 if overlaps_lyric else 0,
                    "overlaps_lyrics": overlaps_lyric,
                }
            )

    out_path = ws.run_dir / "unmatched_candidates.json"
    scan_doc: dict[str, Any] = {
        "enabled": True,
        "provider": chosen,
        "keyterms_injected": 0,
        "vad_filter": vad_mode,
        "regions_total": len(raw_regions),
        "regions_eligible": len(eligible),
        "regions_vad_rejected": len(vad_rejected),
        "regions_scanned": len(to_scan),
        "candidates": candidates,
        "vad_rejected_regions": vad_rejected,
        "dropped_hallucinations": dropped,
        "output_path": str(out_path),
        "warnings": warnings,
    }
    write_json_atomic(out_path, scan_doc)
    return scan_doc


def _impl_align_lyrics(
    video: str | None,
    work_dir: str | None,
    ref: str,
    ref_format: str = "inline",
    language: str | None = None,
    aligner: str = "auto",
    vocal_sep: bool | None = None,
    vocal_sep_engine: str | None = None,
    vocal_sep_model: str | None = None,
    center_channel: bool | None = None,
    energy_snap: bool = True,
    energy_report: bool = False,
    detect_adlibs: bool = False,
    scan_unmatched: str | None = None,
    scan_pad_ms: int = 250,
    scan_min_ms: int = 500,
    cross_aligner: str | None = None,
    refine_timing: bool = False,
    degrade: bool = False,
    overwrite: bool = False,
    async_: bool = False,
) -> dict[str, Any]:
    """Lyrics-first alignment: use reference lyrics as the sole text source, skip silent intro/outro, and run energy QA."""
    from ..align.energy_qa import (
        analyze_energy_qa,
        compute_rms_envelope,
        find_active_vocal_regions,
        snap_segments_to_energy,
    )

    t0 = time.perf_counter()
    ws = _workspace_for_transcribe(video, work_dir)
    if async_:
        return start_background(
            [
                "align-lyrics",
                *(["--for", video] if video else []),
                *(["-w", work_dir] if work_dir else []),
                "--ref",
                ref,
                "--ref-format",
                ref_format,
                *(["--language", language] if language else []),
                "--aligner",
                aligner,
                *(["--vocal-sep"] if vocal_sep is True else (["--no-vocal-sep"] if vocal_sep is False else [])),
                *(["--vocal-sep-engine", vocal_sep_engine] if vocal_sep_engine else []),
                *(["--vocal-sep-model", vocal_sep_model] if vocal_sep_model else []),
                *(["--energy-snap"] if energy_snap else ["--no-energy-snap"]),
                *(["--energy-report"] if energy_report else []),
                *(["--detect-adlibs"] if detect_adlibs else []),
                *(["--scan-unmatched", scan_unmatched] if scan_unmatched else []),
                *(["--scan-pad-ms", str(scan_pad_ms)] if scan_unmatched else []),
                *(["--scan-min-ms", str(scan_min_ms)] if scan_unmatched else []),
                *(["--cross-aligner", cross_aligner] if cross_aligner else []),
                *(["--refine-timing"] if refine_timing else []),
                *(["--degrade"] if degrade else []),
                *(["--overwrite"] if overwrite else []),
            ],
            workspace=ws,
            description=f"align-lyrics {ws.manifest.get('video', {}).get('name')}",
        )

    cfg = load_config(project_dir())
    ref_path = Path(ref).expanduser()
    if not ref_path.is_file():
        raise SubhueError("REFERENCE_NOT_FOUND", f"reference file not found: {ref_path}")
    effective_overwrite = overwrite or bool(cfg.get("policies", {}).get("allow_overwrite", False))
    if ws.has_stage("04_aligned") and not effective_overwrite:
        raise SubhueError(
            "STAGE_EXISTS",
            "04_aligned already exists; pass `--overwrite` to replace it (a backup snapshot is saved)",
            details={"stage": "04_aligned"},
        )

    media = _ensure_media(ws, cfg)
    ir, ref_warnings = _build_ir_from_reference(ws, media, ref_path, language=language, ref_format=ref_format)

    # Reuse existing separated vocals stem when present; otherwise honor explicit flag or auto-separate for singing.
    cached_stem = ws.run_dir / "stems" / "vocals_stereo.wav"
    has_audio = bool(media.get("has_video") or media.get("audio_stream_index") is not None)
    want_vocal_sep = vocal_sep if vocal_sep is not None else (cached_stem.is_file() and cached_stem.stat().st_size > 0)
    use_center = _resolve_center_channel(media, {}, center_channel)
    sep_engine = _resolve_vocal_sep_engine(cfg, {}, vocal_sep_engine)
    sep_model = vocal_sep_model or cfg.get("defaults", {}).get("vocal_sep_model")

    prep: dict[str, Any] | None = None
    wav_path: Path | None = None
    intervals: list[tuple[int, int]] = []
    if has_audio:
        prep = _prepare_align_audio(
            ws,
            media,
            cfg,
            want_vocal_sep=bool(want_vocal_sep),
            center=use_center,
            vocal_sep_engine=sep_engine,
            vocal_sep_model=str(sep_model) if sep_model else None,
        )
        wav_path = prep["wav"]
        intervals = prep["intervals"]

    active_regions: list[tuple[int, int]] = []
    envelope: dict[str, Any] | None = None
    if wav_path is not None and wav_path.is_file():
        envelope = compute_rms_envelope(wav_path)
        active_regions = find_active_vocal_regions(envelope)
        # Distribute untimed reference lyrics strictly over active vocal regions so silent intro/outro are skipped.
        has_explicit_ts = False
        try:
            from ..align.color_markup import parse_reference

            parsed_ref = parse_reference(
                ref_path.read_text(encoding="utf-8-sig", errors="replace"), ref_format=ref_format
            )
            has_explicit_ts = any(e.get("start_ms") is not None for e in parsed_ref)
        except Exception:
            has_explicit_ts = False
        if not has_explicit_ts and active_regions:
            _distribute_segments_over_regions(ir.segments, active_regions)

    effective_aligner = aligner
    if effective_aligner == "auto":
        default_aligner = str(cfg.get("defaults", {}).get("aligner") or "auto")
        if default_aligner != "auto":
            effective_aligner = default_aligner
        else:
            effective_aligner = "qwen3"

    align_report = run_alignment(
        ir,
        cfg,
        aligner=effective_aligner,
        audio_path=wav_path,
        speech_intervals=intervals or active_regions or None,
        degrade=degrade,
    )

    snap_report: dict[str, Any] | None = None
    if energy_snap and envelope is not None:
        snap_report = snap_segments_to_energy(ir.segments, envelope)

    energy_qa: dict[str, Any] | None = None
    unmatched_scan: dict[str, Any] | None = None
    cross_check_report: dict[str, Any] | None = None
    cross_segments: list[Any] | None = None
    if cross_aligner and wav_path is not None and wav_path.is_file():
        cross_name = cross_aligner.strip().lower()
        primary_name = str(align_report.get("aligner") or effective_aligner).strip().lower()
        if cross_name and cross_name != primary_name:
            try:
                cross_ir = ir.model_copy(deep=True)
                cross_res = run_alignment(
                    cross_ir,
                    cfg,
                    aligner=cross_name,
                    audio_path=wav_path,
                    speech_intervals=intervals or active_regions or None,
                    degrade=False,
                )
                cross_segments = cross_ir.segments
                cross_check_report = {
                    "aligner": cross_res.get("aligner") or cross_name,
                    "aligned": cross_res.get("aligned"),
                    "interpolated": cross_res.get("interpolated"),
                }
            except Exception as exc:
                cross_check_report = {"aligner": cross_name, "error": f"{type(exc).__name__}: {exc}"}
    if wav_path is not None and wav_path.is_file():
        energy_qa = analyze_energy_qa(
            ir.segments,
            wav_path,
            reference_segments=cross_segments,
            include_timeline=energy_report,
        )
        if cross_check_report is not None:
            cross_check_report["disagreement_count"] = int(
                (energy_qa.get("issue_counts") or {}).get("aligner_disagreement") or 0
            )
        if scan_unmatched:
            unmatched_scan = _scan_unmatched_vocal_regions(
                ws=ws,
                cfg=cfg,
                media=media,
                wav_path=wav_path,
                lyric_segments=ir.segments,
                raw_regions=list(energy_qa.get("unmatched_vocal_regions") or []),
                requested_provider=scan_unmatched,
                language=language,
                pad_ms=scan_pad_ms,
                min_ms=scan_min_ms,
            )

    backup_path: str | None = None
    with ws.lock():
        ws.load_manifest()
        if ws.has_stage("04_aligned"):
            backup_path = ws.backup_stage("04_aligned", "align_lyrics_overwrite")
        ws.write_stage("01_raw", ir)
        ws.write_stage("04_aligned", ir)
        ws.manifest["provider"] = "reference"
        ws.manifest["align_mode"] = "lyrics_first"
        ws.manifest["aligner"] = str(align_report.get("aligner") or effective_aligner)
        ws.manifest["reference_file"] = str(ref_path)
        ws.manifest["ref_format"] = ref_format
        ws.manifest["transcribe_report"] = {
            "skipped": True,
            "mode": "lyrics_first",
            "reference_file": str(ref_path),
            "ref_format": ref_format,
            "active_regions": len(active_regions),
        }
        if unmatched_scan and unmatched_scan.get("output_path"):
            ws.manifest["unmatched_candidates_path"] = unmatched_scan["output_path"]
        ws.save_manifest()

    warnings = list(ref_warnings) + list(align_report.get("warnings") or [])
    if unmatched_scan:
        warnings.extend(unmatched_scan.get("warnings") or [])
        n_cands = len(unmatched_scan.get("candidates") or [])
        if n_cands > 0:
            warnings.append(
                f"{n_cands} unmatched speech/ad-lib candidate(s) found and saved to "
                f"{unmatched_scan.get('output_path')} (NOT auto-inserted into 04_aligned); "
                "review and add confirmed lines via `proofread` patch"
            )
    if energy_qa:
        for iss in energy_qa.get("issues") or []:
            if iss.get("code") in {
                "ZERO_DURATION_WORD",
                "COMPRESSED_SEGMENT",
                "TAIL_TRUNCATED",
                "START_IN_SILENCE",
                "ALIGNER_DISAGREEMENT",
            }:
                warnings.append(f"[{iss['code']}] {iss['message']}")
        if detect_adlibs and energy_qa.get("unmatched_vocal_regions"):
            n_unm = len(energy_qa["unmatched_vocal_regions"])
            warnings.append(
                f"{n_unm} unmatched vocal energy region(s) detected outside reference lyrics; "
                "inspect `unmatched_vocal_regions` for possible ad-libs or backing vocals"
            )

    record_stage_metric(
        ws,
        "align-lyrics",
        duration_ms=round((time.perf_counter() - t0) * 1000),
        media_duration_ms=int(media.get("duration_ms") or 0) or None,
        extra={"aligner": str(align_report.get("aligner") or effective_aligner), "mode": "lyrics_first"},
    )
    payload: dict[str, Any] = {
        "ok": True,
        "mode": "lyrics_first",
        "workspace": str(ws.run_dir),
        "stage": "04_aligned",
        "reference_file": str(ref_path),
        "ref_format": ref_format,
        "segments": len(ir.segments),
        "aligner": align_report.get("aligner") or effective_aligner,
        "aligned": align_report.get("aligned"),
        "interpolated": align_report.get("interpolated"),
        "reused_vocals_stem": bool(want_vocal_sep and cached_stem.is_file()),
        "active_vocal_regions": [[s, e] for s, e in active_regions],
        "skipped_intro_ms": energy_qa.get("leading_silence_ms") if energy_qa else 0,
        "skipped_outro_ms": energy_qa.get("trailing_silence_ms") if energy_qa else 0,
        **({"energy_snap": snap_report} if snap_report is not None else {}),
        **({"energy_qa": energy_qa} if energy_qa is not None else {}),
        **({"cross_aligner": cross_check_report} if cross_check_report is not None else {}),
        **({"unmatched_scan": unmatched_scan} if unmatched_scan is not None else {}),
        **({"backup": backup_path} if backup_path else {}),
        "next": "review `energy_qa` warnings, then run `subhue refine-timing` or export timing with `subhue export --format json`",
    }
    if warnings:
        payload["warnings"] = warnings
    if refine_timing:
        refine_res = _impl_refine_timing(video, str(ws.run_dir))
        payload["refine_timing"] = refine_res
        payload["next"] = refine_res["next"]
    return payload


def align_lyrics_cmd(
    video: str | None = typer.Option(None, "--for", help="source video or audio file"),
    work_dir: str | None = typer.Option(None, "-w", help="explicit workspace run directory"),
    ref: str = typer.Option(..., "--ref", help="official/complete lyrics file (sole text source)"),
    ref_format: str = typer.Option("inline", "--ref-format", help="inline | interleaved | monolingual"),
    language: str | None = typer.Option(None, "--language", help="lyrics language code (e.g. ja, zh, en)"),
    aligner: str = typer.Option("auto", "--aligner", help="auto | qwen3 | ctc | cohere | sofa"),
    vocal_sep: bool | None = typer.Option(None, "--vocal-sep/--no-vocal-sep", help="auto-reuses existing vocals stem"),
    vocal_sep_engine: str | None = typer.Option(None, "--vocal-sep-engine", help="demucs | audio-separator"),
    vocal_sep_model: str | None = typer.Option(None, "--vocal-sep-model", help="model filename for audio-separator"),
    center_channel: bool | None = typer.Option(None, "--center-channel/--no-center-channel"),
    energy_snap: bool = typer.Option(
        True, "--energy-snap/--no-energy-snap", help="snap silent starts & truncated tails using RMS envelope"
    ),
    energy_report: bool = typer.Option(False, "--energy-report", help="include ASCII RMS timeline report"),
    detect_adlibs: bool = typer.Option(
        False, "--detect-adlibs", help="highlight active vocal regions outside reference lyrics"
    ),
    scan_unmatched: str | None = typer.Option(
        None,
        "--scan-unmatched",
        help="slice unmatched vocal regions, filter via Silero VAD, and propose ad-libs with keyterm-free ASR (auto | qwen3-asr | faster-whisper | ...)",
    ),
    scan_pad_ms: int = typer.Option(250, "--scan-pad-ms", min=0, help="padding added around each unmatched clip (ms)"),
    scan_min_ms: int = typer.Option(
        500, "--scan-min-ms", min=100, help="minimum unmatched region duration to scan (ms)"
    ),
    cross_aligner: str | None = typer.Option(
        None,
        "--cross-aligner",
        help="optional alternate aligner (e.g. ctc, cohere, qwen3) to flag >300ms boundary disagreements",
    ),
    refine_timing: bool = typer.Option(False, "--refine-timing", help="chain `refine-timing` after alignment"),
    degrade: bool = typer.Option(False, "--degrade", help="fall back to VAD interpolation if aligner env is missing"),
    overwrite: bool = typer.Option(False, "--overwrite", help="replace existing 04_aligned (with backup)"),
    async_: bool = typer.Option(False, "--async", help="run in background"),
) -> None:
    return guarded(_impl_align_lyrics)(
        video,
        work_dir,
        ref,
        ref_format,
        language,
        aligner,
        vocal_sep,
        vocal_sep_engine,
        vocal_sep_model,
        center_channel,
        energy_snap,
        energy_report,
        detect_adlibs,
        scan_unmatched,
        scan_pad_ms,
        scan_min_ms,
        cross_aligner,
        refine_timing,
        degrade,
        overwrite,
        async_,
    )


def register(app: typer.Typer) -> None:
    app.add_typer(_build_transcribe_app(), name="transcribe")
    app.command("align-lyrics")(align_lyrics_cmd)
    app.command("reconcile")(reconcile_cmd)
    app.command("resegment")(resegment_cmd)
    app.command("align")(align_cmd)
    app.command("prefetch-shots")(prefetch_shots_cmd)
    app.command("refine-timing")(refine_timing_cmd)
    app.command("unfreeze")(unfreeze_cmd)
    app.command("format-layout")(format_layout_cmd)
    app.command("diarize")(diarize_cmd)
    app.command("shift")(shift_cmd)
