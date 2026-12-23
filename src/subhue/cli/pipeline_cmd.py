from __future__ import annotations

from pathlib import Path
from typing import Any

import typer

from ..align import run_alignment
from ..align.reconcile import propose_matches
from ..core.config import (
    CLOUD_PROVIDERS,
    load_config,
    resolve_align_mode,
    resolve_profile,
    resolve_vocal_sep_stage,
    select_provider_from_chain,
)
from ..core.workspace import Workspace
from ..media.chunker import detect_speech_intervals_auto
from ..media.ffmpeg import detect_shots, extract_audio
from ..media.vocal_sep import separate_vocals
from ..postprocess.layout import format_layout
from ..postprocess.shift import shift_timeline
from ..postprocess.timing import refine_timing
from ..providers.base import ProviderContext
from ..providers.cloud_asr import CloudAsrProvider
from ..providers.funasr import FunAsrProvider
from ..providers.gemini import GeminiProvider
from ..providers.gemini import fill_blocked_chunks as _fill_blocked_chunks
from ..providers.qwen_asr import QwenAsrProvider, resolve_qwen_asr_model, select_qwen_asr_model
from ..providers.whisper import WhisperProvider
from ..schema.ir import ReconcileProposal
from ..schema.response import SubhueError
from .common import (
    guarded,
    load_latest,
    project_dir,
    require_fresh,
    stale_summary,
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


def _provider_for(name: str, cfg: dict[str, Any]):
    if name == "host_agent":
        raise SubhueError(
            "HOST_AGENT_REQUIRES_SUBCOMMANDS",
            "host_agent uses the three-step protocol: prepare, ingest, assemble",
            hint="run `subhue transcribe prepare --for <video> --provider host_agent`",
        )
    if name == "gemini":
        return GeminiProvider()
    if name == "qwen3-asr":
        return QwenAsrProvider()
    if name in {"faster-whisper", "whisper"}:
        return WhisperProvider()
    if name == "funasr":
        return FunAsrProvider()
    if name in {"deepgram", "assemblyai", "moss"}:
        return CloudAsrProvider(name)
    raise SubhueError(
        "UNKNOWN_PROVIDER",
        f"unknown provider: {name}",
        details={"options": ["gemini", "qwen3-asr", "faster-whisper", "funasr", "deepgram", "assemblyai", "moss"]},
    )


def _resolve_profile_cfg(
    cfg: dict[str, Any],
    profile_arg: str,
    provider: str | None,
    model: str | None,
    *,
    offline: bool = False,
) -> tuple[str, dict[str, Any], list[dict[str, str]]]:
    name, profile = resolve_profile(cfg, profile_arg)
    if not profile:
        profile = {"provider_chain": ["gemini", "host_agent", "qwen3-asr"], "modality": "video", "fps": 1}
        name = name or "live_concert"
    if model:
        profile["model"] = model
    _apply_default_qwen_asr_model(profile, cfg)
    if offline and provider and (provider in CLOUD_PROVIDERS or provider == "host_agent"):
        raise SubhueError(
            "OFFLINE_CONFLICT",
            f"--offline cannot be combined with explicit --provider {provider!r}",
            hint="remove --offline or pick a local provider (qwen3-asr, faster-whisper, funasr)",
        )
    chosen, skipped = select_provider_from_chain(
        cfg,
        profile,
        project_dir=project_dir(),
        offline=offline,
        explicit_provider=provider,
    )
    if chosen == "qwen3-asr" and model and resolve_qwen_asr_model(model) is None:
        raise SubhueError(
            "UNKNOWN_MODEL",
            f"unknown qwen3-asr model: {model!r}",
            hint="use qwen3-asr-0.6b, qwen3-asr-1.7b, a Hugging Face Qwen/* repo, or an existing local path",
            details={"options": ["qwen3-asr-0.6b", "qwen3-asr-1.7b"]},
        )
    profile["provider"] = chosen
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
) -> dict[str, Any]:
    ws = workspace_required(video, work_dir)
    cfg = load_config(project_dir())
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
            ],
            workspace=ws,
            description=f"transcribe {ws.manifest.get('video', {}).get('name')}",
        )
    media = _ensure_media(ws, cfg)
    profile_name, profile, skipped_providers = _resolve_profile_cfg(cfg, profile_arg, provider, model, offline=offline)
    use_center = _resolve_center_channel(media, profile, center_channel)
    prov_name = str(profile.get("provider") or "gemini")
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
    ctx = ProviderContext(
        cfg=cfg,
        profile=profile,
        workspace_dir=ws.run_dir,
        media_path=video_path,
        media=media,
        profile_name=profile_name,
        project_dir=ws.project_dir,
        resume=resume,
        extra={"language": language, "center_channel": use_center},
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
    if fill_blocked_chunks:
        output = _fill_blocked_chunks(ctx)
    else:
        prov = _provider_for(prov_name, cfg)
        output = prov.transcribe(ctx)
    with ws.lock():
        ws.load_manifest()
        ir = _build_ir_from_output(ws, media, output)
        ws.write_stage("01_raw", ir)
        ws.manifest["profile"] = profile_name
        ws.manifest["provider"] = output.provider
        ws.manifest["align_mode"] = align_mode
        ws.manifest["vocal_sep_engine"] = sep_engine
        if sep_model:
            ws.manifest["vocal_sep_model"] = str(sep_model)
        if output.provider == "qwen3-asr" and output.model:
            ws.manifest["qwen_asr_model"] = output.model
        else:
            ws.manifest.pop("qwen_asr_model", None)
        ws.manifest["transcribe_report"] = output.report
        ws.save_manifest()
        if fill_blocked_chunks:
            (ws.run_dir / "chunks" / "gemini_state.json").unlink(missing_ok=True)
    return {
        "ok": True,
        "workspace": str(ws.run_dir),
        "stage": "01_raw",
        "profile": profile_name,
        "provider": output.provider,
        "model": output.model,
        "align_mode": align_mode,
        "vocal_sep_stage": sep_stage,
        "vocal_sep_engine": sep_engine,
        "skipped_providers": skipped_providers,
        "segments": len(ir.segments),
        "speakers": list(ir.speakers),
        "report": output.report,
        "stems": stems_info,
        "next": "optionally run `subhue reconcile --ref <lyrics> --propose`",
    }


def _impl_reconcile(
    video: str | None,
    work_dir: str | None,
    ref: str,
    ref_format: str = "inline",
) -> dict[str, Any]:
    ws = workspace_required(video, work_dir)
    if not ws.has_stage("01_raw"):
        raise SubhueError("STAGE_MISSING", "01_raw not found; run transcribe first")
    run_manifest = ws.load_manifest()
    if run_manifest.get("frozen"):
        raise SubhueError("STRUCTURE_FROZEN", "structure is frozen; reconcile must run before refine-timing")
    ref_path = Path(ref).expanduser()
    if not ref_path.is_file():
        raise SubhueError("REFERENCE_NOT_FOUND", f"reference file not found: {ref_path}")
    text = ref_path.read_text(encoding="utf-8", errors="replace")
    ir = ws.load_stage("01_raw")
    try:
        result = propose_matches(ir, text, ref_format=ref_format)
    except ValueError as exc:
        raise SubhueError("REFERENCE_PARSE_ERROR", str(exc)) from exc
    proposals = [ReconcileProposal.model_validate(p) for p in result.proposals]
    ir.reconcile_proposals = proposals
    with ws.lock():
        ws.load_manifest()
        ws.write_stage("02_proposed", ir)
        ws.manifest["reconcile_summary"] = result.summary
        ws.manifest["reference_file"] = str(ref_path)
        ws.save_manifest()
    return {
        "ok": True,
        "workspace": str(ws.run_dir),
        "stage": "02_proposed",
        "revision": ir.revision,
        **result.summary,
        "next": "run `subhue view --with-ref` then `subhue patch --mode reconcile_resolve`",
    }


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
    elif center:
        wav_name = "align_16k_center.wav"
    else:
        wav_name = "align_16k.wav"
    align_wav = ws.run_dir / "chunks" / wav_name
    use_dynaudnorm = (not want_vocal_sep) if dynaudnorm is None else (dynaudnorm and not want_vocal_sep)
    needs_extract = not align_wav.is_file() or (
        want_vocal_sep and source.is_file() and align_wav.stat().st_mtime < source.stat().st_mtime
    )
    if needs_extract:
        extract_audio(
            source,
            align_wav,
            cfg,
            sample_rate=16000,
            mono=True,
            audio_stream_index=media.get("audio_stream_index") if source == video_path else None,
            offset_ms=offset_ms,
            center=center,
            dynaudnorm=use_dynaudnorm,
        )
    intervals = detect_speech_intervals_auto(align_wav, cfg)
    return {"wav": align_wav, "intervals": intervals, "stems": stems_info, "center_channel": center}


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
) -> dict[str, Any]:
    ws = workspace_required(video, work_dir)
    cfg = load_config(project_dir())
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
            ],
            workspace=ws,
            description=f"align {ws.manifest.get('video', {}).get('name')}",
        )
    if ws.has_stage("03_resolved"):
        base_stage = "03_resolved"
    elif ws.has_stage("02_proposed"):
        base_stage = "02_proposed"
    elif ws.has_stage("01_raw"):
        base_stage = "01_raw"
    else:
        raise SubhueError("STAGE_MISSING", "no transcript found; run transcribe first")
    require_fresh(ws, base_stage)
    media = _ensure_media(ws, cfg)
    ir = ws.load_stage(base_stage)
    manifest = ws.load_manifest()
    manifest_profile = manifest.get("profile") or "auto"
    manifest_align_mode = manifest.get("align_mode")
    _profile_name, profile = resolve_profile(cfg, str(manifest_profile))
    if manifest.get("qwen_asr_model"):
        profile["qwen_asr_model"] = manifest["qwen_asr_model"]
    _apply_default_qwen_asr_model(profile, cfg)
    if aligner == "auto":
        default_aligner = cfg["defaults"].get("aligner", "auto")
        if default_aligner != "auto":
            aligner = default_aligner
        elif profile.get("aligner"):
            aligner = str(profile["aligner"])
        elif manifest_align_mode == "anchor":
            aligner = "anchor"
        else:
            aligner = "auto"
    if vocal_sep is None:
        vocal_sep = bool(profile.get("vocal_sep")) and bool(media.get("has_video"))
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
    report = run_alignment(
        ir,
        cfg,
        aligner=aligner,
        audio_path=wav_path,
        speech_intervals=intervals,
        scoped=scoped,
        section=section,
        degrade=degrade,
        model=str(profile["model"]) if profile.get("model") else None,
        qwen_asr_model=select_qwen_asr_model(profile),
    )
    with ws.lock():
        ws.load_manifest()
        ws.write_stage("04_aligned", ir)
    align_result: dict[str, Any] = {
        "ok": True,
        "workspace": str(ws.run_dir),
        "base_stage": base_stage,
        "stage": "04_aligned",
        "aligner": report.get("aligner"),
        "align_mode": manifest_align_mode,
        "aligned": report.get("aligned"),
        "interpolated": report.get("interpolated"),
        "tracks": report.get("tracks"),
        "windows": report.get("windows"),
        "anchored_chunks": report.get("anchored_chunks"),
        "overlapping_tracks": report.get("overlapping_tracks"),
        "center_channel": bool(prep.get("center_channel")) if prep else False,
        "stems": prep.get("stems") if prep else None,
        "degraded": report.get("degraded", False),
        "next": "run `subhue refine-timing`",
    }
    if report.get("warnings"):
        align_result["warnings"] = report["warnings"]
    return align_result


def _impl_refine_timing(
    video: str | None,
    work_dir: str | None,
    lock_singing: bool | None = None,
    shots: bool = True,
) -> dict[str, Any]:
    ws = workspace_required(video, work_dir)
    cfg = load_config(project_dir())
    base_stage = None
    for candidate in ("04_aligned", "03_resolved", "02_proposed", "01_raw"):
        if ws.has_stage(candidate):
            base_stage = candidate
            break
    if base_stage is None:
        raise SubhueError("STAGE_MISSING", "no stage found for refine-timing")
    require_fresh(ws, base_stage)
    ir = ws.load_stage(base_stage)
    media = _ensure_media(ws, cfg)
    manifest_profile = ws.load_manifest().get("profile") or "auto"
    _profile_name, profile = resolve_profile(cfg, str(manifest_profile))
    effective_lock_singing = (
        lock_singing if lock_singing is not None else bool(profile.get("lock_singing_boundaries", True))
    )
    shot_points: list[int] = []
    if shots and media.get("has_video") and not media.get("is_vfr"):
        try:
            shot_points = detect_shots(ws.manifest["video"]["path"], cfg)
        except SubhueError:
            shot_points = []
    intervals: list[tuple[int, int]] = []
    wav_path = ws.run_dir / "chunks" / "align_16k.wav"
    if wav_path.is_file():
        intervals = detect_speech_intervals_auto(wav_path, cfg)
    report = refine_timing(
        ir,
        speech_intervals=intervals,
        shots=shot_points,
        lock_singing=effective_lock_singing,
    )
    with ws.lock():
        ws.load_manifest()
        ws.write_stage("05_timed", ir)
        ws.manifest["frozen"] = True
        ws.save_manifest()
    return {
        "ok": True,
        "workspace": str(ws.run_dir),
        "base_stage": base_stage,
        "stage": "05_timed",
        "frozen": True,
        "shot_cuts": len(shot_points),
        **report,
        "next": "run `subhue view --compact` then `subhue patch --mode translate_only`",
    }


def _impl_format_layout(
    video: str | None,
    work_dir: str | None,
    aspect: str | None = None,
    max_units: float | None = None,
) -> dict[str, Any]:
    ws = workspace_required(video, work_dir)
    cfg = load_config(project_dir())
    candidates = ["06_translated", "05_timed", "04_aligned", "03_resolved", "02_proposed", "01_raw"]
    base_stage = None
    for candidate in candidates:
        if ws.has_stage(candidate):
            base_stage = candidate
            break
    if base_stage is None:
        raise SubhueError("STAGE_MISSING", "no stage found for format-layout")
    require_fresh(ws, base_stage)
    ir = ws.load_stage(base_stage)
    overrides = cfg.get("layout", {})
    report = format_layout(
        ir,
        aspect_profile=aspect,
        max_units=max_units,
        max_units_override=overrides if overrides else None,
    )
    with ws.lock():
        ws.load_manifest()
        ws.write_stage("07_formatted", ir)
    return {
        "ok": True,
        "workspace": str(ws.run_dir),
        "base_stage": base_stage,
        "stage": "07_formatted",
        **report,
        "next": "run `subhue lint`, then `subhue preview-frame` and `subhue burn` / `subhue mux`",
    }


def _impl_shift(
    video: str | None,
    work_dir: str | None,
    offset_ms: int,
    section: str | None = None,
) -> dict[str, Any]:
    ws = workspace_required(video, work_dir)
    stage, ir = load_latest(ws)
    if stage is None or ir is None:
        raise SubhueError("STAGE_MISSING", "no stage found to shift")
    report = shift_timeline(ir, offset_ms=offset_ms, section=section)
    with ws.lock():
        ws.load_manifest()
        ws.write_stage(stage, ir)
    return {
        "ok": True,
        "workspace": str(ws.run_dir),
        "stage": stage,
        **report,
        "stale": stale_summary(ws),
    }


def reconcile_cmd(
    video: str | None = typer.Option(None, "--for"),
    work_dir: str | None = typer.Option(None, "-w"),
    ref: str = typer.Option(..., "--ref", help="reference lyrics / script file"),
    ref_format: str = typer.Option("inline", "--ref-format", help="inline | interleaved | monolingual"),
    propose: bool = typer.Option(True, "--propose/--no-propose"),
) -> None:
    if not propose:
        raise typer.BadParameter("only --propose is supported in this release")
    return guarded(_impl_reconcile)(video, work_dir, ref, ref_format)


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
    )


def refine_timing_cmd(
    video: str | None = typer.Option(None, "--for"),
    work_dir: str | None = typer.Option(None, "-w"),
    lock_singing: bool | None = typer.Option(None, "--lock-singing/--no-lock-singing"),
    shots: bool = typer.Option(True, "--shots/--no-shots"),
) -> None:
    return guarded(_impl_refine_timing)(video, work_dir, lock_singing, shots)


def format_layout_cmd(
    video: str | None = typer.Option(None, "--for"),
    work_dir: str | None = typer.Option(None, "-w"),
    aspect: str | None = typer.Option(None, "--aspect", help="landscape | portrait | square"),
    max_units: float | None = typer.Option(None, "--max-units", help="override max line width units"),
) -> None:
    return guarded(_impl_format_layout)(video, work_dir, aspect, max_units)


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
        vocal_sep_model: str | None = typer.Option(None, "--vocal-sep-model", help="model filename for audio-separator"),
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
        )

    make_transcribe_subcommands(sub, _resolve_profile_cfg)
    return sub


def register(app: typer.Typer) -> None:
    app.add_typer(_build_transcribe_app(), name="transcribe")
    app.command("reconcile")(reconcile_cmd)
    app.command("align")(align_cmd)
    app.command("refine-timing")(refine_timing_cmd)
    app.command("format-layout")(format_layout_cmd)
    app.command("shift")(shift_cmd)
