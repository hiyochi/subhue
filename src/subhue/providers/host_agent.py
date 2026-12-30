from __future__ import annotations

from pathlib import Path
from typing import Any

from pydantic import ValidationError

from ..core.cache import atomic_media_output, cache_id, find_media_chunk_file, media_chunks_dir
from ..core.workspace import read_json, write_json_atomic
from ..media.chunker import (
    chunk_ranges,
    detect_speech_intervals_auto,
    encode_audio_chunk_capped,
    encode_proxy_chunk_capped,
    make_keyframe_sheet,
)
from ..media.ffmpeg import detect_shots, extract_audio
from ..schema.response import EXIT_USAGE, SubhueError
from .base import ProviderContext, ProviderOutput
from .gemini import GeminiProvider, known_speakers_from_palette, load_palette
from .host_agent_schema import (
    FLAT_DRAFT_SCHEMA,
    VALID_MODALITIES,
    HostAgentDraft,
    HostAgentDraftSegment,
    HostAgentDraftSpeaker,
    host_agent_dir,
    host_agent_progress,
    ingested_chunk_path,
    load_ingested_chunk,
    parse_draft_timestamp_ms,
    plan_path,
)
from .host_agent_schema import (
    compact_palette as _compact_palette,
)
from .host_agent_schema import (
    load_draft_json as _load_draft_json,
)
from .host_agent_schema import (
    ms_to_mmss as _ms_to_mmss,
)

__all__ = [
    "FLAT_DRAFT_SCHEMA",
    "VALID_MODALITIES",
    "HostAgentDraft",
    "HostAgentDraftSegment",
    "HostAgentDraftSpeaker",
    "assemble_host_agent",
    "host_agent_dir",
    "host_agent_progress",
    "ingest_host_agent_chunk",
    "ingest_local_fallback_chunk",
    "ingested_chunk_path",
    "parse_draft_timestamp_ms",
    "plan_path",
    "prepare_host_agent",
]


def prepare_host_agent(
    ctx: ProviderContext,
    *,
    modality: str | None = None,
    chunk_minutes: int | None = None,
    max_chunk_mb: float | None = None,
    fps: float | None = None,
    vocal_sep: bool | None = None,
    vocal_sep_engine: str | None = None,
    vocal_sep_model: str | None = None,
) -> dict[str, Any]:
    media = ctx.media
    chosen_modality = str(modality or ctx.profile.get("modality") or ("video" if media.get("has_video") else "audio"))
    if chosen_modality not in VALID_MODALITIES:
        raise SubhueError(
            "BAD_MODALITY",
            f"unsupported modality: {chosen_modality!r}",
            exit_code=EXIT_USAGE,
            details={"options": sorted(VALID_MODALITIES)},
        )
    if chosen_modality in {"video", "audio+keyframes"} and not media.get("has_video"):
        chosen_modality = "audio"
    target_min = max(1, int(chunk_minutes or ctx.profile.get("chunk_minutes") or 4))
    max_mb = float(max_chunk_mb if max_chunk_mb is not None else (ctx.profile.get("max_chunk_mb") or 12.0))
    chosen_fps = float(fps if fps is not None else (ctx.profile.get("fps") or 1.0))
    use_center = bool(ctx.extra.get("center_channel"))
    media_input = ctx.media_input()
    existing_stem = ctx.workspace_dir / "stems" / "vocals_stereo.wav"
    vocal_stem_path: Path | None = None
    stems_info: dict[str, Any] | None = None
    vocal_sep_hint: str | None = None
    if vocal_sep is True:
        from ..media.vocal_sep import separate_vocals

        stems_info = separate_vocals(
            ctx.workspace_dir,
            ctx.media_path,
            ctx.cfg,
            offset_ms=int(media.get("audio_start_offset_ms") or 0),
            audio_stream_index=media.get("audio_stream_index"),
            engine=vocal_sep_engine or "demucs",
            model_filename=vocal_sep_model,
        )
        vocal_stem_path = Path(stems_info["path"])
    elif vocal_sep is None and bool(ctx.profile.get("vocal_sep")):
        if existing_stem.is_file() and existing_stem.stat().st_size > 0:
            vocal_stem_path = existing_stem
            stems_info = {"path": str(existing_stem), "reused": True}
        else:
            vocal_sep_hint = (
                "no cached vocal stem yet; pass `--vocal-sep` to send cleaner separated vocals to host_agent "
                "without adding extra Tokens"
            )
    if vocal_stem_path is not None:
        audio_source = vocal_stem_path
        audio_offset_ms = 0
        audio_stream_index = None
        audio_center = False
        st = vocal_stem_path.stat()
        stem_sig: tuple[str, int, int] | None = (str(vocal_stem_path.resolve()), st.st_size, st.st_mtime_ns)
    else:
        audio_source = ctx.media_path
        audio_offset_ms = media_input[3]
        audio_stream_index = media_input[2]
        audio_center = use_center
        stem_sig = None
    analysis_id = cache_id("host-agent-analysis-v1", media_input, stem_sig)
    fallback_wav = media_chunks_dir(ctx.workspace_dir) / f"host_agent_analysis_{analysis_id}.wav"
    if not fallback_wav.is_file():
        with atomic_media_output(fallback_wav) as staged:
            extract_audio(
                audio_source,
                staged,
                ctx.cfg,
                sample_rate=16000,
                mono=True,
                audio_stream_index=audio_stream_index or 0 if vocal_stem_path is None else None,
                offset_ms=audio_offset_ms,
                center=audio_center,
                dynaudnorm=vocal_stem_path is None,
            )
    speech = detect_speech_intervals_auto(fallback_wav, ctx.cfg)
    duration_ms = int(media.get("duration_ms") or 0)
    target_ms = target_min * 60_000
    min_ms = int(target_ms * 0.75)
    max_ms = max(min_ms + 30_000, int(target_ms * 1.25))
    shot_cuts: list[int] | None = None
    if media.get("has_video") and not media.get("is_vfr") and duration_ms > max_ms:
        try:
            shot_cuts = detect_shots(ctx.media_path, ctx.cfg)
        except SubhueError:
            shot_cuts = None
    ranges = chunk_ranges(
        duration_ms,
        speech,
        target_chunk_ms=target_ms,
        min_chunk_ms=min_ms,
        max_chunk_ms=max_ms,
        overlap_ms=7_000,
        shot_cuts=shot_cuts,
    )
    out_dir = host_agent_dir(ctx.workspace_dir)
    chunks_meta: list[dict[str, Any]] = []
    skipped: list[int] = []
    for pos, rng in enumerate(ranges):
        idx = int(rng["index"])
        start_ms = int(rng["start_ms"])
        end_ms = int(rng["end_ms"])
        overlap_ms = (
            end_ms - int(ranges[pos + 1]["start_ms"])
            if pos + 1 < len(ranges) and int(ranges[pos + 1]["start_ms"]) < end_ms
            else 0
        )
        input_id = cache_id(
            "host-agent-chunk-v1",
            media_input,
            start_ms,
            end_ms,
            chosen_modality,
            max_mb,
            chosen_fps if chosen_modality == "video" else None,
            stem_sig,
        )
        entry: dict[str, Any] = {
            "index": idx,
            "input_id": input_id,
            "start_ms": start_ms,
            "end_ms": end_ms,
            "overlap_ms": overlap_ms,
            "modality": chosen_modality,
        }
        already_ingested = load_ingested_chunk(ctx.workspace_dir, entry) is not None
        entry["ingested"] = already_ingested
        stem = f"chunk_{idx:03d}_{input_id}"
        if chosen_modality == "video":
            proxy = out_dir / f"{stem}.mp4"
            entry["media_path"] = str(proxy)
        else:
            proxy = out_dir / f"{stem}.m4a"
            entry["audio_path"] = str(proxy)
        if not already_ingested and (not proxy.is_file() or proxy.stat().st_size == 0):
            with atomic_media_output(proxy) as staged:
                if chosen_modality == "video":
                    encode_proxy_chunk_capped(
                        ctx.media_path,
                        staged,
                        ctx.cfg,
                        start_ms=start_ms,
                        end_ms=end_ms,
                        max_chunk_mb=max_mb,
                        fps=chosen_fps,
                        center=audio_center,
                        offset_ms=audio_offset_ms,
                        audio_stream_index=audio_stream_index,
                        audio_src=vocal_stem_path,
                    )
                else:
                    encode_audio_chunk_capped(
                        audio_source,
                        staged,
                        ctx.cfg,
                        start_ms=start_ms,
                        end_ms=end_ms,
                        max_chunk_mb=max_mb,
                        center=audio_center,
                        offset_ms=audio_offset_ms,
                        audio_stream_index=audio_stream_index,
                    )
        entry["size_bytes"] = proxy.stat().st_size if proxy.is_file() else 0
        if chosen_modality == "audio+keyframes":
            sheet = out_dir / f"{stem}_keyframes.png"
            if not already_ingested and (not sheet.is_file() or sheet.stat().st_size == 0):
                with atomic_media_output(sheet) as staged:
                    make_keyframe_sheet(ctx.media_path, staged, ctx.cfg, start_ms=start_ms, end_ms=end_ms)
            entry["keyframes_path"] = str(sheet)
            entry["size_bytes"] += sheet.stat().st_size if sheet.is_file() else 0
        if already_ingested:
            skipped.append(idx)
        chunks_meta.append(entry)
    plan = {
        "provider": "host_agent",
        "profile": ctx.profile_name,
        "modality": chosen_modality,
        "chunk_minutes": target_min,
        "max_chunk_mb": max_mb,
        "fps": chosen_fps,
        "center_channel": use_center,
        "vocal_sep": vocal_stem_path is not None,
        **({"vocal_stem": str(vocal_stem_path)} if vocal_stem_path is not None else {}),
        "duration_ms": duration_ms,
        "language": ctx.extra.get("language"),
        "chunks": chunks_meta,
    }
    write_json_atomic(plan_path(ctx.workspace_dir), plan)
    palette = _compact_palette(load_palette(ctx.project_dir))
    res: dict[str, Any] = {
        "provider": "host_agent",
        "modality": chosen_modality,
        "plan_path": str(plan_path(ctx.workspace_dir)),
        "total_chunks": len(chunks_meta),
        "skipped_ingested": skipped,
        "vocal_sep": vocal_stem_path is not None,
        **({"stems": stems_info} if stems_info is not None else {}),
        **({"vocal_sep_hint": vocal_sep_hint} if vocal_sep_hint else {}),
        "chunks": chunks_meta,
        "palette": palette,
        "draft_schema": FLAT_DRAFT_SCHEMA,
        "next": "inspect each chunk with the host agent and run `subhue transcribe ingest --chunk N --input draft.json`",
    }
    return res


def ingest_host_agent_chunk(
    ctx: ProviderContext,
    *,
    chunk_index: int,
    input_path: str | Path,
) -> dict[str, Any]:
    p_path = plan_path(ctx.workspace_dir)
    if not p_path.is_file():
        raise SubhueError(
            "HOST_AGENT_PLAN_MISSING",
            "host_agent plan.json not found; run `subhue transcribe prepare --provider host_agent` first",
            exit_code=EXIT_USAGE,
        )
    plan = read_json(p_path)
    chunks_by_idx = {int(c["index"]): c for c in plan.get("chunks", [])}
    chunk = chunks_by_idx.get(int(chunk_index))
    if chunk is None:
        raise SubhueError(
            "CHUNK_NOT_FOUND",
            f"chunk {chunk_index} not in plan (available: {sorted(chunks_by_idx)})",
            exit_code=EXIT_USAGE,
        )
    raw = _load_draft_json(Path(input_path).expanduser())
    if isinstance(raw, list):
        payload_obj: dict[str, Any] = {"segments": raw}
    elif isinstance(raw, dict):
        payload_obj = raw
    else:
        raise SubhueError(
            "DRAFT_SCHEMA_INVALID",
            "draft root must be a JSON object or array of segment objects",
            exit_code=EXIT_USAGE,
        )
    try:
        draft = HostAgentDraft.model_validate(payload_obj)
    except ValidationError as exc:
        raise SubhueError(
            "DRAFT_SCHEMA_INVALID",
            f"draft schema validation failed: {exc}",
            exit_code=EXIT_USAGE,
            details={"errors": exc.errors()},
        ) from exc
    chunk_duration_ms = max(0, int(chunk["end_ms"]) - int(chunk["start_ms"]))
    normalized_segments: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    for idx, seg in enumerate(draft.segments):
        try:
            start_ms = parse_draft_timestamp_ms(seg.start)
            end_ms = parse_draft_timestamp_ms(seg.end)
        except (ValueError, TypeError) as exc:
            errors.append({"index": idx, "error": str(exc)})
            continue
        if end_ms <= start_ms:
            errors.append({"index": idx, "error": f"end ({seg.end}) must be after start ({seg.start})"})
            continue
        if chunk_duration_ms and start_ms > chunk_duration_ms + 5000:
            errors.append(
                {
                    "index": idx,
                    "error": f"start ({seg.start}) exceeds chunk duration {_ms_to_mmss(chunk_duration_ms)}",
                }
            )
            continue
        text = seg.text.strip()
        if not text:
            continue
        kind = seg.kind if seg.kind in {"speech", "singing", "sound_event", "music"} else "speech"
        normalized_segments.append(
            {
                "start": _ms_to_mmss(start_ms),
                "end": _ms_to_mmss(end_ms),
                "text": text,
                "kind": kind,
                "speaker_ids": [seg.spk.strip()] if seg.spk and seg.spk.strip() else [],
                "track": seg.track,
                **({"language": seg.language} if seg.language else {}),
            }
        )
    if errors:
        raise SubhueError(
            "DRAFT_TIMESTAMP_INVALID",
            f"invalid segment timestamps in chunk {chunk_index}: {errors[0]['error']}",
            exit_code=EXIT_USAGE,
            details={"errors": errors},
        )
    record = {
        "chunk_index": int(chunk_index),
        "input_id": chunk.get("input_id"),
        "start_ms": int(chunk["start_ms"]),
        "end_ms": int(chunk["end_ms"]),
        "overlap_ms": int(chunk.get("overlap_ms") or 0),
        "payload": {
            "language": draft.language or plan.get("language"),
            "speakers": [sp.model_dump() for sp in draft.speakers],
            "segments": normalized_segments,
        },
        "source": "host_agent",
    }
    target = ingested_chunk_path(ctx.workspace_dir, int(chunk_index), chunk.get("input_id"))
    write_json_atomic(target, record)
    progress = host_agent_progress(ctx.workspace_dir)
    return {
        "chunk_index": int(chunk_index),
        "segments_ingested": len(normalized_segments),
        "ingested_path": str(target),
        "progress": progress,
    }


def ingest_local_fallback_chunk(
    ctx: ProviderContext,
    *,
    chunk_index: int,
    fallback_provider: str | None = None,
) -> dict[str, Any]:
    """Transcribe a single blocked chunk locally and store as ingested."""
    from ..core.runner import run_worker

    p_path = plan_path(ctx.workspace_dir)
    if not p_path.is_file():
        raise SubhueError(
            "HOST_AGENT_PLAN_MISSING",
            "host_agent plan.json not found; run `subhue transcribe prepare --provider host_agent` first",
            exit_code=EXIT_USAGE,
        )
    plan = read_json(p_path)
    chunks_by_idx = {int(c["index"]): c for c in plan.get("chunks", [])}
    chunk = chunks_by_idx.get(int(chunk_index))
    if chunk is None:
        raise SubhueError("CHUNK_NOT_FOUND", f"chunk {chunk_index} not in plan", exit_code=EXIT_USAGE)
    media_file = chunk.get("audio_path") or chunk.get("media_path")
    if not media_file:
        raise SubhueError("CHUNK_MEDIA_MISSING", f"no prepared media for chunk {chunk_index}", exit_code=EXIT_USAGE)
    from .base import ensure_wav_16k

    input_suffix = f"_{chunk['input_id']}" if chunk.get("input_id") else ""
    wav_path = ensure_wav_16k(
        media_file,
        host_agent_dir(ctx.workspace_dir) / f"chunk_{int(chunk_index):03d}{input_suffix}_fallback_16k.wav",
        ctx.cfg,
    )
    chosen_fb = str(fallback_provider or ctx.profile.get("local_fallback_provider") or "faster-whisper").lower()
    lang = ctx.extra.get("language") or plan.get("language")
    if chosen_fb == "qwen3-asr":
        from .qwen_asr import select_qwen_asr_model

        qwen_model = select_qwen_asr_model(ctx.profile)
        proc = run_worker(
            "align-qwen",
            "transcribe_qwen_asr",
            {
                "audio_path": str(wav_path),
                "language": lang,
                "model_path": qwen_model,
            },
            ctx.cfg,
            timeout=3600,
        )
        raw_segs = (proc.get("raw") or proc).get("segments", [])
        detected_lang = (proc.get("raw") or proc).get("language") or lang
    elif chosen_fb in {"faster-whisper", "whisper"}:
        fw_model = str(ctx.profile.get("model") or "small")
        proc = run_worker(
            "local-asr",
            "transcribe_faster_whisper",
            {
                "audio_path": str(wav_path),
                "language": lang,
                "model": fw_model,
            },
            ctx.cfg,
            timeout=3600,
        )
        raw_segs = proc.get("segments", [])
        detected_lang = proc.get("language") or lang
    else:
        raise SubhueError(
            "UNKNOWN_FALLBACK_PROVIDER",
            f"unsupported local fallback provider: {chosen_fb!r}",
            exit_code=EXIT_USAGE,
            details={"options": ["faster-whisper", "qwen3-asr"]},
        )
    segs = [
        {
            "start": _ms_to_mmss(int(s.get("start_ms", 0))),
            "end": _ms_to_mmss(max(int(s.get("start_ms", 0)) + 1, int(s.get("end_ms", 0)))),
            "text": str(s.get("text", "")).strip(),
            "kind": "speech",
            "speaker_ids": [],
            "track": 0,
        }
        for s in raw_segs
        if str(s.get("text", "")).strip()
    ]
    record = {
        "chunk_index": int(chunk_index),
        "input_id": chunk.get("input_id"),
        "start_ms": int(chunk["start_ms"]),
        "end_ms": int(chunk["end_ms"]),
        "overlap_ms": int(chunk.get("overlap_ms") or 0),
        "payload": {
            "language": detected_lang,
            "speakers": [],
            "segments": segs,
        },
        "source": "local_fallback",
        "fallback_provider": chosen_fb,
    }
    target = ingested_chunk_path(ctx.workspace_dir, int(chunk_index), chunk.get("input_id"))
    write_json_atomic(target, record)
    return {
        "chunk_index": int(chunk_index),
        "segments_ingested": len(segs),
        "ingested_path": str(target),
        "source": "local_fallback",
        "fallback_provider": chosen_fb,
        "progress": host_agent_progress(ctx.workspace_dir),
    }


def assemble_host_agent(
    ctx: ProviderContext,
    *,
    allow_partial: bool = False,
) -> ProviderOutput:
    p_path = plan_path(ctx.workspace_dir)
    if not p_path.is_file():
        raise SubhueError(
            "HOST_AGENT_PLAN_MISSING",
            "host_agent plan.json not found; run `subhue transcribe prepare --provider host_agent` first",
            exit_code=EXIT_USAGE,
        )
    plan = read_json(p_path)
    results: list[dict[str, Any]] = []
    missing: list[int] = []
    local_filled: list[int] = []
    for ch in plan.get("chunks", []):
        idx = int(ch["index"])
        rec = load_ingested_chunk(ctx.workspace_dir, ch)
        if rec is not None:
            rec = {**rec, "overlap_ms": int(ch.get("overlap_ms") or 0)}
            results.append(rec)
            if rec.get("source") == "local_fallback":
                local_filled.append(idx)
        else:
            missing.append(idx)
    if missing and not allow_partial:
        raise SubhueError(
            "CHUNKS_INCOMPLETE",
            f"cannot assemble; missing ingested chunks: {missing}",
            exit_code=EXIT_USAGE,
            hint="ingest remaining chunks or pass --allow-partial",
            details={"missing_chunks": missing},
        )
    if not results:
        raise SubhueError(
            "CHUNKS_EMPTY",
            "no ingested chunks available to assemble",
            exit_code=EXIT_USAGE,
        )
    palette = load_palette(ctx.project_dir)
    known = known_speakers_from_palette(palette)
    stitcher = GeminiProvider()
    segments, speakers, report_extra, lang, _ = stitcher._stitch(ctx, results, known)
    report: dict[str, Any] = {
        "chunks": len(plan.get("chunks", [])),
        "assembled_chunks": len(results),
        "missing_chunks": missing,
        "local_filled_chunks": local_filled,
        "deduped_segments": len(segments),
        **report_extra,
    }
    has_relink_candidates = bool(local_filled) or any(
        len(s.speaker_ids or []) == 1 and str(s.speaker_ids[0]).startswith("c") and "_spk_" in str(s.speaker_ids[0])
        for s in segments
    )
    if has_relink_candidates and speakers and bool(ctx.profile.get("relink_speakers", True)):
        existing_audio = find_media_chunk_file(
            ctx.workspace_dir,
            "analysis_16k_center.wav",
            "align_16k_center.wav",
            "analysis_16k.wav",
            "align_16k.wav",
        )
        if existing_audio is None:
            for search_dir in (ctx.workspace_dir / "chunks" / "media", ctx.workspace_dir / "chunks"):
                if search_dir.is_dir():
                    existing_audio = next(search_dir.glob("host_agent_analysis_*.wav"), None)
                    if existing_audio is not None:
                        break
        if existing_audio is not None:
            from .diarize import relink_chunk_speakers

            report["speaker_relink"] = relink_chunk_speakers(
                segments,
                speakers,
                existing_audio,
                ctx.cfg,
                model=str(ctx.profile.get("relink_model") or "wespeaker-resnet293"),
                apply=bool(ctx.profile.get("relink_speakers_apply", False)),
            )
    return ProviderOutput(
        provider="host_agent",
        model="host_agent",
        modality=str(plan.get("modality") or "video"),
        primary_language=lang or plan.get("language"),
        segments=segments,
        speakers=speakers,
        capabilities={
            "has_word_timestamps": False,
            "has_diarization": True,
            "has_confidence": False,
        },
        report=report,
    )
