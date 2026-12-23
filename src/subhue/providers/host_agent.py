from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError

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

VALID_MODALITIES = {"video", "audio", "audio+keyframes"}
_REL_TIME_RE = re.compile(r"^\s*(?:(\d+):)?(\d{1,2}):(\d{2})(?:\.(\d{1,3}))?\s*$")
_SEC_TIME_RE = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*s?\s*$")

FLAT_DRAFT_SCHEMA: dict[str, Any] = {
    "description": (
        "Flat per-chunk transcript draft. Either a JSON array of segment objects or "
        '{"language": "...", "speakers": [...], "segments": [...]}.'
    ),
    "segment_fields": {
        "start": "chunk-relative MM:SS.mmm (or HH:MM:SS.mmm, seconds float, or int ms)",
        "end": "chunk-relative MM:SS.mmm (must be > start)",
        "spk": "speaker id from palette.json or local id like spk_0",
        "track": "integer track index (0 main, 1 harmony/overlap)",
        "text": "verbatim spoken/sung text (do not translate or reorder)",
    },
    "optional_fields": {
        "kind": "speech | singing | sound_event | music",
        "language": "BCP-47 tag (e.g. ja, zh-CN, en)",
    },
}


class HostAgentDraftSegment(BaseModel):
    model_config = ConfigDict(extra="ignore")
    start: str | int | float
    end: str | int | float
    spk: str = "spk_0"
    track: int = Field(default=0, ge=0)
    text: str
    kind: str = "speech"
    language: str | None = None


class HostAgentDraftSpeaker(BaseModel):
    model_config = ConfigDict(extra="ignore")
    id: str
    name: str | None = None
    visual_cue: str | None = None


class HostAgentDraft(BaseModel):
    model_config = ConfigDict(extra="ignore")
    language: str | None = None
    speakers: list[HostAgentDraftSpeaker] = Field(default_factory=list)
    segments: list[HostAgentDraftSegment] = Field(default_factory=list)


def host_agent_dir(workspace_dir: Path) -> Path:
    path = workspace_dir / "chunks" / "host_agent"
    path.mkdir(parents=True, exist_ok=True)
    return path


def plan_path(workspace_dir: Path) -> Path:
    return host_agent_dir(workspace_dir) / "plan.json"


def ingested_chunk_path(workspace_dir: Path, chunk_index: int) -> Path:
    return host_agent_dir(workspace_dir) / f"chunk_{chunk_index:03d}.ingested.json"


def parse_draft_timestamp_ms(value: str | float) -> int:
    if isinstance(value, bool):
        raise TypeError(f"boolean is not a valid timestamp: {value!r}")
    if isinstance(value, int):
        if value < 0:
            raise ValueError(f"negative timestamp: {value}")
        return value
    if isinstance(value, float):
        if value < 0:
            raise ValueError(f"negative timestamp: {value}")
        return round(value * 1000)
    text = str(value).strip()
    m = _REL_TIME_RE.match(text)
    if m:
        hours = int(m.group(1) or 0)
        minutes = int(m.group(2))
        seconds = int(m.group(3))
        if minutes >= 60 or seconds >= 60:
            raise ValueError(f"invalid MM:SS timestamp: {value!r}")
        frac = int(m.group(4).ljust(3, "0")) if m.group(4) else 0
        return hours * 3_600_000 + minutes * 60_000 + seconds * 1000 + frac
    ms_match = _SEC_TIME_RE.match(text)
    if ms_match:
        return round(float(ms_match.group(1)) * 1000)
    raise ValueError(f"unrecognized timestamp format: {value!r} (expected MM:SS.mmm)")


def _ms_to_mmss(ms: int) -> str:
    ms = max(0, ms)
    total_s, rem_ms = divmod(ms, 1000)
    minutes, seconds = divmod(total_s, 60)
    return f"{minutes:02d}:{seconds:02d}.{rem_ms:03d}"


def host_agent_progress(workspace_dir: Path) -> dict[str, Any] | None:
    p_path = plan_path(workspace_dir)
    if not p_path.is_file():
        return None
    try:
        plan = read_json(p_path)
    except Exception:
        return None
    chunks = plan.get("chunks") or []
    total = len(chunks)
    ingested: list[int] = []
    pending: list[int] = []
    for ch in chunks:
        idx = int(ch["index"])
        if ingested_chunk_path(workspace_dir, idx).is_file():
            ingested.append(idx)
        else:
            pending.append(idx)
    return {
        "modality": plan.get("modality"),
        "total_chunks": total,
        "ingested_chunks": ingested,
        "pending_chunks": pending,
        "complete": total > 0 and not pending,
    }


def _compact_palette(palette: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            "id": str(e.get("id") or e.get("speaker_id") or f"spk_{idx}"),
            "name": e.get("name"),
            "color": e.get("color"),
            "visual_cue": e.get("visual_cue") or e.get("visual"),
        }
        for idx, e in enumerate(palette)
    ]


def prepare_host_agent(
    ctx: ProviderContext,
    *,
    modality: str | None = None,
    chunk_minutes: int | None = None,
    max_chunk_mb: float | None = None,
    fps: float | None = None,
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
    prev_plan: dict[str, Any] = {}
    p_path = plan_path(ctx.workspace_dir)
    if p_path.is_file():
        try:
            prev_plan = read_json(p_path)
        except Exception:
            prev_plan = {}
    plan_changed = bool(prev_plan) and (
        prev_plan.get("modality") != chosen_modality
        or int(prev_plan.get("chunk_minutes") or 0) != target_min
        or float(prev_plan.get("max_chunk_mb") or 0.0) != max_mb
        or float(prev_plan.get("fps") or 1.0) != chosen_fps
        or bool(prev_plan.get("center_channel")) != use_center
    )
    wav_name = "analysis_16k_center.wav" if use_center else "analysis_16k.wav"
    fallback_wav = ctx.workspace_dir / "chunks" / wav_name
    fallback_wav.parent.mkdir(parents=True, exist_ok=True)
    if not fallback_wav.is_file():
        extract_audio(
            ctx.media_path,
            fallback_wav,
            ctx.cfg,
            sample_rate=16000,
            mono=True,
            audio_stream_index=media.get("audio_stream_index") or 0,
            offset_ms=media.get("audio_start_offset_ms") or 0,
            center=use_center,
            dynaudnorm=True,
        )
    speech = detect_speech_intervals_auto(fallback_wav, ctx.cfg)
    duration_ms = int(media.get("duration_ms") or 0)
    target_ms = target_min * 60_000
    min_ms = max(60_000, int(target_ms * 0.75))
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
        already_ingested = ingested_chunk_path(ctx.workspace_dir, idx).is_file()
        entry: dict[str, Any] = {
            "index": idx,
            "start_ms": start_ms,
            "end_ms": end_ms,
            "overlap_ms": overlap_ms,
            "modality": chosen_modality,
            "ingested": already_ingested,
        }
        if already_ingested:
            skipped.append(idx)
            chunks_meta.append(entry)
            continue
        if chosen_modality == "video":
            vid_path = out_dir / f"chunk_{idx:03d}.mp4"
            if plan_changed or not vid_path.is_file() or vid_path.stat().st_size == 0:
                encode_proxy_chunk_capped(
                    ctx.media_path,
                    vid_path,
                    ctx.cfg,
                    start_ms=start_ms,
                    end_ms=end_ms,
                    max_chunk_mb=max_mb,
                    fps=chosen_fps,
                )
            entry["media_path"] = str(vid_path)
            entry["size_bytes"] = vid_path.stat().st_size if vid_path.is_file() else 0
        elif chosen_modality == "audio":
            aud_path = out_dir / f"chunk_{idx:03d}.m4a"
            if plan_changed or not aud_path.is_file() or aud_path.stat().st_size == 0:
                encode_audio_chunk_capped(
                    ctx.media_path,
                    aud_path,
                    ctx.cfg,
                    start_ms=start_ms,
                    end_ms=end_ms,
                    max_chunk_mb=max_mb,
                    center=use_center,
                )
            entry["audio_path"] = str(aud_path)
            entry["size_bytes"] = aud_path.stat().st_size if aud_path.is_file() else 0
        else:
            aud_path = out_dir / f"chunk_{idx:03d}.m4a"
            if plan_changed or not aud_path.is_file() or aud_path.stat().st_size == 0:
                encode_audio_chunk_capped(
                    ctx.media_path,
                    aud_path,
                    ctx.cfg,
                    start_ms=start_ms,
                    end_ms=end_ms,
                    max_chunk_mb=max_mb,
                    center=use_center,
                )
            kf_path = out_dir / f"chunk_{idx:03d}_keyframes.png"
            if plan_changed or not kf_path.is_file() or kf_path.stat().st_size == 0:
                make_keyframe_sheet(
                    ctx.media_path,
                    kf_path,
                    ctx.cfg,
                    start_ms=start_ms,
                    end_ms=end_ms,
                )
            entry["audio_path"] = str(aud_path)
            entry["keyframes_path"] = str(kf_path)
            entry["size_bytes"] = (
                (aud_path.stat().st_size if aud_path.is_file() else 0)
                + (kf_path.stat().st_size if kf_path.is_file() else 0)
            )
        chunks_meta.append(entry)
    plan = {
        "provider": "host_agent",
        "profile": ctx.profile_name,
        "modality": chosen_modality,
        "chunk_minutes": target_min,
        "max_chunk_mb": max_mb,
        "fps": chosen_fps,
        "center_channel": use_center,
        "duration_ms": duration_ms,
        "language": ctx.extra.get("language"),
        "chunks": chunks_meta,
    }
    write_json_atomic(plan_path(ctx.workspace_dir), plan)
    palette = _compact_palette(load_palette(ctx.project_dir))
    return {
        "provider": "host_agent",
        "modality": chosen_modality,
        "plan_path": str(plan_path(ctx.workspace_dir)),
        "total_chunks": len(chunks_meta),
        "skipped_ingested": skipped,
        "chunks": chunks_meta,
        "palette": palette,
        "draft_schema": FLAT_DRAFT_SCHEMA,
        "next": "inspect each chunk with the host agent and run `subhue transcribe ingest --chunk N --input draft.json`",
    }


def _load_draft_json(input_path: Path) -> Any:
    if not input_path.is_file():
        raise SubhueError(
            "DRAFT_NOT_FOUND",
            f"draft file not found: {input_path}",
            exit_code=EXIT_USAGE,
        )
    text = input_path.read_text(encoding="utf-8-sig")
    try:
        return json.loads(text)
    except json.JSONDecodeError as exc:
        raise SubhueError(
            "DRAFT_INVALID_JSON",
            f"invalid JSON at line {exc.lineno} column {exc.colno}: {exc.msg}",
            exit_code=EXIT_USAGE,
            details={"line": exc.lineno, "column": exc.colno, "path": str(input_path)},
        ) from exc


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
    target = ingested_chunk_path(ctx.workspace_dir, int(chunk_index))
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

    wav_path = ensure_wav_16k(
        media_file,
        host_agent_dir(ctx.workspace_dir) / f"chunk_{int(chunk_index):03d}_fallback_16k.wav",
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
    target = ingested_chunk_path(ctx.workspace_dir, int(chunk_index))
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
        c_path = ingested_chunk_path(ctx.workspace_dir, idx)
        if c_path.is_file():
            rec = read_json(c_path)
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
    report = {
        "chunks": len(plan.get("chunks", [])),
        "assembled_chunks": len(results),
        "missing_chunks": missing,
        "local_filled_chunks": local_filled,
        "deduped_segments": len(segments),
        **report_extra,
    }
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
