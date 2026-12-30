from __future__ import annotations

from pathlib import Path
from typing import Any

from ..core.runner import run_worker
from ..schema.ir import TranscriptIR
from .helpers import (
    assign_segments_to_chunks,
    bridge_singing_gaps,
    finalize_aligned_segments,
    group_by_track,
    guard_words_with_vad,
    interpolate_words,
    mark_overlapping_tracks,
    normalize_backend_words,
    repair_collapsed_segments,
    trim_singing_tail,
    window_segments,
)

QWEN3_LANGUAGES = {"zh", "en", "ja", "ko", "yue", "fr", "de", "es", "ru", "ar", "pt"}
COARSE_BOUND_PROVIDERS = {
    "reference",
    "host_agent",
    "gemini",
    "moss",
    "moss-local",
    "funasr-nano",
    "kanaria",
    "haas-ja",
}

__all__ = [
    "QWEN3_LANGUAGES",
    "align_with_qwen",
    "assign_segments_to_chunks",
    "bridge_singing_gaps",
    "degrade_align",
    "group_by_track",
    "guard_words_with_vad",
    "interpolate_words",
    "mark_overlapping_tracks",
    "normalize_backend_words",
    "repair_collapsed_segments",
    "trim_singing_tail",
    "window_segments",
]


def align_with_qwen(
    ir: TranscriptIR,
    cfg: dict[str, Any],
    *,
    audio_path: str | Path | None,
    speech_intervals: list[tuple[int, int]] | None = None,
    scoped: bool = False,
    section: str | None = None,
    asr_model: str | None = None,
    max_window_ms: int | None = None,
) -> dict[str, Any]:
    targets = [
        seg
        for seg in ir.segments
        if seg.text.strip()
        and (section is None or seg.chapter_id == section)
        and (not scoped or seg.kind in {"singing", "speech"})
    ]
    if not targets:
        return {"aligned": 0, "interpolated": 0, "aligner": "qwen3", "tracks": 0, "windows": 0, "overlapping_tracks": 0}
    python_env = "align-qwen"
    tracks = group_by_track(targets)
    by_seg: dict[Any, Any] = {}
    worker_windows: list[dict[str, Any]] = []
    is_coarse_ref = ir.source.provider == "reference"
    is_coarse_bounds = is_coarse_ref or ir.source.provider in COARSE_BOUND_PROVIDERS
    media_duration_ms = int(ir.media.duration_ms or 0)
    anchored_chunks = 0
    warnings: list[str] = []
    cached_asr_chunks: list[dict[str, Any]] | None = None
    if is_coarse_ref and audio_path and media_duration_ms > 15_000 and len(targets) > 2:
        try:
            anchor_res = run_worker(
                python_env,
                "transcribe_qwen_asr_chunks",
                {
                    "audio_path": str(audio_path),
                    "language": ir.source.primary_language or targets[0].language,
                    "model_path": asr_model,
                    "chunk_ms": 16_000,
                },
                cfg,
                timeout=1800,
            )
            asr_chunks = anchor_res.get("chunks") or []
            if len(asr_chunks) > 1:
                cached_asr_chunks = asr_chunks
                anchored_chunks = len(asr_chunks)
        except Exception as exc:
            warnings.append(f"qwen3 anchor chunking skipped ({type(exc).__name__}): {exc}")
            cached_asr_chunks = None
    effective_window_ms = (
        max(10_000, int(max_window_ms)) if max_window_ms is not None else (120_000 if is_coarse_ref else 15_000)
    )
    for track_id, track_segs in tracks.items():
        windows = window_segments(
            track_segs,
            max_window_ms=effective_window_ms,
            split_by_language=True,
            default_language=ir.source.primary_language,
        )
        for win_idx, win_segs in enumerate(windows):
            win_start = 0 if (is_coarse_ref and len(windows) == 1) else max(0, min(s.start_ms for s in win_segs) - 300)
            win_end = (
                (media_duration_ms or max(s.end_ms for s in win_segs))
                if (is_coarse_ref and len(windows) == 1)
                else max(s.end_ms for s in win_segs) + 300
            )
            payload_items = [
                {
                    "segment_id": seg.id,
                    "text": seg.text,
                    "offset_ms": seg.start_ms,
                    "end_ms": seg.end_ms,
                    "language": seg.language or ir.source.primary_language,
                    "track": track_id,
                    "window_id": f"t{track_id}_w{win_idx:03d}",
                    "audio_path": str(audio_path) if audio_path else None,
                }
                for seg in win_segs
            ]
            multi_windows_payload: list[dict[str, Any]] | None = None
            if cached_asr_chunks and audio_path and len(win_segs) > 2:
                if len(windows) == 1:
                    win_chunks = cached_asr_chunks
                else:
                    win_chunks = [
                        c
                        for c in cached_asr_chunks
                        if int(c.get("end_ms", 0)) >= win_start and int(c.get("start_ms", 0)) <= win_end
                    ]
                if len(win_chunks) > 1:
                    assign = assign_segments_to_chunks(
                        win_segs, win_chunks, language=ir.source.primary_language or win_segs[0].language
                    )
                    grouped: dict[int, list[dict[str, Any]]] = {}
                    for seg_item, chunk_idx in zip(payload_items, assign):
                        grouped.setdefault(chunk_idx, []).append(seg_item)
                    pad_ms = 3000
                    multi_windows_payload = []
                    for chunk_idx in sorted(grouped):
                        ch = win_chunks[chunk_idx]
                        multi_windows_payload.append(
                            {
                                "start_ms": max(0, int(ch["start_ms"]) - pad_ms),
                                "end_ms": min(
                                    media_duration_ms or int(ch["end_ms"]) + pad_ms, int(ch["end_ms"]) + pad_ms
                                ),
                                "language": ir.source.primary_language or win_segs[0].language,
                                "items": grouped[chunk_idx],
                            }
                        )
            worker_payload: dict[str, Any] = {
                "items": payload_items,
                "track": track_id,
                "audio_path": str(audio_path) if audio_path else None,
                "model_path": None,
                "language": ir.source.primary_language or win_segs[0].language,
            }
            if multi_windows_payload:
                worker_payload["multi_windows"] = multi_windows_payload
            else:
                worker_payload["joint_window"] = bool(audio_path and len(win_segs) > 1)
                worker_payload["window_start_ms"] = win_start
                worker_payload["window_end_ms"] = win_end
            worker_windows.append(worker_payload)
    batch = worker_windows[0] if len(worker_windows) == 1 else {"windows": worker_windows}
    result = run_worker(python_env, "align_qwen", batch, cfg, timeout=3600 * max(1, len(worker_windows)))
    for r in result.get("results", []):
        if r.get("error"):
            warnings.append(f"segment {r.get('segment_id')}: {r['error']}")
        by_seg[r.get("segment_id")] = r.get("words")
    stats = finalize_aligned_segments(
        ir,
        targets,
        tracks,
        by_seg,
        aligner_name="qwen3",
        is_coarse_bounds=is_coarse_bounds,
        audio_path=audio_path,
        speech_intervals=speech_intervals,
        media_duration_ms=media_duration_ms,
    )
    report: dict[str, Any] = {
        "aligner": "qwen3",
        "tracks": len(tracks),
        "windows": len(worker_windows),
        "anchored_chunks": anchored_chunks,
        **stats,
    }
    if isinstance(result.get("worker_metrics"), dict):
        report["worker_metrics"] = result["worker_metrics"]
    if warnings:
        report["warnings"] = warnings
    return report


def degrade_align(
    ir: TranscriptIR,
    *,
    reason: str = "dependency_missing",
    speech_intervals: list[tuple[int, int]] | None = None,
) -> dict[str, Any]:
    count = 0
    vad_count = 0
    for seg in ir.segments:
        if seg.text.strip():
            seg.words = interpolate_words(seg, speech_intervals=speech_intervals)
            seg.ext["alignment_status"] = "interpolated"
            if speech_intervals:
                seg.ext["align_note"] = "degraded_vad"
                vad_count += 1
            count += 1
    out: dict[str, Any] = {"aligned": 0, "interpolated": count, "degraded": True, "reason": reason}
    if vad_count:
        out["vad_interpolated"] = vad_count
    return out
