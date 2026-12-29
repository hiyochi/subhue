from __future__ import annotations

from pathlib import Path
from typing import Any

from ..core.runner import run_worker
from ..providers.cohere_asr import COHERE_SUPPORTED_LANGUAGES, DEFAULT_COHERE_ASR_MODEL, resolve_cohere_asr_model
from ..schema.ir import TranscriptIR
from .helpers import finalize_aligned_segments
from .qwen3 import (
    COARSE_BOUND_PROVIDERS,
    group_by_track,
    window_segments,
)


def align_with_cohere(
    ir: TranscriptIR,
    cfg: dict[str, Any],
    *,
    audio_path: str | Path | None,
    speech_intervals: list[tuple[int, int]] | None = None,
    section: str | None = None,
    model: str | None = None,
    max_window_ms: int | None = None,
) -> dict[str, Any]:
    """Standalone forced alignment using Cohere Transcribe 2 encoder alignment heads (10 ms, Apache 2.0)."""
    targets = [seg for seg in ir.segments if seg.text.strip() and (section is None or seg.chapter_id == section)]
    if not targets:
        return {
            "aligned": 0,
            "interpolated": 0,
            "aligner": "cohere",
            "tracks": 0,
            "windows": 0,
            "overlapping_tracks": 0,
        }
    resolved_model = resolve_cohere_asr_model(model) or DEFAULT_COHERE_ASR_MODEL
    tracks = group_by_track(targets)
    by_seg: dict[Any, Any] = {}
    worker_windows: list[dict[str, Any]] = []
    warnings: list[str] = []
    unaligned_words: list[dict[str, Any]] = []
    is_coarse_ref = ir.source.provider == "reference"
    is_coarse_bounds = is_coarse_ref or ir.source.provider in COARSE_BOUND_PROVIDERS
    media_duration_ms = int(ir.media.duration_ms or 0)

    unsupported_langs: set[str] = set()

    def _safe_lang(raw: str | None) -> str | None:
        if not raw:
            return None
        base = str(raw).strip().lower().replace("_", "-").split("-")[0]
        if base in COHERE_SUPPORTED_LANGUAGES:
            return base
        unsupported_langs.add(base)
        return None

    effective_window_ms = (
        max(10_000, int(max_window_ms)) if max_window_ms is not None else (120_000 if is_coarse_ref else 30_000)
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
            win_lang = _safe_lang(ir.source.primary_language or win_segs[0].language)
            items = [
                {
                    "segment_id": seg.id,
                    "text": seg.text,
                    "offset_ms": seg.start_ms,
                    "end_ms": seg.end_ms,
                    "language": _safe_lang(seg.language or ir.source.primary_language),
                    "track": track_id,
                    "window_id": f"t{track_id}_w{win_idx:03d}",
                    "audio_path": str(audio_path) if audio_path else None,
                }
                for seg in win_segs
            ]
            worker_windows.append(
                {
                    "items": items,
                    "track": track_id,
                    "audio_path": str(audio_path) if audio_path else None,
                    "model_path": resolved_model,
                    "language": win_lang,
                    "joint_window": bool(audio_path and len(win_segs) > 1),
                    "window_start_ms": win_start,
                    "window_end_ms": win_end,
                }
            )
    batch = worker_windows[0] if len(worker_windows) == 1 else {"windows": worker_windows}
    result = run_worker("local-asr", "align_cohere", batch, cfg, timeout=3600 * max(1, len(worker_windows)))
    if result.get("unaligned_words"):
        unaligned_words.extend(result["unaligned_words"])
    for err in result.get("alignment_errors") or []:
        warnings.append(str(err))
    for r in result.get("results", []):
        if r.get("error"):
            warnings.append(f"segment {r.get('segment_id')}: {r['error']}")
        if r.get("unaligned_words") and not result.get("unaligned_words"):
            unaligned_words.extend(r["unaligned_words"])
        by_seg[r.get("segment_id")] = r.get("words")

    if unsupported_langs:
        langs_list = ", ".join(sorted(unsupported_langs))
        warnings.append(
            f"cohere-asr does not officially support language(s): {langs_list}; "
            "omitted language hint for auto-detection"
        )
    stats = finalize_aligned_segments(
        ir,
        targets,
        tracks,
        by_seg,
        aligner_name="cohere",
        is_coarse_bounds=is_coarse_bounds,
        audio_path=audio_path,
        speech_intervals=speech_intervals,
        media_duration_ms=media_duration_ms,
    )
    report: dict[str, Any] = {
        "aligner": "cohere",
        "model": resolved_model,
        "tracks": len(tracks),
        "windows": len(worker_windows),
        **stats,
    }
    if unaligned_words:
        report["unaligned_words"] = unaligned_words
    if warnings:
        report["warnings"] = warnings
    return report
