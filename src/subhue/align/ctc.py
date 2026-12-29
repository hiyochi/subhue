"""CTC forced alignment via torchaudio's MMS_FA pipeline (20 ms frame step).

Note: Meta MMS_FA pretrained weights are distributed under CC-BY-NC 4.0 (non-commercial).
For commercial-friendly forced alignment, prefer ``--aligner qwen3`` (Apache-2.0),
``--aligner cohere`` (Apache-2.0), or ``--aligner sofa`` (MIT, singing-oriented).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ..core.runner import run_worker
from ..schema.ir import TranscriptIR
from .helpers import finalize_aligned_segments
from .normalize import normalize_for_ctc
from .phonetic import phonetic_tokens
from .qwen3 import (
    COARSE_BOUND_PROVIDERS,
    group_by_track,
    window_segments,
)


def _romanize_for_mms(text: str, language: str | None) -> str:
    tokens = phonetic_tokens(text, language=language)
    parts = ["".join(ch for ch in t.phonetic.lower() if "a" <= ch <= "z" or ch == "'") for t in tokens]
    return "".join(p for p in parts if p)


def align_with_ctc(
    ir: TranscriptIR,
    cfg: dict[str, Any],
    *,
    audio_path: str | Path | None,
    speech_intervals: list[tuple[int, int]] | None = None,
    section: str | None = None,
) -> dict[str, Any]:
    targets = [seg for seg in ir.segments if seg.text.strip() and (section is None or seg.chapter_id == section)]
    if not targets:
        return {"aligned": 0, "interpolated": 0, "aligner": "ctc", "tracks": 0, "windows": 0, "overlapping_tracks": 0}
    tracks = group_by_track(targets)
    by_seg: dict[Any, Any] = {}
    worker_windows: list[dict[str, Any]] = []
    is_coarse_ref = ir.source.provider == "reference"
    is_coarse_bounds = is_coarse_ref or ir.source.provider in COARSE_BOUND_PROVIDERS
    media_duration_ms = int(ir.media.duration_ms or 0)
    for track_id, track_segs in tracks.items():
        windows = window_segments(track_segs, max_window_ms=60_000)
        for win_idx, win_segs in enumerate(windows):
            win_start = 0 if (is_coarse_ref and len(windows) == 1) else max(0, min(s.start_ms for s in win_segs) - 300)
            win_end = (
                (media_duration_ms or max(s.end_ms for s in win_segs))
                if (is_coarse_ref and len(windows) == 1)
                else max(s.end_ms for s in win_segs) + 300
            )
            items = []
            for seg in win_segs:
                normalized, mapping = normalize_for_ctc(seg.text)
                roman = _romanize_for_mms(seg.text, seg.language or ir.source.primary_language)
                items.append(
                    {
                        "segment_id": seg.id,
                        "text": normalized,
                        "roman_text": roman or normalized,
                        "grapheme_map": mapping,
                        "offset_ms": seg.start_ms,
                        "track": track_id,
                        "window_id": f"t{track_id}_w{win_idx:03d}",
                        "audio_path": str(audio_path) if audio_path else None,
                        "window_ms": min(max(seg.end_ms - seg.start_ms + 2000, 30_000), 60_000),
                    }
                )
            worker_windows.append(
                {
                    "items": items,
                    "track": track_id,
                    "audio_path": str(audio_path) if audio_path else None,
                    "joint_window": bool(audio_path and len(win_segs) > 1),
                    "window_start_ms": win_start,
                    "window_end_ms": win_end,
                }
            )
    batch = worker_windows[0] if len(worker_windows) == 1 else {"windows": worker_windows}
    result = run_worker("align-ctc", "align_ctc", batch, cfg, timeout=3600 * max(1, len(worker_windows)))
    for r in result.get("results", []):
        by_seg[r.get("segment_id")] = r.get("words")
    stats = finalize_aligned_segments(
        ir,
        targets,
        tracks,
        by_seg,
        aligner_name="ctc",
        is_coarse_bounds=is_coarse_bounds,
        audio_path=audio_path,
        speech_intervals=speech_intervals,
        media_duration_ms=media_duration_ms,
    )
    return {
        "aligner": "ctc",
        "tracks": len(tracks),
        "windows": len(worker_windows),
        **stats,
    }
