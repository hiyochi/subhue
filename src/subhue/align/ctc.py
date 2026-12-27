"""CTC forced alignment via torchaudio's MMS_FA pipeline (20 ms frame step).

Note: Meta MMS_FA pretrained weights are distributed under CC-BY-NC 4.0 (non-commercial).
For commercial-friendly forced alignment, prefer ``--aligner qwen3`` (Apache-2.0),
``--aligner cohere`` (Apache-2.0), or ``--aligner sofa`` (MIT, singing-oriented).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ..core.runner import run_worker
from ..schema.ir import TranscriptIR, Word
from .normalize import normalize_for_ctc
from .phonetic import phonetic_tokens
from .qwen3 import (
    COARSE_BOUND_PROVIDERS,
    bridge_singing_gaps,
    group_by_track,
    guard_words_with_vad,
    mark_overlapping_tracks,
    normalize_backend_words,
    repair_collapsed_segments,
    trim_singing_tail,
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
    aligned = 0
    interpolated = 0
    collapsed_indices: list[int] = []
    for idx, seg in enumerate(targets):
        words_data = normalize_backend_words(by_seg.get(seg.id))
        if not words_data:
            collapsed_indices.append(idx)
            interpolated += 1
            continue
        words = [
            Word(
                text=w["text"],
                start_ms=max(0, w["start_ms"]),
                end_ms=max(w["start_ms"], w["end_ms"]),
                confidence=w.get("confidence"),
                speaker_id=w.get("speaker_id"),
                is_punctuation=not str(w["text"]).strip(),
            )
            for w in words_data
        ]
        raw_start = min(w.start_ms for w in words)
        raw_end = max(w.end_ms for w in words)
        if raw_end - raw_start < 120:
            collapsed_indices.append(idx)
            interpolated += 1
            continue
        if is_coarse_bounds or seg.ext.get("alignment_status") == "coarse":
            seg.start_ms = raw_start
            seg.end_ms = raw_end
        if speech_intervals and seg.kind != "singing":
            words = guard_words_with_vad(
                words,
                seg_start_ms=seg.start_ms,
                seg_end_ms=seg.end_ms,
                speech_intervals=speech_intervals,
            )
            if (is_coarse_bounds or seg.ext.get("alignment_status") == "coarse") and words:
                seg.start_ms = min(w.start_ms for w in words)
                seg.end_ms = max(w.end_ms for w in words)
        seg.words = words
        seg.ext["alignment_status"] = "aligned"
        seg.ext["aligner"] = "ctc"
        aligned += 1
    collapsed_ids = {targets[i].id for i in collapsed_indices}
    bridged_gaps = 0
    trimmed_tail_ms = 0
    for track_segs in tracks.values():
        track_collapsed = {i for i, s in enumerate(track_segs) if s.id in collapsed_ids}
        if is_coarse_bounds:
            for i in range(1, len(track_segs)):
                prev_s = track_segs[i - 1]
                cur_s = track_segs[i]
                if i in track_collapsed or (i - 1) in track_collapsed:
                    continue
                if (
                    cur_s.start_ms < prev_s.end_ms
                    and cur_s.end_ms > prev_s.start_ms
                    and prev_s.end_ms > prev_s.start_ms
                ):
                    mid = (max(prev_s.start_ms, cur_s.start_ms) + min(prev_s.end_ms, cur_s.end_ms)) // 2
                    if mid > prev_s.start_ms and mid < cur_s.end_ms:
                        prev_s.end_ms = mid
                        cur_s.start_ms = mid
                        for w in prev_s.words:
                            w.end_ms = min(w.end_ms, prev_s.end_ms)
                            w.start_ms = min(w.start_ms, w.end_ms)
                    else:
                        cur_s.start_ms = min(cur_s.end_ms, prev_s.end_ms)
                    for w in cur_s.words:
                        w.start_ms = max(w.start_ms, cur_s.start_ms)
                        w.end_ms = max(w.end_ms, w.start_ms)
            for idx, seg in enumerate(track_segs):
                if idx not in track_collapsed and seg.end_ms - seg.start_ms < 120:
                    track_collapsed.add(idx)
                    aligned = max(0, aligned - 1)
                    interpolated += 1
        if track_collapsed:
            repair_collapsed_segments(track_segs, sorted(track_collapsed), media_duration_ms=media_duration_ms)
        if is_coarse_ref and audio_path:
            bridged_gaps += bridge_singing_gaps(track_segs, audio_path)
            trimmed_tail_ms += trim_singing_tail(track_segs, audio_path)
    overlapping = mark_overlapping_tracks(ir)
    return {
        "aligned": aligned,
        "interpolated": interpolated,
        "aligner": "ctc",
        "tracks": len(tracks),
        "windows": len(worker_windows),
        "bridged_singing_gaps": bridged_gaps,
        "trimmed_tail_ms": trimmed_tail_ms,
        "overlapping_tracks": overlapping,
    }
