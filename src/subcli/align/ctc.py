from __future__ import annotations

from pathlib import Path
from typing import Any

from ..core.runner import run_worker
from ..schema.ir import TranscriptIR, Word
from .normalize import normalize_for_ctc
from .qwen3 import guard_words_with_vad, interpolate_words, normalize_backend_words


def align_with_ctc(
    ir: TranscriptIR,
    cfg: dict[str, Any],
    *,
    audio_path: str | Path | None,
    speech_intervals: list[tuple[int, int]] | None = None,
    section: str | None = None,
) -> dict[str, Any]:
    targets = [
        seg
        for seg in ir.segments
        if seg.text.strip() and (section is None or seg.chapter_id == section)
    ]
    items = []
    for seg in targets:
        normalized, mapping = normalize_for_ctc(seg.text)
        items.append(
            {
                "segment_id": seg.id,
                "text": normalized,
                "grapheme_map": mapping,
                "offset_ms": seg.start_ms,
                "audio_path": str(audio_path) if audio_path else None,
                "window_ms": min(max(seg.end_ms - seg.start_ms + 2000, 30_000), 60_000),
            }
        )
    result = run_worker(
        "align-ctc", "align_ctc", {"items": items, "audio_path": str(audio_path) if audio_path else None}, cfg
    )
    by_seg = {r.get("segment_id"): r.get("words") for r in result.get("results", [])}
    aligned = 0
    interpolated = 0
    for seg in targets:
        words_data = normalize_backend_words(by_seg.get(seg.id))
        if not words_data:
            seg.words = interpolate_words(seg)
            seg.ext["alignment_status"] = "interpolated"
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
        seg.words = guard_words_with_vad(
            words,
            seg_start_ms=seg.start_ms,
            seg_end_ms=seg.end_ms,
            speech_intervals=speech_intervals or [],
        )
        seg.ext["alignment_status"] = "aligned"
        aligned += 1
    return {"aligned": aligned, "interpolated": interpolated, "aligner": "ctc"}
