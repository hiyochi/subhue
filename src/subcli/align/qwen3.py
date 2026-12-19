from __future__ import annotations

from pathlib import Path
from typing import Any

from ..core.runner import run_worker
from ..schema.ir import Segment, TranscriptIR, Word
from ..schema.response import EXIT_DEPENDENCY, SubcliError, dependency_missing
from .normalize import normalize_for_ctc

QWEN3_LANGUAGES = {"zh", "en", "ja", "ko", "yue", "fr", "de", "es", "ru", "ar", "pt"}


def interpolate_words(seg: Segment) -> list[Word]:
    units = list(seg.text)
    if not units:
        return []
    total = seg.end_ms - seg.start_ms
    n = len(units)
    words: list[Word] = []
    for idx, ch in enumerate(units):
        start = seg.start_ms + round(total * idx / n)
        end = seg.start_ms + round(total * (idx + 1) / n)
        words.append(
            Word(text=ch, start_ms=start, end_ms=max(end, start), is_punctuation=not ch.strip())
        )
    return words


def guard_words_with_vad(
    words: list[Word],
    *,
    seg_start_ms: int,
    seg_end_ms: int,
    speech_intervals: list[tuple[int, int]],
    max_drift_ms: int = 1200,
) -> list[Word]:
    if not speech_intervals or not words:
        return words
    intervals = [(max(s, seg_start_ms), min(e, seg_end_ms)) for s, e in speech_intervals]
    intervals = [(s, e) for s, e in intervals if e > s]
    if not intervals:
        return words

    def clamp_to_speech(t: int) -> int:
        for s, e in intervals:
            if s <= t <= e:
                return t
        best = min(intervals, key=lambda se: min(abs(t - se[0]), abs(t - se[1])))
        if best[0] - 80 <= t < best[0]:
            return best[0]
        if best[1] < t <= best[1] + 80:
            return best[1]
        return min(max(t, best[0]), best[1])

    clamped: list[Word] = []
    for word in words:
        start = clamp_to_speech(word.start_ms)
        end = clamp_to_speech(word.end_ms)
        anchor_start = word.start_ms
        anchor_end = word.end_ms
        if abs(start - anchor_start) > max_drift_ms:
            start = anchor_start
        if abs(end - anchor_end) > max_drift_ms:
            end = anchor_end
        if end < start:
            end = start
        clamped.append(
            Word(
                text=word.text,
                start_ms=start,
                end_ms=end,
                confidence=word.confidence,
                speaker_id=word.speaker_id,
                is_punctuation=word.is_punctuation,
            )
        )
    prev_end = seg_start_ms
    for word in clamped:
        if word.start_ms < prev_end:
            word.start_ms = prev_end
        if word.end_ms < word.start_ms:
            word.end_ms = word.start_ms
        prev_end = word.end_ms
    return clamped


def normalize_backend_words(raw: Any, *, offset_ms: int = 0) -> list[dict[str, Any]]:
    words: list[dict[str, Any]] = []
    if raw is None:
        return words
    if isinstance(raw, dict):
        raw = raw.get("words") or raw.get("items") or []
    for item in raw or []:
        if isinstance(item, dict):
            text = str(item.get("text") or item.get("word") or item.get("token") or "")
            start = item.get("start_ms", item.get("start", 0))
            end = item.get("end_ms", item.get("end", 0))
            if isinstance(start, float) and start < 1000:
                start = start * 1000
            if isinstance(end, float) and end < 1000:
                end = end * 1000
            words.append(
                {
                    "text": text,
                    "start_ms": int(round(float(start))) + offset_ms,
                    "end_ms": int(round(float(end))) + offset_ms,
                    "confidence": item.get("confidence"),
                    "speaker_id": item.get("speaker_id") or item.get("speaker"),
                }
            )
        elif isinstance(item, (list, tuple)) and len(item) >= 2:
            words.append(
                {
                    "text": str(item[2]) if len(item) > 2 else "",
                    "start_ms": int(round(float(item[0]) * (1000 if float(item[0]) < 1000 else 1)))
                    + offset_ms,
                    "end_ms": int(round(float(item[1]) * (1000 if float(item[1]) < 1000 else 1)))
                    + offset_ms,
                }
            )
    return words


def align_with_qwen(
    ir: TranscriptIR,
    cfg: dict[str, Any],
    *,
    audio_path: str | Path | None,
    speech_intervals: list[tuple[int, int]] | None = None,
    scoped: bool = False,
    section: str | None = None,
) -> dict[str, Any]:
    targets = [
        seg
        for seg in ir.segments
        if seg.text.strip()
        and (section is None or seg.chapter_id == section)
        and (not scoped or seg.kind in {"singing", "speech"})
    ]
    if not targets:
        return {"aligned": 0, "interpolated": 0, "aligner": "qwen3"}
    python_env = "align-qwen"
    payload_items = []
    for seg in targets:
        payload_items.append(
            {
                "segment_id": seg.id,
                "text": seg.text,
                "offset_ms": seg.start_ms,
                "language": seg.language,
                "audio_path": str(audio_path) if audio_path else None,
            }
        )
    result = run_worker(
        python_env,
        "align_qwen",
        {
            "items": payload_items,
            "audio_path": str(audio_path) if audio_path else None,
            "model_path": None,
        },
        cfg,
        timeout=3600,
    )
    by_seg = {r.get("segment_id"): r.get("words") for r in result.get("results", [])}
    aligned = 0
    interpolated = 0
    for seg in targets:
        raw = by_seg.get(seg.id)
        words_data = normalize_backend_words(raw)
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
        words = guard_words_with_vad(
            words,
            seg_start_ms=seg.start_ms,
            seg_end_ms=seg.end_ms,
            speech_intervals=speech_intervals or [],
        )
        seg.words = words
        seg.ext["alignment_status"] = "aligned"
        aligned += 1
    return {"aligned": aligned, "interpolated": interpolated, "aligner": "qwen3"}


def degrade_align(ir: TranscriptIR, *, reason: str = "dependency_missing") -> dict[str, Any]:
    count = 0
    for seg in ir.segments:
        if seg.text.strip():
            seg.words = interpolate_words(seg)
            seg.ext["alignment_status"] = "interpolated"
            count += 1
    return {"aligned": 0, "interpolated": count, "degraded": True, "reason": reason}
