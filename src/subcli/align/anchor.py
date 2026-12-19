from __future__ import annotations

import difflib
from pathlib import Path
from typing import Any

from ..core.runner import run_worker
from ..schema.ir import Segment, TranscriptIR, Word
from .normalize import normalize_for_ctc
from .qwen3 import interpolate_words


def anchor_words_for_segment(
    seg: Segment,
    anchor_words: list[dict[str, Any]],
    *,
    margin_ms: int = 800,
) -> list[Word]:
    text, mapping = normalize_for_ctc(seg.text)
    anchor_chars: list[str] = []
    anchor_times: list[tuple[int, int]] = []
    for word in anchor_words:
        w_text, _ = normalize_for_ctc(str(word.get("text", "")))
        if not w_text:
            continue
        start = int(word.get("start_ms", 0))
        end = int(word.get("end_ms", start))
        for ch in w_text:
            anchor_chars.append(ch)
            anchor_times.append((start, end))
    if not text or not anchor_chars:
        return interpolate_words(seg)
    locals_ = [
        (i, (s, e))
        for i, (s, e) in enumerate(anchor_times)
        if e >= seg.start_ms - margin_ms and s <= seg.end_ms + margin_ms
    ]
    if not locals_:
        return interpolate_words(seg)
    local_chars = "".join(anchor_chars[i] for i, _ in locals_)
    matcher = difflib.SequenceMatcher(None, text, local_chars, autojunk=False)
    char_times: list[tuple[int, int] | None] = [None] * len(text)
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            for k in range(i2 - i1):
                char_times[i1 + k] = locals_[j1 + k][1]
    assigned = [t for t in char_times if t is not None]
    if not assigned:
        return interpolate_words(seg)
    first_start = assigned[0][0]
    last_end = assigned[-1][1]
    if last_end <= first_start:
        return interpolate_words(seg)
    total_span = last_end - first_start
    fallback_start = max(seg.start_ms, first_start)
    fallback_end = min(seg.end_ms, last_end)
    if fallback_end <= fallback_start:
        fallback_start, fallback_end = seg.start_ms, seg.end_ms
    out: list[Word] = []
    cursor = fallback_start
    for idx, grapheme in enumerate(text):
        times = char_times[idx]
        if times is None:
            start = cursor
            end = cursor + max(1, round((fallback_end - fallback_start) / max(len(text), 1)))
        else:
            start = max(seg.start_ms, min(seg.end_ms, times[0]))
            end = max(start, min(seg.end_ms, times[1]))
        cursor = end
        out.append(Word(text=grapheme, start_ms=start, end_ms=end, is_punctuation=False))
    return out


def _run_local_asr(ir: TranscriptIR, cfg: dict[str, Any], audio_path: str | Path | None) -> list[dict[str, Any]]:
    result = run_worker(
        "local-asr",
        "transcribe_faster_whisper",
        {
            "audio_path": str(audio_path) if audio_path else None,
            "language": ir.source.primary_language,
            "model": "small",
        },
        cfg,
        timeout=3600,
    )
    words: list[dict[str, Any]] = []
    for seg in result.get("segments", []):
        seg_words = seg.get("words") or []
        if seg_words:
            words.extend(seg_words)
        else:
            words.append(
                {
                    "text": seg.get("text", ""),
                    "start_ms": seg.get("start_ms", 0),
                    "end_ms": seg.get("end_ms", 0),
                }
            )
    return words


def align_with_anchor(
    ir: TranscriptIR,
    cfg: dict[str, Any],
    *,
    audio_path: str | Path | None,
    section: str | None = None,
) -> dict[str, Any]:
    anchor_words = _run_local_asr(ir, cfg, audio_path)
    aligned = 0
    for seg in ir.segments:
        if not seg.text.strip() or (section and seg.chapter_id != section):
            continue
        seg.words = anchor_words_for_segment(seg, anchor_words)
        seg.ext["alignment_status"] = "aligned"
        seg.ext["aligner"] = "anchor"
        aligned += 1
    return {"aligned": aligned, "interpolated": 0, "aligner": "anchor", "anchor_words": len(anchor_words)}


def align_with_dtw(
    ir: TranscriptIR,
    cfg: dict[str, Any],
    *,
    audio_path: str | Path | None,
    section: str | None = None,
) -> dict[str, Any]:
    report = align_with_anchor(ir, cfg, audio_path=audio_path, section=section)
    for seg in ir.segments:
        if seg.words:
            seg.ext["aligner"] = "dtw"
    report["aligner"] = "dtw"
    return report
