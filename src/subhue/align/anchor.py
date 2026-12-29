from __future__ import annotations

import difflib
from pathlib import Path
from typing import Any

from ..core.runner import run_worker
from ..schema.ir import Segment, TranscriptIR, Word
from .normalize import normalize_for_ctc
from .qwen3 import interpolate_words


def _anchor_words_for_segment_with_status(
    seg: Segment,
    anchor_words: list[dict[str, Any]],
    *,
    margin_ms: int = 800,
) -> tuple[list[Word], bool]:
    text, _mapping = normalize_for_ctc(seg.text)
    anchor_chars: list[str] = []
    anchor_times: list[tuple[int, int]] = []
    for word in anchor_words:
        w_text, _ = normalize_for_ctc(str(word.get("text", "")))
        if not w_text:
            continue
        start = int(word.get("start_ms", 0))
        end = max(start, int(word.get("end_ms", start)))
        step = (end - start) / max(len(w_text), 1)
        for idx, ch in enumerate(w_text):
            c_start = round(start + idx * step)
            c_end = max(c_start, round(start + (idx + 1) * step))
            anchor_chars.append(ch)
            anchor_times.append((c_start, c_end))
    if not text or not anchor_chars:
        return interpolate_words(seg), False
    locals_ = [
        (i, (s, e))
        for i, (s, e) in enumerate(anchor_times)
        if e >= seg.start_ms - margin_ms and s <= seg.end_ms + margin_ms
    ]
    if not locals_:
        return interpolate_words(seg), False
    local_chars = "".join(anchor_chars[i] for i, _ in locals_)
    matcher = difflib.SequenceMatcher(None, text, local_chars, autojunk=False)
    char_times: list[tuple[int, int] | None] = [None] * len(text)
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            for k in range(i2 - i1):
                char_times[i1 + k] = locals_[j1 + k][1]
    assigned = [t for t in char_times if t is not None]
    if not assigned:
        return interpolate_words(seg), False
    first_start = assigned[0][0]
    last_end = assigned[-1][1]
    if last_end <= first_start:
        return interpolate_words(seg), False
    fallback_start = max(seg.start_ms, first_start)
    fallback_end = min(seg.end_ms, last_end)
    if fallback_end <= fallback_start:
        fallback_start, fallback_end = seg.start_ms, seg.end_ms
    out: list[Word] = []
    cursor = fallback_start
    step_ms = max(1, round((fallback_end - fallback_start) / max(len(text), 1)))
    for idx, grapheme in enumerate(text):
        times = char_times[idx]
        if times is None:
            start = min(seg.end_ms, max(seg.start_ms, cursor))
            end = min(seg.end_ms, max(start, start + step_ms))
        else:
            start = min(seg.end_ms, max(cursor, max(seg.start_ms, times[0])))
            end = min(seg.end_ms, max(start, times[1]))
        cursor = end
        out.append(Word(text=grapheme, start_ms=start, end_ms=end, is_punctuation=False))
    return out, True


def anchor_words_for_segment(
    seg: Segment,
    anchor_words: list[dict[str, Any]],
    *,
    margin_ms: int = 800,
) -> list[Word]:
    words, _matched = _anchor_words_for_segment_with_status(seg, anchor_words, margin_ms=margin_ms)
    return words


def _run_local_asr(
    ir: TranscriptIR,
    cfg: dict[str, Any],
    audio_path: str | Path | None,
    *,
    model: str = "small",
) -> list[dict[str, Any]]:
    result = run_worker(
        "local-asr",
        "transcribe_faster_whisper",
        {
            "audio_path": str(audio_path) if audio_path else None,
            "language": ir.source.primary_language,
            "model": model,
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
    model: str | None = None,
) -> dict[str, Any]:
    from .qwen3 import mark_overlapping_tracks

    anchor_words = _run_local_asr(ir, cfg, audio_path, model=model or "small")
    aligned = 0
    interpolated = 0
    for seg in ir.segments:
        if not seg.text.strip() or (section and seg.chapter_id != section):
            continue
        words, matched = _anchor_words_for_segment_with_status(seg, anchor_words)
        seg.words = words
        if matched:
            seg.ext["alignment_status"] = "aligned"
            aligned += 1
        else:
            seg.ext["alignment_status"] = "interpolated"
            interpolated += 1
        seg.ext["aligner"] = "anchor"
    overlapping = mark_overlapping_tracks(ir)
    return {
        "aligned": aligned,
        "interpolated": interpolated,
        "aligner": "anchor",
        "anchor_words": len(anchor_words),
        "overlapping_tracks": overlapping,
    }


def _dtw_align_chars_with_status(
    seg: Segment,
    anchor_words: list[dict[str, Any]],
    *,
    margin_ms: int = 800,
) -> tuple[list[Word], bool]:
    """Align segment characters to local anchor timestamps via weighted DTW."""
    text, _mapping = normalize_for_ctc(seg.text)
    anchor_chars: list[str] = []
    anchor_times: list[tuple[int, int]] = []
    for word in anchor_words:
        w_text, _ = normalize_for_ctc(str(word.get("text", "")))
        if not w_text:
            continue
        start = int(word.get("start_ms", 0))
        end = max(start, int(word.get("end_ms", start)))
        if end < seg.start_ms - margin_ms or start > seg.end_ms + margin_ms:
            continue
        step = (end - start) / max(len(w_text), 1)
        for idx, ch in enumerate(w_text):
            c_start = round(start + idx * step)
            c_end = max(c_start, round(start + (idx + 1) * step))
            anchor_chars.append(ch)
            anchor_times.append((c_start, c_end))
    if not text or not anchor_chars:
        return interpolate_words(seg), False
    n, m = len(text), len(anchor_chars)
    inf = float("inf")
    dp = [[inf] * (m + 1) for _ in range(n + 1)]
    back = [[(0, 0)] * (m + 1) for _ in range(n + 1)]
    dp[0][0] = 0.0
    for i in range(1, n + 1):
        dp[i][0] = dp[i - 1][0] + 0.8
        back[i][0] = (i - 1, 0)
    for j in range(1, m + 1):
        dp[0][j] = dp[0][j - 1] + 0.8
        back[0][j] = (0, j - 1)
    for i in range(1, n + 1):
        tc = text[i - 1]
        for j in range(1, m + 1):
            ac = anchor_chars[j - 1]
            sub_cost = 0.0 if tc == ac else 1.0
            candidates = (
                (dp[i - 1][j - 1] + sub_cost, (i - 1, j - 1)),
                (dp[i - 1][j] + 0.7, (i - 1, j)),
                (dp[i][j - 1] + 0.7, (i, j - 1)),
            )
            best_cost, prev = min(candidates, key=lambda pair: pair[0])
            dp[i][j] = best_cost
            back[i][j] = prev
    # Backtrack warping path and map each segment char to matched anchor time span
    spans_by_char: list[list[tuple[int, int]]] = [[] for _ in range(n)]
    ci, cj = n, m
    while ci > 0 or cj > 0:
        pi, pj = back[ci][cj]
        if pi == ci - 1 and pj == cj - 1 and text[ci - 1] == anchor_chars[cj - 1]:
            spans_by_char[ci - 1].append(anchor_times[cj - 1])
        ci, cj = pi, pj
    out: list[Word] = []
    cursor = seg.start_ms
    default_step = max(1, round((seg.end_ms - seg.start_ms) / max(n, 1)))
    has_match = any(spans_by_char)
    for idx, ch in enumerate(text):
        matched = spans_by_char[idx]
        if matched:
            raw_s = min(s for s, _ in matched)
            raw_e = max(e for _, e in matched)
            start = max(cursor, min(seg.end_ms, max(seg.start_ms, raw_s)))
            end = max(start, min(seg.end_ms, raw_e))
        else:
            start = min(cursor, seg.end_ms)
            end = min(seg.end_ms, start + default_step)
        cursor = end
        out.append(Word(text=ch, start_ms=start, end_ms=end, is_punctuation=False))
    return out, has_match


def dtw_align_chars(
    seg: Segment,
    anchor_words: list[dict[str, Any]],
    *,
    margin_ms: int = 800,
) -> list[Word]:
    words, _matched = _dtw_align_chars_with_status(seg, anchor_words, margin_ms=margin_ms)
    return words


def align_with_dtw(
    ir: TranscriptIR,
    cfg: dict[str, Any],
    *,
    audio_path: str | Path | None,
    section: str | None = None,
    model: str | None = None,
) -> dict[str, Any]:
    from .qwen3 import group_by_track, mark_overlapping_tracks

    anchor_words = _run_local_asr(ir, cfg, audio_path, model=model or "small")
    targets = [seg for seg in ir.segments if seg.text.strip() and (not section or seg.chapter_id == section)]
    tracks = group_by_track(targets)
    aligned = 0
    interpolated = 0
    for track_segs in tracks.values():
        for seg in track_segs:
            words, matched = _dtw_align_chars_with_status(seg, anchor_words)
            seg.words = words
            if matched:
                seg.ext["alignment_status"] = "aligned"
                aligned += 1
            else:
                seg.ext["alignment_status"] = "interpolated"
                interpolated += 1
            seg.ext["aligner"] = "dtw"
    overlapping = mark_overlapping_tracks(ir)
    return {
        "aligned": aligned,
        "interpolated": interpolated,
        "aligner": "dtw",
        "anchor_words": len(anchor_words),
        "tracks": len(tracks),
        "overlapping_tracks": overlapping,
    }
