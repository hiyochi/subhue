from __future__ import annotations

import difflib
from pathlib import Path
from typing import Any

from ..core.runner import run_worker
from ..schema.ir import Segment, TranscriptIR, Word
from ..schema.response import SubhueError
from .dtw import is_degenerate_alignment
from .helpers import interpolate_words, normalize_backend_words
from .normalize import normalize_for_ctc


def _anchor_words_for_segment_with_status(
    seg: Segment,
    anchor_words: list[dict[str, Any]],
    *,
    margin_ms: int = 800,
    speech_intervals: list[tuple[int, int]] | None = None,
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
        return interpolate_words(seg, speech_intervals=speech_intervals), False
    locals_ = [
        (i, (s, e))
        for i, (s, e) in enumerate(anchor_times)
        if e >= seg.start_ms - margin_ms and s <= seg.end_ms + margin_ms
    ]
    if not locals_:
        return interpolate_words(seg, speech_intervals=speech_intervals), False
    local_chars = "".join(anchor_chars[i] for i, _ in locals_)
    matcher = difflib.SequenceMatcher(None, text, local_chars, autojunk=False)
    char_times: list[tuple[int, int] | None] = [None] * len(text)
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            for k in range(i2 - i1):
                char_times[i1 + k] = locals_[j1 + k][1]
    assigned = [t for t in char_times if t is not None]
    if not assigned:
        return interpolate_words(seg, speech_intervals=speech_intervals), False
    first_start = assigned[0][0]
    last_end = assigned[-1][1]
    if last_end <= first_start:
        return interpolate_words(seg, speech_intervals=speech_intervals), False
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
    speech_intervals: list[tuple[int, int]] | None = None,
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
        words, matched = _anchor_words_for_segment_with_status(seg, anchor_words, speech_intervals=speech_intervals)
        seg.words = words
        if matched:
            seg.ext["alignment_status"] = "aligned"
            aligned += 1
        else:
            seg.ext["alignment_status"] = "interpolated"
            if speech_intervals:
                seg.ext["align_note"] = "anchor_miss_vad"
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
    speech_intervals: list[tuple[int, int]] | None = None,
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
        return interpolate_words(seg, speech_intervals=speech_intervals), False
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
    has_match = any(spans_by_char)
    if not has_match:
        return interpolate_words(seg, speech_intervals=speech_intervals), False
    out: list[Word] = []
    cursor = seg.start_ms
    default_step = max(1, round((seg.end_ms - seg.start_ms) / max(n, 1)))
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
    speech_intervals: list[tuple[int, int]] | None = None,
    section: str | None = None,
    model: str | None = None,
    mode: str = "auto",
) -> dict[str, Any]:
    from .qwen3 import group_by_track, mark_overlapping_tracks

    chosen_model = model or "small"
    targets = [seg for seg in ir.segments if seg.text.strip() and (not section or seg.chapter_id == section)]
    tracks = group_by_track(targets)
    aligned = 0
    interpolated = 0
    whisper_aligned = 0
    anchor_fallback = 0
    vad_interpolated = 0
    warnings: list[str] = []
    fallback_segs: list[Segment] = []

    can_try_whisper = mode == "whisper" or (mode == "auto" and bool((cfg.get("models") or {}).get("env_root")))
    if can_try_whisper and audio_path and targets:
        whisper_by_id: dict[Any, dict[str, Any]] = {}
        whisper_ok = False
        try:
            payload_items = [
                {
                    "segment_id": seg.id,
                    "text": seg.text,
                    "offset_ms": seg.start_ms,
                    "end_ms": seg.end_ms,
                    "language": seg.language or ir.source.primary_language,
                }
                for seg in targets
            ]
            models_cfg = cfg.get("models") if isinstance(cfg, dict) else {}
            dtw_payload: dict[str, Any] = {
                "audio_path": str(audio_path),
                "model": chosen_model,
                "language": ir.source.primary_language,
                "items": payload_items,
            }
            if isinstance(models_cfg, dict):
                if models_cfg.get("device"):
                    dtw_payload["device"] = str(models_cfg["device"]).strip()
                if models_cfg.get("compute_type"):
                    dtw_payload["compute_type"] = str(models_cfg["compute_type"]).strip()
            res = run_worker(
                "local-asr",
                "align_whisper_dtw",
                dtw_payload,
                cfg,
                timeout=3600,
            )
            if res.get("available", True):
                whisper_ok = True
                for entry in res.get("results") or []:
                    whisper_by_id[entry.get("segment_id")] = entry
            elif res.get("reason"):
                warnings.append(str(res["reason"]))
        except SubhueError as exc:
            if mode == "whisper" and exc.error_code == "DEPENDENCY_MISSING":
                raise
            warnings.append(f"whisper_dtw fallback ({exc.error_code}): {exc.message}")

        for seg in targets:
            if not whisper_ok:
                fallback_segs.append(seg)
                continue
            entry = whisper_by_id.get(seg.id) or {}
            raw_words = normalize_backend_words(entry.get("words"))
            words = [
                Word(
                    text=w["text"],
                    start_ms=max(seg.start_ms, min(seg.end_ms, w["start_ms"]))
                    if seg.end_ms > seg.start_ms
                    else w["start_ms"],
                    end_ms=max(seg.start_ms, min(seg.end_ms, w["end_ms"]))
                    if seg.end_ms > seg.start_ms
                    else w["end_ms"],
                    confidence=w.get("confidence"),
                    is_punctuation=not str(w["text"]).strip(),
                )
                for w in raw_words
            ]
            if not is_degenerate_alignment(words, seg.start_ms, seg.end_ms):
                seg.words = words
                seg.ext["alignment_status"] = "aligned"
                seg.ext["aligner"] = "dtw"
                seg.ext["dtw_method"] = "whisper_cross_attention"
                if entry.get("retried"):
                    seg.ext["dtw_retried"] = True
                aligned += 1
                whisper_aligned += 1
            else:
                fallback_segs.append(seg)
    else:
        fallback_segs = list(targets)

    anchor_words: list[dict[str, Any]] = []
    if fallback_segs:
        anchor_words = _run_local_asr(ir, cfg, audio_path, model=chosen_model)
        for seg in fallback_segs:
            words, matched = _dtw_align_chars_with_status(
                seg,
                anchor_words,
                speech_intervals=speech_intervals,
            )
            seg.words = words
            seg.ext["aligner"] = "dtw"
            if matched:
                seg.ext["alignment_status"] = "aligned"
                seg.ext["dtw_method"] = "anchor_dtw"
                aligned += 1
                anchor_fallback += 1
            else:
                seg.ext["alignment_status"] = "interpolated"
                seg.ext["dtw_method"] = "vad_interpolated" if speech_intervals else "interpolated"
                if speech_intervals:
                    vad_interpolated += 1
                interpolated += 1

    overlapping = mark_overlapping_tracks(ir)
    report: dict[str, Any] = {
        "aligned": aligned,
        "interpolated": interpolated,
        "aligner": "dtw",
        "dtw_mode": mode,
        "whisper_aligned": whisper_aligned,
        "anchor_fallback": anchor_fallback,
        "vad_interpolated": vad_interpolated,
        "anchor_words": len(anchor_words),
        "tracks": len(tracks),
        "overlapping_tracks": overlapping,
    }
    if warnings:
        report["warnings"] = warnings
    return report
