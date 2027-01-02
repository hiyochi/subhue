from __future__ import annotations

import math
import struct
import wave
from pathlib import Path
from typing import Any

from ..schema.ir import Segment, TranscriptIR, Word, grapheme_len


def assign_segments_to_chunks(
    segments: list[Segment],
    chunks: list[dict[str, Any]],
    *,
    language: str | None = None,
) -> list[int]:
    """Monotonically map ordered segments to coarse ASR chunks via phonetic similarity DP."""
    n = len(segments)
    m = len(chunks)
    if n == 0 or m == 0:
        return [0] * n
    if m == 1:
        return [0] * n
    from rapidfuzz import fuzz

    from .phonetic import phonetic_string

    chunk_ph = [phonetic_string(str(c.get("text", "")), language=language) for c in chunks]
    seg_ph = [phonetic_string(s.text, language=s.language or language) for s in segments]

    scores: list[list[float]] = []
    for i in range(n):
        sp = seg_ph[i]
        row: list[float] = []
        # Mild positional prior breaks ties cleanly on repeated choruses / short chants.
        expected_j = (i / max(n - 1, 1)) * (m - 1) if n > 1 else 0.0
        for j in range(m):
            cp = chunk_ph[j]
            sim = float(fuzz.partial_ratio(sp, cp)) if (sp and cp) else 0.0
            prior = -6.0 * abs(j - expected_j)
            row.append(sim + prior)
        scores.append(row)

    neg_inf = float("-inf")
    dp = [[neg_inf] * m for _ in range(n)]
    parent = [[0] * m for _ in range(n)]
    for j in range(m):
        dp[0][j] = scores[0][j]
    for i in range(1, n):
        best_prev = neg_inf
        best_k = 0
        for j in range(m):
            if dp[i - 1][j] > best_prev:
                best_prev = dp[i - 1][j]
                best_k = j
            dp[i][j] = best_prev + scores[i][j]
            parent[i][j] = best_k
    last_j = max(range(m), key=lambda j: dp[n - 1][j])
    assignment = [0] * n
    cur = last_j
    for i in range(n - 1, -1, -1):
        assignment[i] = cur
        cur = parent[i][cur]
    return assignment


def _chunk_rms_from_bytes(chunk: bytes) -> float | None:
    usable = (len(chunk) // 2) * 2
    if usable < 2:
        return None
    vals = struct.unpack("<" + "h" * (usable // 2), chunk[:usable])
    return math.sqrt(sum(v * v for v in vals) / len(vals)) / 32768.0


def bridge_singing_gaps(
    segments: list[Segment],
    audio_path: str | Path | None,
    *,
    max_gap_ms: int = 550,
    min_active_rms: float = 0.04,
) -> int:
    """Extend singing segment ends across short vocal-active gaps (no true rest)."""
    if not audio_path or not Path(audio_path).is_file() or len(segments) < 2:
        return 0
    bridged = 0
    try:
        with wave.open(str(audio_path), "rb") as wf:
            rate = wf.getframerate()
            width = wf.getsampwidth()
            nframes = wf.getnframes()
            if width != 2 or rate <= 0 or nframes <= 0:
                return 0
            win_frames = max(1, int(rate * 0.05))
            for i in range(len(segments) - 1):
                prev_s = segments[i]
                next_s = segments[i + 1]
                if prev_s.kind != "singing" or next_s.kind != "singing":
                    continue
                gap = next_s.start_ms - prev_s.end_ms
                if gap <= 0 or gap > max_gap_ms:
                    continue
                start_f = max(0, min(nframes - 1, int(prev_s.end_ms / 1000.0 * rate)))
                end_f = max(start_f + 1, min(nframes, int(next_s.start_ms / 1000.0 * rate)))
                if end_f <= start_f:
                    continue
                wf.setpos(start_f)
                remaining = end_f - start_f
                min_rms = float("inf")
                while remaining > 0:
                    take = min(remaining, win_frames)
                    rms = _chunk_rms_from_bytes(wf.readframes(take))
                    if rms is not None:
                        min_rms = min(min_rms, rms)
                    remaining -= take
                if min_rms != float("inf") and min_rms >= min_active_rms:
                    prev_s.end_ms = next_s.start_ms
                    bridged += 1
    except Exception:
        return bridged
    return bridged


def trim_singing_tail(
    segments: list[Segment],
    audio_path: str | Path | None,
    *,
    min_active_rms: float = 0.05,
    tail_pad_ms: int = 250,
    min_trim_ms: int = 800,
) -> int:
    """Trim trailing silence/crowd-cheer tail from the final long singing segment."""
    if not audio_path or not Path(audio_path).is_file() or not segments:
        return 0
    last = segments[-1]
    if last.kind != "singing" or (last.end_ms - last.start_ms) < 2500:
        return 0
    try:
        with wave.open(str(audio_path), "rb") as wf:
            rate = wf.getframerate()
            width = wf.getsampwidth()
            nframes = wf.getnframes()
            if width != 2 or rate <= 0 or nframes <= 0:
                return 0
            win_frames = max(1, int(rate * 0.05))
            start_f = max(0, min(nframes - 1, int(last.start_ms / 1000.0 * rate)))
            end_f = max(start_f + 1, min(nframes, int(last.end_ms / 1000.0 * rate)))
            # Require a short sustained active tail (>= 3 consecutive 50ms frames) to ignore isolated claps/pops.
            consecutive = 0
            last_active_f: int | None = None
            pos = end_f
            while pos > start_f:
                lo = max(start_f, pos - win_frames)
                wf.setpos(lo)
                rms = _chunk_rms_from_bytes(wf.readframes(pos - lo))
                if rms is not None and rms >= min_active_rms:
                    consecutive += 1
                    if consecutive >= 3:
                        last_active_f = pos + win_frames * 2
                        break
                else:
                    consecutive = 0
                pos = lo
    except Exception:
        return 0
    if last_active_f is None:
        return 0
    new_end = min(last.end_ms, round(last_active_f / rate * 1000) + tail_pad_ms)
    new_end = max(new_end, last.start_ms + 800)
    saved = last.end_ms - new_end
    if saved < min_trim_ms:
        return 0
    old_span = max(last.end_ms - last.start_ms, 1)
    new_span = new_end - last.start_ms
    for w in last.words:
        rs = (w.start_ms - last.start_ms) / old_span
        re_ = (w.end_ms - last.start_ms) / old_span
        w.start_ms = max(last.start_ms, min(new_end, round(last.start_ms + rs * new_span)))
        w.end_ms = max(w.start_ms, min(new_end, round(last.start_ms + re_ * new_span)))
    last.end_ms = new_end
    return saved


def repair_collapsed_segments(
    targets: list[Segment],
    collapsed_indices: list[int],
    *,
    media_duration_ms: int = 0,
    speech_intervals: list[tuple[int, int]] | None = None,
) -> None:
    """Smoothly distribute contiguous collapsed/zero-duration spans across neighbor gaps."""
    if not collapsed_indices:
        return
    collapsed_set = set(collapsed_indices)
    ordered = sorted(collapsed_indices)
    runs: list[list[int]] = [[ordered[0]]]
    for idx in ordered[1:]:
        if idx == runs[-1][-1] + 1:
            runs[-1].append(idx)
        else:
            runs.append([idx])
    for run in runs:
        lo, hi = run[0], run[-1]
        left_ms = 0
        for k in range(lo - 1, -1, -1):
            if k not in collapsed_set:
                left_ms = targets[k].end_ms
                break
        right_ms = media_duration_ms or max(targets[hi].end_ms, left_ms + len(run) * 800)
        for k in range(hi + 1, len(targets)):
            if k not in collapsed_set:
                right_ms = targets[k].start_ms
                break
        if right_ms - left_ms < len(run) * 200:
            needed = max(600 * len(run), 800) - max(0, right_ms - left_ms)
            if lo > 0 and (lo - 1) not in collapsed_set:
                prev_s = targets[lo - 1]
                prev_dur = prev_s.end_ms - prev_s.start_ms
                borrow_l = min(needed // 2 + (needed % 2), max(0, prev_dur - 1500), prev_dur // 4)
                if borrow_l > 0:
                    prev_s.end_ms -= borrow_l
                    for w in prev_s.words:
                        w.end_ms = min(w.end_ms, prev_s.end_ms)
                        w.start_ms = min(w.start_ms, w.end_ms)
                    left_ms = prev_s.end_ms
            remaining = max(0, max(600 * len(run), 800) - max(0, right_ms - left_ms))
            if remaining > 0 and hi + 1 < len(targets) and (hi + 1) not in collapsed_set:
                next_s = targets[hi + 1]
                next_dur = next_s.end_ms - next_s.start_ms
                borrow_r = min(remaining, max(0, next_dur - 1500), next_dur // 4)
                if borrow_r > 0:
                    next_s.start_ms += borrow_r
                    for w in next_s.words:
                        w.start_ms = max(w.start_ms, next_s.start_ms)
                        w.end_ms = max(w.end_ms, w.start_ms)
                    right_ms = next_s.start_ms
        if right_ms - left_ms < len(run) * 200:
            for idx in run:
                seg = targets[idx]
                active = _clip_and_merge_intervals(seg.start_ms, seg.end_ms, speech_intervals)
                seg.words = interpolate_words(seg, speech_intervals=active or None)
                seg.ext["alignment_status"] = "interpolated"
                seg.ext["align_note"] = "collapsed_span_vad" if active else "collapsed_span"
            continue
        weights = [max(grapheme_len(targets[idx].text), 1) for idx in run]
        total_w = sum(weights) or 1
        total_span = right_ms - left_ms
        min_each = 200
        spare = max(0, total_span - min_each * len(run))
        allocs = [min_each + round(spare * w / total_w) for w in weights]
        diff = total_span - sum(allocs)
        if allocs:
            allocs[-1] = max(1, allocs[-1] + diff)
        cursor = left_ms
        for pos, (idx, span) in enumerate(zip(run, allocs)):
            seg = targets[idx]
            end = right_ms if pos == len(run) - 1 else min(right_ms, cursor + max(1, span))
            end = max(cursor + 1, end) if end < cursor + 1 and pos < len(run) - 1 else max(cursor, end)
            seg.start_ms = min(cursor, right_ms)
            seg.end_ms = min(right_ms, max(seg.start_ms, end))
            active = _clip_and_merge_intervals(seg.start_ms, seg.end_ms, speech_intervals)
            seg.words = interpolate_words(seg, speech_intervals=active or None)
            seg.ext["alignment_status"] = "interpolated"
            seg.ext["align_note"] = "collapsed_span_vad" if active else "collapsed_span"
            cursor = seg.end_ms


def _clip_and_merge_intervals(
    seg_start_ms: int,
    seg_end_ms: int,
    speech_intervals: list[tuple[int, int]] | None,
) -> list[tuple[int, int]]:
    if not speech_intervals or seg_end_ms <= seg_start_ms:
        return []
    clipped = [
        (max(int(s), seg_start_ms), min(int(e), seg_end_ms))
        for s, e in speech_intervals
        if min(int(e), seg_end_ms) > max(int(s), seg_start_ms)
    ]
    if not clipped:
        return []
    clipped.sort()
    merged: list[list[int]] = [[clipped[0][0], clipped[0][1]]]
    for s, e in clipped[1:]:
        if s <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([s, e])
    return [(s, e) for s, e in merged if e > s]


def _map_active_time(active: list[tuple[int, int]], active_pos: float, *, is_start: bool = False) -> int:
    remaining = max(0.0, active_pos)
    last_idx = len(active) - 1
    for idx, (s, e) in enumerate(active):
        span = float(e - s)
        if remaining < span or (remaining == span and (not is_start or idx == last_idx)):
            return round(s + remaining)
        remaining -= span
    return active[-1][1]


def tighten_segment_to_words(
    seg: Segment,
    *,
    threshold_ms: int = 800,
    pad_ms: int = 100,
    min_start_ms: int = 0,
    max_end_ms: int | None = None,
) -> bool:
    """Trim large leading/trailing dead silence inside a segment to its aligned word span."""
    if not seg.words or seg.kind not in {"speech", "singing"}:
        return False
    first_start = min(w.start_ms for w in seg.words)
    last_end = max(w.end_ms for w in seg.words)
    if last_end <= first_start:
        return False
    new_start = seg.start_ms
    new_end = seg.end_ms
    changed = False
    if first_start - seg.start_ms > threshold_ms:
        cand_start = max(seg.start_ms, min_start_ms, first_start - pad_ms)
        if cand_start < first_start and cand_start > seg.start_ms:
            new_start = cand_start
            changed = True
    if seg.end_ms - last_end > threshold_ms:
        upper = seg.end_ms if max_end_ms is None else min(seg.end_ms, max_end_ms)
        cand_end = min(upper, last_end + pad_ms)
        if cand_end > last_end and cand_end < seg.end_ms:
            new_end = cand_end
            changed = True
    if changed and new_end > new_start:
        seg.start_ms = new_start
        seg.end_ms = new_end
        seg.ext["bounds_tightened"] = True
        return True
    return False


def _is_cjk_interpolate(text: str, language: str | None) -> bool:
    lang = (language or "").strip().lower()
    if lang.startswith(("zh", "ja", "ko")):
        return True
    if lang and not lang.startswith(("und", "auto", "mul")):
        return False
    import re

    chars = [ch for ch in text if not ch.isspace()]
    if not chars:
        return True
    cjk_count = sum(1 for ch in chars if re.match(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7af]", ch))
    return (cjk_count / len(chars)) >= 0.35


def interpolate_words(
    seg: Segment,
    *,
    speech_intervals: list[tuple[int, int]] | None = None,
) -> list[Word]:
    from ..schema.ir import split_graphemes

    if not _is_cjk_interpolate(seg.text, seg.language):
        raw_tokens = [tok for tok in seg.text.split() if tok]
        # Keep word-level tokens for multi-word Latin text ("not stopping.") instead of per-letter splits.
        units = raw_tokens if len(raw_tokens) >= 2 else split_graphemes(seg.text)
    else:
        units = split_graphemes(seg.text)
    if not units:
        return []
    active = _clip_and_merge_intervals(seg.start_ms, seg.end_ms, speech_intervals)
    if active:
        weights = [float(max(len(u), 1)) if (u.strip() and any(ch.isalnum() for ch in u)) else 0.15 for u in units]
        total_weight = sum(weights)
        if total_weight <= 0:
            weights = [1.0] * len(units)
            total_weight = float(len(units))
        total_active = float(sum(e - s for s, e in active))
        words: list[Word] = []
        cum = 0.0
        prev_end = active[0][0]
        for ch, w in zip(units, weights, strict=True):
            start_pos = total_active * cum / total_weight
            cum += w
            end_pos = total_active * cum / total_weight
            start = max(prev_end, _map_active_time(active, start_pos, is_start=True))
            end = max(start, _map_active_time(active, end_pos, is_start=False))
            prev_end = end
            words.append(Word(text=ch, start_ms=start, end_ms=end, is_punctuation=not ch.strip()))
        return words
    total = seg.end_ms - seg.start_ms
    weights = [max(len(u), 1) for u in units]
    total_w = sum(weights) or len(units)
    words = []
    acc = 0
    for u, w in zip(units, weights, strict=True):
        start = seg.start_ms + round(total * acc / total_w)
        acc += w
        end = seg.start_ms + round(total * acc / total_w)
        words.append(Word(text=u, start_ms=start, end_ms=max(end, start), is_punctuation=not u.strip()))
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
        end = max(end, start)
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
        word.start_ms = min(seg_end_ms, max(word.start_ms, prev_end))
        word.end_ms = min(seg_end_ms, max(word.end_ms, word.start_ms))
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
            if "start_ms" in item or "end_ms" in item:
                start_ms = round(float(item.get("start_ms", 0))) + offset_ms
                end_ms = round(float(item.get("end_ms", start_ms - offset_ms))) + offset_ms
            else:
                start_ms = round(float(item.get("start", 0)) * 1000) + offset_ms
                end_ms = round(float(item.get("end", 0)) * 1000) + offset_ms
            end_ms = max(start_ms, end_ms)
            words.append(
                {
                    "text": text,
                    "start_ms": start_ms,
                    "end_ms": end_ms,
                    "confidence": item.get("confidence"),
                    "speaker_id": item.get("speaker_id") or item.get("speaker"),
                }
            )
        elif isinstance(item, (list, tuple)) and len(item) >= 2:
            words.append(
                {
                    "text": str(item[2]) if len(item) > 2 else "",
                    "start_ms": round(float(item[0]) * (1000 if float(item[0]) < 1000 else 1)) + offset_ms,
                    "end_ms": round(float(item[1]) * (1000 if float(item[1]) < 1000 else 1)) + offset_ms,
                }
            )
    return words


def group_by_track(segments: list[Segment]) -> dict[int, list[Segment]]:
    grouped: dict[int, list[Segment]] = {}
    for seg in segments:
        grouped.setdefault(seg.track, []).append(seg)
    for segs in grouped.values():
        segs.sort(key=lambda s: (s.start_ms, s.end_ms, s.id))
    return dict(sorted(grouped.items()))


def window_segments(
    segments: list[Segment],
    *,
    max_window_ms: int = 240_000,
    split_by_language: bool = False,
    default_language: str | None = None,
) -> list[list[Segment]]:
    if not segments:
        return []
    ordered = sorted(segments, key=lambda s: (s.start_ms, s.end_ms, s.id))
    windows: list[list[Segment]] = []
    current: list[Segment] = []
    win_start = 0
    win_lang: str | None = None

    def _base_lang(raw: str | None) -> str | None:
        if not raw:
            return None
        return str(raw).strip().lower().replace("_", "-").split("-")[0] or None

    for seg in ordered:
        seg_lang = _base_lang(seg.language or default_language)
        lang_changed = split_by_language and bool(current) and seg_lang != win_lang
        if current and (seg.end_ms - win_start > max_window_ms or lang_changed):
            windows.append(current)
            current = []
        if not current:
            win_start = seg.start_ms
            win_lang = seg_lang
        current.append(seg)
    if current:
        windows.append(current)
    return windows


def trim_stretched_speech_word(
    seg: Segment,
    speech_intervals: list[tuple[int, int]],
    *,
    lead_pad_ms: int = 80,
    tail_pad_ms: int = 80,
) -> bool:
    """Pull back anomalously stretched leading/trailing speech words across long silence."""
    if seg.kind != "speech" or not seg.words or not speech_intervals:
        return False
    seg_dur = seg.end_ms - seg.start_ms
    if seg_dur < 3500:
        return False
    ordered_words = sorted(seg.words, key=lambda w: (w.start_ms, w.end_ms))
    seg.words = ordered_words
    changed = False

    longest_w = max(ordered_words, key=lambda w: w.end_ms - w.start_ms)
    longest_idx = ordered_words.index(longest_w)
    w_dur = longest_w.end_ms - longest_w.start_ms
    if w_dur >= 3000 and w_dur / seg_dur >= 0.55:
        overlapping = [(s, e) for s, e in speech_intervals if e > longest_w.start_ms and s < longest_w.end_ms]
        if overlapping:
            if longest_w is ordered_words[-1] and w_dur / seg_dur >= 0.65:
                first_s, first_e = min(overlapping, key=lambda pair: pair[0])
                target_end = min(longest_w.end_ms, max(longest_w.start_ms + 120, first_e + tail_pad_ms))
                if first_s <= longest_w.start_ms + 500 and longest_w.end_ms - target_end >= 1000:
                    longest_w.end_ms = target_end
                    seg.end_ms = max(seg.start_ms + 120, max(w.end_ms for w in ordered_words))
                    changed = True
            elif longest_w is ordered_words[0] and w_dur / seg_dur >= 0.65:
                last_s, last_e = max(overlapping, key=lambda pair: pair[1])
                target_start = max(longest_w.start_ms, min(longest_w.end_ms - 120, last_s - lead_pad_ms))
                if last_e >= longest_w.end_ms - 500 and target_start - longest_w.start_ms >= 1000:
                    longest_w.start_ms = target_start
                    seg.start_ms = min(seg.end_ms - 120, min(w.start_ms for w in ordered_words))
                    changed = True
            elif 0 < longest_idx < len(ordered_words) - 1:
                clipped_ov = sorted(
                    (max(s, longest_w.start_ms), min(e, longest_w.end_ms))
                    for s, e in overlapping
                    if min(e, longest_w.end_ms) > max(s, longest_w.start_ms)
                )
                first_s = clipped_ov[0][0]
                last_e = clipped_ov[-1][1]
                has_big_edge_gap = (first_s - longest_w.start_ms >= 1500) or (longest_w.end_ms - last_e >= 1500)
                has_interior_gap = any(
                    clipped_ov[i + 1][0] - clipped_ov[i][1] >= 1500 for i in range(len(clipped_ov) - 1)
                )
                if has_interior_gap:
                    best_island = max(clipped_ov, key=lambda pair: pair[1] - pair[0])
                    new_ws = max(longest_w.start_ms, best_island[0] - lead_pad_ms)
                    new_we = min(longest_w.end_ms, best_island[1] + tail_pad_ms)
                    if new_we - new_ws >= 120 and (
                        new_ws > longest_w.start_ms + 500 or new_we < longest_w.end_ms - 500
                    ):
                        longest_w.start_ms = new_ws
                        longest_w.end_ms = new_we
                        seg.ext["interior_gap_detected"] = True
                        changed = True
                elif has_big_edge_gap:
                    new_ws = (
                        max(longest_w.start_ms, first_s - lead_pad_ms)
                        if first_s - longest_w.start_ms >= 1500
                        else longest_w.start_ms
                    )
                    new_we = (
                        min(longest_w.end_ms, last_e + tail_pad_ms)
                        if longest_w.end_ms - last_e >= 1500
                        else longest_w.end_ms
                    )
                    if new_we - new_ws >= 120:
                        longest_w.start_ms = new_ws
                        longest_w.end_ms = new_we
                        changed = True

    # Also catch multi-word segments whose start/end is stretched across >=2s of confirmed non-speech.
    if not changed and seg_dur >= 4500:
        overlapping_seg = [(s, e) for s, e in speech_intervals if e > seg.start_ms and s < seg.end_ms]
        if overlapping_seg:
            first_vad_s = min(s for s, _ in overlapping_seg)
            last_vad_e = max(e for _, e in overlapping_seg)
            if first_vad_s - seg.start_ms >= 2000 and seg.end_ms - first_vad_s >= 400:
                new_start = max(seg.start_ms, first_vad_s - lead_pad_ms)
                shifted_words = [w for w in ordered_words if w.start_ms < new_start]
                if shifted_words:
                    next_anchor = next(
                        (w.start_ms for w in ordered_words if w.start_ms >= new_start),
                        seg.end_ms,
                    )
                    slot_end = max(new_start + len(shifted_words) * 60, next_anchor)
                    slot_end = min(slot_end, seg.end_ms)
                    span = max(0, slot_end - new_start)
                    for idx, w in enumerate(shifted_words):
                        ws = new_start + round(span * idx / len(shifted_words))
                        we = new_start + round(span * (idx + 1) / len(shifted_words))
                        w.start_ms = max(new_start, min(seg.end_ms, ws))
                        w.end_ms = max(w.start_ms, min(seg.end_ms, we))
                seg.start_ms = min(seg.end_ms - 120, new_start)
                changed = True
            if seg.end_ms - last_vad_e >= 2000 and last_vad_e - seg.start_ms >= 400:
                new_end = min(seg.end_ms, last_vad_e + tail_pad_ms)
                tail_words = [w for w in ordered_words if w.end_ms > new_end]
                if tail_words:
                    prev_anchor = max(
                        (w.end_ms for w in ordered_words if w.end_ms <= new_end),
                        default=seg.start_ms,
                    )
                    slot_start = min(prev_anchor, max(seg.start_ms, new_end - len(tail_words) * 60))
                    span = max(0, new_end - slot_start)
                    for idx, w in enumerate(tail_words):
                        ws = slot_start + round(span * idx / len(tail_words))
                        we = slot_start + round(span * (idx + 1) / len(tail_words))
                        w.start_ms = max(seg.start_ms, min(new_end, ws))
                        w.end_ms = max(w.start_ms, min(new_end, we))
                seg.end_ms = max(seg.start_ms + 120, new_end)
                changed = True

    if changed:
        prev_end = seg.start_ms
        for w in ordered_words:
            w.start_ms = min(seg.end_ms, max(w.start_ms, prev_end))
            w.end_ms = min(seg.end_ms, max(w.end_ms, w.start_ms))
            prev_end = w.end_ms
        seg.ext["stretched_word_trimmed"] = True
    return changed


def repair_zero_duration_words(
    words: list[Word],
    *,
    min_word_ms: int = 20,
    min_neighbor_ms: int = 60,
    seg_start_ms: int = 0,
    seg_end_ms: int | None = None,
) -> int:
    """Give isolated zero-duration aligned words a small positive span using adjacent slack or neighbors."""
    if not words:
        return 0
    repaired = 0
    n = len(words)
    for idx, w in enumerate(words):
        if w.is_punctuation or not w.text.strip() or w.end_ms > w.start_ms:
            continue
        target = max(1, int(min_word_ms))
        left_bound = words[idx - 1].end_ms if idx > 0 else seg_start_ms
        right_bound = words[idx + 1].start_ms if idx + 1 < n else (seg_end_ms if seg_end_ms is not None else w.start_ms)
        # 1. Prefer unused gap right after the word, then right before it.
        if right_bound > w.end_ms:
            take = min(target, right_bound - w.end_ms)
            w.end_ms += take
            target -= take
        if target > 0 and w.start_ms > left_bound:
            take = min(target, w.start_ms - left_bound)
            w.start_ms -= take
            target -= take
        # 2. If still zero-duration, borrow from an adjacent word with enough headroom.
        if target > 0 and idx + 1 < n:
            nxt = words[idx + 1]
            slack = (nxt.end_ms - nxt.start_ms) - min_neighbor_ms
            if slack > 0:
                take = min(target, slack)
                nxt.start_ms += take
                w.end_ms = nxt.start_ms
                target -= take
        if target > 0 and idx > 0:
            prev = words[idx - 1]
            slack = (prev.end_ms - prev.start_ms) - min_neighbor_ms
            if slack > 0:
                take = min(target, slack)
                prev.end_ms -= take
                w.start_ms = prev.end_ms
                target -= take
        if w.end_ms > w.start_ms:
            repaired += 1
    return repaired


def finalize_aligned_segments(
    ir: TranscriptIR,
    targets: list[Segment],
    tracks: dict[int, list[Segment]],
    by_seg: dict[Any, Any],
    *,
    aligner_name: str,
    is_coarse_bounds: bool,
    audio_path: str | Path | None,
    speech_intervals: list[tuple[int, int]] | None,
    media_duration_ms: int,
) -> dict[str, int]:
    """Shared post-alignment finalization for qwen3, ctc, and cohere aligners."""
    aligned = 0
    interpolated = 0
    repaired_zero_words = 0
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
        if speech_intervals and seg.kind == "speech":
            trim_stretched_speech_word(seg, speech_intervals)
        repaired_zero_words += repair_zero_duration_words(
            seg.words,
            seg_start_ms=seg.start_ms,
            seg_end_ms=seg.end_ms,
        )
        seg.ext["alignment_status"] = "aligned"
        seg.ext["aligner"] = aligner_name
        seg.ext.pop("words_dirty", None)
        seg.ext.pop("align_note", None)
        if not is_coarse_bounds and seg.ext.get("alignment_status") != "coarse":
            tighten_segment_to_words(seg)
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
            repair_collapsed_segments(
                track_segs,
                sorted(track_collapsed),
                media_duration_ms=media_duration_ms,
                speech_intervals=speech_intervals,
            )
        if is_coarse_bounds and audio_path:
            bridged_gaps += bridge_singing_gaps(track_segs, audio_path)
            trimmed_tail_ms += trim_singing_tail(track_segs, audio_path)

    overlapping = mark_overlapping_tracks(ir)
    tightened = sum(1 for seg in targets if seg.ext.get("bounds_tightened"))
    return {
        "aligned": aligned,
        "interpolated": interpolated,
        "bridged_singing_gaps": bridged_gaps,
        "trimmed_tail_ms": trimmed_tail_ms,
        "tightened_segments": tightened,
        "overlapping_tracks": overlapping,
        **({"repaired_zero_words": repaired_zero_words} if repaired_zero_words > 0 else {}),
    }


def mark_overlapping_tracks(ir: TranscriptIR) -> int:
    for seg in ir.segments:
        seg.ext.pop("overlapping_tracks", None)
    flagged_ids: set[str] = set()
    ordered = sorted(ir.segments, key=lambda s: (s.start_ms, s.end_ms, s.track))
    for i, a in enumerate(ordered):
        for b in ordered[i + 1 :]:
            if b.start_ms >= a.end_ms:
                break
            if a.track != b.track:
                a.ext["overlapping_tracks"] = True
                b.ext["overlapping_tracks"] = True
                flagged_ids.add(a.id)
                flagged_ids.add(b.id)
    return len(flagged_ids)
