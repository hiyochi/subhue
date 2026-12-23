from __future__ import annotations

from pathlib import Path
from typing import Any

from ..core.runner import run_worker
from ..schema.ir import Segment, TranscriptIR, Word, grapheme_len

QWEN3_LANGUAGES = {"zh", "en", "ja", "ko", "yue", "fr", "de", "es", "ru", "ar", "pt"}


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
    import math
    import struct
    import wave

    try:
        with wave.open(str(audio_path), "rb") as wf:
            rate = wf.getframerate()
            channels = wf.getnchannels()
            width = wf.getsampwidth()
            nframes = wf.getnframes()
            if width != 2 or rate <= 0 or nframes <= 0:
                return 0
            pcm = wf.readframes(nframes)
    except Exception:
        return 0
    win_frames = max(1, int(rate * 0.05))
    frame_bytes = width * channels
    bridged = 0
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
        min_rms = float("inf")
        pos = start_f
        while pos < end_f:
            hi = min(end_f, pos + win_frames)
            chunk = pcm[pos * frame_bytes : hi * frame_bytes]
            if len(chunk) >= 2:
                vals = struct.unpack("<" + "h" * (len(chunk) // 2), chunk[: (len(chunk) // 2) * 2])
                rms = math.sqrt(sum(v * v for v in vals) / len(vals)) / 32768.0
                min_rms = min(min_rms, rms)
            pos = hi
        if min_rms != float("inf") and min_rms >= min_active_rms:
            prev_s.end_ms = next_s.start_ms
            bridged += 1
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
    import math
    import struct
    import wave

    try:
        with wave.open(str(audio_path), "rb") as wf:
            rate = wf.getframerate()
            channels = wf.getnchannels()
            width = wf.getsampwidth()
            nframes = wf.getnframes()
            if width != 2 or rate <= 0 or nframes <= 0:
                return 0
            pcm = wf.readframes(nframes)
    except Exception:
        return 0
    win_frames = max(1, int(rate * 0.05))
    frame_bytes = width * channels
    start_f = max(0, min(nframes - 1, int(last.start_ms / 1000.0 * rate)))
    end_f = max(start_f + 1, min(nframes, int(last.end_ms / 1000.0 * rate)))
    # Require a short sustained active tail (>= 2 consecutive 50ms frames) to ignore isolated claps/pops.
    consecutive = 0
    last_active_f: int | None = None
    pos = end_f
    while pos > start_f:
        lo = max(start_f, pos - win_frames)
        chunk = pcm[lo * frame_bytes : pos * frame_bytes]
        if len(chunk) >= 2:
            vals = struct.unpack("<" + "h" * (len(chunk) // 2), chunk[: (len(chunk) // 2) * 2])
            rms = math.sqrt(sum(v * v for v in vals) / len(vals)) / 32768.0
            if rms >= min_active_rms:
                consecutive += 1
                if consecutive >= 3:
                    last_active_f = pos + win_frames * 2
                    break
            else:
                consecutive = 0
        pos = lo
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
            # Try borrowing a modest slice from disproportionately long immediate neighbors so cues stay visible.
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
                seg.words = interpolate_words(seg)
                seg.ext["alignment_status"] = "interpolated"
                seg.ext["align_note"] = "collapsed_span"
            continue
        weights = [max(grapheme_len(targets[idx].text), 1) for idx in run]
        total_w = sum(weights) or 1
        cursor = left_ms
        for pos, (idx, w) in enumerate(zip(run, weights)):
            seg = targets[idx]
            span = max(200, round((right_ms - left_ms) * w / total_w))
            end = right_ms if pos == len(run) - 1 else min(right_ms, cursor + span)
            end = max(end, cursor + 1)
            seg.start_ms = cursor
            seg.end_ms = end
            seg.words = interpolate_words(seg)
            seg.ext["alignment_status"] = "interpolated"
            seg.ext["align_note"] = "collapsed_span"
            cursor = end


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
        words.append(Word(text=ch, start_ms=start, end_ms=max(end, start), is_punctuation=not ch.strip()))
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
        word.start_ms = max(word.start_ms, prev_end)
        word.end_ms = max(word.end_ms, word.start_ms)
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
                    "start_ms": round(float(start)) + offset_ms,
                    "end_ms": round(float(end)) + offset_ms,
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
) -> list[list[Segment]]:
    if not segments:
        return []
    ordered = sorted(segments, key=lambda s: (s.start_ms, s.end_ms, s.id))
    windows: list[list[Segment]] = []
    current: list[Segment] = []
    win_start = 0
    for seg in ordered:
        if current and seg.end_ms - win_start > max_window_ms:
            windows.append(current)
            current = []
        if not current:
            win_start = seg.start_ms
        current.append(seg)
    if current:
        windows.append(current)
    return windows


def mark_overlapping_tracks(ir: TranscriptIR) -> int:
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


def align_with_qwen(
    ir: TranscriptIR,
    cfg: dict[str, Any],
    *,
    audio_path: str | Path | None,
    speech_intervals: list[tuple[int, int]] | None = None,
    scoped: bool = False,
    section: str | None = None,
    asr_model: str | None = None,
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
    window_count = 0
    is_coarse_ref = ir.source.provider == "reference"
    media_duration_ms = int(ir.media.duration_ms or 0)
    anchored_chunks = 0
    warnings: list[str] = []
    for track_id, track_segs in tracks.items():
        windows = window_segments(track_segs, max_window_ms=240_000)
        for win_idx, win_segs in enumerate(windows):
            window_count += 1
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
            if is_coarse_ref and audio_path and media_duration_ms > 15_000 and len(win_segs) > 2:
                try:
                    anchor_res = run_worker(
                        python_env,
                        "transcribe_qwen_asr_chunks",
                        {
                            "audio_path": str(audio_path),
                            "language": ir.source.primary_language or win_segs[0].language,
                            "model_path": asr_model,
                            "chunk_ms": 16_000,
                        },
                        cfg,
                        timeout=1800,
                    )
                    asr_chunks = anchor_res.get("chunks") or []
                    if len(asr_chunks) > 1:
                        anchored_chunks = len(asr_chunks)
                        assign = assign_segments_to_chunks(
                            win_segs, asr_chunks, language=ir.source.primary_language or win_segs[0].language
                        )
                        grouped: dict[int, list[dict[str, Any]]] = {}
                        for seg_item, chunk_idx in zip(payload_items, assign):
                            grouped.setdefault(chunk_idx, []).append(seg_item)
                        pad_ms = 1000
                        multi_windows_payload = []
                        for chunk_idx in sorted(grouped):
                            ch = asr_chunks[chunk_idx]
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
                except Exception as exc:
                    warnings.append(f"qwen3 anchor chunking skipped ({type(exc).__name__}): {exc}")
                    multi_windows_payload = None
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
            result = run_worker(
                python_env,
                "align_qwen",
                worker_payload,
                cfg,
                timeout=3600,
            )
            for r in result.get("results", []):
                by_seg[r.get("segment_id")] = r.get("words")
    aligned = 0
    interpolated = 0
    collapsed_indices: list[int] = []
    for idx, seg in enumerate(targets):
        raw = by_seg.get(seg.id)
        words_data = normalize_backend_words(raw)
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
            # Collapsed zero/near-zero alignment (common on fast overlapping vocals).
            collapsed_indices.append(idx)
            interpolated += 1
            continue
        if is_coarse_ref or seg.ext.get("alignment_status") == "coarse":
            # Replace coarse equal-weight placeholder bounds with real aligned word span.
            seg.start_ms = raw_start
            seg.end_ms = raw_end
        # Speech-oriented Silero VAD drops sustained singing vowels; only clamp non-singing segments.
        if speech_intervals and seg.kind != "singing":
            words = guard_words_with_vad(
                words,
                seg_start_ms=seg.start_ms,
                seg_end_ms=seg.end_ms,
                speech_intervals=speech_intervals,
            )
            if is_coarse_ref and words:
                seg.start_ms = min(w.start_ms for w in words)
                seg.end_ms = max(w.end_ms for w in words)
        seg.words = words
        seg.ext["alignment_status"] = "aligned"
        aligned += 1
    # Split cross-window overlaps at midpoint rather than squeezing cur_s to 0ms, then repair collapsed spans.
    if is_coarse_ref:
        for i in range(1, len(targets)):
            prev_s = targets[i - 1]
            cur_s = targets[i]
            if i in collapsed_indices or (i - 1) in collapsed_indices:
                continue
            if cur_s.start_ms < prev_s.end_ms and cur_s.end_ms > prev_s.start_ms and prev_s.end_ms > prev_s.start_ms:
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
        for idx, seg in enumerate(targets):
            if idx not in collapsed_indices and seg.end_ms - seg.start_ms < 120:
                collapsed_indices.append(idx)
                aligned = max(0, aligned - 1)
                interpolated += 1
    if collapsed_indices:
        repair_collapsed_segments(targets, collapsed_indices, media_duration_ms=media_duration_ms)
    bridged_gaps = 0
    trimmed_tail_ms = 0
    if is_coarse_ref and audio_path:
        bridged_gaps = bridge_singing_gaps(targets, audio_path)
        trimmed_tail_ms = trim_singing_tail(targets, audio_path)
    overlapping = mark_overlapping_tracks(ir)
    report: dict[str, Any] = {
        "aligned": aligned,
        "interpolated": interpolated,
        "aligner": "qwen3",
        "tracks": len(tracks),
        "windows": window_count,
        "anchored_chunks": anchored_chunks,
        "bridged_singing_gaps": bridged_gaps,
        "trimmed_tail_ms": trimmed_tail_ms,
        "overlapping_tracks": overlapping,
    }
    if warnings:
        report["warnings"] = warnings
    return report


def degrade_align(ir: TranscriptIR, *, reason: str = "dependency_missing") -> dict[str, Any]:
    count = 0
    for seg in ir.segments:
        if seg.text.strip():
            seg.words = interpolate_words(seg)
            seg.ext["alignment_status"] = "interpolated"
            count += 1
    return {"aligned": 0, "interpolated": count, "degraded": True, "reason": reason}
