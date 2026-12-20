from __future__ import annotations

from pathlib import Path
from typing import Any

from ..core.runner import run_worker
from ..schema.ir import Segment, TranscriptIR, Word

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
    for track_id, track_segs in tracks.items():
        windows = window_segments(track_segs, max_window_ms=240_000)
        for win_idx, win_segs in enumerate(windows):
            window_count += 1
            win_start = 0 if (is_coarse_ref and len(windows) == 1) else max(0, min(s.start_ms for s in win_segs) - 300)
            win_end = (
                (ir.media.duration_ms or max(s.end_ms for s in win_segs))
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
            result = run_worker(
                python_env,
                "align_qwen",
                {
                    "items": payload_items,
                    "track": track_id,
                    "audio_path": str(audio_path) if audio_path else None,
                    "model_path": None,
                    "joint_window": bool(audio_path and len(win_segs) > 1),
                    "window_start_ms": win_start,
                    "window_end_ms": win_end,
                    "language": ir.source.primary_language or win_segs[0].language,
                },
                cfg,
                timeout=3600,
            )
            for r in result.get("results", []):
                by_seg[r.get("segment_id")] = r.get("words")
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
        raw_start = min(w.start_ms for w in words)
        raw_end = max(w.end_ms for w in words)
        if raw_end - raw_start < 120:
            # Collapsed zero/near-zero alignment (common on fast overlapping vocals): mark interpolated.
            seg.words = interpolate_words(seg)
            seg.ext["alignment_status"] = "interpolated"
            seg.ext["align_note"] = "collapsed_span"
            interpolated += 1
            continue
        if is_coarse_ref or seg.ext.get("alignment_status") == "coarse":
            # Replace coarse equal-weight placeholder bounds with real aligned word span.
            seg.start_ms = raw_start
            seg.end_ms = raw_end
        words = guard_words_with_vad(
            words,
            seg_start_ms=seg.start_ms,
            seg_end_ms=seg.end_ms,
            speech_intervals=speech_intervals or [],
        )
        seg.words = words
        seg.ext["alignment_status"] = "aligned"
        aligned += 1
    overlapping = mark_overlapping_tracks(ir)
    return {
        "aligned": aligned,
        "interpolated": interpolated,
        "aligner": "qwen3",
        "tracks": len(tracks),
        "windows": window_count,
        "overlapping_tracks": overlapping,
    }


def degrade_align(ir: TranscriptIR, *, reason: str = "dependency_missing") -> dict[str, Any]:
    count = 0
    for seg in ir.segments:
        if seg.text.strip():
            seg.words = interpolate_words(seg)
            seg.ext["alignment_status"] = "interpolated"
            count += 1
    return {"aligned": 0, "interpolated": count, "degraded": True, "reason": reason}
