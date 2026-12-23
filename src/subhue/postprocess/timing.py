from __future__ import annotations

import itertools
import re
from typing import Any

from ..schema.ir import Segment, TranscriptIR, Word

_SENTENCE_END = re.compile(r"[.!?。！？…]$")


def _new_segment_id(existing: set[str], start: int) -> str:
    nums = [int(m.group(1)) for s in existing if (m := re.match(r"seg_(\d+)$", s))]
    num = max(nums + [start - 1]) + 1
    while f"seg_{num:04d}" in existing:
        num += 1
    existing.add(f"seg_{num:04d}")
    return f"seg_{num:04d}"


def _words_match_text(seg: Segment) -> bool:
    """Only split a speech segment by words when joining word texts preserves the original text."""
    joined = re.sub(r"\s+", "", "".join(w.text for w in seg.words)).lower()
    original = re.sub(r"\s+", "", seg.text).lower()
    return bool(joined) and joined == original


def _split_speech_segment(
    seg: Segment,
    *,
    pause_ms: int,
    existing_ids: set[str],
) -> list[Segment]:
    if not seg.words or not _words_match_text(seg):
        return [seg]
    words = sorted(seg.words, key=lambda w: (w.start_ms, w.end_ms))
    groups: list[list[Word]] = [[words[0]]]
    for word in words[1:]:
        prev = groups[-1][-1]
        gap = word.start_ms - prev.end_ms
        if gap >= pause_ms and prev.end_ms > groups[-1][0].start_ms:
            groups.append([word])
        else:
            groups[-1].append(word)
    if len(groups) == 1:
        return [seg]
    out: list[Segment] = []
    for idx, group in enumerate(groups):
        text = "".join(w.text for w in group).strip()
        if not text:
            continue
        start = min(w.start_ms for w in group)
        end = max(w.end_ms for w in group)
        if idx == 0:
            clone = seg.model_copy(deep=True)
            clone.text = text
            clone.words = group
            clone.start_ms = start
            clone.end_ms = end
            clone.color_spans = []
            clone.layout.orig_breaks = []
            out.append(clone)
        else:
            new_id = _new_segment_id(existing_ids, len(existing_ids) + 1)
            out.append(
                Segment(
                    id=new_id,
                    chapter_id=seg.chapter_id,
                    start_ms=start,
                    end_ms=end,
                    text=text,
                    raw_text=text,
                    language=seg.language,
                    kind=seg.kind,
                    text_source=seg.text_source,
                    speaker_ids=list(seg.speaker_ids),
                    track=seg.track,
                    words=group,
                    ext=dict(seg.ext),
                )
            )
        out[-1].ext["refined"] = True
    return out


def _snap_boundary(value: int, points: list[int], tolerance: int) -> int:
    best = None
    best_dist = None
    for point in points:
        dist = abs(point - value)
        if dist <= tolerance and (best_dist is None or dist < best_dist):
            best = point
            best_dist = dist
    return best if best is not None else value


def _vad_closure(seg: Segment, intervals: list[tuple[int, int]], tolerance: int = 160) -> None:
    if not intervals:
        return
    overlapping = [(s, e) for s, e in intervals if e > seg.start_ms and s < seg.end_ms]
    if not overlapping:
        return
    first_start = min(s for s, _ in overlapping)
    last_end = max(e for _, e in overlapping)
    if abs(first_start - seg.start_ms) <= tolerance:
        seg.start_ms = first_start
    if abs(last_end - seg.end_ms) <= tolerance:
        seg.end_ms = last_end
    if seg.words:
        for word in seg.words:
            word.start_ms = max(word.start_ms, seg.start_ms)
            word.end_ms = min(word.end_ms, seg.end_ms)
            word.end_ms = max(word.end_ms, word.start_ms)


def refine_timing(
    ir: TranscriptIR,
    *,
    speech_intervals: list[tuple[int, int]] | None = None,
    shots: list[int] | None = None,
    lock_singing: bool = True,
    pause_ms: int = 300,
    shot_tolerance_ms: int = 180,
) -> dict[str, Any]:
    existing_ids = {s.id for s in ir.segments}
    new_segments: list[Segment] = []
    splits = 0
    for seg in ir.segments:
        if seg.kind == "speech" and not (lock_singing and seg.kind == "singing"):
            parts = _split_speech_segment(seg, pause_ms=pause_ms, existing_ids=existing_ids)
            if len(parts) > 1:
                splits += len(parts) - 1
            new_segments.extend(parts)
        else:
            new_segments.append(seg)
    ir.segments = sorted(new_segments, key=lambda s: (s.start_ms, s.track, s.id))
    shot_points = shots or []
    for seg in ir.segments:
        if "orig_start_ms" not in seg.ext:
            seg.ext["orig_start_ms"] = seg.start_ms
            seg.ext["orig_end_ms"] = seg.end_ms
        if speech_intervals:
            _vad_closure(seg, speech_intervals)
        if shot_points:
            seg.start_ms = _snap_boundary(seg.start_ms, shot_points, shot_tolerance_ms)
            seg.end_ms = _snap_boundary(seg.end_ms, shot_points, shot_tolerance_ms)
            seg.end_ms = max(seg.end_ms, seg.start_ms)
        seg.layout = seg.layout.__class__(orig_breaks=[], tr_breaks={})
    by_track: dict[int, list[Segment]] = {}
    for seg in ir.segments:
        by_track.setdefault(seg.track, []).append(seg)
    trimmed = 0
    for segs in by_track.values():
        segs.sort(key=lambda s: (s.start_ms, s.end_ms))
        for prev, cur in itertools.pairwise(segs):
            if prev.end_ms > cur.start_ms:
                prev.end_ms = max(prev.start_ms, cur.start_ms)
                trimmed += 1
    has_cross_overlap = False
    ordered = sorted(ir.segments, key=lambda s: (s.start_ms, s.end_ms))
    for i, a in enumerate(ordered):
        for b in ordered[i + 1 :]:
            if b.start_ms >= a.end_ms:
                break
            if a.track != b.track:
                has_cross_overlap = True
                a.ext["overlapping_tracks"] = True
                b.ext["overlapping_tracks"] = True
    return {
        "segments": len(ir.segments),
        "split_segments": splits,
        "trimmed_overlaps": trimmed,
        "cross_track_overlap": has_cross_overlap,
        "frozen": True,
    }
