from __future__ import annotations

import itertools
import re
from typing import Any

from ..align.helpers import mark_overlapping_tracks, tighten_segment_to_words
from ..schema.ir import Segment, TranscriptIR, Word
from .resegment import _ends_hard_punct, _is_cjk_text, _join_words_fallback, _should_avoid_split, _slice_text_by_words


def _clamp_words(seg: Segment) -> None:
    if not seg.words:
        return
    ordered = sorted(seg.words, key=lambda w: (w.start_ms, w.end_ms))
    for idx, word in enumerate(ordered):
        word.start_ms = min(seg.end_ms, max(seg.start_ms, word.start_ms))
        max_end = seg.end_ms
        if idx + 1 < len(ordered):
            nxt_start = min(seg.end_ms, max(seg.start_ms, ordered[idx + 1].start_ms))
            if nxt_start >= word.start_ms:
                max_end = min(max_end, nxt_start)
        word.end_ms = min(max_end, max(word.start_ms, word.end_ms))
    seg.words = ordered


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
    min_duration_ms: int = 600,
    min_words: int = 2,
) -> tuple[list[Segment], list[tuple[int, int]] | None]:
    if not seg.words or not _words_match_text(seg):
        return [seg], None
    words = sorted(seg.words, key=lambda w: (w.start_ms, w.end_ms))
    is_reseg = bool(seg.ext.get("resegmented"))
    strong_gap_ms = max(pause_ms * 2, 1200)
    groups: list[list[Word]] = [[words[0]]]
    for word in words[1:]:
        cur_group = groups[-1]
        prev = cur_group[-1]
        gap = word.start_ms - prev.end_ms
        cur_dur = prev.end_ms - cur_group[0].start_ms
        if is_reseg:
            # Avoid shattering already-resegmented cues into 1-word fragments.
            can_split = (
                gap >= strong_gap_ms
                and prev.end_ms > cur_group[0].start_ms
                and (
                    _ends_hard_punct(prev.text)
                    or (
                        len(cur_group) >= min_words
                        and cur_dur >= min_duration_ms
                        and not _should_avoid_split(prev.text, word.text)
                    )
                )
            )
        else:
            can_split = gap >= pause_ms and prev.end_ms > cur_group[0].start_ms
        if can_split:
            groups.append([word])
        else:
            cur_group.append(word)
    if is_reseg and len(groups) > 1:
        cleaned_groups: list[list[Word]] = [groups[0]]
        for grp in groups[1:]:
            prev_grp = cleaned_groups[-1]
            grp_dur = grp[-1].end_ms - grp[0].start_ms
            if not _ends_hard_punct(prev_grp[-1].text) and (len(grp) < min_words and grp_dur < min_duration_ms):
                prev_grp.extend(grp)
            else:
                cleaned_groups.append(grp)
        groups = cleaned_groups
    if len(groups) == 1:
        return [seg], None
    texts = _slice_text_by_words(seg.text, words, groups)
    if texts is None:
        cjk = _is_cjk_text(seg.text, seg.language)
        texts = [_join_words_fallback(g, cjk=cjk) for g in groups]
    out: list[Segment] = []
    word_ranges: list[tuple[int, int]] = []
    cursor = 0
    parent_id = seg.id
    for group, raw_text in zip(groups, texts, strict=True):
        w_start = cursor
        w_end = cursor + len(group)
        cursor = w_end
        text = raw_text.strip()
        if not text:
            continue
        start = min(w.start_ms for w in group)
        end = max(w.end_ms for w in group)
        if not out:
            clone = seg.model_copy(deep=True)
            clone.text = text
            clone.words = group
            clone.start_ms = start
            clone.end_ms = end
            clone.color_spans = []
            clone.layout.orig_breaks = []
            if clone.translations:
                clone.ext["translations_dirty"] = True
            clone.ext["parent_id"] = parent_id
            clone.ext["parent_word_range"] = [w_start, w_end]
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
                    ext={
                        **dict(seg.ext),
                        "translations_dirty": bool(seg.translations),
                        "parent_id": parent_id,
                        "parent_word_range": [w_start, w_end],
                    },
                )
            )
        word_ranges.append((w_start, w_end))
        out[-1].ext["refined"] = True
    return (out, word_ranges) if out else ([seg], None)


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
    seg.end_ms = max(seg.end_ms, seg.start_ms)
    _clamp_words(seg)


def _trim_stretched_words(
    seg: Segment,
    intervals: list[tuple[int, int]],
    *,
    tail_pad_ms: int = 80,
) -> bool:
    """Pull back anomalously stretched speech word tails using VAD speech intervals."""
    if seg.kind != "speech" or not seg.words or not intervals:
        return False
    seg_dur = seg.end_ms - seg.start_ms
    if seg_dur < 3500:
        return False
    longest_w = max(seg.words, key=lambda w: w.end_ms - w.start_ms)
    w_dur = longest_w.end_ms - longest_w.start_ms
    if w_dur < 3000 or w_dur / seg_dur < 0.65:
        return False
    if longest_w is not seg.words[-1]:
        return False
    # Find the first VAD interval overlapping the stretched word start window.
    overlapping = [(s, e) for s, e in intervals if e > longest_w.start_ms and s < longest_w.end_ms]
    if not overlapping:
        return False
    first_s, first_e = min(overlapping, key=lambda pair: pair[0])
    target_end = min(longest_w.end_ms, max(longest_w.start_ms + 120, first_e + tail_pad_ms))
    if first_s <= longest_w.start_ms + 500 and longest_w.end_ms - target_end >= 1000:
        longest_w.end_ms = target_end
        seg.end_ms = max(seg.start_ms + 120, max(w.end_ms for w in seg.words))
        seg.ext["stretched_word_trimmed"] = True
        _clamp_words(seg)
        return True
    return False


def refine_timing(
    ir: TranscriptIR,
    *,
    speech_intervals: list[tuple[int, int]] | None = None,
    shots: list[int] | None = None,
    lock_singing: bool = True,
    pause_ms: int = 300,
    shot_tolerance_ms: int = 180,
    preserve_cues: bool = False,
    resplit: bool = False,
) -> dict[str, Any]:
    existing_ids = {s.id for s in ir.segments}
    before_count = len(ir.segments)
    new_segments: list[Segment] = []
    splits = 0
    resplit_seg_ids: list[str] = []
    protected_cues = 0
    raw_lineage: list[tuple[str, list[tuple[str, int, int, str]]]] = []
    for seg in ir.segments:
        is_protected = seg.ext.get("resegment_strategy") == "agent" or seg.ext.get("align_note") == "manual_timing"
        should_skip_split = preserve_cues or (is_protected and not resplit)
        if seg.kind == "speech" and not should_skip_split:
            parts, ranges = _split_speech_segment(seg, pause_ms=pause_ms, existing_ids=existing_ids)
            if len(parts) > 1:
                splits += len(parts) - 1
                resplit_seg_ids.append(seg.id)
                if ranges is not None:
                    raw_lineage.append(
                        (
                            seg.id,
                            [(part.id, r[0], r[1], part.text) for part, r in zip(parts, ranges, strict=True)],
                        )
                    )
            new_segments.extend(parts)
        else:
            if seg.kind == "speech" and is_protected and not preserve_cues and not resplit:
                protected_cues += 1
            new_segments.append(seg)
    ir.segments = sorted(new_segments, key=lambda s: (s.start_ms, s.track, s.id))
    shot_points = shots or []
    stretched_words_trimmed = 0
    tightened_segments = 0
    for seg in ir.segments:
        if "orig_start_ms" not in seg.ext:
            seg.ext["orig_start_ms"] = seg.start_ms
            seg.ext["orig_end_ms"] = seg.end_ms
        if not (lock_singing and seg.kind == "singing"):
            if tighten_segment_to_words(seg):
                tightened_segments += 1
            if speech_intervals:
                if _trim_stretched_words(seg, speech_intervals):
                    stretched_words_trimmed += 1
                _vad_closure(seg, speech_intervals)
            if shot_points:
                new_start = _snap_boundary(seg.start_ms, shot_points, shot_tolerance_ms)
                new_end = _snap_boundary(seg.end_ms, shot_points, shot_tolerance_ms)
                if new_end > new_start:
                    seg.start_ms = new_start
                    seg.end_ms = new_end
                    _clamp_words(seg)
        seg.layout = seg.layout.__class__(orig_breaks=[], tr_breaks={})
    by_track: dict[int, list[Segment]] = {}
    for seg in ir.segments:
        by_track.setdefault(seg.track, []).append(seg)
    trimmed = 0
    collapsed_by_trim = 0
    for segs in by_track.values():
        segs.sort(key=lambda s: (s.start_ms, s.end_ms))
        for prev, cur in itertools.pairwise(segs):
            if prev.end_ms > cur.start_ms:
                had_dur = prev.end_ms > prev.start_ms
                prev.end_ms = max(prev.start_ms, cur.start_ms)
                trimmed += 1
                if had_dur and prev.end_ms <= prev.start_ms:
                    prev.ext["alignment_status"] = "interpolated"
                    prev.ext["align_note"] = "collapsed_span"
                    collapsed_by_trim += 1
    for seg in ir.segments:
        _clamp_words(seg)
    id_map: dict[str, str] = {}
    if splits > 0:
        ordered = sorted(ir.segments, key=lambda s: (s.start_ms, s.track, s.id))
        for new_idx, seg in enumerate(ordered, start=1):
            new_id = f"seg_{new_idx:04d}"
            if seg.id != new_id:
                id_map[seg.id] = new_id
                seg.id = new_id
        ir.segments = ordered
    split_lineage: list[dict[str, Any]] = []
    for parent_id, children in raw_lineage:
        split_lineage.append(
            {
                "parent_id": parent_id,
                "children": [
                    {
                        "seg_id": id_map.get(cid, cid),
                        "word_start": ws_idx,
                        "word_end": we_idx,
                        "text": ctext,
                    }
                    for cid, ws_idx, we_idx, ctext in children
                ],
            }
        )
    has_cross_overlap = mark_overlapping_tracks(ir) > 0
    report: dict[str, Any] = {
        "before_segments": before_count,
        "after_segments": len(ir.segments),
        "segments": len(ir.segments),
        "split_segments": splits,
        "preserve_cues": preserve_cues,
        "trimmed_overlaps": trimmed,
        "collapsed_by_trim": collapsed_by_trim,
        "stretched_words_trimmed": stretched_words_trimmed,
        "tightened_segments": tightened_segments,
        "cross_track_overlap": has_cross_overlap,
        "id_map": id_map,
        "frozen": True,
    }
    if resplit_seg_ids:
        report["resplit_seg_ids"] = resplit_seg_ids
    if protected_cues > 0:
        report["protected_agent_cues"] = protected_cues
    if split_lineage:
        report["split_lineage"] = split_lineage
    return report
