from __future__ import annotations

import re
import time
from pathlib import Path
from typing import Any

from ..schema.ir import Segment, TranscriptIR, Word
from .prosody import ProsodyFeature, extract_boundary_prosody_with_meta
from .resegment_agent import _join_word_group_text, apply_agent_resegment, prepare_agent_resegment
from .resegment_dp import (
    _compute_preboundary_lengthening,
    _enforce_max_chars_groups,
    _nearest_shot_bonus,
    _prefix_char_lengths,
    _score_word_boundaries,
    solve_dp_word_groups,
)
from .resegment_text import (
    _ABBREV_RE,
    _CJK_CHAR_RE,
    _CLAUSE_STARTERS,
    _CLOSE_TO_OPEN,
    _HARD_PUNCT_RE,
    _NO_SPLIT_AFTER,
    _NUMBER_WORDS,
    _OPEN_BRACKETS,
    _PAIRED_BRACKETS,
    _SENTENCE_START_SKIP,
    _SOFT_PUNCT_RE,
    _attach_display_tokens,
    _build_contiguous_runs,
    _collect_run_words_and_tokens,
    _compute_bracket_depths,
    _ends_hard_punct,
    _ends_soft_punct,
    _group_char_len,
    _is_cjk_text,
    _is_proper_noun_pair,
    _join_words_fallback,
    _new_segment_id,
    _norm_alnum_spans,
    _should_avoid_split,
    _slice_text_by_words,
    _split_text_sentences,
    _strip_edge_punct,
)
from .sbd import (
    BoundaryProb,
    BoundaryScorer,
    SbdRunner,
    detect_sentence_boundaries,
    needs_sbd_split,
    resolve_sbd_model_path,
    score_word_streams,
    split_text_by_indices,
)

__all__ = [
    "_ABBREV_RE",
    "_CJK_CHAR_RE",
    "_CLAUSE_STARTERS",
    "_CLOSE_TO_OPEN",
    "_HARD_PUNCT_RE",
    "_NO_SPLIT_AFTER",
    "_NUMBER_WORDS",
    "_OPEN_BRACKETS",
    "_PAIRED_BRACKETS",
    "_SENTENCE_START_SKIP",
    "_SOFT_PUNCT_RE",
    "_attach_display_tokens",
    "_build_contiguous_runs",
    "_collect_run_words_and_tokens",
    "_compute_bracket_depths",
    "_compute_preboundary_lengthening",
    "_ends_hard_punct",
    "_ends_soft_punct",
    "_enforce_max_chars_groups",
    "_group_char_len",
    "_is_cjk_text",
    "_is_proper_noun_pair",
    "_join_word_group_text",
    "_join_words_fallback",
    "_nearest_shot_bonus",
    "_new_segment_id",
    "_norm_alnum_spans",
    "_prefix_char_lengths",
    "_score_word_boundaries",
    "_should_avoid_split",
    "_slice_text_by_words",
    "_split_text_sentences",
    "_strip_edge_punct",
    "apply_agent_resegment",
    "merge_short_clauses",
    "merge_short_segments",
    "prepare_agent_resegment",
    "resegment_ir",
    "resolve_sbd_model_path",
    "solve_dp_word_groups",
]


def _split_segment_by_words(
    seg: Segment,
    *,
    max_duration_ms: int,
    pause_ms: int,
    min_duration_ms: int,
    max_chars: int,
    cjk: bool,
    existing_ids: set[str],
    neural_probs: list[BoundaryProb] | None = None,
    prosody_features: list[ProsodyFeature] | None = None,
    prosody_confidence: float = 1.0,
    shot_cuts: list[int] | None = None,
) -> list[Segment]:
    words = sorted(seg.words, key=lambda w: (w.start_ms, w.end_ms))
    if len(words) <= 1:
        return [seg]
    word_display_tokens = _attach_display_tokens(seg, words)
    ranges, b_scores, _b_reasons = solve_dp_word_groups(
        words,
        word_display_tokens,
        max_duration_ms=max_duration_ms,
        pause_ms=pause_ms,
        min_duration_ms=min_duration_ms,
        max_chars=max_chars,
        cjk=cjk,
        neural_probs=neural_probs,
        prosody_features=prosody_features,
        prosody_confidence=prosody_confidence,
        shot_cuts=shot_cuts,
    )
    groups = [words[lo:hi] for lo, hi in ranges]
    groups = _enforce_max_chars_groups(groups, max_chars=max_chars, cjk=cjk, boundary_scores=b_scores)
    if len(groups) <= 1:
        return [seg]
    texts = _slice_text_by_words(seg.text, words, groups)
    if texts is None:
        texts = [_join_words_fallback(g, cjk=cjk) for g in groups]

    out: list[Segment] = []
    for grp, txt in zip(groups, texts, strict=True):
        if not txt.strip():
            continue
        start = min(w.start_ms for w in grp)
        end = max(w.end_ms for w in grp)
        if not out:
            clone = seg.model_copy(deep=True)
            clone.text = txt
            clone.raw_text = txt
            clone.words = grp
            clone.start_ms = start
            clone.end_ms = end
            clone.color_spans = []
            clone.layout.orig_breaks = []
            if clone.translations:
                clone.ext["translations_dirty"] = True
            clone.ext["resegmented"] = True
            clone.ext["resegment_strategy"] = "auto_dp"
            out.append(clone)
        else:
            new_id = _new_segment_id(existing_ids, len(existing_ids) + 1)
            out.append(
                Segment(
                    id=new_id,
                    chapter_id=seg.chapter_id,
                    start_ms=start,
                    end_ms=end,
                    text=txt,
                    raw_text=txt,
                    language=seg.language,
                    kind=seg.kind,
                    text_source=seg.text_source,
                    speaker_ids=list(seg.speaker_ids),
                    track=seg.track,
                    words=grp,
                    ext={
                        **dict(seg.ext),
                        "resegmented": True,
                        "resegment_strategy": "auto_dp",
                        "translations_dirty": bool(seg.translations),
                    },
                )
            )
    return out if out else [seg]


def _split_overlong_text_fallback(text: str, *, max_chars: int) -> list[str]:
    """Split an overlong punctuation-sparse text chunk near soft punctuation, spaces, or midpoint."""
    cleaned = text.strip()
    if max_chars <= 0 or len(cleaned) <= max_chars:
        return [cleaned] if cleaned else []
    out: list[str] = []
    stack = [cleaned]
    while stack:
        cur = stack.pop().strip()
        if not cur:
            continue
        if len(cur) <= max_chars or len(cur) < 12:
            out.append(cur)
            continue
        mid = len(cur) // 2
        lo = max(4, mid - max(4, len(cur) // 4))
        hi = min(len(cur) - 4, mid + max(4, len(cur) // 4))
        cut: int | None = None
        # Prefer soft punctuation, then whitespace, then midpoint.
        best_dist = len(cur)
        for idx in range(lo, hi + 1):
            if cur[idx - 1] in ",，、：:;；。！？!?":
                dist = abs(idx - mid)
                if dist < best_dist:
                    best_dist = dist
                    cut = idx
        if cut is None:
            best_dist = len(cur)
            for idx in range(lo, hi + 1):
                if cur[idx].isspace():
                    dist = abs(idx - mid)
                    if dist < best_dist:
                        best_dist = dist
                        cut = idx
        if cut is None:
            cut = mid
        left = cur[:cut].strip()
        right = cur[cut:].strip()
        if not left or not right:
            out.append(cur)
            continue
        stack.append(right)
        stack.append(left)
    return out


def _split_text_with_neural(
    text: str,
    *,
    cjk: bool,
    max_chars: int,
    boundary_probs: list[BoundaryProb],
    tokens: list[str],
) -> list[str] | None:
    """Split punctuation-sparse wordless text using multilingual neural boundary probabilities."""
    n = len(tokens)
    if n < 2 or len(boundary_probs) != n or max_chars <= 0:
        return None
    total_len = len(text.strip())
    if total_len <= max_chars:
        return None
    # Recursively split any chunk > max_chars at the highest-probability balanced neural break.
    joiner = "" if cjk else " "
    out: list[str] = []
    stack: list[tuple[int, int]] = [(0, n)]
    while stack:
        lo, hi = stack.pop()
        chunk_txt = joiner.join(tokens[lo:hi]).strip()
        if hi - lo < 2 or len(chunk_txt) <= max_chars:
            if chunk_txt:
                out.append(chunk_txt)
            continue
        mid = (lo + hi) / 2.0
        best_cut: int | None = None
        best_score = float("-inf")
        for idx in range(lo + 1, hi):
            p_hard, p_soft = boundary_probs[idx - 1]
            p_score = 16.0 * p_hard + 10.0 * p_soft
            if p_score < 2.0:
                continue
            left_len = len(joiner.join(tokens[lo:idx]).strip())
            right_len = len(joiner.join(tokens[idx:hi]).strip())
            if left_len < (4 if cjk else 8) or right_len < (4 if cjk else 8):
                continue
            bal = -abs(idx - mid) * 0.25
            fit_bonus = (4.0 if left_len <= max_chars else 0.0) + (4.0 if right_len <= max_chars else 0.0)
            cand = p_score + bal + fit_bonus
            if cand > best_score:
                best_score = cand
                best_cut = idx
        if best_cut is None:
            return None
        stack.append((best_cut, hi))
        stack.append((lo, best_cut))
    return out if len(out) > 1 else None


def _split_segment_by_text(
    seg: Segment,
    *,
    existing_ids: set[str],
    pieces: list[str] | None = None,
    note_key: str | None = None,
    max_chars: int = 0,
    max_duration_ms: int = 0,
    neural_text_tokens: list[str] | None = None,
    neural_text_probs: list[BoundaryProb] | None = None,
    cjk: bool = False,
) -> list[Segment]:
    resolved_pieces = pieces if pieces is not None else _split_text_sentences(seg.text)
    if pieces is None and neural_text_tokens and neural_text_probs and max_chars > 0:
        neural_expanded: list[str] = []
        used_neural = False
        if len(resolved_pieces) == 1 and len(resolved_pieces[0]) > max_chars:
            ns = _split_text_with_neural(
                resolved_pieces[0],
                cjk=cjk,
                max_chars=max_chars,
                boundary_probs=neural_text_probs,
                tokens=neural_text_tokens,
            )
            if ns and len(ns) > 1:
                neural_expanded = ns
                used_neural = True
        if used_neural:
            resolved_pieces = neural_expanded
            note_key = note_key or "neural_text"
    # Fallback hard-split only for genuinely overlong cues (>max(max_duration_ms, 8000)ms
    # and >1.5x max_chars) so slightly long punctuation-sparse lines stay intact for SBD/agent splitting.
    hard_dur_ms = max(max_duration_ms, 8000)
    hard_chars = round(max_chars * 1.5) if max_chars > 0 else 0
    if pieces is None and note_key != "neural_text" and hard_chars > 0 and (seg.end_ms - seg.start_ms) > hard_dur_ms:
        expanded: list[str] = []
        for piece in resolved_pieces:
            if len(piece) > hard_chars:
                expanded.extend(_split_overlong_text_fallback(piece, max_chars=max_chars))
            else:
                expanded.append(piece)
        resolved_pieces = expanded
    if len(resolved_pieces) <= 1:
        return [seg]
    total_chars = sum(max(len(p), 1) for p in resolved_pieces)
    span = max(0, seg.end_ms - seg.start_ms)
    cursor_ms = seg.start_ms
    acc_chars = 0
    out: list[Segment] = []
    for idx, piece in enumerate(resolved_pieces):
        acc_chars += max(len(piece), 1)
        end_ms = seg.end_ms if idx == len(resolved_pieces) - 1 else seg.start_ms + round(span * acc_chars / total_chars)
        end_ms = max(cursor_ms, min(seg.end_ms, end_ms))
        if not out:
            clone = seg.model_copy(deep=True)
            clone.text = piece
            clone.raw_text = piece
            clone.start_ms = cursor_ms
            clone.end_ms = end_ms
            clone.words = []
            clone.color_spans = []
            clone.layout.orig_breaks = []
            clone.ext["resegmented"] = True
            clone.ext["alignment_status"] = "interpolated"
            if note_key:
                clone.ext["resegment_source"] = note_key
            if clone.translations:
                clone.ext["translations_dirty"] = True
            out.append(clone)
        else:
            new_id = _new_segment_id(existing_ids, len(existing_ids) + 1)
            extra = {
                **dict(seg.ext),
                "resegmented": True,
                "alignment_status": "interpolated",
                "translations_dirty": bool(seg.translations),
            }
            if note_key:
                extra["resegment_source"] = note_key
            out.append(
                Segment(
                    id=new_id,
                    chapter_id=seg.chapter_id,
                    start_ms=cursor_ms,
                    end_ms=end_ms,
                    text=piece,
                    raw_text=piece,
                    language=seg.language,
                    kind=seg.kind,
                    text_source=seg.text_source,
                    speaker_ids=list(seg.speaker_ids),
                    track=seg.track,
                    words=[],
                    ext=extra,
                )
            )
        cursor_ms = end_ms
    return out


def _split_segment_with_sbd(
    seg: Segment,
    *,
    boundaries: list[int],
    cjk: bool,
    existing_ids: set[str],
) -> list[Segment]:
    pieces = split_text_by_indices(seg.text, boundaries)
    if len(pieces) <= 1:
        return [seg]
    if seg.words:
        words = sorted(seg.words, key=lambda w: (w.start_ms, w.end_ms))
        src_norm, src_pos = _norm_alnum_spans(seg.text)
        word_norms = ["".join(ch.lower() for ch in w.text if ch.isalnum()) for w in words]
        if src_norm and "".join(word_norms) == src_norm:
            # Map each word to the piece containing its starting character position.
            piece_ranges: list[tuple[int, int]] = []
            cursor = 0
            for piece in pieces:
                idx = seg.text.find(piece, cursor)
                if idx < 0:
                    piece_ranges = []
                    break
                piece_ranges.append((idx, idx + len(piece)))
                cursor = idx + len(piece)
            if len(piece_ranges) == len(pieces):
                groups: list[list[Word]] = [[] for _ in pieces]
                alnum_cursor = 0
                for w, wn in zip(words, word_norms, strict=True):
                    if not wn:
                        continue
                    char_pos = src_pos[alnum_cursor]
                    alnum_cursor += len(wn)
                    assigned_idx = len(pieces) - 1
                    for pi, (_ps, pe) in enumerate(piece_ranges):
                        if char_pos < pe:
                            assigned_idx = pi
                            break
                    groups[assigned_idx].append(w)
                if all(groups):
                    out: list[Segment] = []
                    for grp, txt in zip(groups, pieces, strict=True):
                        start = min(w.start_ms for w in grp)
                        end = max(w.end_ms for w in grp)
                        if not out:
                            clone = seg.model_copy(deep=True)
                            clone.text = txt
                            clone.raw_text = txt
                            clone.words = grp
                            clone.start_ms = start
                            clone.end_ms = end
                            clone.color_spans = []
                            clone.layout.orig_breaks = []
                            clone.ext["resegmented"] = True
                            clone.ext["resegment_source"] = "sbd"
                            if clone.translations:
                                clone.ext["translations_dirty"] = True
                            out.append(clone)
                        else:
                            new_id = _new_segment_id(existing_ids, len(existing_ids) + 1)
                            out.append(
                                Segment(
                                    id=new_id,
                                    chapter_id=seg.chapter_id,
                                    start_ms=start,
                                    end_ms=end,
                                    text=txt,
                                    raw_text=txt,
                                    language=seg.language,
                                    kind=seg.kind,
                                    text_source=seg.text_source,
                                    speaker_ids=list(seg.speaker_ids),
                                    track=seg.track,
                                    words=grp,
                                    ext={
                                        **dict(seg.ext),
                                        "resegmented": True,
                                        "resegment_source": "sbd",
                                        "translations_dirty": bool(seg.translations),
                                    },
                                )
                            )
                    return out
    return _split_segment_by_text(seg, existing_ids=existing_ids, pieces=pieces, note_key="sbd")


def merge_short_segments(
    segments: list[Segment],
    *,
    min_duration_ms: int = 650,
    min_words: int = 2,
    max_duration_ms: int = 7500,
    max_chars: int = 0,
    max_gap_ms: int = 900,
    include_singing: bool = False,
    default_language: str | None = None,
    boundary_probs_by_seg_end: dict[str, BoundaryProb] | None = None,
) -> tuple[list[Segment], int]:
    """Merge ultra-short or 1-word speech fragments into an adjacent cue on the same track."""
    if len(segments) < 2:
        return segments, 0
    ordered = sorted(segments, key=lambda s: (s.start_ms, s.track, s.id))
    by_track: dict[int, list[Segment]] = {}
    for seg in ordered:
        by_track.setdefault(seg.track, []).append(seg)

    merged_total = 0
    output: list[Segment] = []

    _DANGLING_ONE_WORD = frozenset({"oh", "see", "yep", "yeah", "well", "and", "but", "or", "so", "if", "yet", "now"})

    def _is_short_frag(seg: Segment, cjk: bool) -> bool:
        if not include_singing and seg.kind == "singing":
            return False
        if seg.kind != "speech":
            return False
        dur = max(0, seg.end_ms - seg.start_ms)
        stripped = seg.text.strip()
        if dur < min_duration_ms:
            return True
        if cjk:
            core = re.sub(r"[\s。！？!?.,，、；;：:\"“”'’（）()「」『』]", "", stripped)
            return bool(len(core) <= 2 and dur < 1200)
        tokens = stripped.split()
        if len(tokens) == 1:
            tok_low = _strip_edge_punct(tokens[0]).lower()
            if tok_low in _NO_SPLIT_AFTER or tok_low in _DANGLING_ONE_WORD or tok_low.endswith("'s"):
                return True
        return bool(len(tokens) < min_words and dur < max(min_duration_ms * 2, 1600))

    def _combine(left: Segment, right: Segment, cjk: bool) -> Segment:
        joiner = "" if cjk else " "
        combined = left.model_copy(deep=True)
        combined.text = f"{left.text.strip()}{joiner}{right.text.strip()}".strip()
        if left.raw_text or right.raw_text:
            combined.raw_text = (
                f"{(left.raw_text or left.text).strip()}{joiner}{(right.raw_text or right.text).strip()}".strip()
            )
        combined.start_ms = min(left.start_ms, right.start_ms)
        combined.end_ms = max(left.end_ms, right.end_ms)
        combined.words = sorted([*left.words, *right.words], key=lambda w: (w.start_ms, w.end_ms))
        seen_spk: list[str] = []
        for sid in [*left.speaker_ids, *right.speaker_ids]:
            if sid not in seen_spk:
                seen_spk.append(sid)
        combined.speaker_ids = seen_spk
        combined.color_spans = []
        combined.layout.orig_breaks = []
        if left.translations or right.translations:
            combined.ext["translations_dirty"] = True
        combined.ext["resegmented"] = True
        return combined

    for track_segs in by_track.values():
        items = list(track_segs)
        idx = 0
        while idx < len(items):
            cur = items[idx]
            cjk = _is_cjk_text(cur.text, cur.language or default_language)
            eff_max_chars = max_chars if max_chars > 0 else (28 if cjk else 84)
            if not _is_short_frag(cur, cjk):
                idx += 1
                continue

            def _can_merge(
                left: Segment,
                right: Segment,
                *,
                is_cjk: bool = cjk,
                limit_chars: int = eff_max_chars,
            ) -> tuple[bool, int]:
                if left.kind != right.kind or left.speaker_ids != right.speaker_ids:
                    return False, 10**9
                if left.translations or right.translations:
                    return False, 10**9
                gap = max(0, right.start_ms - left.end_ms)
                if gap > max_gap_ms:
                    return False, 10**9
                merged_dur = max(left.end_ms, right.end_ms) - min(left.start_ms, right.start_ms)
                if merged_dur > max_duration_ms + 500:
                    return False, 10**9
                merged_len = len(left.text.strip()) + len(right.text.strip()) + (0 if is_cjk else 1)
                if merged_len > limit_chars + 4:
                    return False, 10**9
                return True, gap

            prev_seg = items[idx - 1] if idx > 0 else None
            next_seg = items[idx + 1] if idx + 1 < len(items) else None
            can_prev, prev_gap = _can_merge(prev_seg, cur) if prev_seg is not None else (False, 10**9)
            can_next, next_gap = _can_merge(cur, next_seg) if next_seg is not None else (False, 10**9)
            if not can_prev and not can_next:
                idx += 1
                continue
            # Prefer attaching sentence-ending words to previous cue, conjunctions/openers to next cue.
            # When neural boundary probabilities are present, attach to whichever side has the weaker boundary.
            prefer_prev = can_prev and _ends_hard_punct(cur.text)
            if not prefer_prev and can_prev and can_next and boundary_probs_by_seg_end:
                assert prev_seg is not None
                p_prev_end = boundary_probs_by_seg_end.get(prev_seg.id)
                p_cur_end = boundary_probs_by_seg_end.get(cur.id)
                if p_prev_end is not None and p_cur_end is not None:
                    sep_prev = p_prev_end[0] * 1.5 + p_prev_end[1]
                    sep_next = p_cur_end[0] * 1.5 + p_cur_end[1]
                    if abs(sep_prev - sep_next) >= 0.12:
                        prefer_prev = sep_prev < sep_next
                        go_prev = prefer_prev
                    else:
                        go_prev = prev_gap <= next_gap
                else:
                    go_prev = prev_gap <= next_gap
            else:
                go_prev = prefer_prev or (can_prev and (not can_next or prev_gap <= next_gap))
            if go_prev:
                assert prev_seg is not None
                items[idx - 1] = _combine(prev_seg, cur, cjk)
                del items[idx]
                merged_total += 1
                idx = max(0, idx - 1)
            else:
                assert next_seg is not None
                items[idx] = _combine(cur, next_seg, cjk)
                del items[idx + 1]
                merged_total += 1
        output.extend(items)
    output.sort(key=lambda s: (s.start_ms, s.track, s.id))
    return output, merged_total


def merge_short_clauses(
    segments: list[Segment],
    *,
    max_duration_ms: int = 7500,
    max_chars: int = 0,
    max_gap_ms: int = 700,
    short_cue_ms: int = 3500,
    include_singing: bool = False,
    default_language: str | None = None,
    boundary_probs_by_seg_end: dict[str, BoundaryProb] | None = None,
) -> tuple[list[Segment], int]:
    """Merge consecutive short speech fragments into natural sentence/clause cues."""
    if len(segments) < 2:
        return segments, 0
    ordered = sorted(segments, key=lambda s: (s.start_ms, s.track, s.id))
    by_track: dict[int, list[Segment]] = {}
    for seg in ordered:
        by_track.setdefault(seg.track, []).append(seg)

    merged_total = 0
    output: list[Segment] = []

    def _combine(left: Segment, right: Segment, cjk: bool) -> Segment:
        joiner = "" if cjk else " "
        combined = left.model_copy(deep=True)
        combined.text = f"{left.text.strip()}{joiner}{right.text.strip()}".strip()
        if left.raw_text or right.raw_text:
            combined.raw_text = (
                f"{(left.raw_text or left.text).strip()}{joiner}{(right.raw_text or right.text).strip()}".strip()
            )
        combined.start_ms = min(left.start_ms, right.start_ms)
        combined.end_ms = max(left.end_ms, right.end_ms)
        combined.words = sorted([*left.words, *right.words], key=lambda w: (w.start_ms, w.end_ms))
        seen_spk: list[str] = []
        for sid in [*left.speaker_ids, *right.speaker_ids]:
            if sid not in seen_spk:
                seen_spk.append(sid)
        combined.speaker_ids = seen_spk
        combined.color_spans = []
        combined.layout.orig_breaks = []
        if left.translations or right.translations:
            combined.ext["translations_dirty"] = True
        combined.ext["resegmented"] = True
        return combined

    for track_segs in by_track.values():
        items: list[Segment] = []
        for seg in track_segs:
            if not items:
                items.append(seg)
                continue
            prev = items[-1]
            if not include_singing and (prev.kind == "singing" or seg.kind == "singing"):
                items.append(seg)
                continue
            if prev.kind != "speech" or seg.kind != "speech":
                items.append(seg)
                continue
            if prev.speaker_ids != seg.speaker_ids:
                items.append(seg)
                continue
            if prev.translations or seg.translations:
                items.append(seg)
                continue
            cjk = _is_cjk_text(f"{prev.text} {seg.text}", prev.language or seg.language or default_language)
            eff_max_chars = max_chars if max_chars > 0 else (28 if cjk else 84)
            gap = max(0, seg.start_ms - prev.end_ms)
            if gap > max_gap_ms:
                items.append(seg)
                continue
            prev_dur = max(0, prev.end_ms - prev.start_ms)
            cur_dur = max(0, seg.end_ms - seg.start_ms)
            merged_dur = max(prev.end_ms, seg.end_ms) - min(prev.start_ms, seg.start_ms)
            merged_len = len(prev.text.strip()) + len(seg.text.strip()) + (0 if cjk else 1)
            prev_ends_hard = _ends_hard_punct(prev.text)
            prev_ends_soft = _ends_soft_punct(prev.text)
            both_short = prev_dur <= short_cue_ms and cur_dur <= short_cue_ms
            if (
                merged_dur <= max_duration_ms
                and merged_len <= eff_max_chars
                and (not prev_ends_hard or (both_short and gap <= min(max_gap_ms, 350)))
                and (both_short or prev_ends_soft or not prev_ends_hard)
            ):
                items[-1] = _combine(prev, seg, cjk)
                merged_total += 1
            else:
                items.append(seg)
        output.extend(items)
    output.sort(key=lambda s: (s.start_ms, s.track, s.id))
    return output, merged_total


def _regroup_run_with_dp(
    run_segs: list[Segment],
    *,
    cjk: bool,
    neural_probs: list[BoundaryProb] | None,
    max_duration_ms: int,
    pause_ms: int,
    min_duration_ms: int,
    max_chars: int,
    existing_ids: set[str],
    prosody_features: list[ProsodyFeature] | None = None,
    prosody_confidence: float = 1.0,
    shot_cuts: list[int] | None = None,
) -> tuple[list[Segment], int]:
    """Regroup a contiguous word-aligned run across segment boundaries using global DP."""
    stream, tokens, _slices = _collect_run_words_and_tokens(run_segs, sort_each=True)
    if len(stream) <= 1:
        return list(run_segs), 0
    words_only = [w for _, w in stream]
    ranges, b_scores, _b_reasons = solve_dp_word_groups(
        words_only,
        tokens,
        max_duration_ms=max_duration_ms,
        pause_ms=pause_ms,
        min_duration_ms=min_duration_ms,
        max_chars=max_chars,
        cjk=cjk,
        neural_probs=neural_probs,
        prosody_features=prosody_features,
        prosody_confidence=prosody_confidence,
        shot_cuts=shot_cuts,
    )
    groups_words = [words_only[lo:hi] for lo, hi in ranges]
    groups_words = _enforce_max_chars_groups(groups_words, max_chars=max_chars, cjk=cjk, boundary_scores=b_scores)
    # Recompute [lo, hi) ranges after hard max_chars post-pass.
    final_ranges: list[tuple[int, int]] = []
    cursor = 0
    for grp in groups_words:
        final_ranges.append((cursor, cursor + len(grp)))
        cursor += len(grp)

    # Short-circuit if DP produced the exact same boundaries as input segments.
    orig_ranges: list[tuple[int, int]] = []
    orig_cursor = 0
    for seg in run_segs:
        orig_ranges.append((orig_cursor, orig_cursor + len(seg.words)))
        orig_cursor += len(seg.words)
    if final_ranges == orig_ranges:
        return list(run_segs), 0

    built: list[Segment] = []
    for grp_idx, (lo, hi) in enumerate(final_ranges):
        chunk = stream[lo:hi]
        anchor = chunk[0][0]
        words_copy = [w.model_copy(deep=True) for _, w in chunk]
        same_source = all(s.id == anchor.id for s, _ in chunk)
        if same_source and len(words_copy) == len(anchor.words):
            sliced = _slice_text_by_words(anchor.text, anchor.words, [words_copy])
            txt = sliced[0] if sliced else ("".join(tokens[lo:hi]) if cjk else " ".join(tokens[lo:hi]))
        else:
            chunk_toks = [t.strip() for t in tokens[lo:hi] if t.strip()]
            txt = "".join(chunk_toks) if cjk else " ".join(chunk_toks)
        if not txt.strip():
            continue
        source_seg_ids: list[str] = []
        speakers: list[str] = []
        for s, _ in chunk:
            if s.id not in source_seg_ids:
                source_seg_ids.append(s.id)
            for sid in s.speaker_ids:
                if sid not in speakers:
                    speakers.append(sid)
        seg_id = anchor.id if grp_idx == 0 and same_source else _new_segment_id(existing_ids, len(existing_ids) + 1)
        if seg_id == anchor.id:
            clone = anchor.model_copy(deep=True)
            clone.text = txt
            clone.raw_text = txt
            clone.words = words_copy
            clone.start_ms = min(w.start_ms for w in words_copy)
            clone.end_ms = max(w.end_ms for w in words_copy)
            clone.color_spans = []
            clone.layout.orig_breaks = []
            clone.ext["resegmented"] = True
            clone.ext["resegment_strategy"] = "auto_dp"
            clone.ext["lineage"] = {"source_seg_ids": source_seg_ids, "global_word_range": [lo, hi]}
            built.append(clone)
        else:
            existing_ids.add(seg_id)
            ext: dict[str, Any] = {
                "resegmented": True,
                "resegment_strategy": "auto_dp",
                "alignment_status": anchor.ext.get("alignment_status") or "aligned",
                "lineage": {"source_seg_ids": source_seg_ids, "global_word_range": [lo, hi]},
            }
            if anchor.ext.get("aligner") is not None:
                ext["aligner"] = anchor.ext["aligner"]
            built.append(
                Segment(
                    id=seg_id,
                    chapter_id=anchor.chapter_id,
                    start_ms=min(w.start_ms for w in words_copy),
                    end_ms=max(w.end_ms for w in words_copy),
                    text=txt,
                    raw_text=txt,
                    language=anchor.language,
                    kind=anchor.kind,
                    text_source=anchor.text_source,
                    speaker_ids=speakers,
                    track=anchor.track,
                    words=words_copy,
                    ext=ext,
                )
            )
    changed = max(0, len(built) - len(run_segs))
    return (built if built else list(run_segs)), changed


def resegment_ir(
    ir: TranscriptIR,
    *,
    max_duration_ms: int = 5500,
    pause_ms: int = 450,
    min_duration_ms: int = 600,
    max_chars: int = 0,
    include_singing: bool = False,
    use_sbd: bool = False,
    sbd_model: str | Path | None = None,
    sbd_threshold: float = 0.5,
    sbd_runner: SbdRunner | None = None,
    cfg: dict[str, Any] | None = None,
    merge_short: bool = False,
    semantic_merge: bool = False,
    use_boundary_model: bool = True,
    boundary_model: str | Path | None = None,
    boundary_scorer: BoundaryScorer | None = None,
    use_prosody: bool = True,
    audio_path: str | Path | None = None,
    shot_cuts: list[int] | None = None,
    regroup: bool = False,
) -> dict[str, Any]:
    existing_ids = {s.id for s in ir.segments}
    new_segments: list[Segment] = []
    before_count = len(ir.segments)
    split_count = 0
    sbd_splits = 0
    regrouped_runs = 0
    sbd_model_path = resolve_sbd_model_path(sbd_model, cfg) if (use_sbd and sbd_runner is None) else None
    sbd_active = bool(use_sbd and (sbd_runner is not None or sbd_model_path is not None))
    sbd_status = "disabled"
    if use_sbd:
        sbd_status = "active" if sbd_active else "skipped_no_model"

    # Score contiguous word streams in one batched pass so neural models see full cross-segment context.
    runs = _build_contiguous_runs(
        ir.segments,
        include_singing=include_singing,
        default_language=ir.source.primary_language,
    )
    run_by_first_id: dict[str, tuple[list[Segment], bool]] = {}
    seg_id_to_run_idx: dict[str, tuple[int, int, int]] = {}
    score_items: list[tuple[list[str], bool]] = []
    word_streams: list[list[Word]] = []
    run_streams_meta: list[tuple[list[Segment], bool, dict[str, tuple[int, int]]]] = []
    for run_idx, (run_segs, run_cjk) in enumerate(runs):
        run_by_first_id[run_segs[0].id] = (run_segs, run_cjk)
        stream, tokens, seg_slices = _collect_run_words_and_tokens(run_segs, sort_each=True)
        run_streams_meta.append((run_segs, run_cjk, seg_slices))
        score_items.append((tokens, run_cjk))
        word_streams.append([w for _, w in stream])
        for sid, (lo, hi) in seg_slices.items():
            seg_id_to_run_idx[sid] = (run_idx, lo, hi)

    # Also score overlong wordless segments so neural clause/sentence boundaries apply there too.
    text_sbd_segs: list[tuple[Segment, list[str], bool]] = []
    text_sbd_map: dict[str, tuple[list[str], list[BoundaryProb]]] = {}
    for seg in ir.segments:
        if (not include_singing and seg.kind == "singing") or seg.words or seg.translations:
            continue
        cjk_t = _is_cjk_text(seg.text, seg.language or ir.source.primary_language)
        eff_mc = max_chars if max_chars > 0 else (24 if cjk_t else 68)
        if len(seg.text.strip()) > eff_mc:
            toks = list(seg.text.strip()) if cjk_t else seg.text.strip().split()
            if len(toks) >= 2:
                text_sbd_segs.append((seg, toks, cjk_t))

    t_boundary = time.perf_counter()
    boundary_scorer_mode = "disabled"
    run_probs: list[list[BoundaryProb] | None] = [None] * len(runs)
    combined_items = [*score_items, *[(toks, cjk_t) for _s, toks, cjk_t in text_sbd_segs]]
    if (use_boundary_model or boundary_scorer is not None) and combined_items:
        combined_probs, boundary_scorer_mode = score_word_streams(
            combined_items,
            model_dir=boundary_model,
            cfg=cfg,
            scorer=boundary_scorer,
        )
        run_probs = combined_probs[: len(score_items)]
        for (tseg, ttoks, _tcjk), tprobs in zip(text_sbd_segs, combined_probs[len(score_items) :], strict=True):
            if tprobs is not None and len(tprobs) == len(ttoks):
                text_sbd_map[tseg.id] = (ttoks, tprobs)
    boundary_ms = round((time.perf_counter() - t_boundary) * 1000)

    t_prosody = time.perf_counter()
    prosody_scorer_mode = "disabled"
    prosody_meta: dict[str, Any] = {"confidence": 1.0, "snr_db": None, "engine": "none"}
    run_prosody: list[list[ProsodyFeature] | None] = [None] * len(runs)
    if use_prosody and word_streams:
        run_prosody, prosody_scorer_mode, prosody_meta = extract_boundary_prosody_with_meta(audio_path, word_streams)
    prosody_ms = round((time.perf_counter() - t_prosody) * 1000)
    prosody_conf = float(prosody_meta.get("confidence", 1.0))

    boundary_probs_by_seg_end: dict[str, BoundaryProb] = {}
    for run_idx, (_rsegs, _rcjk, seg_slices) in enumerate(run_streams_meta):
        probs = run_probs[run_idx]
        if probs is None:
            continue
        for sid, (_lo, hi) in seg_slices.items():
            if 0 < hi <= len(probs):
                boundary_probs_by_seg_end[sid] = probs[hi - 1]

    t_dp = time.perf_counter()
    consumed_ids: set[str] = set()
    for seg in ir.segments:
        if seg.id in consumed_ids:
            continue
        if not include_singing and seg.kind == "singing":
            new_segments.append(seg)
            continue

        if regroup and seg.id in run_by_first_id:
            run_segs, run_cjk = run_by_first_id[seg.id]
            run_idx = seg_id_to_run_idx[seg.id][0]
            if len(run_segs) > 1 or (run_segs and run_segs[0].words):
                effective_max_chars = max_chars if max_chars > 0 else (24 if run_cjk else 68)
                regrouped, changed = _regroup_run_with_dp(
                    run_segs,
                    cjk=run_cjk,
                    neural_probs=run_probs[run_idx],
                    prosody_features=run_prosody[run_idx],
                    prosody_confidence=prosody_conf,
                    shot_cuts=shot_cuts,
                    max_duration_ms=max_duration_ms,
                    pause_ms=pause_ms,
                    min_duration_ms=min_duration_ms,
                    max_chars=effective_max_chars,
                    existing_ids=existing_ids,
                )
                split_count += changed
                if len(run_segs) > 1:
                    regrouped_runs += 1
                new_segments.extend(regrouped)
                consumed_ids.update(rs.id for rs in run_segs)
                continue

        cjk = _is_cjk_text(seg.text, seg.language or ir.source.primary_language)
        effective_max_chars = max_chars if max_chars > 0 else (24 if cjk else 68)
        initial_parts = [seg]
        if sbd_active and needs_sbd_split(seg, max_duration_ms=max_duration_ms, max_chars=effective_max_chars):
            boundaries = detect_sentence_boundaries(
                seg.text,
                model_path=sbd_model_path,
                threshold=sbd_threshold,
                runner=sbd_runner,
            )
            if boundaries:
                sbd_parts = _split_segment_with_sbd(seg, boundaries=boundaries, cjk=cjk, existing_ids=existing_ids)
                if len(sbd_parts) > 1:
                    sbd_splits += len(sbd_parts) - 1
                    initial_parts = sbd_parts

        seg_probs: list[BoundaryProb] | None = None
        seg_prosody: list[ProsodyFeature] | None = None
        if len(initial_parts) == 1 and seg.id in seg_id_to_run_idx:
            run_idx, lo, hi = seg_id_to_run_idx[seg.id]
            full_probs = run_probs[run_idx]
            if full_probs is not None and hi <= len(full_probs):
                seg_probs = full_probs[lo:hi]
            full_prosody = run_prosody[run_idx]
            if full_prosody is not None and hi <= len(full_prosody) and hi > lo:
                seg_prosody = [(0.0, 0.0), *full_prosody[lo + 1 : hi]]

        parts: list[Segment] = []
        for cand in initial_parts:
            if cand.words:
                cand_probs = seg_probs if (seg_probs is not None and len(seg_probs) == len(cand.words)) else None
                cand_prosody = (
                    seg_prosody if (seg_prosody is not None and len(seg_prosody) == len(cand.words)) else None
                )
                sub = _split_segment_by_words(
                    cand,
                    max_duration_ms=max_duration_ms,
                    pause_ms=pause_ms,
                    min_duration_ms=min_duration_ms,
                    max_chars=effective_max_chars,
                    cjk=cjk,
                    existing_ids=existing_ids,
                    neural_probs=cand_probs,
                    prosody_features=cand_prosody,
                    prosody_confidence=prosody_conf,
                    shot_cuts=shot_cuts,
                )
            else:
                t_pair = text_sbd_map.get(cand.id)
                sub = _split_segment_by_text(
                    cand,
                    existing_ids=existing_ids,
                    max_chars=effective_max_chars,
                    max_duration_ms=max_duration_ms,
                    neural_text_tokens=t_pair[0] if t_pair else None,
                    neural_text_probs=t_pair[1] if t_pair else None,
                    cjk=cjk,
                )
            parts.extend(sub)
        if len(parts) > 1:
            split_count += len(parts) - 1
        new_segments.extend(parts)
    dp_ms = round((time.perf_counter() - t_dp) * 1000)
    ir.segments = sorted(new_segments, key=lambda s: (s.start_ms, s.track, s.id))
    merged_short = 0
    if merge_short:
        ir.segments, merged_short = merge_short_segments(
            ir.segments,
            min_duration_ms=max(min_duration_ms, 600),
            min_words=2,
            max_duration_ms=max_duration_ms,
            max_chars=max_chars,
            include_singing=include_singing,
            default_language=ir.source.primary_language,
            boundary_probs_by_seg_end=boundary_probs_by_seg_end or None,
        )
    merged_clauses = 0
    if semantic_merge:
        ir.segments, merged_clauses = merge_short_clauses(
            ir.segments,
            max_duration_ms=max_duration_ms,
            max_chars=max_chars,
            max_gap_ms=pause_ms,
            include_singing=include_singing,
            default_language=ir.source.primary_language,
        )
    collapsed_repaired = 0
    if split_count > 0:
        from ..align.helpers import repair_collapsed_segments

        by_track: dict[int, list[Segment]] = {}
        for seg in ir.segments:
            by_track.setdefault(seg.track, []).append(seg)
        media_dur = int(ir.media.duration_ms or 0)
        for track_segs in by_track.values():
            collapsed_indices = [
                idx
                for idx, seg in enumerate(track_segs)
                if seg.kind in {"speech", "singing"} and seg.end_ms - seg.start_ms < 120
            ]
            if collapsed_indices:
                repair_collapsed_segments(track_segs, collapsed_indices, media_duration_ms=media_dur)
                collapsed_repaired += len(collapsed_indices)
    report: dict[str, Any] = {
        "before_segments": before_count,
        "after_segments": len(ir.segments),
        "split_segments": split_count,
        "max_duration_ms": max_duration_ms,
        "pause_ms": pause_ms,
        "boundary_scorer": boundary_scorer_mode,
        "prosody_scorer": prosody_scorer_mode,
        "prosody_confidence": prosody_conf,
        "prosody_snr_db": prosody_meta.get("snr_db"),
        "prosody_engine": prosody_meta.get("engine"),
        "shot_cuts_used": len(shot_cuts) if shot_cuts else 0,
        "boundary_ms": boundary_ms,
        "prosody_ms": prosody_ms,
        "dp_ms": dp_ms,
        "strategy": "auto_dp",
    }
    if regroup:
        report["regroup"] = True
        report["regrouped_runs"] = regrouped_runs
    if merged_short > 0:
        report["merged_short_segments"] = merged_short
    if merged_clauses > 0:
        report["merged_clause_segments"] = merged_clauses
    if collapsed_repaired > 0:
        report["collapsed_repaired"] = collapsed_repaired
    if use_sbd:
        report["sbd_status"] = sbd_status
        report["sbd_splits"] = sbd_splits
    return report
