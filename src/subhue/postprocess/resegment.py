from __future__ import annotations

import itertools
import re
from pathlib import Path
from typing import Any

from ..schema.ir import Segment, TranscriptIR, Word
from .sbd import (
    SbdRunner,
    detect_sentence_boundaries,
    needs_sbd_split,
    resolve_sbd_model_path,
    split_text_by_indices,
)

_HARD_PUNCT_RE = re.compile(r"[。！？!?；;]+[\"”’」』）】\)]*$|\.(?![0-9])[\"”’\)]*$")
_SOFT_PUNCT_RE = re.compile(r"[,，、：:]+[\"”’」』）】\)]*$")
_ABBREV_RE = re.compile(r"\b(?:Mr|Mrs|Ms|Dr|Prof|St|Jr|Sr|vs|etc|e\.g|i\.e)\.$", re.IGNORECASE)
_CJK_CHAR_RE = re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7af]")
_NO_SPLIT_AFTER = frozenset(
    {
        "a",
        "an",
        "the",
        "my",
        "your",
        "his",
        "her",
        "its",
        "our",
        "their",
        "this",
        "that",
        "these",
        "those",
        "of",
        "to",
        "in",
        "on",
        "at",
        "by",
        "for",
        "with",
        "from",
        "into",
        "onto",
        "about",
        "between",
        "through",
        "without",
        "within",
        "very",
        "so",
        "too",
        "not",
        "no",
        "mental",
        "physical",
        "social",
        "personal",
        "emotional",
        "human",
        "modern",
        "entire",
        "whole",
    }
)
_NUMBER_WORDS = frozenset(
    {
        "one",
        "two",
        "three",
        "four",
        "five",
        "six",
        "seven",
        "eight",
        "nine",
        "ten",
        "first",
        "second",
        "third",
        "both",
        "every",
        "each",
        "all",
        "half",
    }
)
_SENTENCE_START_SKIP = frozenset(
    {
        "I",
        "I'm",
        "I've",
        "I'd",
        "I'll",
        "And",
        "But",
        "Or",
        "So",
        "Because",
        "When",
        "While",
        "If",
        "The",
        "A",
        "An",
        "This",
        "That",
        "These",
        "Those",
        "He",
        "She",
        "It",
        "We",
        "They",
        "You",
        "Just",
        "Now",
        "Then",
        "Here",
        "There",
        "Not",
        "No",
        "Well",
        "Yes",
    }
)


def _strip_edge_punct(token: str) -> str:
    return token.strip().strip(".,!?\"'()“”’—–-:;[]")


def _is_proper_noun_pair(prev_tok: str, next_tok: str) -> bool:
    """Detect adjacent Title-Case tokens likely belonging to a single proper noun or title."""
    p = _strip_edge_punct(prev_tok)
    n = _strip_edge_punct(next_tok)
    if not p or not n:
        return False
    if _ends_hard_punct(prev_tok) or _ends_soft_punct(prev_tok):
        return False
    if p in _SENTENCE_START_SKIP or n in _SENTENCE_START_SKIP:
        return False
    return (
        len(p) >= 2
        and len(n) >= 2
        and p[0].isupper()
        and any(ch.islower() for ch in p[1:])
        and n[0].isupper()
        and any(ch.islower() for ch in n[1:])
    )


def _should_avoid_split(prev_tok: str, next_tok: str) -> bool:
    """Return True when splitting between prev_tok and next_tok would break a tight phrase."""
    if _ends_hard_punct(prev_tok) or _ends_soft_punct(prev_tok):
        return False
    p_low = _strip_edge_punct(prev_tok).lower()
    if p_low in _NO_SPLIT_AFTER or p_low in _NUMBER_WORDS:
        return True
    return _is_proper_noun_pair(prev_tok, next_tok)


_CLAUSE_STARTERS = frozenset(
    {
        "and",
        "but",
        "or",
        "so",
        "because",
        "once",
        "when",
        "while",
        "if",
        "than",
        "that",
        "which",
        "who",
        "where",
        "although",
        "though",
        "until",
        "before",
        "after",
    }
)


def _is_cjk_text(text: str, language: str | None) -> bool:
    lang = (language or "").strip().lower()
    if lang.startswith(("zh", "ja", "ko")):
        return True
    if lang and not lang.startswith(("und", "auto", "mul")):
        return False
    chars = [ch for ch in text if not ch.isspace()]
    if not chars:
        return True
    return sum(1 for ch in chars if _CJK_CHAR_RE.match(ch)) / len(chars) >= 0.35


def _new_segment_id(existing: set[str], start: int) -> str:
    nums = [int(m.group(1)) for s in existing if (m := re.match(r"seg_(\d+)$", s))]
    num = max(nums + [start - 1]) + 1
    while f"seg_{num:04d}" in existing:
        num += 1
    existing.add(f"seg_{num:04d}")
    return f"seg_{num:04d}"


def _norm_alnum_spans(text: str) -> tuple[str, list[int]]:
    chars: list[str] = []
    positions: list[int] = []
    for idx, ch in enumerate(text):
        if ch.isalnum():
            chars.append(ch.lower())
            positions.append(idx)
    return "".join(chars), positions


def _slice_text_by_words(
    seg_text: str,
    all_words: list[Word],
    groups: list[list[Word]],
) -> list[str] | None:
    """Slice original seg.text for each word group, preserving spaces and trailing punctuation."""
    src_norm, src_pos = _norm_alnum_spans(seg_text)
    if not src_norm:
        return None
    word_norms = ["".join(ch.lower() for ch in w.text if ch.isalnum()) for w in all_words]
    if "".join(word_norms) != src_norm:
        return None
    word_char_end: list[int] = []
    cursor = 0
    for wn in word_norms:
        cursor += len(wn)
        word_char_end.append(cursor)
    group_end_indices: list[int] = []
    w_cursor = 0
    for grp in groups:
        w_cursor += len(grp)
        group_end_indices.append(word_char_end[w_cursor - 1])
    out: list[str] = []
    start_char = 0
    for gi, alnum_end in enumerate(group_end_indices):
        if gi == len(group_end_indices) - 1:
            end_char = len(seg_text)
        else:
            last_pos = src_pos[alnum_end - 1]
            nxt_pos = src_pos[alnum_end]
            # Keep trailing punctuation attached to the ending sentence; stop before next token whitespace.
            end_char = last_pos + 1
            while end_char < nxt_pos and not seg_text[end_char].isspace():
                end_char += 1
        chunk = seg_text[start_char:end_char].strip()
        out.append(chunk)
        start_char = end_char
        while start_char < len(seg_text) and seg_text[start_char].isspace():
            start_char += 1
    return out


def _join_words_fallback(group: list[Word], *, cjk: bool) -> str:
    if cjk:
        return "".join(w.text for w in group).strip()
    parts = [w.text.strip() for w in group if w.text.strip()]
    return " ".join(parts)


def _ends_hard_punct(token: str) -> bool:
    t = token.strip()
    if not t:
        return False
    if _ABBREV_RE.search(t):
        return False
    return bool(_HARD_PUNCT_RE.search(t))


def _ends_soft_punct(token: str) -> bool:
    t = token.strip()
    return bool(t and _SOFT_PUNCT_RE.search(t))


def _split_text_sentences(text: str) -> list[str]:
    """Split raw text into sentence-like chunks when no word timestamps are available."""
    if not text.strip():
        return []
    # Split on CJK/Latin sentence endings followed by optional closing quotes and whitespace or next char.
    pattern = re.compile(r"([。！？!?；;]+[\"”’」』）】\)]*|\.(?![0-9])[\"”’\)]*(?=\s|$))")
    pieces: list[str] = []
    pos = 0
    for m in pattern.finditer(text):
        end = m.end()
        chunk = text[pos:end].strip()
        if chunk and not _ABBREV_RE.search(chunk):
            pieces.append(chunk)
            pos = end
    tail = text[pos:].strip()
    if tail:
        pieces.append(tail)
    return pieces if len(pieces) > 1 else [text.strip()]


def _group_char_len(words: list[Word], *, cjk: bool) -> int:
    if not words:
        return 0
    if cjk:
        return sum(len(w.text.strip()) for w in words)
    return len(" ".join(w.text.strip() for w in words if w.text.strip()))


def _enforce_max_chars_groups(
    groups: list[list[Word]],
    *,
    max_chars: int,
    cjk: bool,
) -> list[list[Word]]:
    """Hard post-pass splitting any group still over max_chars at the best boundary."""
    if max_chars <= 0:
        return groups
    result: list[list[Word]] = []
    stack = list(reversed(groups))
    while stack:
        grp = stack.pop()
        if len(grp) < 2 or _group_char_len(grp, cjk=cjk) <= max_chars:
            result.append(grp)
            continue
        # Score split indices 1..len(grp)-1 preferring balanced halves and soft/clause/gap cues.
        mid = len(grp) / 2.0
        best_idx = max(1, len(grp) // 2)
        best_score = float("-inf")
        for idx in range(1, len(grp)):
            left = grp[:idx]
            right = grp[idx:]
            left_len = _group_char_len(left, cjk=cjk)
            right_len = _group_char_len(right, cjk=cjk)
            score = -abs(idx - mid)
            if left_len <= max_chars:
                score += 6.0
            if right_len <= max_chars:
                score += 6.0
            prev_tok = left[-1].text.strip()
            next_tok = right[0].text.strip()
            if _ends_hard_punct(prev_tok):
                score += 12.0
            elif _ends_soft_punct(prev_tok):
                score += 9.0
            elif next_tok.lower().strip(".,!?\"'()“”’") in _CLAUSE_STARTERS:
                score += 5.0
            elif _should_avoid_split(prev_tok, next_tok):
                score -= 7.0
            elif prev_tok.lower().strip(".,!?\"'()“”’") in _NO_SPLIT_AFTER:
                score -= 5.0
            gap = right[0].start_ms - left[-1].end_ms
            if gap >= 150:
                score += min(gap / 100.0, 5.0)
            if score > best_score:
                best_score = score
                best_idx = idx
        stack.append(grp[best_idx:])
        stack.append(grp[:best_idx])
    return result


def _split_segment_by_words(
    seg: Segment,
    *,
    max_duration_ms: int,
    pause_ms: int,
    min_duration_ms: int,
    max_chars: int,
    cjk: bool,
    existing_ids: set[str],
) -> list[Segment]:
    words = sorted(seg.words, key=lambda w: (w.start_ms, w.end_ms))
    if len(words) <= 1:
        return [seg]
    # Also attach punctuation context from seg.text if aligner stripped punctuation.
    src_norm, src_pos = _norm_alnum_spans(seg.text)
    word_norms = ["".join(ch.lower() for ch in w.text if ch.isalnum()) for w in words]
    word_display_tokens: list[str] = [w.text for w in words]
    if src_norm and "".join(word_norms) == src_norm:
        pos_cursor = 0
        rebuilt_toks: list[str] = []
        for idx, wn in enumerate(word_norms):
            if not wn:
                rebuilt_toks.append(words[idx].text)
                continue
            end_alnum = pos_cursor + len(wn)
            last_ch = src_pos[end_alnum - 1]
            limit = src_pos[end_alnum] if end_alnum < len(src_pos) else len(seg.text)
            tok_end = last_ch + 1
            while tok_end < limit and not seg.text[tok_end].isspace():
                tok_end += 1
            rebuilt_toks.append(seg.text[src_pos[pos_cursor] : tok_end])
            pos_cursor = end_alnum
        word_display_tokens = rebuilt_toks

    groups: list[list[Word]] = []
    cur: list[Word] = []
    cur_chars = 0
    last_soft_idx: int | None = None
    last_gap_idx: int | None = None
    last_gap_ms = 0
    last_clause_idx: int | None = None

    def _flush(split_idx: int | None = None) -> None:
        nonlocal cur_chars, last_soft_idx, last_gap_idx, last_gap_ms, last_clause_idx
        if not cur:
            return
        if split_idx is None or split_idx <= 0 or split_idx >= len(cur):
            groups.append(cur.copy())
            cur.clear()
            cur_chars = 0
            last_soft_idx = None
            last_gap_idx = None
            last_gap_ms = 0
            last_clause_idx = None
        else:
            groups.append(cur[:split_idx])
            rest = cur[split_idx:]
            cur.clear()
            cur.extend(rest)
            cur_chars = sum(len(w.text.strip()) + (0 if cjk else 1) for w in cur)
            last_soft_idx = None
            last_gap_idx = None
            last_gap_ms = 0
            last_clause_idx = None

    for idx, word in enumerate(words):
        tok = word_display_tokens[idx]
        if cur:
            prev = cur[-1]
            prev_tok = word_display_tokens[idx - 1]
            gap = word.start_ms - prev.end_ms
            cur_dur = prev.end_ms - cur[0].start_ms
            strong_pause = gap >= max(pause_ms * 2, 1200)
            can_pause_split = (
                gap >= pause_ms
                and prev.end_ms > cur[0].start_ms
                and (
                    strong_pause
                    or _ends_hard_punct(prev_tok)
                    or (len(cur) >= 2 and cur_dur >= min_duration_ms and not _should_avoid_split(prev_tok, tok))
                )
            )
            if can_pause_split:
                _flush()
            elif gap > last_gap_ms and len(cur) >= 2 and not _should_avoid_split(prev_tok, tok):
                last_gap_ms = gap
                last_gap_idx = len(cur)
            if (
                tok.strip().lower().strip(".,!?\"'()“”’") in _CLAUSE_STARTERS
                and len(cur) >= 2
                and not _should_avoid_split(prev_tok, tok)
            ):
                last_clause_idx = len(cur)
        cur.append(word)
        cur_chars += len(tok.strip()) + (0 if cjk else 1)
        dur = cur[-1].end_ms - cur[0].start_ms
        if _ends_hard_punct(tok) and (dur >= min_duration_ms or len(cur) >= 2):
            _flush()
            continue
        if _ends_soft_punct(tok) and len(cur) >= 2:
            last_soft_idx = len(cur)
        if dur >= max_duration_ms or cur_chars >= max_chars:
            # Avoid stranding a 1-word sentence tail (e.g. "playing?") right before hard punctuation,
            # but only when the tail stays near max_chars.
            if (
                dur < max_duration_ms + 1200
                and idx + 1 < len(words)
                and _ends_hard_punct(word_display_tokens[idx + 1])
                and cur_chars + len(word_display_tokens[idx + 1].strip()) <= max_chars + 4
            ):
                continue
            if last_soft_idx is not None and last_soft_idx >= 2:
                _flush(last_soft_idx)
            elif last_gap_idx is not None and last_gap_ms >= 150 and last_gap_idx >= 2:
                _flush(last_gap_idx)
            elif last_clause_idx is not None and last_clause_idx >= 2:
                _flush(last_clause_idx)
            elif len(cur) >= 2:
                prev_tok_cur = word_display_tokens[idx - 1] if idx > 0 else ""
                if idx + 1 < len(words) and _should_avoid_split(tok, word_display_tokens[idx + 1]):
                    # Wait one more token to avoid splitting proper-noun pairs or determiners.
                    continue
                if _should_avoid_split(prev_tok_cur, tok) and len(cur) >= 3:
                    _flush(len(cur) - 1)
                else:
                    _flush()
    _flush()

    groups = _enforce_max_chars_groups(groups, max_chars=max_chars, cjk=cjk)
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


def _split_segment_by_text(
    seg: Segment,
    *,
    existing_ids: set[str],
    pieces: list[str] | None = None,
    note_key: str | None = None,
    max_chars: int = 0,
    max_duration_ms: int = 0,
) -> list[Segment]:
    resolved_pieces = pieces if pieces is not None else _split_text_sentences(seg.text)
    # Fallback hard-split only for genuinely overlong cues (>max(max_duration_ms, 8000)ms
    # and >1.5x max_chars) so slightly long punctuation-sparse lines stay intact for SBD/agent splitting.
    hard_dur_ms = max(max_duration_ms, 8000)
    hard_chars = round(max_chars * 1.5) if max_chars > 0 else 0
    if pieces is None and hard_chars > 0 and (seg.end_ms - seg.start_ms) > hard_dur_ms:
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
            prefer_prev = can_prev and _ends_hard_punct(cur.text)
            if prefer_prev or (can_prev and (not can_next or prev_gap <= next_gap)):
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
) -> dict[str, Any]:
    existing_ids = {s.id for s in ir.segments}
    new_segments: list[Segment] = []
    before_count = len(ir.segments)
    split_count = 0
    sbd_splits = 0
    sbd_model_path = resolve_sbd_model_path(sbd_model, cfg) if (use_sbd and sbd_runner is None) else None
    sbd_active = bool(use_sbd and (sbd_runner is not None or sbd_model_path is not None))
    sbd_status = "disabled"
    if use_sbd:
        sbd_status = "active" if sbd_active else "skipped_no_model"
    for seg in ir.segments:
        if not include_singing and seg.kind == "singing":
            new_segments.append(seg)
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
        parts: list[Segment] = []
        for cand in initial_parts:
            if cand.words:
                sub = _split_segment_by_words(
                    cand,
                    max_duration_ms=max_duration_ms,
                    pause_ms=pause_ms,
                    min_duration_ms=min_duration_ms,
                    max_chars=effective_max_chars,
                    cjk=cjk,
                    existing_ids=existing_ids,
                )
            else:
                sub = _split_segment_by_text(
                    cand,
                    existing_ids=existing_ids,
                    max_chars=effective_max_chars,
                    max_duration_ms=max_duration_ms,
                )
            parts.extend(sub)
        if len(parts) > 1:
            split_count += len(parts) - 1
        new_segments.extend(parts)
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
    }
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


def prepare_agent_resegment(
    ir: TranscriptIR,
    *,
    include_singing: bool = False,
    only_long: bool = False,
    long_ms: int = 7000,
) -> dict[str, Any]:
    """Return word-indexed segments so a host agent can choose semantic boundaries without timing math."""
    items: list[dict[str, Any]] = []
    global_idx = 0
    for seg in ir.segments:
        if not include_singing and seg.kind == "singing":
            continue
        dur = max(0, seg.end_ms - seg.start_ms)
        if only_long and dur <= long_ms:
            global_idx += len(seg.words)
            continue
        word_entries = []
        for idx, w in enumerate(seg.words):
            word_entries.append({"i": idx, "g": global_idx, "text": w.text, "start_ms": w.start_ms, "end_ms": w.end_ms})
            global_idx += 1
        items.append(
            {
                "seg_id": seg.id,
                "start_ms": seg.start_ms,
                "end_ms": seg.end_ms,
                "duration_ms": dur,
                "kind": seg.kind,
                "language": seg.language,
                "text": seg.text,
                "word_count": len(seg.words),
                "words": word_entries,
            }
        )
    out: dict[str, Any] = {
        "base_revision": ir.revision,
        "segment_count": len(items),
        "global_word_count": global_idx,
        "segments": items,
        "schema_hint": (
            'Provide {"base_revision": N, "splits": [{"seg_id": "seg_0001", "split_before_words": [6]}]} '
            'or {"base_revision": N, "groups": [{"from": 0, "to": 4}, {"from": 5, "to": 10}, {"from": 11, "to": 16}]}. '
            "IMPORTANT: 'from' and 'to' are BOTH INCLUSIVE global word indices (g); contiguous groups must start "
            "each group at prev.to + 1 (not prev.to). Also accepts [seg_id, word_index] pairs, e.g. "
            '{"from": ["seg_0014", 0], "to": ["seg_0015", 2]}.'
        ),
    }
    if only_long:
        out["only_long"] = True
        out["long_ms"] = long_ms
    return out


def _join_word_group_text(seg_words: list[tuple[Segment, Any]], *, cjk: bool) -> str:
    tokens = [str(w.text).strip() for _, w in seg_words if str(w.text).strip()]
    return "".join(tokens) if cjk else " ".join(tokens)


def apply_agent_resegment(
    ir: TranscriptIR,
    boundaries: dict[str, Any],
    *,
    include_singing: bool = False,
) -> dict[str, Any]:
    """Apply deterministic agent-chosen word-boundary splits or cross-segment regrouping."""
    from ..schema.response import SubhueError

    if not isinstance(boundaries, dict):
        raise SubhueError("PATCH_INVALID", "boundaries JSON must be an object")
    if "base_revision" in boundaries and boundaries["base_revision"] is not None:
        base_rev = int(boundaries["base_revision"])
        if base_rev != ir.revision:
            raise SubhueError(
                "REVISION_CONFLICT",
                f"base_revision {base_rev} does not match current revision {ir.revision}",
                details={"current_revision": ir.revision, "base_revision": base_rev},
            )
    splits_spec = boundaries.get("splits")
    groups_spec = boundaries.get("groups")
    if bool(splits_spec) == bool(groups_spec):
        raise SubhueError(
            "PATCH_INVALID",
            "boundaries JSON must provide exactly one of non-empty 'splits' or 'groups'",
        )

    before_count = len(ir.segments)
    existing_ids = {s.id for s in ir.segments}
    new_segments: list[Segment] = []
    changed_count = 0
    lineage: list[dict[str, Any]] = []
    cross_chunk_joins: list[dict[str, Any]] = []

    if splits_spec:
        split_map: dict[str, list[int]] = {}
        for entry in splits_spec:
            if not isinstance(entry, dict) or not entry.get("seg_id"):
                raise SubhueError("PATCH_INVALID", "each split entry requires seg_id and split_before_words")
            sid = str(entry["seg_id"])
            raw_idxs = entry.get("split_before_words") or []
            if not isinstance(raw_idxs, list):
                raise SubhueError("PATCH_INVALID", f"split_before_words must be a list for {sid}")
            split_map[sid] = sorted({int(x) for x in raw_idxs})

        seg_ids_in_ir = {s.id for s in ir.segments}
        for sid in split_map:
            if sid not in seg_ids_in_ir:
                raise SubhueError("SEGMENT_NOT_FOUND", f"segment not found: {sid}")

        for seg in ir.segments:
            cuts = split_map.get(seg.id)
            if not cuts or (not include_singing and seg.kind == "singing"):
                new_segments.append(seg)
                continue
            if not seg.words:
                raise SubhueError("PATCH_INVALID", f"segment {seg.id} has no aligned words to split")
            for idx in cuts:
                if not (0 < idx < len(seg.words)):
                    raise SubhueError(
                        "PATCH_INVALID",
                        f"split_before_words index {idx} out of range for {seg.id} ({len(seg.words)} words)",
                    )
            bounds = [0, *cuts, len(seg.words)]
            word_groups = [seg.words[a:b] for a, b in itertools.pairwise(bounds)]
            cjk = _is_cjk_text(seg.text, seg.language or ir.source.primary_language)
            texts = _slice_text_by_words(seg.text, seg.words, word_groups)
            if texts is None:
                texts = [_join_words_fallback(g, cjk=cjk) for g in word_groups]
            for part_idx, (grp, txt) in enumerate(zip(word_groups, texts, strict=True)):
                start = min(w.start_ms for w in grp)
                end = max(w.end_ms for w in grp)
                if part_idx == 0:
                    clone = seg.model_copy(deep=True)
                    clone.text = txt
                    clone.raw_text = txt
                    clone.words = [w.model_copy(deep=True) for w in grp]
                    clone.start_ms = start
                    clone.end_ms = end
                    clone.color_spans = []
                    clone.layout.orig_breaks = []
                    if clone.translations:
                        clone.ext["translations_dirty"] = True
                    clone.ext["resegmented"] = True
                    clone.ext["resegment_strategy"] = "agent"
                    new_segments.append(clone)
                else:
                    new_id = _new_segment_id(existing_ids, len(existing_ids) + 1)
                    ext: dict[str, Any] = {
                        "resegmented": True,
                        "resegment_strategy": "agent",
                        "alignment_status": seg.ext.get("alignment_status") or "aligned",
                    }
                    if seg.ext.get("aligner") is not None:
                        ext["aligner"] = seg.ext["aligner"]
                    new_segments.append(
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
                            words=[w.model_copy(deep=True) for w in grp],
                            ext=ext,
                        )
                    )
            changed_count += len(word_groups) - 1
    else:
        # Cross-segment word-cursor regrouping using inclusive [from, to] ranges.
        stream: list[tuple[Segment, Any]] = []
        pos_index: dict[tuple[str, int], int] = {}
        untouched: list[Segment] = []
        for seg in ir.segments:
            if not include_singing and seg.kind == "singing":
                untouched.append(seg)
                continue
            if not seg.words:
                raise SubhueError(
                    "PATCH_INVALID",
                    f"agent regrouping requires aligned words on segment {seg.id}",
                )
            for w_idx, w in enumerate(seg.words):
                pos_index[(seg.id, w_idx)] = len(stream)
                stream.append((seg, w))

        def _resolve_cursor(val: Any, label: str) -> int:
            if isinstance(val, int) and not isinstance(val, bool):
                if not (0 <= val < len(stream)):
                    raise SubhueError(
                        "PATCH_INVALID",
                        f"global word cursor '{label}' out of range: {val} (0..{len(stream) - 1})",
                    )
                return val
            if not isinstance(val, (list, tuple)) or len(val) != 2:
                raise SubhueError("PATCH_INVALID", f"group '{label}' must be global int or [seg_id, word_index]")
            key = (str(val[0]), int(val[1]))
            if key not in pos_index:
                raise SubhueError("PATCH_INVALID", f"invalid group '{label}' cursor: {val!r}")
            return pos_index[key]

        if not isinstance(groups_spec, list) or not groups_spec:
            raise SubhueError("PATCH_INVALID", "'groups' must be a non-empty list of {'from': ..., 'to': ...} objects")
        last_end = -1
        built: list[Segment] = []
        for grp_idx, entry in enumerate(groups_spec):
            if not isinstance(entry, dict) or "from" not in entry or "to" not in entry:
                raise SubhueError("PATCH_INVALID", f"group #{grp_idx} requires 'from' and 'to' cursors")
            lo = _resolve_cursor(entry["from"], "from")
            hi = _resolve_cursor(entry["to"], "to")
            if hi < lo:
                raise SubhueError("PATCH_INVALID", f"group #{grp_idx} has 'to' before 'from'")
            if lo <= last_end:
                raise SubhueError(
                    "PATCH_INVALID",
                    f"group #{grp_idx} overlaps or precedes previous group "
                    f"(got from={lo}, prev to={last_end}; 'to' is inclusive, so next group must start at {last_end + 1})",
                )
            if grp_idx == 0 and lo != 0:
                raise SubhueError(
                    "PATCH_INVALID",
                    f"groups must start at global word index 0 (got {lo}); missing leading word(s) 0..{lo - 1}",
                )
            if grp_idx > 0 and lo != last_end + 1:
                raise SubhueError(
                    "PATCH_INVALID",
                    f"gap between group #{grp_idx - 1} (ends at {last_end}) and group #{grp_idx} (starts at {lo}); "
                    f"missing word(s) {last_end + 1}..{lo - 1}",
                )
            last_end = hi
            chunk = stream[lo : hi + 1]
            anchor = chunk[0][0]
            cjk = _is_cjk_text(anchor.text, anchor.language or ir.source.primary_language)
            same_source = all(s.id == anchor.id for s, _ in chunk)
            words_copy = [w.model_copy(deep=True) for _, w in chunk]
            if same_source and len(words_copy) == len(anchor.words):
                sliced = _slice_text_by_words(anchor.text, anchor.words, [words_copy])
                txt = sliced[0] if sliced else _join_word_group_text(chunk, cjk=cjk)
            else:
                txt = _join_word_group_text(chunk, cjk=cjk)
            start = min(w.start_ms for w in words_copy)
            end = max(w.end_ms for w in words_copy)
            speakers: list[str] = []
            source_seg_ids: list[str] = []
            for s, _ in chunk:
                if s.id not in source_seg_ids:
                    source_seg_ids.append(s.id)
                for sid in s.speaker_ids:
                    if sid not in speakers:
                        speakers.append(sid)
            seg_id = _new_segment_id(existing_ids, len(existing_ids) + 1)
            existing_ids.add(seg_id)
            ext: dict[str, Any] = {
                "resegmented": True,
                "resegment_strategy": "agent",
                "alignment_status": anchor.ext.get("alignment_status") or "aligned",
                "lineage": {"source_seg_ids": source_seg_ids, "global_word_range": [lo, hi + 1]},
            }
            if anchor.ext.get("aligner") is not None:
                ext["aligner"] = anchor.ext["aligner"]
            if len(source_seg_ids) > 1:
                cross_chunk_joins.append(
                    {
                        "seg_id": seg_id,
                        "source_seg_ids": source_seg_ids,
                        "hint": "verify punctuation and casing across joined chunk boundary",
                    }
                )
            lineage.append({"seg_id": seg_id, "source_seg_ids": source_seg_ids, "global_word_range": [lo, hi + 1]})
            built.append(
                Segment(
                    id=seg_id,
                    chapter_id=anchor.chapter_id,
                    start_ms=start,
                    end_ms=end,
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
        if stream and last_end != len(stream) - 1:
            raise SubhueError(
                "PATCH_INVALID",
                f"groups must end at global word index {len(stream) - 1} (got {last_end}); "
                f"missing trailing word(s) {last_end + 1}..{len(stream) - 1}",
            )
        new_segments = [*untouched, *built]
        changed_count = max(0, len(built) - (before_count - len(untouched)))

    ir.segments = sorted(new_segments, key=lambda s: (s.start_ms, s.track, s.id))
    res: dict[str, Any] = {
        "before_segments": before_count,
        "after_segments": len(ir.segments),
        "split_segments": changed_count,
        "strategy": "agent",
    }
    if lineage:
        res["lineage"] = lineage
    if cross_chunk_joins:
        res["cross_chunk_joins"] = cross_chunk_joins
    return res
