"""Punctuation, bracket-depth, token-slicing, and run-grouping helpers for resegmentation."""

from __future__ import annotations

import re

from ..schema.ir import Segment, Word

_HARD_PUNCT_RE = re.compile(r"[。！？!?；;।॥۔؟።]+[\"”’」』）】\)]*$|\.(?![0-9])[\"”’\)]*$")
_SOFT_PUNCT_RE = re.compile(r"[,，、：:،؛፣—–]+[\"”’」』）】\)]*$")
_ABBREV_RE = re.compile(r"\b(?:Mr|Mrs|Ms|Dr|Prof|St|Jr|Sr|vs|etc|e\.g|i\.e)\.$", re.IGNORECASE)
_CJK_CHAR_RE = re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7af]")
_PAIRED_BRACKETS: tuple[tuple[str, str], ...] = (
    ("(", ")"),
    ("[", "]"),
    ("{", "}"),
    ("（", "）"),
    ("【", "】"),
    ("《", "》"),
    ("〈", "〉"),
    ("「", "」"),
    ("『", "』"),
    ("“", "”"),
    ("‘", "’"),
    ("«", "»"),
    ("„", "“"),
    ("‹", "›"),
)
_OPEN_BRACKETS = {op: cl for op, cl in _PAIRED_BRACKETS}
_CLOSE_TO_OPEN = {cl: op for op, cl in _PAIRED_BRACKETS}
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
            if alnum_end <= 0 or alnum_end >= len(src_pos):
                return None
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


def _compute_bracket_depths(tokens: list[str], *, max_span_tokens: int = 40) -> list[int]:
    """Return depth[i] = count of matched paired brackets/quotes wrapping split position i."""
    n = len(tokens)
    if n < 2:
        return [0] * n
    stacks: dict[str, list[int]] = {op: [] for op in _OPEN_BRACKETS}
    diff = [0] * (n + 1)
    for idx, tok in enumerate(tokens):
        for ch in tok:
            if ch in _OPEN_BRACKETS:
                # For ambiguous chars like “ that act as open in „“ and close in “”, only close if „ is active.
                if ch in _CLOSE_TO_OPEN and stacks.get(_CLOSE_TO_OPEN[ch]):
                    open_idx = stacks[_CLOSE_TO_OPEN[ch]].pop()
                    if 0 <= idx - open_idx <= max_span_tokens and open_idx < idx:
                        diff[open_idx + 1] += 1
                        diff[idx + 1] -= 1
                else:
                    stacks[ch].append(idx)
            elif ch in _CLOSE_TO_OPEN:
                opener = _CLOSE_TO_OPEN[ch]
                if stacks[opener]:
                    open_idx = stacks[opener].pop()
                    if 0 <= idx - open_idx <= max_span_tokens and open_idx < idx:
                        diff[open_idx + 1] += 1
                        diff[idx + 1] -= 1
    depths = [0] * n
    cur = 0
    for i in range(n):
        cur += diff[i]
        depths[i] = max(0, cur)
    return depths


def _attach_display_tokens(seg: Segment, words: list[Word]) -> list[str]:
    """Attach punctuation from seg.text onto aligned words when the aligner stripped punctuation."""
    src_norm, src_pos = _norm_alnum_spans(seg.text)
    word_norms = ["".join(ch.lower() for ch in w.text if ch.isalnum()) for w in words]
    if not (src_norm and "".join(word_norms) == src_norm):
        return [w.text for w in words]
    pos_cursor = 0
    rebuilt: list[str] = []
    for idx, wn in enumerate(word_norms):
        if not wn:
            rebuilt.append(words[idx].text)
            continue
        end_alnum = pos_cursor + len(wn)
        last_ch = src_pos[end_alnum - 1]
        limit = src_pos[end_alnum] if end_alnum < len(src_pos) else len(seg.text)
        tok_end = last_ch + 1
        while tok_end < limit and not seg.text[tok_end].isspace():
            tok_end += 1
        rebuilt.append(seg.text[src_pos[pos_cursor] : tok_end])
        pos_cursor = end_alnum
    return rebuilt


def _build_contiguous_runs(
    segments: list[Segment],
    *,
    include_singing: bool,
    default_language: str | None,
) -> list[tuple[list[Segment], bool]]:
    """Group consecutive eligible word-aligned segments with matching track/kind/speaker/script."""
    runs: list[tuple[list[Segment], bool]] = []
    cur_segs: list[Segment] = []
    cur_key: tuple[int, str, tuple[str, ...], bool] | None = None
    for seg in segments:
        eligible = (include_singing or seg.kind != "singing") and seg.kind in {"speech", "singing"}
        if not eligible or not seg.words or seg.translations:
            if cur_segs and cur_key is not None:
                runs.append((cur_segs, cur_key[3]))
                cur_segs = []
                cur_key = None
            continue
        cjk = _is_cjk_text(seg.text, seg.language or default_language)
        key = (seg.track, seg.kind, tuple(seg.speaker_ids), cjk)
        if cur_key is None or key == cur_key:
            cur_segs.append(seg)
            cur_key = key
        else:
            runs.append((cur_segs, cur_key[3]))
            cur_segs = [seg]
            cur_key = key
    if cur_segs and cur_key is not None:
        runs.append((cur_segs, cur_key[3]))
    return runs


def _collect_run_words_and_tokens(
    run_segs: list[Segment],
    *,
    sort_each: bool = True,
) -> tuple[list[tuple[Segment, Word]], list[str], dict[str, tuple[int, int]]]:
    """Flatten words and attached display tokens for a contiguous run of segments."""
    stream: list[tuple[Segment, Word]] = []
    display_tokens: list[str] = []
    seg_slices: dict[str, tuple[int, int]] = {}
    for seg in run_segs:
        words = sorted(seg.words, key=lambda w: (w.start_ms, w.end_ms)) if sort_each else list(seg.words)
        toks = _attach_display_tokens(seg, words)
        start = len(stream)
        for w, tok in zip(words, toks, strict=True):
            stream.append((seg, w))
            display_tokens.append(tok)
        seg_slices[seg.id] = (start, len(stream))
    return stream, display_tokens, seg_slices
