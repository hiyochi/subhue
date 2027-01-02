from __future__ import annotations

import bisect
import itertools
import math
import re
import statistics
import time
from pathlib import Path
from typing import Any

from ..schema.ir import Segment, TranscriptIR, Word
from .prosody import ProsodyFeature, extract_boundary_prosody_with_meta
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


def _compute_preboundary_lengthening(words: list[Word], *, window: int = 6) -> list[float]:
    """Estimate universal pre-boundary final-word lengthening vs local speaking rate (0..1)."""
    n = len(words)
    if n < 3:
        return [0.0] * n
    rates: list[float | None] = []
    durs: list[int] = []
    for w in words:
        dur = max(0, w.end_ms - w.start_ms)
        durs.append(dur)
        char_len = sum(1 for ch in w.text if ch.isalnum())
        if dur > 0 and char_len > 0:
            rates.append(dur / char_len)
        else:
            rates.append(None)
    out = [0.0] * n
    for i in range(n):
        rate = rates[i]
        if rate is None or durs[i] < 120:
            continue
        lo = max(0, i - window)
        hi = min(n, i + window + 1)
        neighbors = [r for j, r in enumerate(rates[lo:hi], start=lo) if j != i and r is not None]
        if len(neighbors) < 2:
            continue
        med = statistics.median(neighbors)
        if med <= 0:
            continue
        ratio = rate / med
        if ratio > 1.25:
            out[i] = min(1.0, (ratio - 1.25) / 0.75)
    return out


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


def _nearest_shot_bonus(prev_end_ms: int, cur_start_ms: int, sorted_cuts: list[int]) -> float:
    """Return a gentle boundary reward [0, 3.5] when a visual shot cut coincides with a word seam."""
    if not sorted_cuts:
        return 0.0
    lo = min(prev_end_ms, cur_start_ms)
    hi = max(prev_end_ms, cur_start_ms)
    mid = (lo + hi) // 2
    pos = bisect.bisect_left(sorted_cuts, mid)
    best_dist = 10**9
    for idx in (pos - 1, pos):
        if 0 <= idx < len(sorted_cuts):
            cut = sorted_cuts[idx]
            dist = 0 if lo <= cut <= hi else min(abs(cut - lo), abs(cut - hi))
            best_dist = min(best_dist, dist)
    if best_dist <= 120:
        return 3.5
    if best_dist < 250:
        return 3.5 * (1.0 - (best_dist - 120) / 130.0)
    return 0.0


def _score_word_boundaries(
    words: list[Word],
    tokens: list[str],
    *,
    pause_ms: int,
    neural_probs: list[BoundaryProb] | None = None,
    prosody_features: list[ProsodyFeature] | None = None,
    prosody_confidence: float = 1.0,
    shot_cuts: list[int] | None = None,
) -> tuple[list[float], list[str]]:
    """Score split desirability between words[i-1] and words[i] (index 0 unused).

    Uses language-agnostic signals: optional multilingual neural (p_hard, p_soft),
    optional acoustic prosody (inter-word energy valley & voiced pitch reset, attenuated
    under low SNR/BGM), optional cached shot cuts, universal punctuation categories,
    paired bracket/quote depth, continuous silence gap, and local pre-boundary final-word
    lengthening. Legacy English phrase priors only apply as low-weight fallback when no
    neural boundary probabilities exist.
    """
    n = len(words)
    scores = [0.0] * n
    reasons = ["none"] * n
    if n < 2:
        return scores, reasons

    bracket_depths = _compute_bracket_depths(tokens)
    lengthening = _compute_preboundary_lengthening(words)
    eff_pause = max(pause_ms, 100)
    use_neural = neural_probs is not None and len(neural_probs) == n
    use_prosody = prosody_features is not None and len(prosody_features) == n
    eff_prosody_conf = max(0.0, min(1.0, float(prosody_confidence)))
    sorted_shots = sorted(shot_cuts) if shot_cuts else []
    shot_scale = 1.0
    if sorted_shots:
        lo_pos = bisect.bisect_left(sorted_shots, words[0].start_ms)
        hi_pos = bisect.bisect_right(sorted_shots, words[-1].end_ms)
        stream_dur_s = max(1.0, (words[-1].end_ms - words[0].start_ms) / 1000.0)
        cuts_per_sec = max(0, hi_pos - lo_pos) / stream_dur_s
        if cuts_per_sec > 0.35:
            # Fast-cut montages/commentary (>1 cut/sec) carry noisy editorial cuts;
            # attenuate shot_cut down to a mild tie-breaker so cuts don't shatter short phrases.
            shot_scale = max(0.20, 1.0 - (cuts_per_sec - 0.35) / 0.85 * 0.80)

    for i in range(1, n):
        prev_w = words[i - 1]
        cur_w = words[i]
        prev_tok = tokens[i - 1].strip()
        cur_tok = tokens[i].strip()
        gap = max(0, cur_w.start_ms - prev_w.end_ms)

        score = 0.0
        reason = "neutral"

        if bracket_depths[i] > 0:
            score -= 18.0
            reason = "inside_brackets"

        if cur_tok and not any(ch.isalnum() for ch in cur_tok) and all(ch not in _OPEN_BRACKETS for ch in cur_tok):
            score -= 25.0
            reason = "punct_glue"
        elif prev_tok and not any(ch.isalnum() for ch in prev_tok) and any(ch in _OPEN_BRACKETS for ch in prev_tok):
            score -= 25.0
            reason = "open_bracket_glue"

        punct_bonus = 0.0
        if _ends_hard_punct(prev_tok):
            punct_bonus = 18.0
            if reason != "inside_brackets":
                reason = "hard_punct"
        elif _ends_soft_punct(prev_tok):
            punct_bonus = 8.0
            if reason != "inside_brackets":
                reason = "soft_punct"

        if use_neural:
            assert neural_probs is not None
            p_hard, p_soft = neural_probs[i - 1]
            p_hard = max(0.0, min(1.0, p_hard))
            p_soft = max(0.0, min(1.0, p_soft))
            neural_bonus = 16.0 * p_hard + 10.0 * p_soft
            if punct_bonus > 0:
                score += max(punct_bonus, neural_bonus)
            else:
                score += neural_bonus
                p_total = min(1.0, p_hard + p_soft)
                if p_total < 0.08 and gap < eff_pause:
                    # Log-scaled continuation penalty preserves discrimination between weak clause
                    # boundaries (~0.03) and tight intra-phrase bonds (~0.0001).
                    log_floor = math.log10(1e-4)
                    log_pos = (math.log10(max(p_total, 1e-4)) - log_floor) / (math.log10(0.08) - log_floor)
                    score -= 6.5 * (1.0 - max(0.0, min(1.0, log_pos)))
                    if reason != "inside_brackets":
                        reason = "neural_continue"
                elif reason != "inside_brackets":
                    if p_hard >= 0.35:
                        reason = "neural_hard"
                    elif p_soft >= 0.25:
                        reason = "neural_soft"
        else:
            score += punct_bonus

        gap_bonus = 0.0
        if gap >= 60:
            if gap <= eff_pause:
                gap_bonus = 6.0 * (gap - 60) / max(eff_pause - 60, 1)
            else:
                gap_bonus = 6.0 + min(8.0, 8.0 * (gap - eff_pause) / max(eff_pause, 600))
            score += gap_bonus
            if reason in {"neutral", "neural_continue"} and gap >= max(150, eff_pause // 2):
                reason = "pause"

        leng = lengthening[i - 1]
        if bracket_depths[i] == 0 and (gap >= 30 or leng >= 0.35):
            score += 2.8 * leng
            if reason == "neutral" and leng >= 0.55:
                reason = "lengthening"

        aux_bonus = 0.0
        if use_prosody and bracket_depths[i] == 0 and reason not in {"punct_glue", "open_bracket_glue"}:
            assert prosody_features is not None
            energy_valley, pitch_reset = prosody_features[i]
            # Taper energy_valley when explicit gap_ms already dominates so we don't double-count pauses.
            if gap < eff_pause:
                valley_scale = 1.0 if gap <= 150 else max(0.0, 1.0 - (gap - 150) / max(eff_pause - 150, 1))
                eff_valley = energy_valley * valley_scale * eff_prosody_conf
                aux_bonus += 2.6 * eff_valley
                if reason in {"neutral", "neural_continue"} and eff_valley >= 0.55:
                    reason = "acoustic_valley"
            eff_reset = pitch_reset * eff_prosody_conf
            aux_bonus += 2.0 * eff_reset
            if reason in {"neutral", "neural_continue"} and eff_reset >= 0.55:
                reason = "pitch_reset"

        if sorted_shots and bracket_depths[i] == 0 and reason not in {"punct_glue", "open_bracket_glue"}:
            shot_bonus = _nearest_shot_bonus(prev_w.end_ms, cur_w.start_ms, sorted_shots) * shot_scale
            if shot_bonus > 0.0:
                aux_bonus += shot_bonus
                if reason in {"neutral", "neural_continue"} and shot_bonus >= 2.0:
                    reason = "shot_cut"

        if aux_bonus > 0.0:
            # Cap combined acoustic/visual bonuses so co-occurring signals (comma + breath + cut)
            # cannot stack destructively and shatter short openers like "Overall,".
            aux_cap = 1.5 if punct_bonus > 0 else 4.0
            score += min(aux_cap, aux_bonus)

        if prev_tok.endswith("-") and not prev_tok.endswith(("--", "—", "–")):
            score -= 8.0
            if reason != "inside_brackets":
                reason = "hyphen_glue"

        if not use_neural and punct_bonus == 0:
            if _should_avoid_split(prev_tok, cur_tok):
                score -= 7.0
                if reason != "inside_brackets":
                    reason = "phrase_glue"
            elif cur_tok.lower().strip(".,!?\"'()“”’") in _CLAUSE_STARTERS:
                score += 4.0
                if reason == "neutral":
                    reason = "clause_starter"

        scores[i] = score
        reasons[i] = reason

    return scores, reasons


def _prefix_char_lengths(tokens: list[str], *, cjk: bool) -> list[int]:
    prefix = [0] * (len(tokens) + 1)
    for i, tok in enumerate(tokens):
        step = len(tok.strip()) + (0 if cjk else 1)
        prefix[i + 1] = prefix[i] + step
    return prefix


def solve_dp_word_groups(
    words: list[Word],
    tokens: list[str],
    *,
    max_duration_ms: int,
    pause_ms: int,
    min_duration_ms: int,
    max_chars: int,
    cjk: bool,
    neural_probs: list[BoundaryProb] | None = None,
    prosody_features: list[ProsodyFeature] | None = None,
    prosody_confidence: float = 1.0,
    shot_cuts: list[int] | None = None,
    boundary_scores: list[float] | None = None,
    boundary_reasons: list[str] | None = None,
) -> tuple[list[tuple[int, int]], list[float], list[str]]:
    """Find globally optimal contiguous cue ranges [lo, hi) via exact dynamic programming."""
    n = len(words)
    if n == 0:
        return [], [], []
    if boundary_scores is None or boundary_reasons is None:
        scores, reasons = _score_word_boundaries(
            words,
            tokens,
            pause_ms=pause_ms,
            neural_probs=neural_probs,
            prosody_features=prosody_features,
            prosody_confidence=prosody_confidence,
            shot_cuts=shot_cuts,
        )
    else:
        scores, reasons = boundary_scores, boundary_reasons
    if n == 1:
        return [(0, 1)], scores, reasons

    prefix_chars = _prefix_char_lengths(tokens, cjk=cjk)
    cue_penalty = 9.5
    eff_max_dur = max(max_duration_ms, 1000)
    eff_min_dur = max(min_duration_ms, 0)
    elastic_dur = max(800.0, eff_max_dur * 0.25)
    elastic_chars = max(4.0, max_chars * 0.15) if max_chars > 0 else 0.0
    short_char_floor = 6 if cjk else 12
    hard_dur_cap = max(int(eff_max_dur * 2.0), eff_max_dur + 3000)
    hard_char_cap = max(int(max_chars * 1.8), max_chars + 24) if max_chars > 0 else 0

    dp = [float("-inf")] * (n + 1)
    prev_idx = [0] * (n + 1)
    dp[0] = 0.0

    for hi in range(1, n + 1):
        end_ms = words[hi - 1].end_ms
        ends_hard = _ends_hard_punct(tokens[hi - 1])
        best_val = float("-inf")
        best_lo = hi - 1
        for lo in range(hi - 1, -1, -1):
            dur = max(0, end_ms - words[lo].start_ms)
            chars = prefix_chars[hi] - prefix_chars[lo] - (0 if cjk else 1)
            chars = max(0, chars)
            if lo < hi - 1 and (hi - lo > 80 or dur > hard_dur_cap or (hard_char_cap > 0 and chars > hard_char_cap)):
                break

            cost = cue_penalty
            if eff_min_dur > 0 and dur < eff_min_dur and (hi - lo) < n:
                cost += 8.0 * (1.0 - dur / eff_min_dur)
            elif not ends_hard and dur < 1200 and (hi - lo) < n:
                cost += 3.0 * (1.0 - dur / 1200.0)
            if dur > eff_max_dur:
                over = dur - eff_max_dur
                if over <= elastic_dur:
                    cost += (over / 300.0) * 1.4
                else:
                    cost += (elastic_dur / 300.0) * 1.4 + ((over - elastic_dur) / 250.0) * 5.0
            if max_chars > 0 and chars > max_chars:
                over_c = chars - max_chars
                if over_c <= elastic_chars:
                    cost += over_c * 0.65
                else:
                    cost += elastic_chars * 0.65 + (over_c - elastic_chars) * 3.5
            if chars < short_char_floor and not ends_hard and (hi - lo) < n:
                cost += 4.5

            b_score = scores[lo] if lo > 0 else 0.0
            cand = dp[lo] + b_score - cost
            if cand > best_val:
                best_val = cand
                best_lo = lo
        dp[hi] = best_val
        prev_idx[hi] = best_lo

    ranges: list[tuple[int, int]] = []
    cur = n
    while cur > 0:
        lo = prev_idx[cur]
        ranges.append((lo, cur))
        cur = lo
    ranges.reverse()
    return ranges, scores, reasons


def _enforce_max_chars_groups(
    groups: list[list[Word]],
    *,
    max_chars: int,
    cjk: bool,
    boundary_scores: list[float] | None = None,
) -> list[list[Word]]:
    """Hard post-pass splitting any group still over max_chars at the best boundary."""
    if max_chars <= 0:
        return groups
    result: list[list[Word]] = []
    # Track starting global index of each group so boundary_scores align accurately.
    indexed: list[tuple[int, list[Word]]] = []
    offset = 0
    for grp in groups:
        indexed.append((offset, grp))
        offset += len(grp)
    stack = list(reversed(indexed))
    while stack:
        grp_start, grp = stack.pop()
        if len(grp) < 2 or _group_char_len(grp, cjk=cjk) <= max_chars:
            result.append(grp)
            continue
        mid = len(grp) / 2.0
        best_idx = max(1, len(grp) // 2)
        best_score = float("-inf")
        use_ext_scores = boundary_scores is not None and grp_start + len(grp) <= len(boundary_scores)
        for idx in range(1, len(grp)):
            left = grp[:idx]
            right = grp[idx:]
            left_len = _group_char_len(left, cjk=cjk)
            right_len = _group_char_len(right, cjk=cjk)
            score = -abs(idx - mid) * 0.5
            if left_len <= max_chars:
                score += 6.0
            if right_len <= max_chars:
                score += 6.0
            if use_ext_scores:
                assert boundary_scores is not None
                score += boundary_scores[grp_start + idx]
            else:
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
        stack.append((grp_start + best_idx, grp[best_idx:]))
        stack.append((grp_start, grp[:best_idx]))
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


def prepare_agent_resegment(
    ir: TranscriptIR,
    *,
    include_singing: bool = False,
    only_long: bool = False,
    long_ms: int = 7000,
    max_duration_ms: int = 5500,
    pause_ms: int = 450,
    min_duration_ms: int = 600,
    max_chars: int = 0,
    use_boundary_model: bool = True,
    boundary_model: str | Path | None = None,
    boundary_scorer: BoundaryScorer | None = None,
    use_prosody: bool = True,
    audio_path: str | Path | None = None,
    shot_cuts: list[int] | None = None,
    cfg: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Return word-indexed segments plus DP-suggested cue groups and boundary warnings."""
    items: list[dict[str, Any]] = []
    global_idx = 0
    eligible_segs: list[Segment] = []
    seg_global_offset: dict[str, int] = {}
    for seg in ir.segments:
        if not include_singing and seg.kind == "singing":
            continue
        eligible_segs.append(seg)
        seg_global_offset[seg.id] = global_idx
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

    # Compute DP suggestions across contiguous word-aligned eligible runs.
    runs = _build_contiguous_runs(
        eligible_segs,
        include_singing=include_singing,
        default_language=ir.source.primary_language,
    )
    score_items: list[tuple[list[str], bool]] = []
    run_payloads: list[tuple[list[Segment], bool, list[tuple[Segment, Word]], list[str]]] = []
    for run_segs, run_cjk in runs:
        stream, tokens, _slices = _collect_run_words_and_tokens(run_segs, sort_each=False)
        run_payloads.append((run_segs, run_cjk, stream, tokens))
        score_items.append((tokens, run_cjk))

    scorer_mode = "disabled"
    run_probs: list[list[BoundaryProb] | None] = [None] * len(runs)
    if (use_boundary_model or boundary_scorer is not None) and score_items:
        run_probs, scorer_mode = score_word_streams(
            score_items,
            model_dir=boundary_model,
            cfg=cfg,
            scorer=boundary_scorer,
        )

    prosody_mode = "disabled"
    prosody_meta: dict[str, Any] = {"confidence": 1.0, "snr_db": None, "engine": "none"}
    run_prosody: list[list[ProsodyFeature] | None] = [None] * len(runs)
    if use_prosody and run_payloads:
        run_prosody, prosody_mode, prosody_meta = extract_boundary_prosody_with_meta(
            audio_path, [[w for _, w in stream] for _rs, _cjk, stream, _tok in run_payloads]
        )
    prosody_conf = float(prosody_meta.get("confidence", 1.0))

    item_ranges = [
        (seg_global_offset[it["seg_id"]], seg_global_offset[it["seg_id"]] + int(it["word_count"]))
        for it in items
        if it["word_count"] > 0
    ]

    def _overlaps_items(g_from: int, g_to: int) -> bool:
        if not only_long:
            return True
        return any(g_from < r_hi and g_to >= r_lo for r_lo, r_hi in item_ranges)

    suggested_groups: list[dict[str, Any]] = []
    boundary_warnings: list[dict[str, Any]] = []
    for run_idx, (run_segs, run_cjk, stream, tokens) in enumerate(run_payloads):
        if not stream:
            continue
        base_g = seg_global_offset[run_segs[0].id]
        eff_max_chars = max_chars if max_chars > 0 else (24 if run_cjk else 68)
        words_only = [w for _, w in stream]
        ranges, b_scores, b_reasons = solve_dp_word_groups(
            words_only,
            tokens,
            max_duration_ms=max_duration_ms,
            pause_ms=pause_ms,
            min_duration_ms=min_duration_ms,
            max_chars=eff_max_chars,
            cjk=run_cjk,
            neural_probs=run_probs[run_idx],
            prosody_features=run_prosody[run_idx],
            prosody_confidence=prosody_conf,
            shot_cuts=shot_cuts,
        )
        for lo, hi in ranges:
            g_from = base_g + lo
            g_to = base_g + hi - 1
            if not _overlaps_items(g_from, g_to):
                continue
            grp_toks = [t.strip() for t in tokens[lo:hi] if t.strip()]
            txt = "".join(grp_toks) if run_cjk else " ".join(grp_toks)
            start_ms = min(w.start_ms for w in words_only[lo:hi])
            end_ms = max(w.end_ms for w in words_only[lo:hi])
            end_score = round(b_scores[hi], 2) if hi < len(b_scores) else None
            end_reason = b_reasons[hi] if hi < len(b_reasons) else "stream_end"
            suggested_groups.append(
                {
                    "from": g_from,
                    "to": g_to,
                    "start_ms": start_ms,
                    "end_ms": end_ms,
                    "duration_ms": max(0, end_ms - start_ms),
                    "chars": len(txt),
                    "boundary_score": end_score,
                    "boundary_reason": end_reason,
                    "text": txt,
                }
            )
            if hi < len(b_scores):
                if end_reason == "inside_brackets":
                    boundary_warnings.append(
                        {
                            "code": "CROSS_CUE_BRACKET_SPLIT",
                            "after_word_g": g_to,
                            "boundary_score": end_score,
                            "left_tail": tokens[hi - 1],
                            "right_head": tokens[hi],
                        }
                    )
                elif b_scores[hi] < 0.0:
                    boundary_warnings.append(
                        {
                            "code": "LOW_SCORE_BREAK",
                            "after_word_g": g_to,
                            "boundary_score": end_score,
                            "boundary_reason": end_reason,
                            "left_tail": tokens[hi - 1],
                            "right_head": tokens[hi],
                        }
                    )

    out: dict[str, Any] = {
        "base_revision": ir.revision,
        "segment_count": len(items),
        "global_word_count": global_idx,
        "scorer_mode": scorer_mode,
        "prosody_scorer": prosody_mode,
        "segments": items,
        "suggested_groups": suggested_groups,
        "boundary_warnings": boundary_warnings,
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
