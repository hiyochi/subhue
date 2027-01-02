"""Boundary scoring (acoustic, prosody, shot, lexical) and dynamic-programming grouping."""

from __future__ import annotations

import bisect
import math
import statistics

from ..schema.ir import Word
from .prosody import ProsodyFeature
from .resegment_text import (
    _CLAUSE_STARTERS,
    _NO_SPLIT_AFTER,
    _OPEN_BRACKETS,
    _compute_bracket_depths,
    _ends_hard_punct,
    _ends_soft_punct,
    _group_char_len,
    _should_avoid_split,
)
from .sbd import BoundaryProb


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
