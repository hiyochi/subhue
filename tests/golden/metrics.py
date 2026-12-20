from __future__ import annotations

import re
from collections.abc import Sequence

_PUNCT_SPACE_RE = re.compile(r"[\s.,!?;:'\"()\[\]{}<>~—…、。！？「」『』（）]+")


def _levenshtein(a: Sequence[str], b: Sequence[str]) -> int:
    n, m = len(a), len(b)
    if n == 0:
        return m
    if m == 0:
        return n
    prev = list(range(m + 1))
    for i in range(1, n + 1):
        cur = [i] + [0] * m
        ai = a[i - 1]
        for j in range(1, m + 1):
            cost = 0 if ai == b[j - 1] else 1
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost)
        prev = cur
    return prev[m]


def _normalize_words(text: str) -> list[str]:
    cleaned = _PUNCT_SPACE_RE.sub(" ", text.lower()).strip()
    return cleaned.split() if cleaned else []


def _normalize_chars(text: str) -> list[str]:
    return list(_PUNCT_SPACE_RE.sub("", text.lower()))


def wer(reference: str, hypothesis: str) -> float:
    ref = _normalize_words(reference)
    hyp = _normalize_words(hypothesis)
    if not ref:
        return 0.0 if not hyp else 1.0
    return _levenshtein(ref, hyp) / len(ref)


def cer(reference: str, hypothesis: str) -> float:
    ref = _normalize_chars(reference)
    hyp = _normalize_chars(hypothesis)
    if not ref:
        return 0.0 if not hyp else 1.0
    return _levenshtein(ref, hyp) / len(ref)


def boundary_mae_ms(
    ref_spans: Sequence[tuple[int, int]],
    hyp_spans: Sequence[tuple[int, int]],
) -> float:
    pairs = min(len(ref_spans), len(hyp_spans))
    if pairs == 0:
        return 0.0
    total = 0
    for (rs, re_), (hs, he) in zip(ref_spans[:pairs], hyp_spans[:pairs]):
        total += abs(rs - hs) + abs(re_ - he)
    return total / (pairs * 2)


def evaluate_transcript(
    ref_segments: Sequence[tuple[int, int, str]],
    hyp_segments: Sequence[tuple[int, int, str]],
) -> dict[str, float]:
    ref_text = " ".join(text for _, _, text in ref_segments)
    hyp_text = " ".join(text for _, _, text in hyp_segments)
    ref_spans = [(s, e) for s, e, _ in ref_segments]
    hyp_spans = [(s, e) for s, e, _ in hyp_segments]
    return {
        "wer": round(wer(ref_text, hyp_text), 4),
        "cer": round(cer(ref_text, hyp_text), 4),
        "boundary_mae_ms": round(boundary_mae_ms(ref_spans, hyp_spans), 2),
    }
