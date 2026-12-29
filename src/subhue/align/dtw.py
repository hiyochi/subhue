from __future__ import annotations

import math
from typing import Any

from ..schema.ir import Word


def median_smooth_attention(weights: list[list[float]], kernel_size: int = 5) -> list[list[float]]:
    """Apply a row-wise median filter to suppress isolated cross-attention spikes."""
    if not weights or kernel_size <= 1:
        return [list(row) for row in weights]
    k = kernel_size if kernel_size % 2 == 1 else kernel_size + 1
    half = k // 2
    out: list[list[float]] = []
    for row in weights:
        n = len(row)
        if n <= 1:
            out.append(list(row))
            continue
        smoothed: list[float] = []
        for idx in range(n):
            lo = max(0, idx - half)
            hi = min(n, idx + half + 1)
            window = sorted(float(v) for v in row[lo:hi])
            smoothed.append(window[len(window) // 2])
        out.append(smoothed)
    return out


def trace_alignment_path(cost_matrix: list[list[float]]) -> list[tuple[int, int]]:
    """Trace an optimal monotonic DTW warping path through a [n_tokens, n_frames] cost matrix."""
    n = len(cost_matrix)
    if n == 0:
        return []
    m = len(cost_matrix[0])
    if m == 0:
        return []
    if any(len(row) != m for row in cost_matrix):
        raise ValueError("cost_matrix rows must have equal length")

    inf = float("inf")
    dp = [[inf] * (m + 1) for _ in range(n + 1)]
    back = [[(0, 0)] * (m + 1) for _ in range(n + 1)]
    dp[0][0] = 0.0

    for i in range(1, n + 1):
        row = cost_matrix[i - 1]
        for j in range(1, m + 1):
            cost = float(row[j - 1])
            d_diag = dp[i - 1][j - 1]
            d_up = dp[i - 1][j]
            d_left = dp[i][j - 1]
            if d_diag <= d_up and d_diag <= d_left:
                dp[i][j] = cost + d_diag
                back[i][j] = (i - 1, j - 1)
            elif d_left <= d_up:
                dp[i][j] = cost + d_left
                back[i][j] = (i, j - 1)
            else:
                dp[i][j] = cost + d_up
                back[i][j] = (i - 1, j)

    path: list[tuple[int, int]] = []
    ci, cj = n, m
    while ci > 0 and cj > 0:
        path.append((ci - 1, cj - 1))
        ci, cj = back[ci][cj]
    path.reverse()
    return path


def _row_zscore_costs(weights: list[list[float]]) -> list[list[float]]:
    cost_matrix: list[list[float]] = []
    for row in weights:
        if not row:
            cost_matrix.append([])
            continue
        vals = [max(0.0, float(v)) for v in row]
        row_sum = sum(vals)
        if row_sum > 1e-12:
            probs = [v / row_sum for v in vals]
        else:
            probs = [1.0 / len(vals)] * len(vals)
        mean = sum(probs) / len(probs)
        var = sum((p - mean) ** 2 for p in probs) / len(probs)
        std = math.sqrt(var)
        if std > 1e-9:
            normed = [(p - mean) / std for p in probs]
        else:
            normed = [0.0 for _ in probs]
        cost_matrix.append([-x for x in normed])
    return cost_matrix


def align_span_words(
    token_texts: list[str],
    frame_weights: list[list[float]],
    *,
    frame_ms: float = 20.0,
    offset_ms: int = 0,
    max_end_ms: int | None = None,
    kernel_size: int = 5,
    token_probs: list[float] | None = None,
) -> list[dict[str, Any]]:
    """Align token sequence to audio frames from cross-attention weights via monotonic DTW."""
    n = len(token_texts)
    if n == 0 or not frame_weights or len(frame_weights) != n:
        return []
    m = len(frame_weights[0])
    if m == 0:
        return []

    smoothed = median_smooth_attention(frame_weights, kernel_size=kernel_size)
    cost_matrix = _row_zscore_costs(smoothed)
    path = trace_alignment_path(cost_matrix)
    if not path:
        return []

    frames_by_token: list[list[int]] = [[] for _ in range(n)]
    for tok_idx, frame_idx in path:
        frames_by_token[tok_idx].append(frame_idx)

    words: list[dict[str, Any]] = []
    cursor = offset_ms
    for idx, text in enumerate(token_texts):
        assigned = frames_by_token[idx]
        if assigned:
            f_start = assigned[0]
            f_end = assigned[-1] + 1
            raw_s = offset_ms + round(f_start * frame_ms)
            raw_e = offset_ms + round(f_end * frame_ms)
        else:
            raw_s = cursor
            raw_e = cursor
        start_ms = max(cursor, raw_s)
        end_ms = max(start_ms, raw_e)
        if max_end_ms is not None:
            start_ms = min(start_ms, max_end_ms)
            end_ms = min(max_end_ms, max(start_ms, end_ms))
        cursor = end_ms
        conf = float(token_probs[idx]) if token_probs and idx < len(token_probs) else None
        words.append(
            {
                "text": text,
                "start_ms": start_ms,
                "end_ms": end_ms,
                "confidence": conf,
            }
        )
    return words


def is_degenerate_alignment(words: list[Word], seg_start_ms: int, seg_end_ms: int) -> bool:
    """Detect collapsed or zero-duration word alignments that warrant teacher-force or fallback."""
    if not words:
        return True
    seg_dur = max(0, seg_end_ms - seg_start_ms)
    span_start = min(w.start_ms for w in words)
    span_end = max(w.end_ms for w in words)
    if seg_dur >= 400 and (span_end - span_start) < 80:
        return True
    if len(words) >= 3:
        zero_count = sum(1 for w in words if w.end_ms <= w.start_ms)
        if zero_count / len(words) > 0.8:
            return True
    return False
