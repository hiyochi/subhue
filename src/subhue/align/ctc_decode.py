from __future__ import annotations

from collections.abc import Sequence

_NEG_INF = float("-inf")


def forced_align_ctc(
    token_ids: Sequence[int],
    frame_scores: Sequence[Sequence[float]],
    *,
    blank: int = 0,
) -> list[tuple[int, int]]:
    token_list = list(token_ids)
    if not token_list:
        return []
    total_frames = len(frame_scores)
    if total_frames == 0:
        return [(0, 0) for _ in token_list]
    extended = [blank]
    for token in token_list:
        extended.append(token)
        extended.append(blank)
    states = len(extended)
    prev = [_NEG_INF] * states
    back = [[-1] * states for _ in range(total_frames)]
    prev[0] = frame_scores[0][extended[0]]
    if states > 1:
        prev[1] = frame_scores[0][extended[1]]
    for t in range(1, total_frames):
        row = frame_scores[t]
        cur = [_NEG_INF] * states
        for s in range(states):
            best = prev[s]
            source = s
            if s >= 1 and prev[s - 1] > best:
                best = prev[s - 1]
                source = s - 1
            if s >= 2 and extended[s] != blank and extended[s] != extended[s - 2] and prev[s - 2] > best:
                best = prev[s - 2]
                source = s - 2
            if best == _NEG_INF:
                continue
            cur[s] = best + row[extended[s]]
            back[t][s] = source
        prev = cur
    end_state = states - 1
    if states >= 2 and prev[states - 2] > prev[states - 1]:
        end_state = states - 2
    if prev[end_state] == _NEG_INF:
        raise ValueError("no valid CTC alignment path")
    path = [0] * total_frames
    state = end_state
    for t in range(total_frames - 1, -1, -1):
        path[t] = state
        if t > 0:
            state = back[t][state]
            state = max(state, 0)
    first_last: dict[int, list[int]] = {}
    for t, st in enumerate(path):
        if st % 2 == 1:
            slot = first_last.get(st)
            if slot is None:
                first_last[st] = [t, t]
            else:
                slot[1] = t
    spans: list[tuple[int, int]] = []
    for k in range(len(token_list)):
        bounds = first_last.get(2 * k + 1)
        if bounds is not None:
            spans.append((bounds[0], bounds[1] + 1))
        else:
            anchor = spans[-1][1] if spans else 0
            spans.append((anchor, anchor))
    return spans


def spans_from_frame_labels(
    frame_labels: Sequence[int],
    token_ids: Sequence[int],
    *,
    blank: int = 0,
) -> list[tuple[int, int] | None]:
    segments: list[tuple[int, int, int]] = []
    current: tuple[int, int, int] | None = None
    for idx, value in enumerate(frame_labels):
        if value == blank:
            if current is not None:
                segments.append(current)
                current = None
            continue
        if current is not None and current[0] == value:
            current = (value, current[1], idx + 1)
        else:
            if current is not None:
                segments.append(current)
            current = (value, idx, idx + 1)
    if current is not None:
        segments.append(current)
    spans: list[tuple[int, int] | None] = []
    pointer = 0
    for token in token_ids:
        found: tuple[int, int] | None = None
        while pointer < len(segments):
            value, start, end = segments[pointer]
            pointer += 1
            if value == token:
                found = (start, end)
                break
        spans.append(found)
    return spans
