from __future__ import annotations

import itertools
from typing import Any

import regex as rex

from ..schema.ir import TranscriptIR, split_graphemes
from ..schema.response import EXIT_USAGE, SubhueError

LINE_LIMITS = {
    "landscape": 18.0,
    "portrait": 12.0,
    "square": 15.0,
}

NO_LINE_START = set("、。，．！？：；」』）】〉》…‥・，.!?:;)]},%％")
NO_LINE_END = set("（「『【〈《([{“‘")
_CJK_RE = rex.compile(r"[\p{Han}\p{Hiragana}\p{Katakana}\u3000-\u303f\uff00-\uffef]")
_KATAKANA_RE = rex.compile(r"[\p{Katakana}ー]")
_SPACE_RE = rex.compile(r"^\s$")
_LATIN_RE = rex.compile(r"^[A-Za-z0-9]$")


def char_width(grapheme: str) -> float:
    if _SPACE_RE.match(grapheme):
        return 0.35
    if _CJK_RE.match(grapheme):
        return 1.0
    return 0.55


def _is_word_char(grapheme: str) -> bool:
    return bool(_LATIN_RE.match(grapheme))


def _is_katakana_char(grapheme: str) -> bool:
    return bool(_KATAKANA_RE.fullmatch(grapheme))


def _avoid_mid_word_break(graphemes: list[str], line_start: int, brk: int) -> int:
    for predicate in (_is_word_char, _is_katakana_char):
        if brk > line_start + 1 and predicate(graphemes[brk - 1]) and predicate(graphemes[brk]):
            back = brk
            while back > line_start + 1 and predicate(graphemes[back - 1]):
                back -= 1
            if back > line_start and not (predicate(graphemes[back - 1]) and predicate(graphemes[back])):
                return back
    return brk


def compute_breaks(text: str, max_units: float) -> list[int]:
    graphemes = split_graphemes(text)
    n = len(graphemes)
    if n <= 1:
        return []
    if sum(char_width(g) for g in graphemes) <= max_units:
        return []
    boundaries: list[int] = []
    line_start = 0
    width = 0.0
    last_break_ok: int | None = None
    for idx, g in enumerate(graphemes):
        w = char_width(g)
        if width + w > max_units and idx > line_start:
            brk = last_break_ok if last_break_ok is not None and last_break_ok > line_start else idx
            if brk <= line_start:
                brk = idx
            if brk < n and graphemes[brk] in NO_LINE_START and brk + 1 < n:
                brk += 1
            while brk > line_start + 1 and graphemes[brk - 1] in NO_LINE_END:
                brk -= 1
            brk = _avoid_mid_word_break(graphemes, line_start, brk)
            if brk >= n:
                break
            boundaries.append(brk)
            line_start = brk
            width = sum(char_width(x) for x in graphemes[line_start : idx + 1])
            last_break_ok = None
            continue
        width += w
        if idx + 1 < n:
            nxt = graphemes[idx + 1]
            if _SPACE_RE.match(g) or _SPACE_RE.match(nxt) or nxt not in NO_LINE_START and g not in NO_LINE_END and (
                _CJK_RE.match(g) or _CJK_RE.match(nxt)
            ):
                last_break_ok = idx + 1
    if boundaries:
        last_line = n - boundaries[-1]
        if last_line == 1 and boundaries[-1] - (boundaries[-2] if len(boundaries) > 1 else 0) >= 3:
            boundaries[-1] -= 1
    return boundaries


def layout_text(text: str, aspect_profile: str, *, max_units: float | None = None) -> list[int]:
    limit = max_units if max_units is not None else LINE_LIMITS.get(aspect_profile, 18.0)
    return compute_breaks(text, limit)


def format_layout(
    ir: TranscriptIR,
    *,
    aspect_profile: str | None = None,
    max_units: float | None = None,
    min_duration_ms: int = 600,
    flicker_gap_ms: int = 200,
    max_units_override: dict[str, float] | None = None,
) -> dict[str, Any]:
    profile = aspect_profile or ir.media.aspect_profile
    if profile not in LINE_LIMITS:
        raise SubhueError("BAD_ASPECT", f"unknown aspect profile: {profile}", exit_code=EXIT_USAGE)
    orig_limit = max_units if max_units is not None else (max_units_override or {}).get("orig")
    tr_limit = max_units if max_units is not None else (max_units_override or {}).get("translation")
    total_breaks = 0
    for seg in ir.segments:
        before_text = seg.text
        before_translations = dict(seg.translations)
        orig_breaks = layout_text(seg.text, profile, max_units=orig_limit)
        seg.layout.orig_breaks = orig_breaks
        tr_breaks: dict[str, list[int]] = {}
        for lang, text in seg.translations.items():
            tr_breaks[lang] = layout_text(text, profile, max_units=tr_limit)
        seg.layout.tr_breaks = tr_breaks
        if seg.text != before_text or seg.translations != before_translations:
            raise SubhueError("LAYOUT_MUTATED_TEXT", "format-layout must not modify text")
        total_breaks += len(orig_breaks) + sum(len(v) for v in tr_breaks.values())
    by_track: dict[int, list] = {}
    for seg in ir.segments:
        by_track.setdefault(seg.track, []).append(seg)
    absorbed = 0
    padded = 0
    media_limit = ir.media.duration_ms + 500
    for segs in by_track.values():
        segs.sort(key=lambda s: (s.start_ms, s.end_ms))
        for prev, cur in itertools.pairwise(segs):
            gap = cur.start_ms - prev.end_ms
            if 0 < gap < flicker_gap_ms:
                prev.end_ms = cur.start_ms
                absorbed += 1
        for idx, seg in enumerate(segs):
            next_start = segs[idx + 1].start_ms if idx + 1 < len(segs) else media_limit
            if seg.end_ms - seg.start_ms < min_duration_ms:
                target_end = min(seg.start_ms + min_duration_ms, next_start, media_limit)
                if target_end > seg.end_ms:
                    seg.end_ms = target_end
                    padded += 1
    return {
        "aspect_profile": profile,
        "line_limits": {"orig": orig_limit or LINE_LIMITS[profile], "translation": tr_limit or LINE_LIMITS[profile]},
        "breaks": total_breaks,
        "absorbed_gaps": absorbed,
        "padded_min_duration": padded,
    }
