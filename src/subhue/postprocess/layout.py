from __future__ import annotations

import itertools
from typing import Any

import regex as rex

from ..schema.ir import TranscriptIR, split_graphemes
from ..schema.response import EXIT_USAGE, SubhueError

LINE_LIMITS = {
    "landscape": 24.0,
    "portrait": 12.0,
    "square": 15.0,
}

SPEECH_MAX_UNITS = {
    "landscape": 30.0,
    "portrait": 16.0,
    "square": 20.0,
}

_BASE_ASPECT_RATIOS = {
    "landscape": 16.0 / 9.0,
    "portrait": 9.0 / 16.0,
    "square": 1.0,
}

_LIMIT_CLAMPS = {
    "landscape": (14.0, 36.0),
    "portrait": (8.0, 18.0),
    "square": (10.0, 24.0),
}


def _round_half(value: float) -> float:
    return round(value * 2.0) / 2.0


def compute_dynamic_line_limits(
    ir: TranscriptIR,
    *,
    aspect_profile: str,
    fx_plan: Any | None = None,
) -> tuple[float, float, str] | None:
    """Compute (orig_limit, tr_limit, source) from pixel budget or true aspect ratio.

    Returns None when standard defaults (LINE_LIMITS[aspect_profile]) should be used.
    """
    w = float(ir.media.display_width or 0)
    h = float(ir.media.display_height or 0)
    if w <= 0 or h <= 0:
        return None
    lo, hi = _LIMIT_CLAMPS.get(aspect_profile, (10.0, 32.0))

    if fx_plan is not None:
        sz = getattr(fx_plan, "safe_zones", None)
        orig_s = getattr(fx_plan, "orig_style", None)
        tr_s = getattr(fx_plan, "translation_style", None)
        left = float(getattr(sz, "left", 0) or 0)
        right = float(getattr(sz, "right", 0) or 0)
        margin_h = float(getattr(orig_s, "margin_h", 0) or 0)
        avail_w = max(120.0, w - max(left + right, 2.0 * margin_h))
        orig_size = max(12.0, float(getattr(orig_s, "font_size", 48) or 48))
        orig_spacing = max(0.0, float(getattr(orig_s, "spacing", 0.0) or 0.0))
        tr_size = max(12.0, float(getattr(tr_s, "font_size", orig_size) or orig_size))
        tr_spacing = max(0.0, float(getattr(tr_s, "spacing", 0.0) or 0.0))
        orig_units = max(lo, min(hi, _round_half(avail_w / (orig_size * 1.02 + orig_spacing))))
        tr_units = max(lo, min(hi, _round_half(avail_w / (tr_size * 1.02 + tr_spacing))))
        return orig_units, tr_units, "fx_plan"

    base_ar = _BASE_ASPECT_RATIOS.get(aspect_profile)
    if not base_ar:
        return None
    ratio = (w / h) / base_ar
    if abs(ratio - 1.0) < 0.12:
        return None
    base_limit = LINE_LIMITS.get(aspect_profile, 24.0)
    scaled = max(lo, min(hi, _round_half(base_limit * ratio)))
    return scaled, scaled, "aspect_ratio"


SENTENCE_BREAK = set("。！？!?；;.")
NO_LINE_START = set("、。，．！？：；」』）】〉》…‥・.!?:;)]},%％")
NO_LINE_END = set("（「『【〈《([{“‘")
_CJK_RE = rex.compile(r"[\p{Han}\p{Hiragana}\p{Katakana}\p{Hangul}\u3000-\u303f\uff01-\uff60\uffe0-\uffef]")
_KATAKANA_RE = rex.compile(r"[\p{Katakana}ー]")
_SPACE_RE = rex.compile(r"^\s$")
_LATIN_RE = rex.compile(r"^[\p{Latin}0-9']$")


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


def _skip_leading_spaces(graphemes: list[str], brk: int) -> int:
    n = len(graphemes)
    while brk < n and _SPACE_RE.match(graphemes[brk]):
        brk += 1
    return brk


def _is_orphan_tail(tail: list[str]) -> bool:
    stripped = [g for g in tail if not _SPACE_RE.match(g)]
    if not stripped:
        return False
    if len(stripped) == 1:
        return True
    has_space = any(_SPACE_RE.match(g) for g in tail)
    if not has_space and len(stripped) <= 2 and all(_CJK_RE.match(g) or g in NO_LINE_START for g in stripped):
        return True
    return bool(not has_space and any(_LATIN_RE.match(g) for g in stripped))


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
            brk = _skip_leading_spaces(graphemes, brk)
            while brk < n and graphemes[brk] in NO_LINE_START:
                brk += 1
            brk = _skip_leading_spaces(graphemes, brk)
            while brk > line_start + 1 and graphemes[brk - 1] in NO_LINE_END:
                brk -= 1
            brk = _avoid_mid_word_break(graphemes, line_start, brk)
            brk = _skip_leading_spaces(graphemes, brk)
            if brk <= line_start:
                brk = _skip_leading_spaces(graphemes, idx)
            if brk >= n:
                break
            boundaries.append(brk)
            line_start = brk
            if idx + 1 <= line_start:
                width = 0.0
            else:
                width = sum(char_width(x) for x in graphemes[line_start : idx + 1])
            last_break_ok = None
            continue
        width += w
        if idx + 1 < n:
            nxt = graphemes[idx + 1]
            if _SPACE_RE.match(g):
                last_break_ok = _skip_leading_spaces(graphemes, idx + 1)
            elif (
                not _SPACE_RE.match(nxt)
                and nxt not in NO_LINE_START
                and g not in NO_LINE_END
                and (_CJK_RE.match(g) or _CJK_RE.match(nxt))
            ):
                last_break_ok = idx + 1
    if boundaries:
        prev_start = boundaries[-2] if len(boundaries) > 1 else 0
        tail = graphemes[boundaries[-1] :]
        if _is_orphan_tail(tail) and boundaries[-1] - prev_start >= 3:
            # Try pulling the previous word onto the last line to avoid single-word/char widows.
            cand = boundaries[-1] - 1
            while cand > prev_start and _SPACE_RE.match(graphemes[cand - 1]):
                cand -= 1
            cand -= 1
            while cand > prev_start and not _SPACE_RE.match(graphemes[cand - 1]) and _is_word_char(graphemes[cand - 1]):
                cand -= 1
            cand = _skip_leading_spaces(graphemes, cand)
            tail_w = sum(char_width(x) for x in graphemes[cand:])
            if (
                prev_start < cand < boundaries[-1]
                and tail_w <= max_units
                and graphemes[cand - 1] not in NO_LINE_END
                and graphemes[cand] not in NO_LINE_START
            ):
                boundaries[-1] = cand
            elif len(tail) == 1:
                fallback_cand = boundaries[-1] - 1
                fallback_cand = _avoid_mid_word_break(graphemes, prev_start, fallback_cand)
                fallback_cand = _skip_leading_spaces(graphemes, fallback_cand)
                if (
                    fallback_cand > prev_start
                    and fallback_cand < n
                    and graphemes[fallback_cand - 1] not in NO_LINE_END
                    and graphemes[fallback_cand] not in NO_LINE_START
                ):
                    boundaries[-1] = fallback_cand
    return boundaries


def layout_text(text: str, aspect_profile: str, *, max_units: float | None = None) -> list[int]:
    limit = max_units if max_units is not None else LINE_LIMITS.get(aspect_profile, 18.0)
    return compute_breaks(text, limit)


_NO_END_WORDS = frozenset(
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
        "of",
        "to",
        "in",
        "on",
        "at",
        "by",
        "for",
        "with",
        "from",
        "is",
        "was",
        "are",
        "were",
    }
)
_NO_ORPHAN_START_WORDS = frozenset({"it", "a", "an", "to", "of"})
_TITLE_OPEN_CLOSE = (("《", "》"), ("「", "」"), ("『", "』"), ("（", "）"))


def _inside_bracket_span(graphemes: list[str], idx: int) -> bool:
    """Return True when breaking at idx would split inside a matched title/quote bracket pair."""
    for op, cl in _TITLE_OPEN_CLOSE:
        depth = 0
        for g in graphemes[:idx]:
            if g == op:
                depth += 1
            elif g == cl and depth > 0:
                depth -= 1
        if depth > 0:
            return True
    return False


def _prev_word_token(graphemes: list[str], idx: int) -> str:
    end = idx
    while end > 0 and _SPACE_RE.match(graphemes[end - 1]):
        end -= 1
    start = end
    while start > 0 and _is_word_char(graphemes[start - 1]):
        start -= 1
    return "".join(graphemes[start:end]).lower()


def _next_word_token(graphemes: list[str], idx: int) -> str:
    start = _skip_leading_spaces(graphemes, idx)
    end = start
    while end < len(graphemes) and _is_word_char(graphemes[end]):
        end += 1
    return "".join(graphemes[start:end]).lower()


def _balanced_two_line_break(text: str, max_units: float) -> list[int] | None:
    graphemes = split_graphemes(text)
    n = len(graphemes)
    if n < 2:
        return None
    widths = [char_width(g) for g in graphemes]
    total = sum(widths)
    if total <= max_units or total > max_units * 2.0:
        return None
    prefix: list[float] = [0.0]
    for w in widths:
        prefix.append(prefix[-1] + w)
    mid = total / 2.0
    best_idx: int | None = None
    best_score: tuple[float, float] | None = None
    for idx in range(1, n):
        left_w = prefix[idx]
        right_w = total - left_w
        if left_w > max_units or right_w > max_units:
            continue
        prev_g = graphemes[idx - 1]
        cur_g = graphemes[idx]
        if cur_g in NO_LINE_START or prev_g in NO_LINE_END:
            continue
        if prev_g in "—–" and cur_g == prev_g:
            continue
        if _is_word_char(prev_g) and _is_word_char(cur_g):
            continue
        if _is_katakana_char(prev_g) and _is_katakana_char(cur_g):
            continue
        # Strongly prefer sentence-ending punctuation, then comma/dash/pause, then space, then closest to midpoint.
        prev_punct = prev_g
        if _SPACE_RE.match(prev_g):
            back = idx - 2
            while back >= 0 and _SPACE_RE.match(graphemes[back]):
                back -= 1
            prev_punct = graphemes[back] if back >= 0 else ""
        if prev_punct in SENTENCE_BREAK:
            tier = 0.0
        elif prev_punct in "、，,：:—–":
            tier = 1.0
        elif _SPACE_RE.match(prev_g):
            tier = 2.0
        elif _SPACE_RE.match(cur_g):
            continue
        else:
            tier = 3.0
        if _inside_bracket_span(graphemes, idx):
            tier += 3.0
        if tier >= 2.0:
            prev_tok = _prev_word_token(graphemes, idx)
            next_tok = _next_word_token(graphemes, idx)
            if prev_tok in _NO_END_WORDS:
                tier += 1.5
            if next_tok in _NO_ORPHAN_START_WORDS:
                tier += 1.0
        tail_penalty = 0.0 if not _is_orphan_tail(graphemes[idx:]) else 2.0
        cand = (tier + tail_penalty, abs(left_w - mid))
        if best_score is None or cand < best_score:
            best_score = cand
            best_idx = idx
    if best_idx is not None:
        best_idx = _skip_leading_spaces(graphemes, best_idx)
        if best_idx >= n:
            return None
    return [best_idx] if best_idx is not None else None


def _layout_for_segment(
    text: str,
    profile: str,
    *,
    kind: str,
    explicit_limit: float | None,
    dynamic_limit: float | None = None,
    dynamic_speech_cap: float | None = None,
) -> tuple[list[int], bool]:
    base_limit = (
        explicit_limit
        if explicit_limit is not None
        else (dynamic_limit if dynamic_limit is not None else LINE_LIMITS.get(profile, 18.0))
    )
    breaks = compute_breaks(text, base_limit)
    if len(breaks) == 1:
        two_line = _balanced_two_line_break(text, base_limit)
        if two_line is not None:
            return two_line, False
    if explicit_limit is None and kind == "speech" and len(breaks) >= 2:
        speech_cap = dynamic_speech_cap if dynamic_speech_cap is not None else SPEECH_MAX_UNITS.get(profile, base_limit)
        if speech_cap > base_limit:
            two_line = _balanced_two_line_break(text, speech_cap)
            if two_line is not None:
                return two_line, True
            relaxed = compute_breaks(text, speech_cap)
            if len(relaxed) < len(breaks):
                return relaxed, True
    return breaks, False


def format_layout(
    ir: TranscriptIR,
    *,
    aspect_profile: str | None = None,
    max_units: float | None = None,
    orig_max_units: float | None = None,
    tr_max_units: float | None = None,
    min_duration_ms: int = 600,
    flicker_gap_ms: int = 200,
    max_units_override: dict[str, float] | None = None,
    fx_plan: Any | None = None,
) -> dict[str, Any]:
    profile = aspect_profile or ir.media.aspect_profile
    if profile not in LINE_LIMITS:
        raise SubhueError("BAD_ASPECT", f"unknown aspect profile: {profile}", exit_code=EXIT_USAGE)
    if max_units is not None and max_units <= 0:
        raise SubhueError("BAD_MAX_UNITS", "--max-units must be positive", exit_code=EXIT_USAGE)
    orig_limit = (
        orig_max_units
        if orig_max_units is not None
        else (max_units if max_units is not None else (max_units_override or {}).get("orig"))
    )
    tr_limit = (
        tr_max_units
        if tr_max_units is not None
        else (max_units if max_units is not None else (max_units_override or {}).get("translation"))
    )
    if orig_limit is not None and orig_limit <= 0:
        raise SubhueError("BAD_MAX_UNITS", "layout orig max_units must be positive", exit_code=EXIT_USAGE)
    if tr_limit is not None and tr_limit <= 0:
        raise SubhueError("BAD_MAX_UNITS", "layout translation max_units must be positive", exit_code=EXIT_USAGE)
    dyn = (
        compute_dynamic_line_limits(ir, aspect_profile=profile, fx_plan=fx_plan)
        if (orig_limit is None or tr_limit is None)
        else None
    )
    dyn_orig, dyn_tr, dyn_source = dyn if dyn is not None else (None, None, "default")
    if orig_limit is not None and tr_limit is not None:
        limit_source = (
            "cli" if (orig_max_units is not None or tr_max_units is not None or max_units is not None) else "config"
        )
    elif dyn is not None:
        limit_source = dyn_source
    else:
        limit_source = "default"
    # For fx_plan pixel budgets, never relax speech lines past the computed safe-zone limit.
    # For aspect-ratio scaling, scale SPEECH_MAX_UNITS proportionally.
    speech_cap_orig: float | None = None
    speech_cap_tr: float | None = None
    if dyn_source == "fx_plan":
        speech_cap_orig = dyn_orig
        speech_cap_tr = dyn_tr
    elif dyn_source == "aspect_ratio" and dyn_orig is not None:
        ratio = dyn_orig / LINE_LIMITS[profile]
        speech_cap_orig = _round_half(SPEECH_MAX_UNITS[profile] * ratio)
        speech_cap_tr = speech_cap_orig
    total_breaks = 0
    relaxed_speech_lines = 0
    for seg in ir.segments:
        before_text = seg.text
        before_translations = dict(seg.translations)
        orig_breaks, relaxed_orig = _layout_for_segment(
            seg.text,
            profile,
            kind=seg.kind,
            explicit_limit=orig_limit,
            dynamic_limit=dyn_orig,
            dynamic_speech_cap=speech_cap_orig,
        )
        if relaxed_orig:
            relaxed_speech_lines += 1
        seg.layout.orig_breaks = orig_breaks
        tr_breaks: dict[str, list[int]] = {}
        for lang, text in seg.translations.items():
            tb, relaxed_tr = _layout_for_segment(
                text,
                profile,
                kind=seg.kind,
                explicit_limit=tr_limit,
                dynamic_limit=dyn_tr,
                dynamic_speech_cap=speech_cap_tr,
            )
            if relaxed_tr:
                relaxed_speech_lines += 1
            tr_breaks[lang] = tb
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
                max_cue_ms = 6000 if prev.kind == "singing" else 7000
                cur_dur = prev.end_ms - prev.start_ms
                new_dur = cur.start_ms - prev.start_ms
                # Avoid absorbing a micro-gap when doing so would push the cue over the long-cue lint limit.
                if cur_dur <= max_cue_ms and new_dur > max_cue_ms:
                    continue
                prev.end_ms = cur.start_ms
                absorbed += 1
        for idx, seg in enumerate(segs):
            next_start = segs[idx + 1].start_ms if idx + 1 < len(segs) else media_limit
            if seg.end_ms - seg.start_ms < min_duration_ms:
                target_end = min(seg.start_ms + min_duration_ms, next_start, media_limit)
                if target_end > seg.end_ms:
                    seg.end_ms = target_end
                    padded += 1
    eff_orig = orig_limit if orig_limit is not None else (dyn_orig if dyn_orig is not None else LINE_LIMITS[profile])
    eff_tr = tr_limit if tr_limit is not None else (dyn_tr if dyn_tr is not None else LINE_LIMITS[profile])
    eff_speech: float | None = None
    if orig_limit is None and tr_limit is None:
        eff_speech = speech_cap_orig if speech_cap_orig is not None else SPEECH_MAX_UNITS[profile]
    return {
        "aspect_profile": profile,
        "limit_source": limit_source,
        "line_limits": {
            "orig": eff_orig,
            "translation": eff_tr,
        },
        "speech_max_units": eff_speech,
        "relaxed_speech_lines": relaxed_speech_lines,
        "breaks": total_breaks,
        "absorbed_gaps": absorbed,
        "padded_min_duration": padded,
    }


def apply_cps_relief(
    ir: TranscriptIR,
    *,
    target_language: str | None = None,
    max_cps_speech: float | None = None,
    max_cps_singing: float = 16.0,
    max_extend_ms: int = 1200,
    min_gap_ms: int = 40,
    strip_trailing_punct: bool = True,
    replace_inner_cjk_punct: bool = True,
) -> dict[str, Any]:
    """Extend cue end_ms into trailing silence to lower rendered CPS without altering text."""
    from ..export.ass_renderer import _clean_render_text
    from ..schema.ir import grapheme_len
    from .linter import _default_speech_cps, _is_cjk_speech

    if max_extend_ms <= 0 or not ir.segments:
        return {"extended_segments": 0, "total_extended_ms": 0, "extended_seg_ids": []}

    by_track: dict[int, list] = {}
    for seg in ir.segments:
        by_track.setdefault(seg.track, []).append(seg)

    media_dur = int(ir.media.duration_ms or 0)
    extended_ids: list[str] = []
    total_added_ms = 0

    for segs in by_track.values():
        segs.sort(key=lambda s: (s.start_ms, s.end_ms, s.id))
        for idx, seg in enumerate(segs):
            dur = seg.end_ms - seg.start_ms
            if dur <= 0 or not seg.text.strip():
                continue
            cand_lang = target_language
            tr_text: str | None = None
            if cand_lang and seg.translations.get(cand_lang, "").strip():
                tr_text = seg.translations[cand_lang]
            elif not cand_lang:
                for lg, val in seg.translations.items():
                    if val and val.strip():
                        cand_lang = lg
                        tr_text = val
                        break
            if tr_text is not None:
                is_cjk = _is_cjk_speech(tr_text, cand_lang)
                rendered = _clean_render_text(
                    tr_text,
                    is_cjk_target=is_cjk,
                    strip_trailing=strip_trailing_punct,
                    replace_inner_cjk=replace_inner_cjk_punct,
                )
                chars = grapheme_len(rendered)
                limit = (
                    max_cps_singing
                    if seg.kind == "singing"
                    else (max_cps_speech if max_cps_speech is not None else _default_speech_cps(tr_text, cand_lang))
                )
            else:
                chars = grapheme_len(seg.text)
                limit = (
                    max_cps_singing
                    if seg.kind == "singing"
                    else (
                        max_cps_speech
                        if max_cps_speech is not None
                        else _default_speech_cps(seg.text, seg.language or ir.source.primary_language)
                    )
                )
            if chars <= 0 or limit <= 0:
                continue
            cur_cps = chars / (dur / 1000.0)
            if cur_cps <= limit:
                continue
            needed_dur_ms = int((chars / limit) * 1000.0 + 0.999)
            max_cue_ms = 6000 if seg.kind == "singing" else 7000
            if dur >= max_cue_ms:
                continue
            desired_end = seg.start_ms + min(needed_dur_ms, max_cue_ms)
            hard_cap = seg.end_ms + max_extend_ms
            if idx + 1 < len(segs):
                hard_cap = min(hard_cap, segs[idx + 1].start_ms - max(0, min_gap_ms))
            if media_dur > 0:
                hard_cap = min(hard_cap, media_dur)
            new_end = min(desired_end, hard_cap)
            if new_end > seg.end_ms:
                added = new_end - seg.end_ms
                seg.end_ms = new_end
                extended_ids.append(seg.id)
                total_added_ms += added

    return {
        "extended_segments": len(extended_ids),
        "total_extended_ms": total_added_ms,
        "extended_seg_ids": extended_ids[:50],
    }
