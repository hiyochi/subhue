from __future__ import annotations

import re
from typing import Any, Literal

from ..schema.ir import ColorSpan, grapheme_len, validate_hex_color

RefFormat = Literal["inline", "interleaved", "monolingual"]
VALID_REF_FORMATS: tuple[RefFormat, ...] = ("inline", "interleaved", "monolingual")

_TAG_RE = re.compile(r"\[color=([^\]]+)\]|\[/color\]")
_TIME_PREFIX_RE = re.compile(
    r"^\s*[\[(](\d{1,2}):(\d{2})(?:\.(\d{1,3}))?(?:\s*[-–~]\s*(\d{1,2}):(\d{2})(?:\.(\d{1,3}))?)?[\])]\s*"
)
_KANA_OR_HANGUL_RE = re.compile(r"[\u3040-\u30ff\uac00-\ud7af]")
_HAN_RE = re.compile(r"[\u4e00-\u9fff]")


def _parse_colors(raw: str) -> list[str]:
    colors = [c.strip() for c in raw.split(",") if c.strip()]
    if not colors:
        raise ValueError("empty color list")
    return [validate_hex_color(c) for c in colors]


def _append_span(spans: list[ColorSpan], start: int, end: int, colors: list[str]) -> None:
    if end <= start:
        return
    if spans and spans[-1].end_grapheme == start and spans[-1].colors == colors:
        spans[-1] = ColorSpan(start_grapheme=spans[-1].start_grapheme, end_grapheme=end, colors=colors)
    else:
        spans.append(ColorSpan(start_grapheme=start, end_grapheme=end, colors=colors))


def parse_color_markup(text: str) -> tuple[str, list[ColorSpan]]:
    plain_parts: list[str] = []
    spans: list[ColorSpan] = []
    stack: list[tuple[int, list[str]]] = []
    cursor = 0
    grapheme_pos = 0
    for match in _TAG_RE.finditer(text):
        if match.start() > cursor:
            chunk = text[cursor : match.start()]
            plain_parts.append(chunk)
            grapheme_pos += grapheme_len(chunk)
        token = match.group(0)
        if token == "[/color]":
            if not stack:
                raise ValueError("unexpected [/color] without opening tag")
            start, colors = stack.pop()
            _append_span(spans, start, grapheme_pos, colors)
        else:
            if stack:
                raise ValueError("nested [color] tags are not supported")
            colors = _parse_colors(match.group(1))
            stack.append((grapheme_pos, colors))
        cursor = match.end()
    if stack:
        raise ValueError("unclosed [color] tag")
    if cursor < len(text):
        plain_parts.append(text[cursor:])
    plain = "".join(plain_parts)
    spans.sort(key=lambda s: s.start_grapheme)
    return plain, spans


def _parse_time_value(mm: str, ss: str, frac: str | None) -> int:
    ms = int(mm) * 60_000 + int(ss) * 1000
    if frac:
        ms += int(frac.ljust(3, "0"))
    return ms


def _iter_content_lines(text: str) -> list[tuple[int, str, int | None, int | None]]:
    out: list[tuple[int, str, int | None, int | None]] = []
    normalized = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    for line_no, raw in enumerate(normalized, start=1):
        line = raw.strip()
        if not line or line.startswith("//"):
            continue
        if line.startswith("#") and not line.startswith("#color"):
            continue
        start_ms = None
        end_ms = None
        time_match = _TIME_PREFIX_RE.match(line)
        if time_match:
            start_ms = _parse_time_value(time_match.group(1), time_match.group(2), time_match.group(3))
            if time_match.group(4) is not None:
                end_ms = _parse_time_value(time_match.group(4), time_match.group(5), time_match.group(6))
            line = line[time_match.end() :]
        if line:
            out.append((line_no, line, start_ms, end_ms))
    return out


def interleaved_hint(text: str) -> str | None:
    """Return a non-mutating hint when an inline file strongly looks interleaved."""
    content = _iter_content_lines(text)
    if len(content) < 4 or len(content) % 2 != 0:
        return None
    for _ln, line, _s, _e in content:
        if "||" in line or " | " in line or line.startswith((">>", "> ", "tr:", "译文:")):
            return None
    pair_count = len(content) // 2
    markup_asym = 0
    script_asym = 0
    for idx in range(0, len(content), 2):
        orig = content[idx][1]
        tr = content[idx + 1][1]
        orig_has_tag = "[color=" in orig
        tr_has_tag = "[color=" in tr
        if orig_has_tag and not tr_has_tag:
            markup_asym += 1
        orig_is_foreign = bool(_KANA_OR_HANGUL_RE.search(orig))
        tr_is_zh = bool(_HAN_RE.search(tr)) and not bool(_KANA_OR_HANGUL_RE.search(tr))
        if orig_is_foreign and tr_is_zh:
            script_asym += 1
    if markup_asym / pair_count >= 0.8 or script_asym / pair_count >= 0.8:
        return (
            f"reference has {len(content)} lines ({pair_count} pairs) that look like alternating "
            "original/translation lyrics; if so, re-run with --ref-format interleaved"
        )
    return None


def parse_reference(
    text: str,
    *,
    default_kind: str = "singing",
    ref_format: str = "inline",
) -> list[dict[str, Any]]:
    if ref_format not in VALID_REF_FORMATS:
        raise ValueError(f"unsupported ref_format {ref_format!r}; expected one of {', '.join(VALID_REF_FORMATS)}")
    content = _iter_content_lines(text)
    entries: list[dict[str, Any]] = []

    if ref_format == "monolingual":
        for _ln, line, start_ms, end_ms in content:
            plain, spans = parse_color_markup(line)
            if not plain.strip():
                continue
            entries.append(
                {
                    "ref_line_id": f"ref_{len(entries) + 1:03d}",
                    "text": plain,
                    "kind": default_kind,
                    "color_spans": [s.model_dump() for s in spans],
                    "translation": None,
                    "translation_color_spans": None,
                    "start_ms": start_ms,
                    "end_ms": end_ms,
                }
            )
        return entries

    if ref_format == "interleaved":
        if len(content) % 2 != 0:
            last_ln, last_line, _s, _e = content[-1]
            raise ValueError(
                f"interleaved ref_format requires an even number of content lines, "
                f"got {len(content)} (last line {last_ln}: {last_line!r})"
            )
        for idx in range(0, len(content), 2):
            orig_ln, orig_line, orig_start, orig_end = content[idx]
            _tr_ln, tr_line, tr_start, tr_end = content[idx + 1]
            plain, spans = parse_color_markup(orig_line)
            if not plain.strip():
                raise ValueError(f"empty original line at line {orig_ln} in interleaved reference")
            tplain, tspans = parse_color_markup(tr_line)
            entries.append(
                {
                    "ref_line_id": f"ref_{len(entries) + 1:03d}",
                    "text": plain,
                    "kind": default_kind,
                    "color_spans": [s.model_dump() for s in spans],
                    "translation": tplain if tplain.strip() else None,
                    "translation_color_spans": [s.model_dump() for s in tspans] if tspans else None,
                    "start_ms": orig_start if orig_start is not None else tr_start,
                    "end_ms": orig_end if orig_end is not None else tr_end,
                }
            )
        return entries

    pending_translation: dict[str, Any] | None = None
    for _ln, line, start_ms, end_ms in content:
        if (
            pending_translation is not None
            and pending_translation.get("translation") is None
            and (line.startswith((">>", "> ")))
        ):
            tr_markup = line[2:].strip()
            plain, spans = parse_color_markup(tr_markup)
            pending_translation["translation"] = plain
            pending_translation["translation_color_spans"] = [s.model_dump() for s in spans]
            pending_translation = None
            continue
        if line.startswith((">", ">>")):
            continue
        translation_markup: str | None = None
        if line.startswith(("tr:", "译文:")):
            line = line.split(":", 1)[1].strip()
            if entries and entries[-1].get("translation") is None:
                plain, spans = parse_color_markup(line)
                entries[-1]["translation"] = plain
                entries[-1]["translation_color_spans"] = [s.model_dump() for s in spans]
            continue
        if "||" in line:
            orig_part, _, trans_part = line.partition("||")
            line = orig_part.strip()
            translation_markup = trans_part.strip()
        elif " | " in line:
            orig_part, _, trans_part = line.partition(" | ")
            line = orig_part.strip()
            translation_markup = trans_part.strip()
        plain, spans = parse_color_markup(line)
        if not plain.strip():
            continue
        entry: dict[str, Any] = {
            "ref_line_id": f"ref_{len(entries) + 1:03d}",
            "text": plain,
            "kind": default_kind,
            "color_spans": [s.model_dump() for s in spans],
            "translation": None,
            "translation_color_spans": None,
            "start_ms": start_ms,
            "end_ms": end_ms,
        }
        if translation_markup:
            tplain, tspans = parse_color_markup(translation_markup)
            entry["translation"] = tplain
            entry["translation_color_spans"] = [s.model_dump() for s in tspans]
        entries.append(entry)
        pending_translation = entry
    return entries
