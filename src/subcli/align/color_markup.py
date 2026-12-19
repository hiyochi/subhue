from __future__ import annotations

import re
from typing import Any

from ..schema.ir import ColorSpan, grapheme_len, validate_hex_color

_TAG_RE = re.compile(r"\[color=([^\]]+)\]|\[/color\]")
_TIME_PREFIX_RE = re.compile(
    r"^\s*[\[(](\d{1,2}):(\d{2})(?:\.(\d{1,3}))?(?:\s*[-–~]\s*(\d{1,2}):(\d{2})(?:\.(\d{1,3}))?)?[\])]\s*"
)


def _parse_colors(raw: str) -> list[str]:
    colors = [c.strip() for c in raw.split(",") if c.strip()]
    if not colors:
        raise ValueError("empty color list")
    return [validate_hex_color(c) for c in colors]


def _append_span(spans: list[ColorSpan], start: int, end: int, colors: list[str]) -> None:
    if end <= start:
        return
    if spans and spans[-1].end_grapheme == start and spans[-1].colors == colors:
        spans[-1] = ColorSpan(
            start_grapheme=spans[-1].start_grapheme, end_grapheme=end, colors=colors
        )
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


def parse_reference(text: str, *, default_kind: str = "singing") -> list[dict[str, Any]]:
    lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    entries: list[dict[str, Any]] = []
    pending_translation: dict[str, Any] | None = None
    for raw in lines:
        line = raw.strip()
        if not line or line.startswith("//"):
            continue
        if line.startswith("#") and not line.startswith("#color"):
            continue
        start_ms = None
        end_ms = None
        time_match = _TIME_PREFIX_RE.match(line)
        if time_match:
            start_ms = _parse_time_value(
                time_match.group(1), time_match.group(2), time_match.group(3)
            )
            if time_match.group(4) is not None:
                end_ms = _parse_time_value(
                    time_match.group(4), time_match.group(5), time_match.group(6)
                )
            line = line[time_match.end() :]
        if (
            pending_translation is not None
            and pending_translation.get("translation") is None
            and (line.startswith(">>") or line.startswith("> "))
        ):
            tr_markup = line[2:].strip()
            plain, spans = parse_color_markup(tr_markup)
            pending_translation["translation"] = plain
            pending_translation["translation_color_spans"] = spans
            pending_translation = None
            continue
        if line.startswith(">") or line.startswith(">>"):
            continue
        translation_markup: str | None = None
        if line.startswith("tr:") or line.startswith("译文:"):
            line = line.split(":", 1)[1].strip()
            if entries and entries[-1].get("translation") is None:
                plain, spans = parse_color_markup(line)
                entries[-1]["translation"] = plain
                entries[-1]["translation_color_spans"] = spans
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
