"""ASS/SSA document parser and override brace helpers."""

from __future__ import annotations

import re
from typing import Any

from ..media.burner import _ass_time_to_ms

_INLINE_FN_RE = re.compile(r"\\fn([^\\}]+)")
_INLINE_BOLD_RE = re.compile(r"\\b(\d+)")
_OVERRIDE_BLOCK_RE = re.compile(r"\{[^}]*\}")


def _check_brace_balance(text: str) -> tuple[bool, int]:
    depth = 0
    for ch in text:
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth < 0:
                return False, depth
    return depth == 0, depth


def parse_ass_document(ass_text: str) -> dict[str, Any]:
    """Parse [Script Info], [V4+ Styles], and [Events] from an ASS/SSA document."""
    play_res_x = 1920
    play_res_y = 1080
    styles: dict[str, dict[str, Any]] = {}
    style_fields: list[str] = []
    event_fields: list[str] = []
    events: list[dict[str, Any]] = []
    section = ""
    inline_fonts: list[dict[str, Any]] = []
    seen_inline: set[tuple[str, int]] = set()

    for line_no, raw_line in enumerate(ass_text.splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith("[") and line.endswith("]"):
            section = line[1:-1].strip().lower()
            continue
        if section == "script info":
            if line.lower().startswith("playresx:"):
                try:
                    play_res_x = int(line.split(":", 1)[1].strip())
                except ValueError:
                    pass
            elif line.lower().startswith("playresy:"):
                try:
                    play_res_y = int(line.split(":", 1)[1].strip())
                except ValueError:
                    pass
            continue
        if section in {"v4+ styles", "v4 styles"}:
            if line.lower().startswith("format:"):
                style_fields = [f.strip().lower() for f in line.split(":", 1)[1].split(",")]
            elif line.lower().startswith("style:"):
                raw_vals = line.split(":", 1)[1].split(",")
                if style_fields and len(raw_vals) >= len(style_fields):
                    row = {style_fields[i]: raw_vals[i].strip() for i in range(len(style_fields))}
                    name = row.get("name") or ""
                    if name:
                        try:
                            bold_raw = int(row.get("bold") or 0)
                        except ValueError:
                            bold_raw = 0
                        try:
                            italic_raw = int(row.get("italic") or 0)
                        except ValueError:
                            italic_raw = 0
                        try:
                            fontsize = float(row.get("fontsize") or 48.0)
                        except ValueError:
                            fontsize = 48.0
                        try:
                            margin_l = int(float(row.get("marginl") or 0))
                            margin_r = int(float(row.get("marginr") or 0))
                            margin_v = int(float(row.get("marginv") or 0))
                        except ValueError:
                            margin_l = margin_r = margin_v = 0
                        styles[name] = {
                            "name": name,
                            "fontname": row.get("fontname") or "",
                            "fontsize": fontsize,
                            "bold": bold_raw != 0,
                            "bold_raw": bold_raw,
                            "italic": italic_raw != 0,
                            "margin_l": margin_l,
                            "margin_r": margin_r,
                            "margin_v": margin_v,
                            "raw_line": raw_line,
                            "line_no": line_no,
                        }
            continue
        if section == "events":
            if line.lower().startswith("format:"):
                event_fields = [f.strip().lower() for f in line.split(":", 1)[1].split(",")]
            elif line.lower().startswith("dialogue:") or line.lower().startswith("comment:"):
                kind, _, rest = line.partition(":")
                is_comment = kind.strip().lower() == "comment"
                n_cols = len(event_fields) if event_fields else 10
                parts = rest.strip().split(",", n_cols - 1)
                if len(parts) < min(10, n_cols):
                    events.append(
                        {
                            "line_no": line_no,
                            "is_comment": is_comment,
                            "malformed": True,
                            "raw": raw_line,
                        }
                    )
                    continue
                if event_fields and len(parts) == len(event_fields):
                    row = {event_fields[i]: parts[i].strip() for i in range(len(event_fields))}
                else:
                    row = {
                        "layer": parts[0].strip(),
                        "start": parts[1].strip(),
                        "end": parts[2].strip(),
                        "style": parts[3].strip(),
                        "name": parts[4].strip(),
                        "text": parts[9] if len(parts) > 9 else "",
                    }
                try:
                    layer = int(row.get("layer") or 0)
                except ValueError:
                    layer = 0
                start_ms = _ass_time_to_ms(row.get("start") or "0:00:00.00")
                end_ms = _ass_time_to_ms(row.get("end") or "0:00:00.00")
                style_name = row.get("style") or "Default"
                raw_text = row.get("text") or ""
                plain = _OVERRIDE_BLOCK_RE.sub("", raw_text).replace("\\N", "\n").replace("\\n", "\n")
                events.append(
                    {
                        "line_no": line_no,
                        "is_comment": is_comment,
                        "malformed": False,
                        "layer": layer,
                        "start_ms": start_ms,
                        "end_ms": end_ms,
                        "style": style_name,
                        "name": row.get("name") or "",
                        "raw_text": raw_text,
                        "plain_text": plain,
                    }
                )
                if not is_comment:
                    cur_bold = 1 if (styles.get(style_name) or {}).get("bold") else 0
                    for block in _OVERRIDE_BLOCK_RE.findall(raw_text):
                        bm = _INLINE_BOLD_RE.search(block)
                        if bm:
                            cur_bold = 1 if int(bm.group(1)) != 0 else 0
                        for fn_m in _INLINE_FN_RE.finditer(block):
                            fn_name = fn_m.group(1).strip()
                            if fn_name and (fn_name, cur_bold) not in seen_inline:
                                seen_inline.add((fn_name, cur_bold))
                                inline_fonts.append({"fontname": fn_name, "bold": bool(cur_bold)})

    return {
        "play_res_x": play_res_x,
        "play_res_y": play_res_y,
        "styles": styles,
        "events": events,
        "inline_fonts": inline_fonts,
    }
