"""External ASS structural linting, FX budget checks, and override float slimming."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from ..schema.ir import Segment
from ..schema.response import SubhueError
from .ass_parse import _OVERRIDE_BLOCK_RE, _check_brace_balance, parse_ass_document

_FSC_RE = re.compile(r"\\fsc[xy](-?\d+(?:\.\d+)?)")
_BLUR_RE = re.compile(r"\\blur(\d+(?:\.\d+)?)")
_FLOAT_BLOAT_RE = re.compile(r"\d+\.\d{6,}")
_DRAW_RECT_RE = re.compile(r"m\s+0\s+0\s+l\s+(\d+)\s+0\s+\1\s+(\d+)\s+0\s+\2", re.IGNORECASE)


def slim_ass_floats(ass_text: str, *, decimals: int = 2) -> tuple[str, int]:
    """Round overly precise floats (4+ decimals) inside ASS override blocks {...} without touching dialogue text."""
    replacements = 0
    long_float_re = re.compile(r"(-?\d+\.\d{4,})")

    def _round_num(m: re.Match[str]) -> str:
        nonlocal replacements
        raw = m.group(1)
        val = float(raw)
        formatted = f"{val:.{decimals}f}".rstrip("0").rstrip(".")
        if formatted in {"", "-0"}:
            formatted = "0"
        if formatted != raw:
            replacements += 1
        return formatted

    def _rewrite_block(m: re.Match[str]) -> str:
        return long_float_re.sub(_round_num, m.group(0))

    out_lines: list[str] = []
    for line in ass_text.splitlines(keepends=True):
        if line.startswith("Dialogue:"):
            parts = line.split(",", 9)
            if len(parts) == 10:
                parts[9] = _OVERRIDE_BLOCK_RE.sub(_rewrite_block, parts[9])
                out_lines.append(",".join(parts))
                continue
        out_lines.append(line)
    return "".join(out_lines), replacements


def _estimate_plain_text_width(text: str, fontsize: float) -> float:
    width = 0.0
    for ch in text:
        if ch == "\n":
            continue
        code = ord(ch)
        if code >= 0x2E80:
            width += fontsize * 1.0
        elif ch.isspace():
            width += fontsize * 0.3
        else:
            width += fontsize * 0.56
    return width


def lint_ass_file(
    ass_path: Path,
    *,
    audio_path: Path | None = None,
    energy_qa: bool = False,
    include_timeline: bool = False,
    min_duration_ms: int = 120,
    max_duration_ms: int = 15_000,
) -> dict[str, Any]:
    """Validate structure, braces, style references, timing, and estimated width of any external ASS file."""
    if not ass_path.is_file():
        raise SubhueError("SUBTITLE_NOT_FOUND", f"ASS file not found: {ass_path}")
    ass_text = ass_path.read_text(encoding="utf-8-sig", errors="replace")
    parsed = parse_ass_document(ass_text)
    styles = parsed["styles"]
    play_res_x = int(parsed["play_res_x"] or 1920)
    play_res_y = int(parsed["play_res_y"] or 1080)
    issues: list[dict[str, Any]] = []
    dialogue_events = [ev for ev in parsed["events"] if not ev.get("is_comment")]
    undefined_styles: set[str] = set()
    zero_dur_count = 0
    bad_brace_count = 0
    short_event_count = 0
    width_overflow_count = 0
    extreme_scale_count = 0
    float_bloat_lines = 0
    flash_starts_ms: list[int] = []
    bucket_counts: dict[int, int] = {}

    for ev in dialogue_events:
        if ev.get("malformed"):
            issues.append(
                {
                    "severity": "error",
                    "code": "ASS_MALFORMED_EVENT",
                    "line_no": ev.get("line_no"),
                    "message": f"line {ev.get('line_no')}: malformed Dialogue event",
                }
            )
            continue
        raw_text = str(ev.get("raw_text") or "")
        s_ms = int(ev["start_ms"])
        e_ms = int(ev["end_ms"])
        if e_ms > s_ms:
            b0 = s_ms // 1000
            b1 = min(b0 + 60, (e_ms - 1) // 1000)
            for b in range(b0, b1 + 1):
                bucket_counts[b] = bucket_counts.get(b, 0) + 1
        if _FLOAT_BLOAT_RE.search(raw_text):
            float_bloat_lines += 1
        max_fsc = max((abs(float(m)) for m in _FSC_RE.findall(raw_text)), default=0.0)
        max_blur = max((float(m) for m in _BLUR_RE.findall(raw_text)), default=0.0)
        if max_fsc > 1000.0:
            extreme_scale_count += 1
            if extreme_scale_count <= 10:
                sev = "warning" if max_blur >= 30.0 or max_fsc >= 5000.0 else "info"
                issues.append(
                    {
                        "severity": sev,
                        "code": "ASS_EXTREME_SCALE",
                        "line_no": ev.get("line_no"),
                        "max_scale_pct": round(max_fsc, 1),
                        "blur": round(max_blur, 1),
                        "message": (
                            f"line {ev.get('line_no')}: extreme scale \\fscx/\\fscy={max_fsc:.0f}%"
                            + (f" with \\blur{max_blur:g}" if max_blur > 0 else "")
                            + " (check px vs multiplier unit bug and render cost)"
                        ),
                    }
                )
        if re.search(r"\\p[1-9]", raw_text):
            rect_m = _DRAW_RECT_RE.search(raw_text)
            if rect_m:
                rw, rh = int(rect_m.group(1)), int(rect_m.group(2))
                if rw >= play_res_x * 0.8 and rh >= play_res_y * 0.8 and 0 < (e_ms - s_ms) <= 1000:
                    flash_starts_ms.append(s_ms)
        balanced, _depth = _check_brace_balance(raw_text)
        if not balanced:
            bad_brace_count += 1
            issues.append(
                {
                    "severity": "error",
                    "code": "ASS_UNBALANCED_BRACES",
                    "line_no": ev.get("line_no"),
                    "message": f"line {ev.get('line_no')}: unbalanced '{{' / '}}' override braces",
                }
            )
        style_name = str(ev.get("style") or "")
        if style_name and style_name not in styles and style_name not in undefined_styles:
            undefined_styles.add(style_name)
            issues.append(
                {
                    "severity": "error",
                    "code": "ASS_UNDEFINED_STYLE",
                    "line_no": ev.get("line_no"),
                    "style": style_name,
                    "message": f"Dialogue references undefined style {style_name!r}",
                }
            )
        dur = int(ev["end_ms"]) - int(ev["start_ms"])
        if dur <= 0:
            zero_dur_count += 1
            issues.append(
                {
                    "severity": "error",
                    "code": "ASS_NONPOSITIVE_DURATION",
                    "line_no": ev.get("line_no"),
                    "duration_ms": dur,
                    "message": f"line {ev.get('line_no')}: non-positive duration ({dur}ms)",
                }
            )
        elif dur < min_duration_ms and not re.search(r"\\p[1-9]", raw_text):
            short_event_count += 1
            if short_event_count <= 20:
                issues.append(
                    {
                        "severity": "info",
                        "code": "ASS_ULTRA_SHORT_EVENT",
                        "line_no": ev.get("line_no"),
                        "duration_ms": dur,
                        "message": f"line {ev.get('line_no')}: event shorter than {min_duration_ms}ms ({dur}ms)",
                    }
                )
        elif dur > max_duration_ms:
            issues.append(
                {
                    "severity": "warning",
                    "code": "ASS_LONG_EVENT",
                    "line_no": ev.get("line_no"),
                    "duration_ms": dur,
                    "message": f"line {ev.get('line_no')}: event lasts {dur}ms (> {max_duration_ms}ms)",
                }
            )
        plain = str(ev.get("plain_text") or "").strip()
        if plain and style_name in styles and not re.search(r"\\p[1-9]", raw_text):
            st = styles[style_name]
            usable_w = max(100.0, float(play_res_x - st["margin_l"] - st["margin_r"]))
            max_line_w = max((_estimate_plain_text_width(ln, st["fontsize"]) for ln in plain.split("\n")), default=0.0)
            if max_line_w > usable_w * 1.05:
                width_overflow_count += 1
                if width_overflow_count <= 20:
                    issues.append(
                        {
                            "severity": "warning",
                            "code": "ASS_ESTIMATED_WIDTH_OVERFLOW",
                            "line_no": ev.get("line_no"),
                            "estimated_width_px": round(max_line_w, 1),
                            "usable_width_px": round(usable_w, 1),
                            "message": (
                                f"line {ev.get('line_no')}: estimated width {max_line_w:.0f}px "
                                f"exceeds usable width {usable_w:.0f}px (PlayResX={play_res_x})"
                            ),
                        }
                    )

    flash_starts_ms.sort()
    rapid_flash_pairs = sum(
        1 for i in range(1, len(flash_starts_ms)) if flash_starts_ms[i] - flash_starts_ms[i - 1] < 1500
    )
    if rapid_flash_pairs > 0 or len(flash_starts_ms) >= 12:
        issues.append(
            {
                "severity": "warning" if rapid_flash_pairs >= 2 else "info",
                "code": "ASS_FLASH_DENSITY",
                "flash_count": len(flash_starts_ms),
                "rapid_flash_pairs": rapid_flash_pairs,
                "message": (
                    f"{len(flash_starts_ms)} fullscreen flash event(s) detected"
                    + (
                        f" ({rapid_flash_pairs} pair(s) < 1.5s apart; check photosensitive comfort)"
                        if rapid_flash_pairs
                        else ""
                    )
                ),
            }
        )
    if float_bloat_lines >= 10:
        issues.append(
            {
                "severity": "info",
                "code": "ASS_FLOAT_BLOAT",
                "float_bloat_lines": float_bloat_lines,
                "message": (
                    f"{float_bloat_lines} event line(s) contain 6+ decimal floats; "
                    "round \\frz/\\fscx/\\fscy to 1-2 decimals to shrink ASS size"
                ),
            }
        )
    max_concurrent = max(bucket_counts.values(), default=0)
    if max_concurrent >= 60:
        issues.append(
            {
                "severity": "warning",
                "code": "ASS_CONCURRENCY_SPIKE",
                "max_concurrent_events": max_concurrent,
                "message": f"peak {max_concurrent} concurrent events/s; heavy libass layering may drop frames",
            }
        )

    energy_report: dict[str, Any] | None = None
    if energy_qa and audio_path is not None and audio_path.is_file():
        from ..align.energy_qa import analyze_energy_qa

        # Deduplicate layered FX events sharing the same plain text & overlapping span before energy QA.
        grouped: dict[tuple[str, int], Segment] = {}
        for ev in dialogue_events:
            if ev.get("malformed"):
                continue
            plain = str(ev.get("plain_text") or "").strip()
            if not plain or re.search(r"\\p[1-9]", str(ev.get("raw_text") or "")):
                continue
            key = (plain, int(ev["start_ms"]) // 500)
            existing = grouped.get(key)
            if existing is None:
                grouped[key] = Segment(
                    id=f"line_{ev['line_no']}",
                    start_ms=int(ev["start_ms"]),
                    end_ms=int(ev["end_ms"]),
                    text=plain,
                    kind="singing",
                )
            else:
                existing.start_ms = min(existing.start_ms, int(ev["start_ms"]))
                existing.end_ms = max(existing.end_ms, int(ev["end_ms"]))
        segs = sorted(grouped.values(), key=lambda s: (s.start_ms, s.end_ms))
        energy_report = analyze_energy_qa(segs, audio_path, include_timeline=include_timeline)
        issues.extend(energy_report.get("issues") or [])

    counts = {
        "error": sum(1 for i in issues if i.get("severity") == "error"),
        "warning": sum(1 for i in issues if i.get("severity") == "warning"),
        "info": sum(1 for i in issues if i.get("severity") == "info"),
    }
    return {
        "ok": counts["error"] == 0,
        "file": str(ass_path),
        "play_res": {"x": play_res_x, "y": play_res_y},
        "style_count": len(styles),
        "dialogue_count": len(dialogue_events),
        "summary": {
            "undefined_styles": sorted(undefined_styles),
            "unbalanced_braces": bad_brace_count,
            "zero_duration_events": zero_dur_count,
            "short_events": short_event_count,
            "width_overflow_events": width_overflow_count,
            "extreme_scale_events": extreme_scale_count,
            "float_bloat_lines": float_bloat_lines,
            "fullscreen_flash_count": len(flash_starts_ms),
            "rapid_flash_pairs": rapid_flash_pairs,
            "max_concurrent_events": max_concurrent,
        },
        "fx_budget": {
            "max_concurrent_events": max_concurrent,
            "fullscreen_flash_count": len(flash_starts_ms),
            "rapid_flash_pairs": rapid_flash_pairs,
            "extreme_scale_events": extreme_scale_count,
            "float_bloat_lines": float_bloat_lines,
        },
        "counts": counts,
        "issues": issues,
        **({"energy_qa": energy_report} if energy_report is not None else {}),
    }
