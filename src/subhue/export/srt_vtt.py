from __future__ import annotations

from ..schema.fx_plan import FxPlan
from ..schema.ir import Segment, TranscriptIR, split_graphemes


def _apply_breaks(text: str, breaks: list[int]) -> str:
    if not breaks:
        return text
    graphemes = split_graphemes(text)
    points = sorted({b for b in breaks if 0 < b < len(graphemes)})
    out: list[str] = []
    for idx, g in enumerate(graphemes):
        if idx in points:
            out.append("\n")
        out.append(g)
    return "".join(out)


def _segment_lines(seg: Segment, plan: FxPlan) -> list[str]:
    lang = plan.translation_language
    orig = _apply_breaks(seg.text, seg.layout.orig_breaks)
    mode = plan.display_mode
    if mode == "translated_only":
        tr_text = seg.translations.get(lang) or ""
        tr = _apply_breaks(tr_text, seg.layout.tr_breaks.get(lang, [])) if tr_text else ""
        return [tr] if tr else []
    tr_text = seg.translations.get(lang) or next(iter(seg.translations.values()), "")
    tr = _apply_breaks(tr_text, seg.layout.tr_breaks.get(lang, [])) if tr_text else ""
    if mode == "original_only":
        return [orig] if orig else []
    lines: list[str] = []
    if orig:
        lines.append(orig)
    if tr:
        lines.append(tr)
    return lines


def _srt_time(ms: int) -> str:
    ms = max(0, int(ms))
    h, rem = divmod(ms, 3_600_000)
    m, rem = divmod(rem, 60_000)
    s, milli = divmod(rem, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{milli:03d}"


def _vtt_time(ms: int) -> str:
    ms = max(0, int(ms))
    h, rem = divmod(ms, 3_600_000)
    m, rem = divmod(rem, 60_000)
    s, milli = divmod(rem, 1000)
    return f"{h:02d}:{m:02d}:{s:02d}.{milli:03d}"


def _sanitize_srt_lines(lines: list[str]) -> list[str]:
    out: list[str] = []
    for line in lines:
        for part in line.replace("\r", "").split("\n"):
            cleaned = part.replace("-->", "->").strip()
            if cleaned:
                out.append(cleaned)
    return out


def _escape_vtt_line(line: str) -> str:
    return line.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace("-->", "->")


def render_srt(ir: TranscriptIR, plan: FxPlan) -> str:
    blocks: list[str] = []
    index = 1
    for seg in sorted(ir.segments, key=lambda s: (s.start_ms, s.track)):
        lines = _sanitize_srt_lines(_segment_lines(seg, plan))
        if not lines:
            continue
        blocks.append(f"{index}\n{_srt_time(seg.start_ms)} --> {_srt_time(seg.end_ms)}\n" + "\n".join(lines))
        index += 1
    return "\n\n".join(blocks) + ("\n" if blocks else "")


def render_vtt(ir: TranscriptIR, plan: FxPlan) -> str:
    blocks: list[str] = ["WEBVTT"]
    for seg in sorted(ir.segments, key=lambda s: (s.start_ms, s.track)):
        lines = [_escape_vtt_line(line) for line in _sanitize_srt_lines(_segment_lines(seg, plan))]
        if not lines:
            continue
        cue_id = seg.id.replace("\r", "").replace("\n", " ").replace("-->", "->")
        blocks.append(f"{cue_id}\n{_vtt_time(seg.start_ms)} --> {_vtt_time(seg.end_ms)}\n" + "\n".join(lines))
    return "\n\n".join(blocks) + "\n"
