from __future__ import annotations

from typing import Any

from ..schema.ir import TranscriptIR


def shift_timeline(ir: TranscriptIR, offset_ms: int, *, section: str | None = None) -> dict[str, Any]:
    shifted_segments = 0
    max_end = 0
    for seg in ir.segments:
        if section and seg.chapter_id != section:
            continue
        seg.start_ms = max(0, seg.start_ms + offset_ms)
        seg.end_ms = max(seg.start_ms, seg.end_ms + offset_ms)
        for word in seg.words:
            word.start_ms = max(seg.start_ms, word.start_ms + offset_ms)
            word.end_ms = min(seg.end_ms, max(word.start_ms, word.end_ms + offset_ms))
        shifted_segments += 1
        max_end = max(max_end, seg.end_ms)
    if section is None:
        for chapter in ir.chapters:
            chapter.start_ms = max(0, chapter.start_ms + offset_ms)
            chapter.end_ms = max(chapter.start_ms, chapter.end_ms + offset_ms)
    else:
        for chapter in ir.chapters:
            if chapter.id == section:
                chapter.start_ms = max(0, chapter.start_ms + offset_ms)
                chapter.end_ms = max(chapter.start_ms, chapter.end_ms + offset_ms)
    if max_end > ir.media.duration_ms + 500:
        ir.media.duration_ms = max_end + 500
    return {"offset_ms": offset_ms, "section": section, "shifted_segments": shifted_segments}
