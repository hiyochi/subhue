from __future__ import annotations

import difflib
import re
from pathlib import Path
from typing import Any

import pysubs2
from rapidfuzz import fuzz

from ..schema.ir import ColorSpan, Segment, TranscriptIR, split_graphemes

EFFECT_RE = re.compile(r"^(?P<seg>[A-Za-z0-9_.\-]+)#(?P<kind>orig|tr:[^#]+|fx)$")
ASS_TAG_RE = re.compile(r"\{[^}]*\}")
MAX_SUBTITLE_BYTES = 50 * 1024 * 1024


def _unescape_ass_text(text: str) -> str:
    return text.replace("\\\u200b", "\\").replace("｛", "{").replace("｝", "}")


def clean_ass_text(text: str) -> str:
    cleaned = ASS_TAG_RE.sub("", text)
    cleaned = cleaned.replace("\\N", "").replace("\\n", "").replace("\\h", " ")
    cleaned = cleaned.replace("\r", "").replace("\n", "")
    return _unescape_ass_text(cleaned)


def parse_subtitle_file(path: str | Path) -> list[dict[str, Any]]:
    file_path = Path(path)
    if file_path.stat().st_size > MAX_SUBTITLE_BYTES:
        raise ValueError(f"subtitle file exceeds {MAX_SUBTITLE_BYTES} bytes limit")
    subs = pysubs2.load(str(file_path))
    events: list[dict[str, Any]] = []
    for ev in subs:
        if ev.is_comment:
            continue
        effect = (ev.effect or "").strip()
        kind = "unmarked"
        seg_id = None
        if effect:
            m = EFFECT_RE.match(effect)
            if m:
                seg_id = m.group("seg")
                kind = m.group("kind")
            elif effect.startswith("fx"):
                kind = "fx"
        raw = ev.text or ""
        event: dict[str, Any] = {
            "seg_id": seg_id,
            "kind": kind,
            "start_ms": int(ev.start),
            "end_ms": int(ev.end),
            "raw_text": raw,
        }
        if kind.startswith("tr:"):
            event["text"] = _unescape_ass_text(ASS_TAG_RE.sub("", raw).replace("\\N", "").replace("\\n", ""))
        elif kind == "unmarked":
            normalized = raw.replace("\\N", "\n").replace("\\n", "\n")
            lines = [clean_ass_text(part).strip() for part in normalized.split("\n")]
            lines = [line for line in lines if line]
            event["lines"] = lines
            event["text"] = " ".join(lines) if lines else ""
        else:
            event["text"] = clean_ass_text(raw)
        events.append(event)
    return events


def _match_plain_events(ir: TranscriptIR, events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    lang = next((lang for seg in ir.segments for lang in seg.translations), "zh-CN")
    used: set[str] = set()
    out: list[dict[str, Any]] = []
    for ev in sorted(events, key=lambda e: e["start_ms"]):
        lines = ev.get("lines") or [ev.get("text", "")]
        orig_text = lines[0] if lines else ""
        rest = lines[1:]
        best_seg = None
        best_score = -1.0
        for seg in ir.segments:
            if seg.id in used:
                continue
            overlap = min(seg.end_ms, ev["end_ms"]) - max(seg.start_ms, ev["start_ms"])
            union = max(seg.end_ms, ev["end_ms"]) - min(seg.start_ms, ev["start_ms"])
            iou = overlap / union if union > 0 else 0.0
            sim = fuzz.ratio(seg.text, orig_text) / 100.0
            score = iou + 0.6 * sim
            if score > best_score:
                best_score = score
                best_seg = seg
        if best_seg is not None and best_score >= 0.35:
            used.add(best_seg.id)
            out.append(
                {
                    "seg_id": best_seg.id,
                    "kind": "orig",
                    "start_ms": ev["start_ms"],
                    "end_ms": ev["end_ms"],
                    "text": orig_text,
                    "raw_text": ev.get("raw_text", orig_text),
                }
            )
            if rest:
                out.append(
                    {
                        "seg_id": best_seg.id,
                        "kind": f"tr:{lang}",
                        "start_ms": ev["start_ms"],
                        "end_ms": ev["end_ms"],
                        "text": " ".join(rest),
                        "raw_text": " ".join(rest),
                    }
                )
        else:
            out.append(
                {
                    "seg_id": None,
                    "kind": "unmarked",
                    "start_ms": ev["start_ms"],
                    "end_ms": ev["end_ms"],
                    "text": ev.get("text", orig_text),
                    "raw_text": ev.get("raw_text", orig_text),
                }
            )
    return out


def _new_id(existing: set[str], id_cursor: list[int] | None = None) -> str:
    nums = [int(m.group(1)) for s in existing if (m := re.match(r"seg_(\d+)$", s))]
    base = max(nums + [0]) + 1
    num = max(base, id_cursor[0]) if id_cursor is not None else base
    while f"seg_{num:04d}" in existing:
        num += 1
    if id_cursor is not None:
        id_cursor[0] = num + 1
    new_id = f"seg_{num:04d}"
    existing.add(new_id)
    return new_id


def _migrate_color_spans(old_text: str, new_text: str, spans: list[ColorSpan]) -> tuple[list[ColorSpan], bool]:
    old_g = split_graphemes(old_text)
    new_g = split_graphemes(new_text)
    if not spans:
        return [], False
    matcher = difflib.SequenceMatcher(None, old_g, new_g, autojunk=False)
    mapping: dict[int, int] = {}
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            for k in range(i2 - i1):
                mapping[i1 + k] = j1 + k
    migrated: list[ColorSpan] = []
    dirty = False
    for span in spans:
        idxs = list(range(span.start_grapheme, min(span.end_grapheme, len(old_g))))
        mapped = [mapping[i] for i in idxs if i in mapping]
        if len(mapped) != len(idxs) or not mapped:
            dirty = True
        if not mapped:
            continue
        start = min(mapped)
        end = max(mapped) + 1
        if migrated and migrated[-1].end_grapheme == start and migrated[-1].colors == span.colors:
            migrated[-1] = ColorSpan(
                start_grapheme=migrated[-1].start_grapheme, end_grapheme=end, colors=list(span.colors)
            )
        else:
            migrated.append(ColorSpan(start_grapheme=start, end_grapheme=end, colors=list(span.colors)))
    if any(sp.end_grapheme > len(new_g) for sp in migrated):
        dirty = True
    if dirty:
        migrated = [
            ColorSpan(
                start_grapheme=max(0, s.start_grapheme),
                end_grapheme=min(len(new_g), s.end_grapheme),
                colors=s.colors,
            )
            for s in migrated
            if min(len(new_g), s.end_grapheme) > max(0, s.start_grapheme)
        ]
    return migrated, dirty


def _remap_words(seg: Segment, new_start: int, new_end: int) -> None:
    old_start, old_end = seg.start_ms, seg.end_ms
    old_span = old_end - old_start
    new_span = new_end - new_start
    if old_span <= 0 or new_span <= 0:
        return
    for word in seg.words:
        ws = new_start + round((word.start_ms - old_start) * new_span / old_span)
        we = new_start + round((word.end_ms - old_start) * new_span / old_span)
        word.start_ms = min(new_end, max(new_start, ws))
        word.end_ms = min(new_end, max(word.start_ms, we))


def _find_parent_segment(
    seg_id: str, start_ms: int, by_id: dict[str, Segment], segments: list[Segment]
) -> Segment | None:
    m = re.match(r"^(seg_\d+)[A-Za-z]+$", seg_id)
    if m and m.group(1) in by_id:
        return by_id[m.group(1)]
    prior = [s for s in segments if s.start_ms <= start_ms]
    if prior:
        return max(prior, key=lambda s: (s.start_ms, s.end_ms))
    return segments[0] if segments else None


def import_events(
    ir: TranscriptIR,
    events: list[dict[str, Any]],
    *,
    min_next_seg_num: int | None = None,
) -> tuple[TranscriptIR, dict[str, Any]]:
    if events and all(ev.get("kind") == "unmarked" for ev in events):
        events = _match_plain_events(ir, events)
    new_ir = ir.model_copy(deep=True)
    existing_ids = {s.id for s in new_ir.segments}
    nums = [int(m.group(1)) for s in existing_ids if (m := re.match(r"seg_(\d+)$", s))]
    id_cursor = [max(max(nums, default=0) + 1, int(min_next_seg_num or 1))]
    by_id = {s.id: s for s in new_ir.segments}
    orig_events: dict[str, list[dict[str, Any]]] = {}
    tr_events: dict[tuple[str, str], dict[str, Any]] = {}
    unmarked: list[dict[str, Any]] = []
    for ev in events:
        kind = ev["kind"]
        if kind == "fx":
            continue
        if kind == "orig" and ev.get("seg_id"):
            orig_events.setdefault(ev["seg_id"], []).append(ev)
        elif kind.startswith("tr:") and ev.get("seg_id"):
            tr_events[(ev["seg_id"], kind.split(":", 1)[1])] = ev
        else:
            unmarked.append(ev)

    report: dict[str, Any] = {
        "updated": [],
        "time_only": [],
        "text_changed": [],
        "color_spans_dirty": [],
        "split_created": [],
        "new_segments": [],
        "deleted_segments": [],
        "translations_updated": [],
    }

    for seg_id, evs in orig_events.items():
        seg = by_id.get(seg_id)
        if seg is None:
            s_ms = max(0, int(evs[0]["start_ms"]))
            e_ms = max(s_ms, int(evs[0]["end_ms"]))
            parent = _find_parent_segment(seg_id, s_ms, by_id, new_ir.segments)
            seg = Segment(
                id=seg_id,
                chapter_id=parent.chapter_id if parent else None,
                start_ms=s_ms,
                end_ms=e_ms,
                text=evs[0]["text"],
                language=parent.language if parent else None,
                kind=parent.kind if parent else "speech",
                text_source="manual",
                speaker_ids=list(parent.speaker_ids) if parent else [],
                track=parent.track if parent else 0,
                ext={"imported": True},
            )
            new_ir.segments.append(seg)
            report["new_segments"].append(seg_id)
            by_id[seg_id] = seg
        evs_sorted = sorted(evs, key=lambda e: e["start_ms"])
        first = evs_sorted[0]
        extra_events = evs_sorted[1:] if len(evs_sorted) > 1 else []
        if _apply_orig_event(seg, first, report):
            report["updated"].append(seg_id)
        insert_pos = new_ir.segments.index(seg)
        for extra in extra_events:
            new_id = _new_id(existing_ids, id_cursor)
            new_seg = Segment(
                id=new_id,
                chapter_id=seg.chapter_id,
                start_ms=extra["start_ms"],
                end_ms=max(extra["start_ms"], extra["end_ms"]),
                text=extra["text"],
                language=seg.language,
                kind=seg.kind,
                text_source="manual",
                speaker_ids=list(seg.speaker_ids),
                track=seg.track,
                words=[],
                translations={},
                translation_color_spans={},
                ext={"imported": True, "split_from": seg_id, "alignment_status": "stale"},
            )
            insert_pos += 1
            new_ir.segments.insert(insert_pos, new_seg)
            by_id[new_id] = new_seg
            report["split_created"].append({"from": seg_id, "new_id": new_id})

    for original in ir.segments:
        if original.id not in orig_events:
            new_ir.segments = [s for s in new_ir.segments if s.id != original.id]
            report["deleted_segments"].append(original.id)

    for (seg_id, lang), ev in tr_events.items():
        seg = by_id.get(seg_id)
        if seg is None:
            continue
        old_tr = seg.translations.get(lang, "")
        new_tr = ev["text"]
        if new_tr != old_tr:
            seg.translations[lang] = new_tr
            seg.layout.tr_breaks.pop(lang, None)
            existing_tr_spans = seg.translation_color_spans.get(lang)
            if existing_tr_spans:
                migrated, dirty = _migrate_color_spans(old_tr, new_tr, existing_tr_spans)
                if migrated:
                    seg.translation_color_spans[lang] = migrated
                else:
                    seg.translation_color_spans.pop(lang, None)
                if dirty:
                    seg.ext["color_spans_dirty"] = True
                    if seg.id not in report["color_spans_dirty"]:
                        report["color_spans_dirty"].append(seg.id)
            report["translations_updated"].append(f"{seg_id}:{lang}")

    for ev in sorted(unmarked, key=lambda e: e["start_ms"]):
        new_id = _new_id(existing_ids, id_cursor)
        seg = Segment(
            id=new_id,
            start_ms=ev["start_ms"],
            end_ms=max(ev["start_ms"], ev["end_ms"]),
            text=ev["text"],
            text_source="manual",
            ext={"imported": True, "alignment_status": "stale"},
        )
        new_ir.segments.append(seg)
        report["new_segments"].append(new_id)

    new_ir.segments.sort(key=lambda s: (s.start_ms, s.track, s.id))
    new_ir.revision = ir.revision + 1
    new_ir = TranscriptIR.model_validate(new_ir.model_dump(mode="python"))
    report["stale"] = bool(report["deleted_segments"] or report["split_created"] or report["new_segments"])
    report["next_seg_num"] = id_cursor[0]
    return new_ir, report


def build_ir_from_events(
    events: list[dict[str, Any]],
    *,
    media: dict[str, Any],
    source_file: str | Path,
    language: str | None = None,
    default_kind: str = "speech",
    min_next_seg_num: int = 1,
) -> tuple[TranscriptIR, dict[str, Any]]:
    from ..schema.ir import MediaInfo, SourceInfo

    sorted_events = sorted(
        [ev for ev in events if ev.get("kind") != "fx"],
        key=lambda e: (int(e["start_ms"]), int(e["end_ms"])),
    )
    segments: list[Segment] = []
    stripped_style_events = 0
    empty_skipped = 0
    clamped_segments: list[str] = []
    duration_ms = int(media.get("duration_ms") or 0)
    limit_ms = duration_ms + 500 if duration_ms > 0 else 0
    next_num = max(1, int(min_next_seg_num))
    for ev in sorted_events:
        raw_text = str(ev.get("raw_text") or "")
        if ASS_TAG_RE.search(raw_text):
            stripped_style_events += 1
        lines = ev.get("lines")
        if lines:
            text = " ".join(part.strip() for part in lines if part.strip())
        else:
            text = str(ev.get("text") or "").strip()
        if not text:
            empty_skipped += 1
            continue
        start_ms = max(0, int(ev["start_ms"]))
        end_ms = max(start_ms, int(ev["end_ms"]))
        seg_id = f"seg_{next_num:04d}"
        if limit_ms and end_ms > limit_ms:
            end_ms = limit_ms
            start_ms = min(start_ms, end_ms)
            clamped_segments.append(seg_id)
        next_num += 1
        seg_kind = default_kind if default_kind in {"speech", "singing", "sound_event", "music"} else "speech"
        segments.append(
            Segment(
                id=seg_id,
                start_ms=start_ms,
                end_ms=end_ms,
                text=text,
                language=language,
                kind=seg_kind,
                text_source="manual",
                ext={"imported": True, "imported_from": Path(source_file).name},
            )
        )
    media_info = MediaInfo.model_validate(media)
    source_info = SourceInfo(
        profile="external_subtitle",
        provider="import_sub",
        primary_language=language,
    )
    ir = TranscriptIR(
        revision=1,
        media=media_info,
        source=source_info,
        segments=segments,
    )
    unpreserved: list[str] = []
    if stripped_style_events:
        unpreserved.append(f"inline override tags/positioning stripped on {stripped_style_events} event(s)")
    if Path(source_file).suffix.lower() in {".ass", ".ssa"}:
        unpreserved.append("external ASS header styles, effects, and script metadata are not imported into IR")
    if clamped_segments:
        unpreserved.append(f"clamped end_ms to media duration limit on {len(clamped_segments)} segment(s)")
    report = {
        "initialized": True,
        "source_file": str(source_file),
        "segments_imported": len(segments),
        "empty_events_skipped": empty_skipped,
        "stripped_style_events": stripped_style_events,
        "clamped_segments": clamped_segments,
        "preserved": ["timing (start_ms, end_ms)", "dialogue text"],
        "unpreserved": unpreserved,
        "next_seg_num": next_num,
    }
    return ir, report


import json

SUBHUE_META_RE = re.compile(r"^;\s*Subhue-([A-Za-z0-9-]+):\s*(.+?)\s*$")


def read_subhue_metadata(path: str | Path) -> dict[str, Any]:
    """Read Subhue revision/fingerprint metadata from ASS header comments or sidecar JSON."""
    file_path = Path(path)
    meta: dict[str, Any] = {}
    if file_path.suffix.lower() in {".ass", ".ssa"} and file_path.is_file():
        try:
            with file_path.open("r", encoding="utf-8-sig", errors="replace") as fh:
                for idx, line in enumerate(fh):
                    if idx > 80:
                        break
                    stripped = line.strip()
                    if stripped.startswith("[") and stripped.lower() != "[script info]":
                        break
                    m = SUBHUE_META_RE.match(stripped)
                    if not m:
                        continue
                    key = m.group(1).lower().replace("-", "_")
                    val = m.group(2).strip()
                    if key in {"base_revision", "segment_count"}:
                        try:
                            meta[key] = int(val)
                        except ValueError:
                            meta[key] = val
                    else:
                        meta[key] = val
        except OSError:
            pass
    sidecar = file_path.with_name(file_path.name + ".subhue.meta.json")
    if sidecar.is_file():
        try:
            raw = json.loads(sidecar.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                for k, v in raw.items():
                    meta.setdefault(k, v)
        except Exception:
            pass
    return meta


def _seg_fields_sig(seg: Segment) -> tuple[Any, ...]:
    return (seg.text, seg.start_ms, seg.end_ms, tuple(sorted(seg.translations.items())))


def preview_import(
    ir: TranscriptIR,
    events: list[dict[str, Any]],
    *,
    base_ir: TranscriptIR | None = None,
    base_revision: int | None = None,
    source_fingerprint: str | None = None,
    expected_fingerprint: str | None = None,
    min_next_seg_num: int | None = None,
) -> tuple[TranscriptIR, dict[str, Any]]:
    """Run import_events without mutating disk state and detect revision/3-way conflicts."""
    new_ir, report = import_events(ir, events, min_next_seg_num=min_next_seg_num)
    conflicts: list[dict[str, Any]] = []
    preserved_concurrent: list[str] = []
    fingerprint_mismatch = bool(
        source_fingerprint and expected_fingerprint and source_fingerprint != expected_fingerprint
    )
    revision_mismatch = base_revision is not None and base_revision != ir.revision
    if base_ir is not None and revision_mismatch:
        base_map = {s.id: s for s in base_ir.segments}
        cur_map = {s.id: s for s in ir.segments}
        imp_map = {s.id: s for s in new_ir.segments}
        for sid, bseg in base_map.items():
            cseg = cur_map.get(sid)
            iseg = imp_map.get(sid)
            cur_changed = (cseg is None) or (_seg_fields_sig(cseg) != _seg_fields_sig(bseg))
            imp_changed = (iseg is None) or (_seg_fields_sig(iseg) != _seg_fields_sig(bseg))
            # User did not touch this segment, but agent updated it since export: preserve agent's version!
            if cur_changed and not imp_changed:
                if cseg is None:
                    new_ir.segments = [s for s in new_ir.segments if s.id != sid]
                else:
                    for idx, seg in enumerate(new_ir.segments):
                        if seg.id == sid:
                            new_ir.segments[idx] = cseg.model_copy(deep=True)
                            break
                for key in ("updated", "time_only", "text_changed", "color_spans_dirty", "deleted_segments"):
                    if sid in report[key]:
                        report[key].remove(sid)
                report["translations_updated"] = [
                    item for item in report["translations_updated"] if not item.startswith(f"{sid}:")
                ]
                preserved_concurrent.append(sid)
                continue
            if cur_changed and imp_changed:
                if cseg is not None and iseg is not None and _seg_fields_sig(cseg) == _seg_fields_sig(iseg):
                    continue
                fields: list[str] = []
                if cseg is None or iseg is None:
                    fields.append("deleted")
                else:
                    if cseg.text != bseg.text and iseg.text != bseg.text and cseg.text != iseg.text:
                        fields.append("text")
                    if (
                        (cseg.start_ms != bseg.start_ms or cseg.end_ms != bseg.end_ms)
                        and (iseg.start_ms != bseg.start_ms or iseg.end_ms != bseg.end_ms)
                        and (cseg.start_ms != iseg.start_ms or cseg.end_ms != iseg.end_ms)
                    ):
                        fields.append("timing")
                    if (
                        cseg.translations != bseg.translations
                        and iseg.translations != bseg.translations
                        and cseg.translations != iseg.translations
                    ):
                        fields.append("translations")
                if fields:
                    conflicts.append({"seg_id": sid, "fields": fields})
    elif revision_mismatch:
        # Without a base snapshot we conservatively report segments modified by the import.
        touched = set(report["text_changed"]) | set(report["time_only"]) | set(report["deleted_segments"])
        for sid in sorted(touched):
            conflicts.append({"seg_id": sid, "fields": ["unknown_base_revision"]})
    report["preserved_concurrent"] = preserved_concurrent
    report["base_revision"] = base_revision
    report["current_revision"] = ir.revision
    report["revision_mismatch"] = revision_mismatch
    report["fingerprint_mismatch"] = fingerprint_mismatch
    report["conflicts"] = conflicts
    report["diff_summary"] = {
        "updated": len(report["updated"]),
        "time_only": len(report["time_only"]),
        "text_changed": len(report["text_changed"]),
        "translations_updated": len(report["translations_updated"]),
        "split_created": len(report["split_created"]),
        "new_segments": len(report["new_segments"]),
        "deleted_segments": len(report["deleted_segments"]),
        "preserved_concurrent": len(preserved_concurrent),
        "conflicts": len(conflicts),
    }
    return new_ir, report


def _apply_orig_event(seg: Segment, ev: dict[str, Any], report: dict[str, Any]) -> bool:
    changed = False
    new_start = int(ev["start_ms"])
    new_end = max(new_start, int(ev["end_ms"]))
    time_changed = new_start != seg.start_ms or new_end != seg.end_ms
    if time_changed:
        _remap_words(seg, new_start, new_end)
        seg.start_ms = new_start
        seg.end_ms = new_end
    new_text = ev["text"]
    text_changed = new_text != seg.text
    if text_changed:
        old_text = seg.text
        seg.text = new_text
        if seg.color_spans:
            migrated, dirty = _migrate_color_spans(old_text, new_text, seg.color_spans)
            seg.color_spans = migrated
            if dirty:
                seg.ext["color_spans_dirty"] = True
                seg.ext["alignment_status"] = "stale"
                report["color_spans_dirty"].append(seg.id)
        seg.layout.orig_breaks = []
        seg.ext["alignment_status"] = seg.ext.get("alignment_status") or "stale"
        report["text_changed"].append(seg.id)
        changed = True
    elif time_changed:
        report["time_only"].append(seg.id)
        changed = True
    if time_changed or text_changed:
        seg.ext["imported"] = True
    return changed
