from __future__ import annotations

import copy
import re
from typing import Any, Literal, cast

from pydantic import BaseModel, ConfigDict, Field

from ..schema.ir import (
    ColorSpan,
    Segment,
    Speaker,
    SpeakerStyle,
    TranscriptIR,
    grapheme_len,
    split_graphemes,
)
from .response import SubhueError

MODES = ("reconcile_resolve", "translate_only", "proofread")

_VALID_KINDS = {"speech", "singing", "sound_event", "music"}

_TRANSLATE_ONLY_OPS = {"set_translation", "set_translation_color_spans", "rename_speaker", "set_layout"}
_RECONCILE_OPS = {
    "adopt_proposal",
    "reject_proposal",
    "set_text",
    "set_kind",
    "set_color_spans",
    "set_translation",
    "set_translation_color_spans",
    "set_speaker_ids",
    "rename_speaker",
    "add_speaker",
    "set_layout",
}
_PROOFREAD_OPS = _RECONCILE_OPS | {
    "merge_speakers",
    "merge_segments",
    "split_segment",
    "delete_segment",
    "add_segment",
    "set_timing",
    "accept_review",
    "clear_review",
}


class PatchOperation(BaseModel):
    model_config = ConfigDict(extra="forbid")
    op: str
    seg_id: str | None = None
    lang: str | None = None
    text: str | None = None
    translation: str | None = None
    color_spans: list[ColorSpan] | None = None
    translation_color_spans: list[ColorSpan] | None = None
    speaker_ids: list[str] | None = None
    speaker_id: str | None = None
    name: str | None = None
    visual_cue: str | None = None
    color: str | None = None
    proposal_id: str | None = None
    fields: list[str] | None = None
    from_speaker_id: str | None = None
    to_speaker_id: str | None = None
    seg_ids: list[str] | None = None
    split_grapheme: int | None = None
    split_before_word: int | None = None
    preserve_alignment: bool = True
    parts: list[dict[str, Any]] | None = None
    kind: str | None = None
    track: int | None = None
    start_ms: int | None = None
    end_ms: int | None = None
    orig_breaks: list[int] | None = None
    tr_breaks: list[int] | None = None
    codes: list[str] | None = None
    reason: str | None = None


class PatchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    base_revision: int = Field(ge=0)
    mode: Literal["reconcile_resolve", "translate_only", "proofread"]
    operations: list[PatchOperation] = Field(default_factory=list)


def _max_seg_num(ir: TranscriptIR) -> int:
    nums = [int(m.group(1)) for s in ir.segments if (m := re.match(r"seg_(\d+)$", s.id))]
    return max(nums, default=0)


def _new_seg_id(ir: TranscriptIR, id_cursor: list[int]) -> str:
    existing = {s.id for s in ir.segments}
    next_num = max(id_cursor[0], _max_seg_num(ir) + 1)
    while f"seg_{next_num:04d}" in existing:
        next_num += 1
    id_cursor[0] = next_num + 1
    return f"seg_{next_num:04d}"


def _find_segment(ir: TranscriptIR, seg_id: str | None) -> Segment:
    if not seg_id:
        raise SubhueError("PATCH_INVALID", "operation requires seg_id")
    for seg in ir.segments:
        if seg.id == seg_id:
            return seg
    raise SubhueError("SEGMENT_NOT_FOUND", f"segment not found: {seg_id}")


def _validate_spans(spans: list[ColorSpan], text: str, seg_id: str) -> None:
    length = grapheme_len(text)
    for span in spans:
        if span.end_grapheme > length:
            raise SubhueError(
                "COLOR_SPAN_OUT_OF_RANGE",
                f"segment {seg_id}: color span {span.start_grapheme}-{span.end_grapheme} exceeds text length {length}",
            )


def _split_times(start: int, end: int, weights: list[int]) -> list[tuple[int, int]]:
    total = sum(max(w, 1) for w in weights) or len(weights)
    span = max(end - start, len(weights))
    cursor = start
    out: list[tuple[int, int]] = []
    for i, weight in enumerate(weights):
        if i == len(weights) - 1:
            out.append((cursor, end))
        else:
            dur = max(1, round(span * max(weight, 1) / total))
            out.append((cursor, min(cursor + dur, end)))
            cursor = out[-1][1]
    return out


def _adopt_proposal(
    ir: TranscriptIR,
    op: PatchOperation,
    accept_fields: list[str] | None,
    id_cursor: list[int],
) -> str:
    if not op.proposal_id:
        raise SubhueError("PATCH_INVALID", "adopt_proposal requires proposal_id")
    proposal = next((p for p in ir.reconcile_proposals if p.proposal_id == op.proposal_id), None)
    if proposal is None:
        raise SubhueError("PROPOSAL_NOT_FOUND", f"proposal not found: {op.proposal_id}")
    sources = [_find_segment(ir, sid) for sid in proposal.source_segment_ids]
    lines = proposal.proposed_lines
    if not lines:
        ir.reconcile_proposals.remove(proposal)
        return f"adopted empty proposal {proposal.proposal_id}"

    field_filter = set(accept_fields) if accept_fields else None

    def apply_line(seg: Segment, line) -> None:
        if field_filter is None or "text" in field_filter:
            seg.text = line.text
            seg.color_spans = copy.deepcopy(line.color_spans)
            seg.kind = line.kind
            seg.ext["color_spans_dirty"] = False
        elif "kind" in field_filter:
            seg.kind = line.kind
        if line.translation and (field_filter is None or "translation" in field_filter):
            seg.translations["zh-CN"] = line.translation
            if line.translation_color_spans is not None:
                seg.translation_color_spans["zh-CN"] = copy.deepcopy(line.translation_color_spans)
        seg.text_source = "reference"

    if len(lines) == 1:
        line = lines[0]
        target = sources[0]
        if len(sources) > 1:
            target.start_ms = min(s.start_ms for s in sources)
            target.end_ms = max(s.end_ms for s in sources)
            target.words = sorted((w for s in sources for w in s.words), key=lambda w: w.start_ms)
            target.raw_text = " ".join(s.raw_text or s.text for s in sources)
            seen: list[str] = []
            for s in sources:
                for sid in s.speaker_ids:
                    if sid not in seen:
                        seen.append(sid)
            target.speaker_ids = seen
            target.track = min(s.track for s in sources)
            target.ext["merge_sources"] = [s.id for s in sources]
            remove_ids = {s.id for s in sources[1:]}
            ir.segments = [s for s in ir.segments if s.id not in remove_ids]
            if line.start_ms is not None and line.end_ms is not None:
                s_ms = max(0, int(line.start_ms))
                e_ms = max(s_ms, int(line.end_ms))
                target.start_ms, target.end_ms = s_ms, e_ms
                target.words = []
        apply_line(target, line)
        target.ext["alignment_status"] = target.ext.get("alignment_status") or "coarse"
        if proposal.mapping_type == "N:1":
            target.ext["alignment_status"] = "coarse"
    else:
        if len(sources) >= len(lines):
            for idx, line in enumerate(lines):
                seg = sources[idx]
                seg.words = []
                apply_line(seg, line)
                seg.ext["alignment_status"] = "coarse"
            if len(sources) > len(lines):
                remove_ids = {s.id for s in sources[len(lines) :]}
                ir.segments = [s for s in ir.segments if s.id not in remove_ids]
        else:
            src = sources[0]
            weights = [max(grapheme_len(line.text), 1) for line in lines]
            times = _split_times(src.start_ms, src.end_ms, weights)
            base_speakers = list(src.speaker_ids)
            created: list[Segment] = []
            for idx, (line, (start, end)) in enumerate(zip(lines, times)):
                if idx == 0:
                    seg = src
                    seg.start_ms, seg.end_ms = start, end
                else:
                    seg = Segment(
                        id=_new_seg_id(ir, id_cursor),
                        chapter_id=src.chapter_id,
                        start_ms=start,
                        end_ms=end,
                        text=line.text,
                        language=src.language,
                        speaker_ids=list(base_speakers),
                        track=src.track,
                    )
                    created.append(seg)
                seg.words = []
                apply_line(seg, line)
                seg.ext["alignment_status"] = "coarse"
                seg.ext["color_spans_dirty"] = False
            insert_at = ir.segments.index(src) + 1
            ir.segments[insert_at:insert_at] = created
    ir.reconcile_proposals.remove(proposal)
    return f"adopted proposal {proposal.proposal_id} ({proposal.mapping_type})"


def _merge_segments(ir: TranscriptIR, op: PatchOperation) -> str:
    unique_ids = list(dict.fromkeys(op.seg_ids or []))
    if len(unique_ids) < 2:
        raise SubhueError("PATCH_INVALID", "merge_segments requires at least two distinct seg_ids")
    segs = [_find_segment(ir, sid) for sid in unique_ids]
    order = {s.id: i for i, s in enumerate(ir.segments)}
    segs.sort(key=lambda s: order[s.id])
    target = segs[0]
    joiner = " "
    texts = [s.text for s in segs if s.text]
    merged_spans: list[ColorSpan] = []
    offset = 0
    for s in segs:
        for span in s.color_spans:
            merged_spans.append(
                ColorSpan(
                    start_grapheme=span.start_grapheme + offset,
                    end_grapheme=span.end_grapheme + offset,
                    colors=list(span.colors),
                )
            )
        offset += grapheme_len(s.text) + (grapheme_len(joiner) if s is not segs[-1] else 0)
    target.text = joiner.join(texts)
    target.color_spans = merged_spans
    target.start_ms = min(s.start_ms for s in segs)
    target.end_ms = max(s.end_ms for s in segs)
    target.words = sorted((w for s in segs for w in s.words), key=lambda w: w.start_ms)
    speakers: list[str] = []
    for s in segs:
        for sid in s.speaker_ids:
            if sid not in speakers:
                speakers.append(sid)
    target.speaker_ids = speakers
    langs = {lang for s in segs for lang in s.translations}
    for lang in langs:
        parts = [s.translations.get(lang, "") for s in segs if s.translations.get(lang)]
        if parts:
            target.translations[lang] = joiner.join(parts)
    remove_ids = {s.id for s in segs[1:]}
    ir.segments = [s for s in ir.segments if s.id not in remove_ids]
    if any(s.color_spans for s in segs):
        target.ext["color_spans_dirty"] = True
    else:
        target.ext["color_spans_dirty"] = False
    return f"merged {len(segs)} segments into {target.id}"


_UNICODE_DASH_RE = re.compile(r"([—–―]+)")


def _split_tokens_with_dashes(tokens: list[str]) -> list[str]:
    """Split Unicode em/en dashes attached to adjacent words into separate tokens."""
    out: list[str] = []
    for tok in tokens:
        if not tok:
            continue
        parts = [p for p in _UNICODE_DASH_RE.split(tok) if p]
        out.extend(parts)
    return out


def _norm_for_word_match(text: str) -> str:
    return "".join(ch.lower() for ch in text if ch.isalnum())


def _remap_words_normalized(old_words: list[Any], new_tokens: list[str]) -> list[Any] | None:
    """Remap word timings across punctuation, casing, dashes, and hyphenation/space splits.

    Handles 1-to-N and N-to-1 contiguous groupings (e.g. ``Souls like`` -> ``Souls-like``,
    ``embodies—the`` -> ``embodies — the``) when the concatenated alphanumeric characters match exactly.
    """
    if not old_words or not new_tokens:
        return None
    # Expand attached Unicode dashes on both sides while keeping original timing bounds.
    exp_old: list[Any] = []
    for w in old_words:
        sub = _split_tokens_with_dashes([w.text])
        sub_alnum = [s for s in sub if _norm_for_word_match(s)]
        if len(sub_alnum) <= 1:
            exp_old.append(w)
            continue
        weights = [max(len(_norm_for_word_match(s)), 1) for s in sub_alnum]
        times = _split_times(int(w.start_ms), int(w.end_ms), weights)
        for s_txt, (s_ms, e_ms) in zip(sub_alnum, times, strict=True):
            exp_old.append(w.model_copy(update={"text": s_txt, "start_ms": s_ms, "end_ms": e_ms}))
    eff_new = [t for t in _split_tokens_with_dashes(new_tokens) if _norm_for_word_match(t)]
    old_norms = [_norm_for_word_match(w.text) for w in exp_old]
    new_norms = [_norm_for_word_match(t) for t in eff_new]
    if not all(old_norms) or not all(new_norms):
        return None
    if "".join(old_norms) != "".join(new_norms):
        return None
    # Build character offset ranges for old words and new tokens over the normalized stream.
    old_ranges: list[tuple[int, int]] = []
    pos = 0
    for norm in old_norms:
        old_ranges.append((pos, pos + len(norm)))
        pos += len(norm)
    remapped: list[Any] = []
    pos = 0
    for tok, norm in zip(eff_new, new_norms, strict=True):
        t_start = pos
        t_end = pos + len(norm)
        pos = t_end
        overlapping = [w for w, (os_, oe_) in zip(exp_old, old_ranges, strict=True) if os_ < t_end and oe_ > t_start]
        if not overlapping:
            return None
        confs = [w.confidence for w in overlapping if getattr(w, "confidence", None) is not None]
        remapped.append(
            overlapping[0].model_copy(
                update={
                    "text": tok,
                    "start_ms": int(overlapping[0].start_ms),
                    "end_ms": int(overlapping[-1].end_ms),
                    "confidence": min(confs) if confs else None,
                }
            )
        )
    return remapped


def _remap_words_diff(
    old_words: list[Any],
    new_tokens: list[str],
    seg_start_ms: int,
    seg_end_ms: int,
) -> tuple[list[Any], int, int] | None:
    """Reuse unchanged word timestamps via word-level diff and interpolate small local edits.

    Returns ``(remapped_words, reused_count, interpolated_count)`` when overlap is high enough
    to avoid invalidating the whole segment; otherwise returns ``None``.
    """
    import difflib

    from ..schema.ir import Word

    if not old_words or not new_tokens:
        return None
    # Normalize dash-glued words into word-bearing units for accurate matching.
    eff_old: list[Any] = []
    for w in old_words:
        sub = [s for s in _split_tokens_with_dashes([w.text]) if _norm_for_word_match(s)]
        if len(sub) <= 1:
            eff_old.append(w)
            continue
        weights = [max(len(_norm_for_word_match(s)), 1) for s in sub]
        times = _split_times(int(w.start_ms), int(w.end_ms), weights)
        for s_txt, (s_ms, e_ms) in zip(sub, times, strict=True):
            eff_old.append(w.model_copy(update={"text": s_txt, "start_ms": s_ms, "end_ms": e_ms}))
    eff_new = [t for t in _split_tokens_with_dashes(new_tokens) if _norm_for_word_match(t)]
    if not eff_old or not eff_new:
        return None
    old_norms = [_norm_for_word_match(w.text) for w in eff_old]
    new_norms = [_norm_for_word_match(t) for t in eff_new]
    matcher = difflib.SequenceMatcher(None, old_norms, new_norms)
    matched = sum(b.size for b in matcher.get_matching_blocks())
    denom = max(len(old_norms), len(new_norms), 1)
    if matched == 0 or (matched / denom) < 0.5:
        return None

    remapped: list[Any] = []
    reused = 0
    interpolated = 0
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            for ow, nt in zip(eff_old[i1:i2], eff_new[j1:j2], strict=True):
                remapped.append(ow.model_copy(update={"text": nt}))
                reused += 1
        elif tag == "replace":
            old_slice = eff_old[i1:i2]
            new_slice = eff_new[j1:j2]
            span_s = int(old_slice[0].start_ms)
            span_e = max(span_s, int(old_slice[-1].end_ms))
            if len(old_slice) == len(new_slice):
                for ow, nt in zip(old_slice, new_slice, strict=True):
                    remapped.append(ow.model_copy(update={"text": nt, "confidence": None}))
                    interpolated += 1
            else:
                weights = [max(len(_norm_for_word_match(t)), 1) for t in new_slice]
                times = _split_times(span_s, span_e, weights)
                for nt, (s_ms, e_ms) in zip(new_slice, times, strict=True):
                    remapped.append(Word(text=nt, start_ms=s_ms, end_ms=e_ms))
                    interpolated += 1
        elif tag == "insert":
            new_slice = eff_new[j1:j2]
            prev_end = int(remapped[-1].end_ms) if remapped else int(seg_start_ms)
            next_start = int(eff_old[i1].start_ms) if i1 < len(eff_old) else int(seg_end_ms)
            if next_start <= prev_end:
                next_start = min(int(seg_end_ms), prev_end)
            weights = [max(len(_norm_for_word_match(t)), 1) for t in new_slice]
            times = _split_times(prev_end, next_start, weights)
            for nt, (s_ms, e_ms) in zip(new_slice, times, strict=True):
                remapped.append(Word(text=nt, start_ms=s_ms, end_ms=e_ms))
                interpolated += 1
        # tag == "delete": drop removed words
    return (remapped, reused, interpolated) if remapped else None


def _partition_words_by_texts(words: list[Any], texts: list[str]) -> list[list[Any]] | None:
    """Map target text parts onto contiguous slices of existing aligned words when exact."""
    if not words or not texts:
        return None
    target_norms = [_norm_for_word_match(t) for t in texts]
    if any(not tn for tn in target_norms):
        return None
    word_norms = [_norm_for_word_match(str(w.text)) for w in words]
    groups: list[list[Any]] = []
    cursor = 0
    for tn in target_norms:
        grp: list[Any] = []
        acc = ""
        while cursor < len(words) and len(acc) < len(tn):
            wn = word_norms[cursor]
            if wn and not tn.startswith(acc + wn):
                return None
            grp.append(words[cursor])
            acc += wn
            cursor += 1
        # Absorb trailing punctuation-only word tokens attached to this part.
        while cursor < len(words) and not word_norms[cursor]:
            grp.append(words[cursor])
            cursor += 1
        if acc != tn or not grp:
            return None
        groups.append(grp)
    if cursor != len(words):
        return None
    return groups


def _join_words_for_split(words: list[Any], language: str | None) -> str:
    raw = [str(w.text).strip() for w in words if str(w.text).strip()]
    if not raw:
        return ""
    lang = (language or "").lower()
    is_cjk = lang.startswith(("zh", "ja", "ko", "chinese", "japanese", "korean"))
    if is_cjk:
        return "".join(raw)
    return " ".join(raw)


def _extract_explicit_part_times(parts: list[dict[str, Any]] | None) -> list[tuple[int, int]] | None:
    if not parts:
        return None
    times: list[tuple[int, int]] = []
    prev_end = -1
    for p in parts:
        s_val = p.get("start_ms")
        e_val = p.get("end_ms")
        if s_val is None or e_val is None:
            return None
        try:
            start = int(s_val)
            end = int(e_val)
        except (TypeError, ValueError):
            return None
        if start < 0 or end <= start or start < prev_end:
            return None
        times.append((start, end))
        prev_end = end
    return times


def _split_segment(ir: TranscriptIR, op: PatchOperation, id_cursor: list[int]) -> str:
    seg = _find_segment(ir, op.seg_id)
    graphemes = split_graphemes(seg.text)
    word_groups: list[list[Any]] | None = None
    explicit_times: list[tuple[int, int]] | None = None
    orig_align_status = seg.ext.get("alignment_status")
    orig_aligner = seg.ext.get("aligner")

    if op.split_before_word is not None:
        if not seg.words:
            raise SubhueError(
                "PATCH_INVALID",
                f"split_before_word requires aligned word timestamps on {seg.id}",
            )
        if not (0 < op.split_before_word < len(seg.words)):
            raise SubhueError("PATCH_INVALID", "split_before_word out of range")
        word_groups = [
            [w.model_copy(deep=True) for w in seg.words[: op.split_before_word]],
            [w.model_copy(deep=True) for w in seg.words[op.split_before_word :]],
        ]
        if op.parts:
            if len(op.parts) != 2:
                raise SubhueError("PATCH_INVALID", "parts must have length 2 when combined with split_before_word")
            texts = [
                str(p.get("text")) if p.get("text") else _join_words_for_split(g, seg.language)
                for p, g in zip(op.parts, word_groups, strict=True)
            ]
        else:
            from ..postprocess.resegment import _slice_text_by_words

            sliced = _slice_text_by_words(seg.text, seg.words, word_groups)
            texts = sliced if sliced is not None else [_join_words_for_split(g, seg.language) for g in word_groups]
    elif op.parts:
        texts = [str(p.get("text", "")) for p in op.parts]
        explicit_times = _extract_explicit_part_times(op.parts)
    elif op.split_grapheme is not None:
        if not (0 < op.split_grapheme < len(graphemes)):
            raise SubhueError("PATCH_INVALID", "split_grapheme out of range")
        texts = ["".join(graphemes[: op.split_grapheme]), "".join(graphemes[op.split_grapheme :])]
    else:
        raise SubhueError("PATCH_INVALID", "split_segment requires split_before_word, split_grapheme, or parts")

    if len(texts) < 2 or any(t == "" for t in texts):
        raise SubhueError("PATCH_INVALID", "split_segment needs at least two non-empty parts")

    if word_groups is None and op.preserve_alignment and seg.words:
        mapped = _partition_words_by_texts(seg.words, texts)
        if mapped is not None:
            word_groups = [[w.model_copy(deep=True) for w in grp] for grp in mapped]

    if word_groups is not None and op.preserve_alignment:
        times = [(min(w.start_ms for w in g), max(w.end_ms for w in g)) for g in word_groups]
        timing_mode = "words"
    elif explicit_times is not None:
        times = explicit_times
        timing_mode = "manual"
    else:
        weights = [max(grapheme_len(t), 1) for t in texts]
        times = _split_times(seg.start_ms, seg.end_ms, weights)
        timing_mode = "coarse"

    orig_has_spans = bool(seg.color_spans)
    created: list[Segment] = []
    for idx, (text, (start, end)) in enumerate(zip(texts, times, strict=True)):
        part_meta = op.parts[idx] if op.parts else {}
        if idx == 0:
            target = seg
            target.text = text
            target.start_ms, target.end_ms = start, end
        else:
            target = Segment(
                id=_new_seg_id(ir, id_cursor),
                chapter_id=seg.chapter_id,
                start_ms=start,
                end_ms=end,
                text=text,
                language=seg.language,
                kind=seg.kind,
                text_source="manual",
                speaker_ids=list(seg.speaker_ids),
                track=seg.track,
            )
            created.append(target)
        target.color_spans = []
        if timing_mode == "words" and word_groups is not None:
            target.words = word_groups[idx]
            target.ext["alignment_status"] = (
                orig_align_status if orig_align_status in {"aligned", "interpolated"} else "aligned"
            )
            if orig_aligner is not None:
                target.ext["aligner"] = orig_aligner
        else:
            target.words = []
            target.ext["alignment_status"] = "coarse"
            if timing_mode == "manual":
                target.ext["align_note"] = "manual_timing"
        if part_meta.get("translation"):
            target.translations["zh-CN"] = part_meta["translation"]
        if orig_has_spans:
            target.ext["color_spans_dirty"] = True
        else:
            target.ext["color_spans_dirty"] = False
    insert_at = ir.segments.index(seg) + 1
    ir.segments[insert_at:insert_at] = created
    return f"split {seg.id} into {len(texts)} segments ({timing_mode})"


def apply_patch(
    ir: TranscriptIR,
    request: PatchRequest,
    *,
    structure_frozen: bool = False,
    min_next_seg_num: int | None = None,
    rebase_non_overlapping: bool = False,
    changed_since_base: set[str] | None = None,
) -> tuple[TranscriptIR, dict[str, Any]]:
    rebased_from: int | None = None
    if request.base_revision != ir.revision:
        non_structural_ops = {"set_translation", "set_translation_color_spans", "set_layout", "rename_speaker"}
        touched = {op.seg_id for op in request.operations if op.seg_id}
        overlaps = sorted(touched & changed_since_base) if changed_since_base else []
        can_rebase = (
            bool(rebase_non_overlapping)
            and not overlaps
            and all(op.op in non_structural_ops for op in request.operations)
        )
        if not can_rebase:
            reason = (
                f"overlapping edits on {', '.join(overlaps[:10])}"
                if overlaps
                else f"base_revision {request.base_revision} does not match current revision {ir.revision}"
            )
            raise SubhueError(
                "REVISION_CONFLICT",
                reason,
                hint="re-read the IR and retry with the current revision (or pass --rebase for non-overlapping translation ops)",
                details={
                    "current_revision": ir.revision,
                    "base_revision": request.base_revision,
                    "touched_seg_ids": sorted(touched)[:50],
                    **({"overlapping_seg_ids": overlaps[:50]} if overlaps else {}),
                },
            )
        rebased_from = request.base_revision
    allowed = {
        "translate_only": _TRANSLATE_ONLY_OPS,
        "reconcile_resolve": _RECONCILE_OPS,
        "proofread": _PROOFREAD_OPS,
    }[request.mode]
    new_ir = ir.model_copy(deep=True)
    id_cursor = [max(_max_seg_num(new_ir) + 1, int(min_next_seg_num or 1))]
    summaries: list[str] = []
    dirty_segments: list[dict[str, Any]] = []
    review_warnings: list[str] = []
    structural = False
    for op in request.operations:
        if op.op not in allowed:
            allowed_list = sorted(allowed)
            raise SubhueError(
                "PATCH_OP_FORBIDDEN",
                f"operation {op.op!r} is not allowed in mode {request.mode}",
                hint=f"allowed ops in mode {request.mode}: {', '.join(allowed_list)}",
                options=[{"id": name, "label": name, "command": None} for name in allowed_list],
                details={"mode": request.mode, "allowed_ops": allowed_list},
            )
        if op.op in {"merge_segments", "split_segment"}:
            if structure_frozen:
                raise SubhueError(
                    "STRUCTURE_FROZEN",
                    "segments are frozen after refine-timing; merge/split is not allowed",
                    hint="run `subhue unfreeze` to unlock structural edits, then re-run `subhue refine-timing` afterward",
                    options=[
                        {"id": "unfreeze", "label": "unlock structure edits", "command": ["subhue", "unfreeze"]},
                    ],
                )
            structural = True
        if op.op == "adopt_proposal":
            if structure_frozen:
                raise SubhueError(
                    "STRUCTURE_FROZEN",
                    "segments are frozen after refine-timing; adopt_proposal is not allowed",
                    hint="run `subhue unfreeze` to unlock structural edits, then re-run `subhue refine-timing` afterward",
                    options=[
                        {"id": "unfreeze", "label": "unlock structure edits", "command": ["subhue", "unfreeze"]},
                    ],
                )
            summaries.append(_adopt_proposal(new_ir, op, op.fields, id_cursor))
            structural = True
        elif op.op == "reject_proposal":
            if not op.proposal_id:
                raise SubhueError("PATCH_INVALID", "reject_proposal requires proposal_id")
            before = len(new_ir.reconcile_proposals)
            new_ir.reconcile_proposals = [p for p in new_ir.reconcile_proposals if p.proposal_id != op.proposal_id]
            if len(new_ir.reconcile_proposals) == before:
                raise SubhueError("PROPOSAL_NOT_FOUND", f"proposal not found: {op.proposal_id}")
            summaries.append(f"rejected proposal {op.proposal_id}")
        elif op.op == "set_translation":
            seg = _find_segment(new_ir, op.seg_id)
            if op.lang is None or op.text is None:
                raise SubhueError("PATCH_INVALID", "set_translation requires lang and text")
            seg.translations[op.lang] = op.text
            spans = op.translation_color_spans
            if spans is None:
                spans = op.color_spans
            if spans is not None:
                _validate_spans(spans, op.text, seg.id)
                seg.translation_color_spans[op.lang] = spans
            elif op.lang in seg.translation_color_spans:
                _validate_spans(seg.translation_color_spans[op.lang], op.text, seg.id)
            summaries.append(f"translated {seg.id} [{op.lang}]")
        elif op.op == "set_translation_color_spans":
            seg = _find_segment(new_ir, op.seg_id)
            if op.lang is None:
                raise SubhueError("PATCH_INVALID", "set_translation_color_spans requires lang")
            spans = op.translation_color_spans or []
            text = seg.translations.get(op.lang, "")
            _validate_spans(spans, text, seg.id)
            if spans:
                seg.translation_color_spans[op.lang] = spans
            else:
                seg.translation_color_spans.pop(op.lang, None)
            summaries.append(f"set translation colors for {seg.id} [{op.lang}]")
        elif op.op == "set_text":
            seg = _find_segment(new_ir, op.seg_id)
            if op.text is None:
                raise SubhueError("PATCH_INVALID", "set_text requires text")
            old_text = seg.text
            if (
                op.text == old_text
                and op.color_spans is None
                and op.kind is None
                and op.translation is None
                and op.translation_color_spans is None
            ):
                summaries.append(f"set text no-op for {seg.id}")
                continue
            seg.text = op.text
            word_sync_note: str | None = None
            if op.text != old_text and seg.words:
                new_tokens = op.text.split()
                if len(new_tokens) == len(seg.words):
                    for word_obj, new_tok in zip(seg.words, new_tokens, strict=True):
                        word_obj.text = new_tok
                    seg.ext.pop("words_dirty", None)
                    word_sync_note = f"synced {len(seg.words)} word(s)"
                else:
                    remapped = _remap_words_normalized(seg.words, new_tokens)
                    if remapped is not None:
                        old_count = len(seg.words)
                        seg.words = remapped
                        seg.ext.pop("words_dirty", None)
                        if seg.ext.get("alignment_status") == "stale":
                            seg.ext["alignment_status"] = "aligned"
                        word_sync_note = (
                            f"remapped {old_count} -> {len(remapped)} word(s) across punctuation/hyphenation/dashes"
                        )
                    else:
                        diff_res = _remap_words_diff(seg.words, new_tokens, seg.start_ms, seg.end_ms)
                        if diff_res is not None:
                            diff_words, reused_cnt, interp_cnt = diff_res
                            old_count = len(seg.words)
                            seg.words = diff_words
                            seg.ext.pop("words_dirty", None)
                            seg.ext["alignment_status"] = "interpolated" if interp_cnt > 0 else "aligned"
                            word_sync_note = (
                                f"diff-remapped {old_count} -> {len(diff_words)} word(s) "
                                f"({reused_cnt} reused, {interp_cnt} interpolated)"
                            )
                        else:
                            seg.ext["words_dirty"] = True
                            seg.ext["alignment_status"] = "stale"
                            word_sync_note = (
                                f"word count changed ({len(seg.words)} -> {len(new_tokens)}); marked alignment stale"
                            )
                            dirty_segments.append(
                                {
                                    "seg_id": seg.id,
                                    "alignment_status": "stale",
                                    "words_dirty": True,
                                    "reason": f"word count changed ({len(seg.words)} -> {len(new_tokens)})",
                                }
                            )
            if op.text != old_text and op.color_spans is None:
                if seg.color_spans:
                    new_len = grapheme_len(op.text)
                    clipped: list[ColorSpan] = []
                    for sp in seg.color_spans:
                        if sp.start_grapheme >= new_len:
                            continue
                        end_g = min(sp.end_grapheme, new_len)
                        if end_g > sp.start_grapheme:
                            clipped.append(
                                ColorSpan(
                                    start_grapheme=sp.start_grapheme,
                                    end_grapheme=end_g,
                                    colors=list(sp.colors),
                                )
                            )
                    seg.color_spans = clipped
                    seg.ext["color_spans_dirty"] = bool(clipped)
                else:
                    seg.ext["color_spans_dirty"] = False
            if op.color_spans is not None:
                _validate_spans(op.color_spans, op.text, seg.id)
                seg.color_spans = op.color_spans
                seg.ext["color_spans_dirty"] = False
            for lang, spans in seg.translation_color_spans.items():
                _validate_spans(spans, seg.translations.get(lang, ""), seg.id)
            tr_note: str | None = None
            if op.translation is not None:
                tr_lang = op.lang or "zh-CN"
                seg.translations[tr_lang] = op.translation
                tr_spans = op.translation_color_spans
                if tr_spans is not None:
                    _validate_spans(tr_spans, op.translation, seg.id)
                    seg.translation_color_spans[tr_lang] = tr_spans
                elif tr_lang in seg.translation_color_spans:
                    _validate_spans(seg.translation_color_spans[tr_lang], op.translation, seg.id)
                tr_note = f"translation[{tr_lang}]"
            elif op.translation_color_spans is not None:
                tr_lang = op.lang or "zh-CN"
                _validate_spans(op.translation_color_spans, seg.translations.get(tr_lang, ""), seg.id)
                if op.translation_color_spans:
                    seg.translation_color_spans[tr_lang] = op.translation_color_spans
                else:
                    seg.translation_color_spans.pop(tr_lang, None)
                tr_note = f"translation_color_spans[{tr_lang}]"
            if op.kind is not None:
                if op.kind not in _VALID_KINDS:
                    raise SubhueError(
                        "PATCH_INVALID",
                        f"invalid kind {op.kind!r}; expected one of {', '.join(sorted(_VALID_KINDS))}",
                    )
                seg.kind = cast(Literal["speech", "singing", "sound_event", "music"], op.kind)
                msg = f"set text and kind={op.kind} for {seg.id}"
            else:
                msg = f"set text for {seg.id}"
            if tr_note:
                msg = f"{msg} + {tr_note}"
            summaries.append(f"{msg} ({word_sync_note})" if word_sync_note else msg)
        elif op.op == "set_kind":
            seg = _find_segment(new_ir, op.seg_id)
            if op.kind is None or op.kind not in _VALID_KINDS:
                raise SubhueError(
                    "PATCH_INVALID",
                    f"set_kind requires kind in {', '.join(sorted(_VALID_KINDS))}",
                )
            seg.kind = cast(Literal["speech", "singing", "sound_event", "music"], op.kind)
            summaries.append(f"set kind={op.kind} for {seg.id}")
        elif op.op == "set_layout":
            seg = _find_segment(new_ir, op.seg_id)
            if op.orig_breaks is None and op.tr_breaks is None:
                raise SubhueError("PATCH_INVALID", "set_layout requires orig_breaks and/or tr_breaks")
            parts_msg: list[str] = []
            if op.orig_breaks is not None:
                max_g = grapheme_len(seg.text)
                cleaned = sorted({int(b) for b in op.orig_breaks})
                if any(b <= 0 or b >= max_g for b in cleaned):
                    raise SubhueError(
                        "PATCH_INVALID",
                        f"orig_breaks must be strictly inside (0, {max_g}) for {seg.id}",
                    )
                seg.layout.orig_breaks = cleaned
                parts_msg.append(f"orig_breaks={cleaned}")
            if op.tr_breaks is not None:
                lang = op.lang or "zh-CN"
                tr_text = seg.translations.get(lang, "")
                max_tr = grapheme_len(tr_text)
                cleaned_tr = sorted({int(b) for b in op.tr_breaks})
                if any(b <= 0 or b >= max_tr for b in cleaned_tr):
                    raise SubhueError(
                        "PATCH_INVALID",
                        f"tr_breaks must be strictly inside (0, {max_tr}) for {seg.id} [{lang}]",
                    )
                seg.layout.tr_breaks[lang] = cleaned_tr
                parts_msg.append(f"tr_breaks[{lang}]={cleaned_tr}")
            summaries.append(f"set layout ({', '.join(parts_msg)}) for {seg.id}")
        elif op.op == "set_color_spans":
            seg = _find_segment(new_ir, op.seg_id)
            spans = op.color_spans or []
            _validate_spans(spans, seg.text, seg.id)
            seg.color_spans = spans
            seg.ext["color_spans_dirty"] = False
            summaries.append(f"set color spans for {seg.id}")
        elif op.op == "set_speaker_ids":
            seg = _find_segment(new_ir, op.seg_id)
            if op.speaker_ids is None:
                raise SubhueError("PATCH_INVALID", "set_speaker_ids requires speaker_ids")
            for sid in op.speaker_ids:
                if sid not in new_ir.speakers:
                    raise SubhueError("SPEAKER_NOT_FOUND", f"unknown speaker: {sid}")
            seg.speaker_ids = list(op.speaker_ids)
            summaries.append(f"set speakers for {seg.id}")
        elif op.op == "rename_speaker":
            sid = op.speaker_id or op.from_speaker_id
            if not sid or sid not in new_ir.speakers:
                raise SubhueError("SPEAKER_NOT_FOUND", f"unknown speaker: {sid}")
            if op.name is not None:
                new_ir.speakers[sid].name = op.name
            if op.visual_cue is not None:
                new_ir.speakers[sid].visual_cue = op.visual_cue
            if op.color is not None:
                new_ir.speakers[sid].style = SpeakerStyle(
                    **{
                        **new_ir.speakers[sid].style.model_dump(),
                        "color": op.color,
                    }
                )
            summaries.append(f"renamed speaker {sid}")
        elif op.op == "add_speaker":
            if not op.speaker_id or not op.name:
                raise SubhueError("PATCH_INVALID", "add_speaker requires speaker_id and name")
            new_ir.speakers[op.speaker_id] = Speaker(
                name=op.name,
                visual_cue=op.visual_cue,
                style=SpeakerStyle(color=op.color or "#FFFFFF"),
            )
            summaries.append(f"added speaker {op.speaker_id}")
        elif op.op == "merge_speakers":
            if not op.from_speaker_id or not op.to_speaker_id:
                raise SubhueError("PATCH_INVALID", "merge_speakers requires from/to speaker ids")
            if op.to_speaker_id not in new_ir.speakers:
                raise SubhueError("SPEAKER_NOT_FOUND", f"unknown speaker: {op.to_speaker_id}")
            if op.from_speaker_id not in new_ir.speakers:
                raise SubhueError("SPEAKER_NOT_FOUND", f"unknown speaker: {op.from_speaker_id}")
            src_id = op.from_speaker_id
            dst_id = op.to_speaker_id
            for seg in new_ir.segments:
                if src_id in seg.speaker_ids:
                    new_ids: list[str] = []
                    for sid in seg.speaker_ids:
                        mapped = dst_id if sid == src_id else sid
                        if mapped not in new_ids:
                            new_ids.append(mapped)
                    seg.speaker_ids = new_ids
                for w in seg.words:
                    if w.speaker_id == src_id:
                        w.speaker_id = dst_id
            del new_ir.speakers[src_id]
            summaries.append(f"merged speaker {src_id} into {dst_id}")
        elif op.op == "merge_segments":
            summaries.append(_merge_segments(new_ir, op))
        elif op.op == "split_segment":
            summaries.append(_split_segment(new_ir, op, id_cursor))
        elif op.op == "delete_segment":
            raw_ids: list[str] = []
            if op.seg_ids:
                raw_ids.extend(op.seg_ids)
            if op.seg_id:
                raw_ids.append(op.seg_id)
            unique_ids = list(dict.fromkeys(raw_ids))
            if not unique_ids:
                raise SubhueError("PATCH_INVALID", "delete_segment requires seg_id or seg_ids")
            for sid in unique_ids:
                _find_segment(new_ir, sid)
            remove_set = set(unique_ids)
            new_ir.segments = [s for s in new_ir.segments if s.id not in remove_set]
            if len(unique_ids) == 1:
                summaries.append(f"deleted segment {unique_ids[0]} (preserved remaining seg_ids)")
            else:
                summaries.append(f"deleted {len(unique_ids)} segments (preserved remaining seg_ids)")
        elif op.op == "set_timing":
            seg = _find_segment(new_ir, op.seg_id)
            if op.start_ms is None and op.end_ms is None:
                raise SubhueError("PATCH_INVALID", "set_timing requires start_ms and/or end_ms")
            new_start = seg.start_ms if op.start_ms is None else max(0, int(op.start_ms))
            new_end = seg.end_ms if op.end_ms is None else max(0, int(op.end_ms))
            if new_end < new_start:
                raise SubhueError("PATCH_INVALID", f"set_timing end_ms ({new_end}) must be >= start_ms ({new_start})")
            old_start, old_end = seg.start_ms, seg.end_ms
            if seg.words:
                old_span = max(old_end - old_start, 1)
                new_span = new_end - new_start
                for w in seg.words:
                    rs = (w.start_ms - old_start) / old_span
                    re_ = (w.end_ms - old_start) / old_span
                    w.start_ms = max(new_start, min(new_end, round(new_start + rs * new_span)))
                    w.end_ms = max(w.start_ms, min(new_end, round(new_start + re_ * new_span)))
            seg.start_ms = new_start
            seg.end_ms = new_end
            seg.ext["alignment_status"] = "aligned"
            seg.ext["align_note"] = "manual_timing"
            seg.ext.pop("words_dirty", None)
            summaries.append(f"updated timing on {seg.id}: {old_start}-{old_end} -> {new_start}-{new_end}")
        elif op.op == "add_segment":
            if op.start_ms is None or op.end_ms is None or op.end_ms <= op.start_ms:
                raise SubhueError("PATCH_INVALID", "add_segment requires start_ms and end_ms with end_ms > start_ms")
            text_val = (op.text or "").strip()
            if not text_val:
                raise SubhueError("PATCH_INVALID", "add_segment requires non-empty text")
            kind_val = (op.kind or "speech").strip()
            if kind_val not in _VALID_KINDS:
                raise SubhueError("PATCH_INVALID", f"invalid segment kind: {kind_val!r}")
            new_id = _new_seg_id(new_ir, id_cursor)
            translations_map: dict[str, str] = {}
            if op.translation and op.translation.strip():
                translations_map[op.lang or "zh-CN"] = op.translation.strip()
            new_seg = Segment(
                id=new_id,
                start_ms=int(op.start_ms),
                end_ms=int(op.end_ms),
                text=text_val,
                language=op.lang if op.lang and not translations_map else new_ir.source.primary_language,
                kind=cast("Literal['speech', 'singing', 'sound_event', 'music']", kind_val),
                text_source="manual",
                speaker_ids=list(op.speaker_ids or []),
                track=max(0, int(op.track or 0)),
                translations=translations_map,
                ext={"alignment_status": "coarse", "align_note": "manual_timing"},
            )
            new_ir.segments.append(new_seg)
            new_ir.segments.sort(key=lambda s: (s.start_ms, s.end_ms, s.track, s.id))
            summaries.append(f"added {new_id} ({new_seg.start_ms}-{new_seg.end_ms}ms, track={new_seg.track})")
        elif op.op == "accept_review":
            seg = _find_segment(new_ir, op.seg_id)
            reason = (op.reason or "").strip()
            if not reason:
                raise SubhueError("PATCH_INVALID", "accept_review requires a non-empty reason")
            raw_codes = [str(c).strip() for c in (op.codes or ["*"]) if str(c).strip()]
            if not raw_codes:
                raw_codes = ["*"]
            existing_reviews = [
                entry
                for entry in (seg.ext.get("accepted_reviews") or [])
                if isinstance(entry, dict) and entry.get("code")
            ]
            by_code = {str(entry["code"]): dict(entry) for entry in existing_reviews}
            for code in raw_codes:
                by_code[code] = {"code": code, "reason": reason}
            seg.ext["accepted_reviews"] = list(by_code.values())
            seg_dur = max(0, seg.end_ms - seg.start_ms)
            if (
                {"STRETCHED_WORD", "ALIGN_COLLAPSED", "INTERNAL_WORD_GAP", "TIMING_SQUEEZE", "*"} & set(raw_codes)
            ) and (seg_dur > 10_000 or seg.ext.get("align_note") == "collapsed_span"):
                review_warnings.append(
                    f"waived alignment warning on {seg.id} ({seg_dur}ms); confirm via audio/review-clips that this is not a real timing misalignment"
                )
            summaries.append(f"accepted review on {seg.id} for {', '.join(raw_codes)} ({reason})")
        elif op.op == "clear_review":
            seg = _find_segment(new_ir, op.seg_id)
            existing_reviews = [
                entry
                for entry in (seg.ext.get("accepted_reviews") or [])
                if isinstance(entry, dict) and entry.get("code")
            ]
            if not op.codes or "*" in op.codes:
                seg.ext.pop("accepted_reviews", None)
                summaries.append(f"cleared all accepted reviews on {seg.id}")
            else:
                drop = {str(c).strip() for c in op.codes if str(c).strip()}
                kept = [e for e in existing_reviews if str(e["code"]) not in drop]
                if kept:
                    seg.ext["accepted_reviews"] = kept
                else:
                    seg.ext.pop("accepted_reviews", None)
                summaries.append(f"cleared accepted review {', '.join(sorted(drop))} on {seg.id}")
        else:
            raise SubhueError("PATCH_OP_UNKNOWN", f"unknown operation: {op.op}")
    new_ir.revision = ir.revision + 1
    try:
        TranscriptIR.model_validate(new_ir.model_dump(mode="json"))
    except Exception as exc:
        raise SubhueError("SCHEMA_INVALID", f"patch produced invalid IR: {exc}") from exc
    summary_out: dict[str, Any] = {
        "mode": request.mode,
        "operations": len(request.operations),
        "summaries": summaries,
        "structural_changed": structural,
        "revision": new_ir.revision,
        "proposal_count": len(new_ir.reconcile_proposals),
        "next_seg_num": id_cursor[0],
    }
    if dirty_segments:
        from .ir import is_segment_alignment_dirty

        # Reconcile dirty_segments against final segment states (e.g., set_text followed by set_timing).
        seg_by_id = {s.id: s for s in new_ir.segments}
        reconciled_dirty = [
            d
            for d in dirty_segments
            if (cur_seg := seg_by_id.get(str(d.get("seg_id") or ""))) is not None
            and is_segment_alignment_dirty(cur_seg)
        ]
        if reconciled_dirty:
            summary_out["dirty_segments"] = reconciled_dirty
    if review_warnings:
        summary_out["warnings"] = review_warnings
    if rebased_from is not None:
        summary_out["rebased_from_revision"] = rebased_from
    return new_ir, summary_out
