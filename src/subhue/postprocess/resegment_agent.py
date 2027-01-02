"""Agent-guided resegmentation protocol (prepare word-indexed proposals and apply boundaries)."""

from __future__ import annotations

import itertools
from pathlib import Path
from typing import Any

from ..schema.ir import Segment, TranscriptIR, Word
from .prosody import ProsodyFeature, extract_boundary_prosody_with_meta
from .resegment_dp import solve_dp_word_groups
from .resegment_text import (
    _build_contiguous_runs,
    _collect_run_words_and_tokens,
    _is_cjk_text,
    _join_words_fallback,
    _new_segment_id,
    _slice_text_by_words,
)
from .sbd import BoundaryProb, BoundaryScorer, score_word_streams


def prepare_agent_resegment(
    ir: TranscriptIR,
    *,
    include_singing: bool = False,
    only_long: bool = False,
    long_ms: int = 7000,
    max_duration_ms: int = 5500,
    pause_ms: int = 450,
    min_duration_ms: int = 600,
    max_chars: int = 0,
    use_boundary_model: bool = True,
    boundary_model: str | Path | None = None,
    boundary_scorer: BoundaryScorer | None = None,
    use_prosody: bool = True,
    audio_path: str | Path | None = None,
    shot_cuts: list[int] | None = None,
    cfg: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Return word-indexed segments plus DP-suggested cue groups and boundary warnings."""
    items: list[dict[str, Any]] = []
    global_idx = 0
    eligible_segs: list[Segment] = []
    seg_global_offset: dict[str, int] = {}
    for seg in ir.segments:
        if not include_singing and seg.kind == "singing":
            continue
        eligible_segs.append(seg)
        seg_global_offset[seg.id] = global_idx
        dur = max(0, seg.end_ms - seg.start_ms)
        if only_long and dur <= long_ms:
            global_idx += len(seg.words)
            continue
        word_entries = []
        for idx, w in enumerate(seg.words):
            word_entries.append({"i": idx, "g": global_idx, "text": w.text, "start_ms": w.start_ms, "end_ms": w.end_ms})
            global_idx += 1
        items.append(
            {
                "seg_id": seg.id,
                "start_ms": seg.start_ms,
                "end_ms": seg.end_ms,
                "duration_ms": dur,
                "kind": seg.kind,
                "language": seg.language,
                "text": seg.text,
                "word_count": len(seg.words),
                "words": word_entries,
            }
        )

    # Compute DP suggestions across contiguous word-aligned eligible runs.
    runs = _build_contiguous_runs(
        eligible_segs,
        include_singing=include_singing,
        default_language=ir.source.primary_language,
    )
    score_items: list[tuple[list[str], bool]] = []
    run_payloads: list[tuple[list[Segment], bool, list[tuple[Segment, Word]], list[str]]] = []
    for run_segs, run_cjk in runs:
        stream, tokens, _slices = _collect_run_words_and_tokens(run_segs, sort_each=False)
        run_payloads.append((run_segs, run_cjk, stream, tokens))
        score_items.append((tokens, run_cjk))

    scorer_mode = "disabled"
    run_probs: list[list[BoundaryProb] | None] = [None] * len(runs)
    if (use_boundary_model or boundary_scorer is not None) and score_items:
        run_probs, scorer_mode = score_word_streams(
            score_items,
            model_dir=boundary_model,
            cfg=cfg,
            scorer=boundary_scorer,
        )

    prosody_mode = "disabled"
    prosody_meta: dict[str, Any] = {"confidence": 1.0, "snr_db": None, "engine": "none"}
    run_prosody: list[list[ProsodyFeature] | None] = [None] * len(runs)
    if use_prosody and run_payloads:
        run_prosody, prosody_mode, prosody_meta = extract_boundary_prosody_with_meta(
            audio_path, [[w for _, w in stream] for _rs, _cjk, stream, _tok in run_payloads]
        )
    prosody_conf = float(prosody_meta.get("confidence", 1.0))

    item_ranges = [
        (seg_global_offset[it["seg_id"]], seg_global_offset[it["seg_id"]] + int(it["word_count"]))
        for it in items
        if it["word_count"] > 0
    ]

    def _overlaps_items(g_from: int, g_to: int) -> bool:
        if not only_long:
            return True
        return any(g_from < r_hi and g_to >= r_lo for r_lo, r_hi in item_ranges)

    suggested_groups: list[dict[str, Any]] = []
    boundary_warnings: list[dict[str, Any]] = []
    for run_idx, (run_segs, run_cjk, stream, tokens) in enumerate(run_payloads):
        if not stream:
            continue
        base_g = seg_global_offset[run_segs[0].id]
        eff_max_chars = max_chars if max_chars > 0 else (24 if run_cjk else 68)
        words_only = [w for _, w in stream]
        ranges, b_scores, b_reasons = solve_dp_word_groups(
            words_only,
            tokens,
            max_duration_ms=max_duration_ms,
            pause_ms=pause_ms,
            min_duration_ms=min_duration_ms,
            max_chars=eff_max_chars,
            cjk=run_cjk,
            neural_probs=run_probs[run_idx],
            prosody_features=run_prosody[run_idx],
            prosody_confidence=prosody_conf,
            shot_cuts=shot_cuts,
        )
        for lo, hi in ranges:
            g_from = base_g + lo
            g_to = base_g + hi - 1
            if not _overlaps_items(g_from, g_to):
                continue
            grp_toks = [t.strip() for t in tokens[lo:hi] if t.strip()]
            txt = "".join(grp_toks) if run_cjk else " ".join(grp_toks)
            start_ms = min(w.start_ms for w in words_only[lo:hi])
            end_ms = max(w.end_ms for w in words_only[lo:hi])
            end_score = round(b_scores[hi], 2) if hi < len(b_scores) else None
            end_reason = b_reasons[hi] if hi < len(b_reasons) else "stream_end"
            suggested_groups.append(
                {
                    "from": g_from,
                    "to": g_to,
                    "start_ms": start_ms,
                    "end_ms": end_ms,
                    "duration_ms": max(0, end_ms - start_ms),
                    "chars": len(txt),
                    "boundary_score": end_score,
                    "boundary_reason": end_reason,
                    "text": txt,
                }
            )
            if hi < len(b_scores):
                if end_reason == "inside_brackets":
                    boundary_warnings.append(
                        {
                            "code": "CROSS_CUE_BRACKET_SPLIT",
                            "after_word_g": g_to,
                            "boundary_score": end_score,
                            "left_tail": tokens[hi - 1],
                            "right_head": tokens[hi],
                        }
                    )
                elif b_scores[hi] < 0.0:
                    boundary_warnings.append(
                        {
                            "code": "LOW_SCORE_BREAK",
                            "after_word_g": g_to,
                            "boundary_score": end_score,
                            "boundary_reason": end_reason,
                            "left_tail": tokens[hi - 1],
                            "right_head": tokens[hi],
                        }
                    )

    out: dict[str, Any] = {
        "base_revision": ir.revision,
        "segment_count": len(items),
        "global_word_count": global_idx,
        "scorer_mode": scorer_mode,
        "prosody_scorer": prosody_mode,
        "segments": items,
        "suggested_groups": suggested_groups,
        "boundary_warnings": boundary_warnings,
        "schema_hint": (
            'Provide {"base_revision": N, "splits": [{"seg_id": "seg_0001", "split_before_words": [6]}]} '
            'or {"base_revision": N, "groups": [{"from": 0, "to": 4}, {"from": 5, "to": 10}, {"from": 11, "to": 16}]}. '
            "IMPORTANT: 'from' and 'to' are BOTH INCLUSIVE global word indices (g); contiguous groups must start "
            "each group at prev.to + 1 (not prev.to). Also accepts [seg_id, word_index] pairs, e.g. "
            '{"from": ["seg_0014", 0], "to": ["seg_0015", 2]}.'
        ),
    }
    if only_long:
        out["only_long"] = True
        out["long_ms"] = long_ms
    return out


def _join_word_group_text(seg_words: list[tuple[Segment, Any]], *, cjk: bool) -> str:
    tokens = [str(w.text).strip() for _, w in seg_words if str(w.text).strip()]
    return "".join(tokens) if cjk else " ".join(tokens)


def apply_agent_resegment(
    ir: TranscriptIR,
    boundaries: dict[str, Any],
    *,
    include_singing: bool = False,
) -> dict[str, Any]:
    """Apply deterministic agent-chosen word-boundary splits or cross-segment regrouping."""
    from ..schema.response import SubhueError

    if not isinstance(boundaries, dict):
        raise SubhueError("PATCH_INVALID", "boundaries JSON must be an object")
    if "base_revision" in boundaries and boundaries["base_revision"] is not None:
        base_rev = int(boundaries["base_revision"])
        if base_rev != ir.revision:
            raise SubhueError(
                "REVISION_CONFLICT",
                f"base_revision {base_rev} does not match current revision {ir.revision}",
                details={"current_revision": ir.revision, "base_revision": base_rev},
            )
    splits_spec = boundaries.get("splits")
    groups_spec = boundaries.get("groups")
    if bool(splits_spec) == bool(groups_spec):
        raise SubhueError(
            "PATCH_INVALID",
            "boundaries JSON must provide exactly one of non-empty 'splits' or 'groups'",
        )

    before_count = len(ir.segments)
    existing_ids = {s.id for s in ir.segments}
    new_segments: list[Segment] = []
    changed_count = 0
    lineage: list[dict[str, Any]] = []
    cross_chunk_joins: list[dict[str, Any]] = []

    if splits_spec:
        split_map: dict[str, list[int]] = {}
        for entry in splits_spec:
            if not isinstance(entry, dict) or not entry.get("seg_id"):
                raise SubhueError("PATCH_INVALID", "each split entry requires seg_id and split_before_words")
            sid = str(entry["seg_id"])
            raw_idxs = entry.get("split_before_words") or []
            if not isinstance(raw_idxs, list):
                raise SubhueError("PATCH_INVALID", f"split_before_words must be a list for {sid}")
            split_map[sid] = sorted({int(x) for x in raw_idxs})

        seg_ids_in_ir = {s.id for s in ir.segments}
        for sid in split_map:
            if sid not in seg_ids_in_ir:
                raise SubhueError("SEGMENT_NOT_FOUND", f"segment not found: {sid}")

        for seg in ir.segments:
            cuts = split_map.get(seg.id)
            if not cuts or (not include_singing and seg.kind == "singing"):
                new_segments.append(seg)
                continue
            if not seg.words:
                raise SubhueError("PATCH_INVALID", f"segment {seg.id} has no aligned words to split")
            for idx in cuts:
                if not (0 < idx < len(seg.words)):
                    raise SubhueError(
                        "PATCH_INVALID",
                        f"split_before_words index {idx} out of range for {seg.id} ({len(seg.words)} words)",
                    )
            bounds = [0, *cuts, len(seg.words)]
            word_groups = [seg.words[a:b] for a, b in itertools.pairwise(bounds)]
            cjk = _is_cjk_text(seg.text, seg.language or ir.source.primary_language)
            texts = _slice_text_by_words(seg.text, seg.words, word_groups)
            if texts is None:
                texts = [_join_words_fallback(g, cjk=cjk) for g in word_groups]
            for part_idx, (grp, txt) in enumerate(zip(word_groups, texts, strict=True)):
                start = min(w.start_ms for w in grp)
                end = max(w.end_ms for w in grp)
                if part_idx == 0:
                    clone = seg.model_copy(deep=True)
                    clone.text = txt
                    clone.raw_text = txt
                    clone.words = [w.model_copy(deep=True) for w in grp]
                    clone.start_ms = start
                    clone.end_ms = end
                    clone.color_spans = []
                    clone.layout.orig_breaks = []
                    if clone.translations:
                        clone.ext["translations_dirty"] = True
                    clone.ext["resegmented"] = True
                    clone.ext["resegment_strategy"] = "agent"
                    new_segments.append(clone)
                else:
                    new_id = _new_segment_id(existing_ids, len(existing_ids) + 1)
                    ext: dict[str, Any] = {
                        "resegmented": True,
                        "resegment_strategy": "agent",
                        "alignment_status": seg.ext.get("alignment_status") or "aligned",
                    }
                    if seg.ext.get("aligner") is not None:
                        ext["aligner"] = seg.ext["aligner"]
                    new_segments.append(
                        Segment(
                            id=new_id,
                            chapter_id=seg.chapter_id,
                            start_ms=start,
                            end_ms=end,
                            text=txt,
                            raw_text=txt,
                            language=seg.language,
                            kind=seg.kind,
                            text_source=seg.text_source,
                            speaker_ids=list(seg.speaker_ids),
                            track=seg.track,
                            words=[w.model_copy(deep=True) for w in grp],
                            ext=ext,
                        )
                    )
            changed_count += len(word_groups) - 1
    else:
        # Cross-segment word-cursor regrouping using inclusive [from, to] ranges.
        stream: list[tuple[Segment, Any]] = []
        pos_index: dict[tuple[str, int], int] = {}
        untouched: list[Segment] = []
        for seg in ir.segments:
            if not include_singing and seg.kind == "singing":
                untouched.append(seg)
                continue
            if not seg.words:
                raise SubhueError(
                    "PATCH_INVALID",
                    f"agent regrouping requires aligned words on segment {seg.id}",
                )
            for w_idx, w in enumerate(seg.words):
                pos_index[(seg.id, w_idx)] = len(stream)
                stream.append((seg, w))

        def _resolve_cursor(val: Any, label: str) -> int:
            if isinstance(val, int) and not isinstance(val, bool):
                if not (0 <= val < len(stream)):
                    raise SubhueError(
                        "PATCH_INVALID",
                        f"global word cursor '{label}' out of range: {val} (0..{len(stream) - 1})",
                    )
                return val
            if not isinstance(val, (list, tuple)) or len(val) != 2:
                raise SubhueError("PATCH_INVALID", f"group '{label}' must be global int or [seg_id, word_index]")
            key = (str(val[0]), int(val[1]))
            if key not in pos_index:
                raise SubhueError("PATCH_INVALID", f"invalid group '{label}' cursor: {val!r}")
            return pos_index[key]

        if not isinstance(groups_spec, list) or not groups_spec:
            raise SubhueError("PATCH_INVALID", "'groups' must be a non-empty list of {'from': ..., 'to': ...} objects")
        last_end = -1
        built: list[Segment] = []
        for grp_idx, entry in enumerate(groups_spec):
            if not isinstance(entry, dict) or "from" not in entry or "to" not in entry:
                raise SubhueError("PATCH_INVALID", f"group #{grp_idx} requires 'from' and 'to' cursors")
            lo = _resolve_cursor(entry["from"], "from")
            hi = _resolve_cursor(entry["to"], "to")
            if hi < lo:
                raise SubhueError("PATCH_INVALID", f"group #{grp_idx} has 'to' before 'from'")
            if lo <= last_end:
                raise SubhueError(
                    "PATCH_INVALID",
                    f"group #{grp_idx} overlaps or precedes previous group "
                    f"(got from={lo}, prev to={last_end}; 'to' is inclusive, so next group must start at {last_end + 1})",
                )
            if grp_idx == 0 and lo != 0:
                raise SubhueError(
                    "PATCH_INVALID",
                    f"groups must start at global word index 0 (got {lo}); missing leading word(s) 0..{lo - 1}",
                )
            if grp_idx > 0 and lo != last_end + 1:
                raise SubhueError(
                    "PATCH_INVALID",
                    f"gap between group #{grp_idx - 1} (ends at {last_end}) and group #{grp_idx} (starts at {lo}); "
                    f"missing word(s) {last_end + 1}..{lo - 1}",
                )
            last_end = hi
            chunk = stream[lo : hi + 1]
            anchor = chunk[0][0]
            cjk = _is_cjk_text(anchor.text, anchor.language or ir.source.primary_language)
            same_source = all(s.id == anchor.id for s, _ in chunk)
            words_copy = [w.model_copy(deep=True) for _, w in chunk]
            if same_source and len(words_copy) == len(anchor.words):
                sliced = _slice_text_by_words(anchor.text, anchor.words, [words_copy])
                txt = sliced[0] if sliced else _join_word_group_text(chunk, cjk=cjk)
            else:
                txt = _join_word_group_text(chunk, cjk=cjk)
            start = min(w.start_ms for w in words_copy)
            end = max(w.end_ms for w in words_copy)
            speakers: list[str] = []
            source_seg_ids: list[str] = []
            for s, _ in chunk:
                if s.id not in source_seg_ids:
                    source_seg_ids.append(s.id)
                for sid in s.speaker_ids:
                    if sid not in speakers:
                        speakers.append(sid)
            seg_id = _new_segment_id(existing_ids, len(existing_ids) + 1)
            existing_ids.add(seg_id)
            ext: dict[str, Any] = {
                "resegmented": True,
                "resegment_strategy": "agent",
                "alignment_status": anchor.ext.get("alignment_status") or "aligned",
                "lineage": {"source_seg_ids": source_seg_ids, "global_word_range": [lo, hi + 1]},
            }
            if anchor.ext.get("aligner") is not None:
                ext["aligner"] = anchor.ext["aligner"]
            if len(source_seg_ids) > 1:
                cross_chunk_joins.append(
                    {
                        "seg_id": seg_id,
                        "source_seg_ids": source_seg_ids,
                        "hint": "verify punctuation and casing across joined chunk boundary",
                    }
                )
            lineage.append({"seg_id": seg_id, "source_seg_ids": source_seg_ids, "global_word_range": [lo, hi + 1]})
            built.append(
                Segment(
                    id=seg_id,
                    chapter_id=anchor.chapter_id,
                    start_ms=start,
                    end_ms=end,
                    text=txt,
                    raw_text=txt,
                    language=anchor.language,
                    kind=anchor.kind,
                    text_source=anchor.text_source,
                    speaker_ids=speakers,
                    track=anchor.track,
                    words=words_copy,
                    ext=ext,
                )
            )
        if stream and last_end != len(stream) - 1:
            raise SubhueError(
                "PATCH_INVALID",
                f"groups must end at global word index {len(stream) - 1} (got {last_end}); "
                f"missing trailing word(s) {last_end + 1}..{len(stream) - 1}",
            )
        new_segments = [*untouched, *built]
        changed_count = max(0, len(built) - (before_count - len(untouched)))

    ir.segments = sorted(new_segments, key=lambda s: (s.start_ms, s.track, s.id))
    res: dict[str, Any] = {
        "before_segments": before_count,
        "after_segments": len(ir.segments),
        "split_segments": changed_count,
        "strategy": "agent",
    }
    if lineage:
        res["lineage"] = lineage
    if cross_chunk_joins:
        res["cross_chunk_joins"] = cross_chunk_joins
    return res
