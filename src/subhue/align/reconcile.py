from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from rapidfuzz import fuzz

from ..schema.ir import Segment, TranscriptIR
from .color_markup import parse_reference
from .phonetic import PhoneticToken, phonetic_tokens

MATCH_THRESHOLD = 0.58
MAX_ROUNDS = 8
MAX_SPAN_MS = 180_000


@dataclass
class StreamToken:
    phonetic: str
    ref_line: int | None
    seg_index: int | None
    start_grapheme: int = 0
    end_grapheme: int = 0
    start_ms: int | None = None


@dataclass
class MatchRecord:
    ref_line: int
    seg_index: int
    score: float
    tokens: int


@dataclass
class ReconcileResult:
    proposals: list[dict[str, Any]]
    summary: dict[str, Any]
    unmatched_ref_lines: list[int] = field(default_factory=list)


def _similarity(a: str, b: str) -> float:
    if not a or not b:
        return 0.0
    if a == b:
        return 1.0
    if len(a) >= 2 and len(b) >= 2 and a[0] == b[0] and abs(len(a) - len(b)) <= 2 and a.startswith(b[:2]):
        return 0.82
    return fuzz.ratio(a, b) / 100.0


def smith_waterman(
    ref: list[StreamToken],
    seg: list[StreamToken],
    *,
    masked_ref: set[int],
    masked_seg: set[int],
    match_score: float = 2.0,
    mismatch_penalty: float = -1.2,
    gap_penalty: float = -0.9,
    max_span_ms: int = MAX_SPAN_MS,
    span_penalty: float = -4.0,
) -> list[tuple[int, int, float]]:
    n, m = len(ref), len(seg)
    if n == 0 or m == 0:
        return []
    score = [[0.0] * (m + 1) for _ in range(n + 1)]
    trace = [[0] * (m + 1) for _ in range(n + 1)]
    best = (0.0, 0, 0)
    for i in range(1, n + 1):
        if i - 1 in masked_ref:
            continue
        r = ref[i - 1].phonetic
        row = score[i]
        prev_row = score[i - 1]
        for j in range(1, m + 1):
            if j - 1 in masked_seg:
                continue
            s = seg[j - 1].phonetic
            sim = _similarity(r, s)
            if sim >= MATCH_THRESHOLD:
                diag = prev_row[j - 1] + match_score * sim
                if i >= 2 and j >= 2 and trace[i - 1][j - 1] == 1:
                    prev_ref = ref[i - 2].ref_line
                    cur_ref = ref[i - 1].ref_line
                    prev_ms = seg[j - 2].start_ms
                    cur_ms = seg[j - 1].start_ms
                    if (
                        prev_ref is not None
                        and cur_ref is not None
                        and prev_ms is not None
                        and cur_ms is not None
                        and abs(cur_ref - prev_ref) <= 1
                        and (cur_ms < prev_ms or cur_ms - prev_ms > max_span_ms)
                    ):
                        diag += span_penalty
            else:
                diag = prev_row[j - 1] + mismatch_penalty
            up = prev_row[j] + gap_penalty
            left = row[j - 1] + gap_penalty
            val = 0.0
            direction = 0
            if diag > val:
                val, direction = diag, 1
            if up > val:
                val, direction = up, 2
            if left > val:
                val, direction = left, 3
            row[j] = val
            trace[i][j] = direction
            if val > best[0]:
                best = (val, i, j)
    if best[0] <= 0:
        return []
    i, j = best[1], best[2]
    path: list[tuple[int, int, float]] = []
    while i > 0 and j > 0 and score[i][j] > 0:
        direction = trace[i][j]
        if direction == 1:
            sim = _similarity(ref[i - 1].phonetic, seg[j - 1].phonetic)
            if sim >= MATCH_THRESHOLD:
                path.append((i - 1, j - 1, sim))
            i -= 1
            j -= 1
        elif direction == 2:
            i -= 1
        elif direction == 3:
            j -= 1
        else:
            break
    path.reverse()
    return path


def _flatten_reference(
    entries: list[dict[str, Any]],
    language: str | None = None,
) -> tuple[list[StreamToken], list[list[PhoneticToken]]]:
    stream: list[StreamToken] = []
    per_line: list[list[PhoneticToken]] = []
    for line_idx, entry in enumerate(entries):
        tokens = phonetic_tokens(entry["text"], language=entry.get("language") or language)
        per_line.append(tokens)
        for tok in tokens:
            stream.append(
                StreamToken(
                    phonetic=tok.phonetic,
                    ref_line=line_idx,
                    seg_index=None,
                    start_grapheme=tok.start_grapheme,
                    end_grapheme=tok.end_grapheme,
                )
            )
    return stream, per_line


def _flatten_segments(
    segments: list[Segment], language: str | None
) -> tuple[list[StreamToken], list[list[PhoneticToken]]]:
    stream: list[StreamToken] = []
    per_seg: list[list[PhoneticToken]] = []
    for seg_idx, seg in enumerate(segments):
        tokens = phonetic_tokens(seg.text, language=seg.language or language)
        per_seg.append(tokens)
        for tok in tokens:
            stream.append(
                StreamToken(
                    phonetic=tok.phonetic,
                    ref_line=None,
                    seg_index=seg_idx,
                    start_grapheme=tok.start_grapheme,
                    end_grapheme=tok.end_grapheme,
                    start_ms=seg.start_ms,
                )
            )
    return stream, per_seg


def _color_speaker_mismatch(entry: dict[str, Any], segs: list[Segment]) -> bool:
    spans = entry.get("color_spans") or []
    if not spans:
        return False
    max_colors = max(len(span.get("colors") or []) for span in spans)
    if max_colors <= 1:
        return False
    speakers = {sid for seg in segs for sid in seg.speaker_ids}
    colors = {c for span in spans for c in (span.get("colors") or [])}
    if speakers and len(speakers) < len(colors):
        return True
    return bool(not speakers and len(segs) == 1 and max_colors > 1)


def propose_matches(
    ir: TranscriptIR,
    reference_text: str,
    *,
    ref_format: str = "inline",
    default_kind: str = "singing",
    inherit_source_kind: bool = False,
) -> ReconcileResult:
    from .color_markup import interleaved_hint

    entries = parse_reference(reference_text, default_kind=default_kind, ref_format=ref_format)
    if not entries:
        return ReconcileResult([], {"ref_lines": 0, "proposals": 0, "ref_format": ref_format})
    hint = interleaved_hint(reference_text) if ref_format == "inline" else None
    language = ir.source.primary_language
    ref_stream, per_ref = _flatten_reference(entries, language)
    seg_stream, _per_seg = _flatten_segments(ir.segments, language)

    masked_ref: set[int] = set()
    masked_seg: set[int] = set()
    matches: list[MatchRecord] = []
    for rnd in range(MAX_ROUNDS):
        path = smith_waterman(ref_stream, seg_stream, masked_ref=masked_ref, masked_seg=masked_seg)
        if not path or (rnd >= 1 and len(path) < 2):
            break
        for ri, si, sim in path:
            rt = ref_stream[ri]
            st = seg_stream[si]
            if rt.ref_line is None or st.seg_index is None:
                continue
            matches.append(
                MatchRecord(
                    ref_line=rt.ref_line,
                    seg_index=st.seg_index,
                    score=sim,
                    tokens=1,
                )
            )
            masked_ref.add(ri)
            masked_seg.add(si)

    ref_to_segs: dict[int, dict[int, list[float]]] = {}
    seg_to_refs: dict[int, dict[int, list[float]]] = {}
    for rec in matches:
        ref_to_segs.setdefault(rec.ref_line, {}).setdefault(rec.seg_index, []).append(rec.score)
        seg_to_refs.setdefault(rec.seg_index, {}).setdefault(rec.ref_line, []).append(rec.score)

    matched_refs = set(ref_to_segs)
    unmatched = [i for i in range(len(entries)) if i not in matched_refs]
    text_counts: dict[str, int] = {}
    for entry in entries:
        text_counts[entry["text"]] = text_counts.get(entry["text"], 0) + 1

    claimed_segs: set[int] = set()
    claimed_refs: set[int] = set()
    proposals: list[dict[str, Any]] = []

    def ref_score_ratio(ref_idx: int, segs: list[int]) -> float:
        total_tokens = len(per_ref[ref_idx])
        matched_tokens = sum(len(ref_to_segs.get(ref_idx, {}).get(s, [])) for s in segs)
        if total_tokens == 0:
            return 0.0
        avg_sim = sum(sum(ref_to_segs[ref_idx][s]) for s in segs if s in ref_to_segs.get(ref_idx, {})) / max(
            matched_tokens, 1
        )
        coverage = min(matched_tokens / total_tokens, 1.0)
        return round(min(1.0, coverage * (0.5 + 0.5 * avg_sim)), 4)

    def make_flags(entry: dict[str, Any], segs: list[Segment], score: float) -> list[str]:
        flags: list[str] = []
        if score < 0.65:
            flags.append("low_phonetic_score")
        if text_counts.get(entry["text"], 0) > 1:
            flags.append("repeated_ref_lines")
        if _color_speaker_mismatch(entry, segs):
            flags.append("color_speaker_count_mismatch")
        return flags

    def line_payload(entry: dict[str, Any], segs: list[Segment] | None = None) -> dict[str, Any]:
        kind = entry.get("kind", default_kind)
        if inherit_source_kind and segs:
            src_kinds = {s.kind for s in segs}
            if len(src_kinds) == 1:
                kind = next(iter(src_kinds))
            elif "singing" not in src_kinds and "speech" in src_kinds:
                kind = "speech"
        return {
            "ref_line_id": entry["ref_line_id"],
            "text": entry["text"],
            "kind": kind,
            "color_spans": entry.get("color_spans") or [],
            "translation": entry.get("translation"),
            "translation_color_spans": entry.get("translation_color_spans"),
            "start_ms": entry.get("start_ms"),
            "end_ms": entry.get("end_ms"),
        }

    proposal_index = 1

    def add_proposal(mapping_type: str, seg_indices: list[int], ref_indices: list[int]) -> None:
        nonlocal proposal_index
        segs = [ir.segments[i] for i in sorted(set(seg_indices))]
        for idx in seg_indices:
            claimed_segs.add(idx)
        for idx in ref_indices:
            claimed_refs.add(idx)
        span = max((s.end_ms for s in segs), default=0) - min((s.start_ms for s in segs), default=0)
        score = min(ref_score_ratio(r, seg_indices) for r in ref_indices)
        flags: list[str] = []
        for r in ref_indices:
            for flag in make_flags(entries[r], segs, score):
                if flag not in flags:
                    flags.append(flag)
        if span > MAX_SPAN_MS and len(ref_indices) == 1 and len(seg_indices) > 1:
            flags.append("wide_time_span")
        proposals.append(
            {
                "proposal_id": f"prop_{proposal_index:03d}",
                "mapping_type": mapping_type,
                "source_segment_ids": [s.id for s in segs],
                "match_score": score,
                "flags": flags,
                "proposed_lines": [line_payload(entries[r], segs) for r in ref_indices],
            }
        )
        proposal_index += 1

    # Keep N:1 merges only when every contributing segment maps solely to that ref line.
    for ref_idx in sorted(ref_to_segs):
        segs = sorted(ref_to_segs[ref_idx])
        if (
            len(segs) > 1
            and ref_idx not in claimed_refs
            and all(s not in claimed_segs for s in segs)
            and all(len(seg_to_refs[s]) == 1 for s in segs)
        ):
            add_proposal("N:1", segs, [ref_idx])

    # For a ref spanning multiple multi-ref segments, assign it to its strongest segment so
    # adjacent segments can still emit clean 1:N proposals instead of collapsing to 1:1.
    effective_seg_to_refs: dict[int, list[int]] = {}
    for ref_idx, seg_scores in ref_to_segs.items():
        if ref_idx in claimed_refs:
            continue
        candidates = [(s, scores) for s, scores in seg_scores.items() if s not in claimed_segs]
        if not candidates:
            continue
        if len(candidates) == 1:
            best_seg = candidates[0][0]
        else:
            best_seg = max(candidates, key=lambda kv: (len(kv[1]), sum(kv[1]), -kv[0]))[0]
        effective_seg_to_refs.setdefault(best_seg, []).append(ref_idx)

    for seg_idx in sorted(effective_seg_to_refs):
        refs = sorted(r for r in effective_seg_to_refs[seg_idx] if r not in claimed_refs)
        if len(refs) > 1 and seg_idx not in claimed_segs:
            add_proposal("1:N", [seg_idx], refs)

    for seg_idx in sorted(effective_seg_to_refs):
        if seg_idx in claimed_segs:
            continue
        refs = sorted(r for r in effective_seg_to_refs[seg_idx] if r not in claimed_refs)
        if len(refs) == 1:
            add_proposal("1:1", [seg_idx], refs)

    unmatched = [i for i in range(len(entries)) if i not in claimed_refs]
    seg_start_by_id = {s.id: s.start_ms for s in ir.segments}
    proposals.sort(key=lambda p: min(seg_start_by_id.get(sid, 0) for sid in p["source_segment_ids"]) or 0)
    for idx, prop in enumerate(proposals, start=1):
        prop["proposal_id"] = f"prop_{idx:03d}"
    summary: dict[str, Any] = {
        "ref_lines": len(entries),
        "ref_format": ref_format,
        "segments": len(ir.segments),
        "proposals": len(proposals),
        "matched_ref_lines": len(claimed_refs),
        "unmatched_ref_lines": [entries[i]["ref_line_id"] for i in unmatched],
        "proposal_types": {
            "1:1": sum(1 for p in proposals if p["mapping_type"] == "1:1"),
            "1:N": sum(1 for p in proposals if p["mapping_type"] == "1:N"),
            "N:1": sum(1 for p in proposals if p["mapping_type"] == "N:1"),
        },
    }
    if hint:
        summary["warnings"] = [hint]
    return ReconcileResult(
        proposals=proposals,
        summary=summary,
        unmatched_ref_lines=unmatched,
    )
