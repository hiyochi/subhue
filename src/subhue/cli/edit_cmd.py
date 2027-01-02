from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path
from typing import Any

import typer

from ..core.config import load_config
from ..core.workspace import STAGE_ORDER, Workspace, read_json, read_snapshot_json, write_json_atomic
from ..export.fonts import check_fonts, font_search_dirs
from ..postprocess.linter import lint_ir
from ..schema.ir import TranscriptIR, migrate_ir
from ..schema.patch import PatchRequest, apply_patch
from ..schema.response import SubhueError
from .common import (
    guarded,
    load_glossary,
    load_latest,
    project_dir,
    record_stage_metric,
    require_fresh,
    stale_summary,
    translated_glossary_terms,
    workspace_required,
)


def _pick_fresh_stage(ws: Workspace, candidates: tuple[str, ...]) -> str | None:
    ws.refresh_stale()
    stages = ws.manifest.get("stages", {})
    first_existing: str | None = None
    for candidate in candidates:
        if not ws.has_stage(candidate):
            continue
        if first_existing is None:
            first_existing = candidate
        if not stages.get(candidate, {}).get("stale"):
            return candidate
    return first_existing


def _find_seg_stage(ws: Workspace, *, with_ref: bool = False, compact: bool = False) -> str:
    if with_ref:
        chosen = _pick_fresh_stage(ws, ("02_proposed", "03_resolved"))
        if chosen:
            return chosen
    if compact:
        chosen = _pick_fresh_stage(
            ws, ("07_formatted", "06_translated", "05_timed", "04_aligned", "03_resolved", "02_proposed", "01_raw")
        )
        if chosen:
            return chosen
    ws.refresh_stale()
    stages = ws.manifest.get("stages", {})
    for candidate in reversed(STAGE_ORDER):
        if ws.has_stage(candidate) and not stages.get(candidate, {}).get("stale"):
            return candidate
    stage = ws.latest_stage()
    if not stage:
        raise SubhueError("STAGE_MISSING", "no transcript snapshots found; run transcribe first")
    return stage


def _segment_timing_anomalies(seg) -> list[str]:
    """Return lightweight anomaly flags for stretched words, long pauses, or >8s cues."""
    flags: list[str] = []
    dur = max(0, seg.end_ms - seg.start_ms)
    if seg.kind in {"speech", "singing"} and dur > 8000:
        flags.append("long_cue")
    if seg.words:
        ordered = sorted(seg.words, key=lambda w: (w.start_ms, w.end_ms))
        if any((w.end_ms - w.start_ms) >= 3000 for w in ordered):
            flags.append("stretched_word")
        if any((ordered[i + 1].start_ms - ordered[i].end_ms) >= 2000 for i in range(len(ordered) - 1)):
            flags.append("internal_word_gap")
    return flags


def _load_compare_candidates(ws: Workspace) -> list[tuple[str, list[Any]]]:
    """Load saved compare/*.json candidate IR segments sorted by provider name."""
    compare_dir = ws.run_dir / "compare"
    if not compare_dir.is_dir():
        return []
    out: list[tuple[str, list[Any]]] = []
    for path in sorted(compare_dir.glob("*.json")):
        try:
            raw = read_json(path)
            cand_ir = TranscriptIR.model_validate(raw)
        except Exception:
            continue
        prov_name = str(cand_ir.source.provider or path.stem)
        segs = [s for s in cand_ir.segments if s.text.strip()]
        out.append((prov_name, segs))
    return out


def _segment_compare_map(seg: Any, candidates: list[tuple[str, list[Any]]]) -> dict[str, dict[str, Any]]:
    """Build per-provider overlapping candidate comparison entry for one segment."""
    import difflib

    from .compare_helpers import (
        _is_proper_noun_variant,
        _normalize_compare_text,
    )

    b_norm = _normalize_compare_text(seg.text)
    b_joined = "".join(ch for ch in b_norm if ch.isalnum())
    b_toks = seg.text.split()
    b_n = ["".join(ch.lower() for ch in t if ch.isalnum()) for t in b_toks]
    out: dict[str, dict[str, Any]] = {}
    for prov_name, csegs in candidates:
        overlapping = [c for c in csegs if min(seg.end_ms, c.end_ms) > max(seg.start_ms, c.start_ms)]
        if not overlapping:
            overlapping = [c for c in csegs if c.end_ms >= seg.start_ms - 500 and c.start_ms <= seg.end_ms + 500]
        cand_text = " ".join(c.text.strip() for c in overlapping if c.text.strip())
        c_norm = _normalize_compare_text(cand_text)
        if b_norm == c_norm:
            diff_kind = "equal"
        else:
            c_joined = "".join(ch for ch in c_norm if ch.isalnum())
            if b_joined == c_joined:
                diff_kind = "formatting"
            else:
                c_toks = cand_text.split()
                c_n = ["".join(ch.lower() for ch in t if ch.isalnum()) for t in c_toks]
                op_pairs = [
                    (" ".join(b_toks[i1:i2]), " ".join(c_toks[j1:j2]))
                    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, b_n, c_n).get_opcodes()
                    if tag != "equal" and b_n[i1:i2] != c_n[j1:j2]
                ]
                if op_pairs and all(_is_proper_noun_variant(bl, cl) for bl, cl in op_pairs):
                    diff_kind = "proper_noun_variant"
                else:
                    diff_kind = "content"
        out[prov_name] = {"text": cand_text, "diff_kind": diff_kind}
    return out


def _seg_payload(
    seg,
    *,
    include_words: bool = False,
    compare_candidates: list[tuple[str, list[Any]]] | None = None,
) -> dict[str, Any]:
    data = seg.model_dump(mode="json", exclude={"words"} if not include_words else None)
    anomalies = _segment_timing_anomalies(seg)
    if anomalies:
        data["timing_anomalies"] = anomalies
    if compare_candidates:
        data["compare"] = _segment_compare_map(seg, compare_candidates)
    if include_words:
        data["words"] = [w.model_dump(mode="json") for w in seg.words]
    return data


def _parse_window(window: str | None, total: int) -> tuple[int, int]:
    if not window:
        return 0, total
    if ":" not in window:
        raise SubhueError("BAD_WINDOW", f"window must be START:END, got {window!r}")
    a, _, b = window.partition(":")
    try:
        start = int(a) if a else 0
        end = int(b) if b else total
    except ValueError as exc:
        raise SubhueError("BAD_WINDOW", f"invalid window: {window!r}") from exc
    start = max(0, start)
    end = min(total, end)
    if end < start:
        raise SubhueError("BAD_WINDOW", f"window end before start: {window!r}")
    return start, end


def _impl_view(
    video: str | None,
    work_dir: str | None,
    with_ref: bool = False,
    compact: bool = False,
    window: str | None = None,
    context: int = 5,
    lang: str = "zh-CN",
    with_words: bool = False,
    stage: str | None = None,
    untranslated_only: bool = False,
    limit: int | None = None,
    with_compare: bool = False,
) -> dict[str, Any]:
    import time

    t0_view = time.perf_counter()
    ws = workspace_required(video, work_dir)
    if stage is not None:
        if stage not in STAGE_ORDER:
            raise SubhueError(
                "BAD_STAGE",
                f"unknown stage: {stage!r}",
                details={"options": list(STAGE_ORDER)},
            )
        if not ws.has_stage(stage):
            raise SubhueError("STAGE_MISSING", f"stage {stage} not found in workspace")
    else:
        stage = _find_seg_stage(ws, with_ref=with_ref, compact=compact)
    ir = ws.load_stage(stage)
    if with_ref:
        proposals = []
        for prop in ir.reconcile_proposals:
            segs = [s for s in ir.segments if s.id in prop.source_segment_ids]
            proposals.append(
                {
                    "proposal_id": prop.proposal_id,
                    "mapping_type": prop.mapping_type,
                    "match_score": prop.match_score,
                    "flags": prop.flags,
                    "source_segments": [
                        {
                            "id": s.id,
                            "start_ms": s.start_ms,
                            "end_ms": s.end_ms,
                            "text": s.text,
                            "kind": s.kind,
                            "speaker_ids": s.speaker_ids,
                            "color_spans": [c.model_dump() for c in s.color_spans],
                        }
                        for s in segs
                    ],
                    "proposed_lines": [p.model_dump(mode="json") for p in prop.proposed_lines],
                }
            )
        return {
            "ok": True,
            "stage": stage,
            "revision": ir.revision,
            "proposals": proposals,
            "summary": ws.manifest.get("reconcile_summary"),
            "speakers": {k: v.model_dump(mode="json") for k, v in ir.speakers.items()},
            "next": 'apply `subhue patch --file <patch.json>` with {"mode": "reconcile_resolve", "base_revision": '
            + str(ir.revision)
            + "}",
        }
    total = len(ir.segments)
    start, end = _parse_window(window, total)
    compare_candidates = _load_compare_candidates(ws) if with_compare else []
    if compact:
        if untranslated_only:
            from ..postprocess.linter import _is_delivery_excluded

            untr_indices = [
                idx
                for idx, s in enumerate(ir.segments)
                if s.text.strip() and not _is_delivery_excluded(s) and not (s.translations.get(lang) or "").strip()
            ]
            total_untranslated = len(untr_indices)
            if limit is not None and limit > 0:
                selected_indices = untr_indices[:limit]
            else:
                selected_indices = untr_indices[start:end] if window else untr_indices
            window_segs = [ir.segments[idx] for idx in selected_indices]
            first_idx = selected_indices[0] if selected_indices else total
            last_idx = selected_indices[-1] + 1 if selected_indices else total
            context_segs = ir.segments[max(0, first_idx - context) : first_idx]
            lookahead_segs = ir.segments[last_idx : min(total, last_idx + 3)]
            remaining_untranslated = max(0, total_untranslated - len(selected_indices))
        else:
            total_untranslated = None
            remaining_untranslated = None
            context_segs = ir.segments[max(0, start - context) : start]
            raw_window = ir.segments[start:end]
            if limit is not None and limit > 0:
                window_segs = raw_window[:limit]
                lookahead_segs = ir.segments[start + len(window_segs) : min(total, start + len(window_segs) + 3)]
            else:
                window_segs = raw_window
                lookahead_segs = ir.segments[end : min(total, end + 3)]
        unclosed_quotes: list[str] = []
        for open_ch, close_ch in (("“", "”"), ("‘", "’"), ("《", "》"), ("「", "」"), ("『", "』")):
            joined_ctx = "".join(s.translations.get(lang, "") for s in context_segs)
            if joined_ctx.count(open_ch) > joined_ctx.count(close_ch):
                unclosed_quotes.append(f"{open_ch}{close_ch}")
        next_hint = (
            'apply `subhue patch --file <patch.json>` with {"mode": "translate_only", "base_revision": '
            + str(ir.revision)
            + "}"
        )
        if stage == "04_aligned":
            next_hint = "run `subhue refine-timing` (or `subhue unfreeze` later if structure changes are needed) before translating"
        elif stage in {"01_raw", "02_proposed", "03_resolved"}:
            next_hint = "optionally run `subhue reconcile` / `subhue align` / `subhue refine-timing` before translating"
        glossary_data = load_glossary(ws.project_dir, ws=ws)
        prior_term_translations: dict[str, dict[str, str]] = {}
        tracked_terms = [t for t in glossary_data if isinstance(t, str) and len(t.strip()) >= 2]
        if tracked_terms:
            lowered_terms = [(t, t.lower()) for t in tracked_terms]
            for seg_item in ir.segments:
                tr_val = (seg_item.translations.get(lang) or "").strip()
                if not tr_val:
                    continue
                seg_low = seg_item.text.lower()
                for orig_term, low_term in lowered_terms:
                    if orig_term in prior_term_translations:
                        continue
                    if low_term in seg_low:
                        prior_term_translations[orig_term] = {
                            "sample_seg_id": seg_item.id,
                            "sample_text": seg_item.text,
                            "sample_translation": tr_val,
                        }
        compact_payload: dict[str, Any] = {
            "ok": True,
            "stage": stage,
            "revision": ir.revision,
            "total_segments": total,
            "window": {"start": start, "end": end},
            "glossary": glossary_data,
            "context": [{"id": s.id, "text": s.text, "translations": s.translations} for s in context_segs],
            "segments": [
                {
                    "id": s.id,
                    "start_ms": s.start_ms,
                    "end_ms": s.end_ms,
                    "duration_ms": max(0, s.end_ms - s.start_ms),
                    "orig_cps": round(len(s.text) / ((s.end_ms - s.start_ms) / 1000.0), 2)
                    if s.end_ms > s.start_ms
                    else None,
                    **(
                        {
                            "tr_cps": round(
                                len(s.translations[lang]) / ((s.end_ms - s.start_ms) / 1000.0),
                                2,
                            )
                        }
                        if s.end_ms > s.start_ms and s.translations.get(lang)
                        else {}
                    ),
                    "text": s.text,
                    "kind": s.kind,
                    "speaker_ids": s.speaker_ids,
                    "track": s.track,
                    "color_spans": [c.model_dump() for c in s.color_spans],
                    "alignment_status": s.ext.get("alignment_status"),
                    **({"words_dirty": True} if s.ext.get("words_dirty") else {}),
                    **({"timing_anomalies": _anom} if (_anom := _segment_timing_anomalies(s)) else {}),
                    "word_count": len(s.words),
                    "translations": s.translations,
                    "translation_color_spans": {
                        k: [c.model_dump() for c in v] for k, v in s.translation_color_spans.items()
                    },
                    **({"compare": _segment_compare_map(s, compare_candidates)} if compare_candidates else {}),
                    **({"words": [[w.text, w.start_ms, w.end_ms] for w in s.words]} if with_words else {}),
                }
                for s in window_segs
            ],
            "lookahead": [{"id": s.id, "text": s.text} for s in lookahead_segs],
            "target_language": lang,
            "next": next_hint,
        }
        if untranslated_only:
            compact_payload["untranslated_only"] = True
            compact_payload["total_untranslated"] = total_untranslated
            compact_payload["remaining_untranslated"] = remaining_untranslated
        if unclosed_quotes:
            compact_payload["unclosed_quotes_in_context"] = unclosed_quotes
        if prior_term_translations:
            compact_payload["prior_term_translations"] = prior_term_translations
        anomaly_seg_ids = [s.id for s in window_segs if _segment_timing_anomalies(s)]
        if anomaly_seg_ids:
            compact_payload["timing_anomaly_seg_ids"] = anomaly_seg_ids
        if with_compare:
            compact_payload["compare_providers"] = [name for name, _ in compare_candidates]
        record_stage_metric(
            ws,
            "view",
            duration_ms=round((time.perf_counter() - t0_view) * 1000),
            extra={"stage": stage, "compact": True},
        )
        return compact_payload
    start, end = _parse_window(window, total)
    full_payload: dict[str, Any] = {
        "ok": True,
        "stage": stage,
        "revision": ir.revision,
        "total_segments": total,
        "media": ir.media.model_dump(mode="json"),
        "source": ir.source.model_dump(mode="json"),
        "speakers": {k: v.model_dump(mode="json") for k, v in ir.speakers.items()},
        "segments": [
            _seg_payload(s, include_words=with_words, compare_candidates=compare_candidates or None)
            for s in ir.segments[start:end]
        ],
    }
    if with_compare:
        full_payload["compare_providers"] = [name for name, _ in compare_candidates]
    record_stage_metric(
        ws,
        "view",
        duration_ms=round((time.perf_counter() - t0_view) * 1000),
        extra={"stage": stage, "compact": False},
    )
    return full_payload


def _fmt_ms_tc(ms: int) -> str:
    h, rem = divmod(max(0, int(ms)), 3_600_000)
    m, rem = divmod(rem, 60_000)
    s, milli = divmod(rem, 1000)
    return f"{h:02d}:{m:02d}:{s:02d}.{milli:03d}" if h else f"{m:02d}:{s:02d}.{milli:03d}"


_USER_REVIEW_CODES = {
    "HALLUCINATION",
    "REPEAT_LOOP",
    "ZERO_DURATION",
    "STRETCHED_WORD",
    "ALIGN_COLLAPSED",
    "ALIGN_LONG_CUE",
    "ALIGNMENT_STALE",
    "LOW_CONFIDENCE",
}


def _impl_inspect(
    video: str | None,
    work_dir: str | None,
    codes: str | None = None,
    limit: int = 50,
    emit_patch: str | None = None,
    unmatched_emit_patch: str | None = None,
    unmatched_ids: str | None = None,
) -> dict[str, Any]:
    ws = workspace_required(video, work_dir)
    stage, ir = load_latest(ws)
    result = lint_ir(ir)
    wanted = {c.strip() for c in codes.split(",") if c.strip()} if codes else None
    issues = [i for i in result["issues"] if wanted is None or i["code"] in wanted]
    by_seg: dict[str, list[dict[str, Any]]] = {}
    for issue in issues:
        if issue["seg_id"]:
            by_seg.setdefault(issue["seg_id"], []).append(issue)
    seg_index = {s.id: idx for idx, s in enumerate(ir.segments)}
    items = []
    for seg_id, seg_issues in list(by_seg.items())[:limit]:
        idx = seg_index.get(seg_id)
        seg = ir.segments[idx] if idx is not None else None
        prev_ctx = None
        next_ctx = None
        if idx is not None:
            if idx > 0:
                p = ir.segments[idx - 1]
                prev_ctx = {"id": p.id, "text": p.text}
            if idx + 1 < len(ir.segments):
                n = ir.segments[idx + 1]
                next_ctx = {"id": n.id, "text": n.text}
        issue_codes = {i["code"] for i in seg_issues}
        needs_user_review = bool(issue_codes & _USER_REVIEW_CODES)
        items.append(
            {
                "seg_id": seg_id,
                "timecode": f"{_fmt_ms_tc(seg.start_ms)}–{_fmt_ms_tc(seg.end_ms)}" if seg else None,
                "needs_user_review": needs_user_review,
                "suggested_action": "confirm_with_user" if needs_user_review else "auto_fix_and_recheck",
                "context": {"prev": prev_ctx, "next": next_ctx},
                "segment": _seg_payload(seg) if seg else None,
                "issues": seg_issues,
            }
        )
    transcribe_report = ws.manifest.get("transcribe_report") or {}
    suspects = list(transcribe_report.get("keyterms_suspects") or [])
    echoes = list(transcribe_report.get("keyterms_echoes") or [])
    glossary_data = load_glossary(ws.project_dir, ws=ws)
    from ..providers.base import find_glossary_variant_hits

    variant_hits = find_glossary_variant_hits(glossary_data, [(s.id, s.text) for s in ir.segments])
    resp: dict[str, Any] = {
        "ok": True,
        "stage": stage,
        "revision": ir.revision,
        "counts": result["counts"],
        "coverage": result["coverage"],
        "total_issues": len(issues),
        "user_review_count": sum(1 for item in items if item["needs_user_review"]),
        "items": items,
    }
    if suspects:
        resp["keyterms_suspects"] = suspects
    if echoes:
        resp["keyterms_echoes"] = echoes
    if variant_hits:
        resp["glossary_variant_hits"] = variant_hits

    # Compact spotlight queue for host-agent proofreading (only flagged high-value segments).
    spotlight: dict[str, dict[str, Any]] = {}

    def _add_spotlight(sid: str, reason: str, detail: Any = None) -> None:
        idx = seg_index.get(sid)
        if idx is None:
            return
        seg = ir.segments[idx]
        entry = spotlight.get(sid)
        if entry is None:
            prev_txt = ir.segments[idx - 1].text if idx > 0 else None
            next_txt = ir.segments[idx + 1].text if idx + 1 < len(ir.segments) else None
            entry: dict[str, Any] = {
                "seg_id": sid,
                "timecode": f"{_fmt_ms_tc(seg.start_ms)}–{_fmt_ms_tc(seg.end_ms)}",
                "text": seg.text,
                "prev_text": prev_txt,
                "next_text": next_txt,
                "reasons": [],
            }
            spotlight[sid] = entry
        reasons_list: list[str] = entry["reasons"]
        if reason not in reasons_list:
            reasons_list.append(reason)
        if detail is not None:
            details_list: list[Any] = entry.setdefault("details", [])
            details_list.append(detail)

    for item in suspects:
        if isinstance(item, dict) and item.get("seg_id"):
            _add_spotlight(str(item["seg_id"]), "keyterm_suspect", item)
    for item in echoes:
        if isinstance(item, dict) and item.get("seg_id"):
            _add_spotlight(str(item["seg_id"]), "keyterm_echo", item)
    for item in variant_hits:
        if isinstance(item, dict) and item.get("seg_id"):
            _add_spotlight(str(item["seg_id"]), "glossary_variant", item)
    for issue in issues:
        if issue.get("code") == "LOW_CONFIDENCE" and issue.get("seg_id"):
            _add_spotlight(
                str(issue["seg_id"]), "low_confidence", issue.get("low_confidence_words") or issue.get("message")
            )
    if spotlight:
        ordered_ids = sorted(spotlight, key=lambda sid: seg_index.get(sid, 0))
        resp["proofread_queue"] = [spotlight[sid] for sid in ordered_ids[:limit]]
    if emit_patch:
        repeat_del_ids = sorted(
            {i["seg_id"] for i in result["issues"] if i["code"] == "REPEAT_LOOP" and i.get("seg_id")}
        )
        echo_seg_ids = sorted({str(e["seg_id"]) for e in echoes if e.get("seg_id")})
        ops: list[dict[str, Any]] = []
        if repeat_del_ids:
            ops.append({"op": "delete_segment", "seg_ids": repeat_del_ids})
        draft = {
            "base_revision": ir.revision,
            "mode": "proofread",
            "operations": ops,
        }
        out_path = Path(emit_patch).expanduser()
        write_json_atomic(out_path, draft)
        stale_ids = sorted(
            {i["seg_id"] for i in result["issues"] if i["code"] == "ALIGNMENT_STALE" and i.get("seg_id")}
        )
        resp["emitted_patch"] = {
            "path": str(out_path),
            "operations": len(ops),
            "delete_segment_ids": repeat_del_ids,
            "echo_segment_ids": echo_seg_ids,
            "stale_alignment_seg_ids": stale_ids,
            "hint": (
                "review before running `subhue patch --file <path>`"
                + (f"; check echo_segment_ids ({', '.join(echo_seg_ids[:5])})" if echo_seg_ids else "")
                + (f"; then run `subhue align --scoped --only-stale --stage {stage}`" if stale_ids else "")
            ),
        }
    if unmatched_emit_patch:
        unm_path = ws.run_dir / "unmatched_candidates.json"
        if not unm_path.is_file():
            raise SubhueError(
                "FILE_NOT_FOUND",
                f"unmatched candidates not found: {unm_path}",
                hint="run `subhue align-lyrics --for <video> --ref <lyrics.txt> --scan-unmatched auto` first",
            )
        unm_doc = read_json(unm_path)
        all_cands = list(unm_doc.get("candidates") or [])
        wanted_ids = {x.strip() for x in unmatched_ids.split(",") if x.strip()} if unmatched_ids else None
        selected = [c for c in all_cands if wanted_ids is None or str(c.get("id") or "") in wanted_ids]
        unm_ops = [
            {
                "op": "add_segment",
                "start_ms": int(c["start_ms"]),
                "end_ms": int(c["end_ms"]),
                "text": str(c.get("text") or "").strip(),
                "kind": str(c.get("suggested_kind") or "speech"),
                "track": int(c.get("suggested_track") or 0),
            }
            for c in selected
            if str(c.get("text") or "").strip() and int(c.get("end_ms") or 0) > int(c.get("start_ms") or 0)
        ]
        draft_unm = {
            "base_revision": ir.revision,
            "mode": "proofread",
            "operations": unm_ops,
        }
        out_unm = Path(unmatched_emit_patch).expanduser()
        write_json_atomic(out_unm, draft_unm)
        resp["unmatched_patch"] = {
            "path": str(out_unm),
            "operations": len(unm_ops),
            "selected_ids": [str(c.get("id")) for c in selected],
            "hint": f"review and apply with `subhue patch --for <video> --file {out_unm}`",
        }
    return resp


def _build_patch_preview(
    old_ir: TranscriptIR, new_ir: TranscriptIR, request: PatchRequest
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Build per-op before/after context preview and detect newly introduced adjacent duplicate texts."""
    old_map = {s.id: s for s in old_ir.segments}
    new_map = {s.id: s for s in new_ir.segments}
    new_order = list(new_ir.segments)
    new_idx = {s.id: idx for idx, s in enumerate(new_order)}
    old_by_track: dict[int, list[Any]] = {}
    new_by_track: dict[int, list[Any]] = {}
    for s in old_ir.segments:
        old_by_track.setdefault(s.track, []).append(s)
    for s in new_order:
        new_by_track.setdefault(s.track, []).append(s)

    changes: list[dict[str, Any]] = []
    for op in request.operations:
        if op.op not in {"set_text", "set_translation", "set_timing"} or not op.seg_id:
            continue
        old_s = old_map.get(op.seg_id)
        new_s = new_map.get(op.seg_id)
        if new_s is None:
            continue
        idx = new_idx[new_s.id]
        prev_txt = new_order[idx - 1].text if idx > 0 else None
        next_txt = new_order[idx + 1].text if idx + 1 < len(new_order) else None
        if op.op == "set_text":
            changes.append(
                {
                    "op": op.op,
                    "seg_id": op.seg_id,
                    "old": old_s.text if old_s else None,
                    "new": new_s.text,
                    "prev_text": prev_txt,
                    "next_text": next_txt,
                }
            )
        elif op.op == "set_translation":
            lang = op.lang or "zh-CN"
            changes.append(
                {
                    "op": op.op,
                    "seg_id": op.seg_id,
                    "lang": lang,
                    "old": old_s.translations.get(lang) if old_s else None,
                    "new": new_s.translations.get(lang),
                    "prev_text": new_order[idx - 1].translations.get(lang) if idx > 0 else None,
                    "next_text": new_order[idx + 1].translations.get(lang) if idx + 1 < len(new_order) else None,
                }
            )
        elif op.op == "set_timing":
            changes.append(
                {
                    "op": op.op,
                    "seg_id": op.seg_id,
                    "old": [old_s.start_ms, old_s.end_ms] if old_s else None,
                    "new": [new_s.start_ms, new_s.end_ms],
                    "prev_text": prev_txt,
                    "next_text": next_txt,
                }
            )

    old_adj_dups: set[tuple[str, str]] = set()
    for segs in old_by_track.values():
        segs.sort(key=lambda s: (s.start_ms, s.end_ms, s.id))
        for a, b in itertools.pairwise(segs):
            if a.text.strip() and a.text.strip() == b.text.strip():
                old_adj_dups.add((a.id, b.id))

    dup_warnings: list[dict[str, Any]] = []
    for track, segs in new_by_track.items():
        segs.sort(key=lambda s: (s.start_ms, s.end_ms, s.id))
        for a, b in itertools.pairwise(segs):
            txt = a.text.strip()
            if txt and txt == b.text.strip() and (a.id, b.id) not in old_adj_dups:
                dup_warnings.append(
                    {
                        "code": "ADJACENT_DUPLICATE_TEXT",
                        "track": track,
                        "seg_ids": [a.id, b.id],
                        "text": txt,
                        "message": f"patch introduces identical adjacent text on {a.id} and {b.id}",
                    }
                )
    return changes, dup_warnings


def _impl_patch(
    video: str | None,
    work_dir: str | None,
    file: str,
    dry_run: bool = False,
    rebase: bool = False,
    realign_stale: bool = False,
) -> dict[str, Any]:
    import time

    t0_patch = time.perf_counter()
    ws = workspace_required(video, work_dir)
    if file == "-":
        raw_text = sys.stdin.read()
        if not raw_text.strip():
            raise SubhueError("PATCH_INVALID", "stdin is empty; expected patch JSON")
        try:
            raw = json.loads(raw_text)
            request = PatchRequest.model_validate(raw)
        except Exception as exc:
            raise SubhueError("PATCH_INVALID", f"invalid patch from stdin: {exc}") from exc
    else:
        path = Path(file).expanduser()
        if not path.is_file():
            raise SubhueError("PATCH_FILE_NOT_FOUND", f"patch file not found: {path}")
        try:
            raw = read_json(path)
            request = PatchRequest.model_validate(raw)
        except Exception as exc:
            raise SubhueError("PATCH_INVALID", f"invalid patch: {exc}") from exc
    mode = request.mode
    if mode == "reconcile_resolve":
        base_stage = _pick_fresh_stage(ws, ("03_resolved", "02_proposed", "01_raw"))
        if base_stage is None:
            raise SubhueError("STAGE_MISSING", "no stage available for reconcile_resolve")
        target_stage = "03_resolved"
    else:
        if mode == "translate_only":
            base_stage = _pick_fresh_stage(ws, ("06_translated", "05_timed"))
            if base_stage is None:
                raise SubhueError(
                    "STRUCTURE_NOT_FROZEN",
                    "translate_only requires refine-timing to complete first (05_timed)",
                    hint="run `subhue refine-timing`",
                )
            target_stage = "06_translated"
        else:
            base_stage = _pick_fresh_stage(
                ws, ("06_translated", "05_timed", "04_aligned", "03_resolved", "02_proposed", "01_raw")
            )
            if base_stage is None:
                raise SubhueError("STAGE_MISSING", "no stage available for proofread")
            if base_stage in {"06_translated", "05_timed"}:
                target_stage = "06_translated"
            elif base_stage == "04_aligned":
                target_stage = "04_aligned"
            else:
                target_stage = "03_resolved"

    def _apply_with_conflict_diff(ir: TranscriptIR, frozen: bool) -> tuple[TranscriptIR, dict[str, Any]]:
        diff_info: dict[str, Any] | None = None
        changed_set: set[str] | None = None
        if request.base_revision != ir.revision:
            try:
                prev_ir = _state_at_rev(ws, request.base_revision)
                diff_info = _diff_irs(prev_ir, ir)
                changed_set = (
                    {c["seg_id"] for c in diff_info["changed"]} | set(diff_info["added"]) | set(diff_info["removed"])
                )
            except Exception:
                diff_info = None
                changed_set = None
        try:
            return apply_patch(
                ir,
                request,
                structure_frozen=frozen,
                min_next_seg_num=ws.next_seg_num(),
                rebase_non_overlapping=rebase,
                changed_since_base=changed_set,
            )
        except SubhueError as exc:
            if exc.error_code == "REVISION_CONFLICT" and diff_info is not None:
                exc.details["diff_since_base"] = {
                    "changed_seg_ids": [c["seg_id"] for c in diff_info["changed"][:50]],
                    "added_seg_ids": diff_info["added"][:50],
                    "removed_seg_ids": diff_info["removed"][:50],
                }
            raise

    if dry_run:
        if base_stage != "01_raw":
            require_fresh(ws, base_stage)
        ir = ws.load_stage(base_stage)
        frozen = bool(ws.manifest.get("frozen"))
        new_ir, summary = _apply_with_conflict_diff(ir, frozen)
        changes_preview, dup_warnings = _build_patch_preview(ir, new_ir, request)
        dry_out: dict[str, Any] = {
            "ok": True,
            "dry_run": True,
            "workspace": str(ws.run_dir),
            "base_stage": base_stage,
            "target_stage": target_stage,
            "revision": new_ir.revision,
            **summary,
        }
        if changes_preview:
            dry_out["changes_preview"] = changes_preview
        if dup_warnings:
            dry_out["duplicate_warnings"] = dup_warnings
            dry_out["warnings"] = [w["message"] for w in dup_warnings]
        return dry_out
    with ws.lock():
        ws.load_manifest()
        if base_stage != "01_raw":
            require_fresh(ws, base_stage)
        ir = ws.load_stage(base_stage)
        frozen = bool(ws.manifest.get("frozen"))
        new_ir, summary = _apply_with_conflict_diff(ir, frozen)
        _changes_preview, dup_warnings = _build_patch_preview(ir, new_ir, request)
        ws.record_next_seg_num(int(summary.get("next_seg_num") or 1))
        rev = len(ws.list_patch_revs()) + 1
        ws.record_patch(
            rev, raw if isinstance(raw, dict) else request.model_dump(), ir, new_ir, target_stage=target_stage
        )
        ws.write_stage(target_stage, new_ir)
    record_stage_metric(
        ws,
        "patch",
        duration_ms=round((time.perf_counter() - t0_patch) * 1000),
        extra={"mode": mode, "operations": len(request.operations), "target_stage": target_stage},
    )
    patch_resp: dict[str, Any] = {
        "ok": True,
        "workspace": str(ws.run_dir),
        "base_stage": base_stage,
        "target_stage": target_stage,
        "patch_rev": rev,
        **summary,
        "stale": stale_summary(ws),
    }
    if dup_warnings:
        patch_resp["duplicate_warnings"] = dup_warnings
        patch_resp.setdefault("warnings", []).extend(w["message"] for w in dup_warnings)
    if summary.get("warnings"):
        patch_resp.setdefault("warnings", []).extend(summary["warnings"])
    if mode == "proofread":
        from ..schema.ir import is_segment_alignment_dirty

        stale_align_ids = [s.id for s in new_ir.segments if is_segment_alignment_dirty(s)]
        if stale_align_ids:
            manifest_data = ws.load_manifest()
            inferred_aligner = str(manifest_data.get("aligner") or "").strip()
            if not inferred_aligner:
                for seg_item in new_ir.segments:
                    a_name = seg_item.ext.get("aligner")
                    if a_name:
                        inferred_aligner = str(a_name).strip()
                        break
            if not inferred_aligner or inferred_aligner == "auto":
                from ..core.config import resolve_profile

                cfg = load_config(project_dir())
                _pname, prof = resolve_profile(cfg, str(manifest_data.get("profile") or "auto"))
                prof_aligner = str(prof.get("aligner") or "").strip()
                if prof_aligner and prof_aligner != "auto":
                    inferred_aligner = prof_aligner
            align_args: dict[str, Any] = {"scoped": True, "only_stale": True, "stage": target_stage}
            cmd_parts = ["subhue align", "--scoped", "--only-stale", f"--stage {target_stage}"]
            if inferred_aligner and inferred_aligner != "auto":
                align_args["aligner"] = inferred_aligner
                cmd_parts.append(f"--aligner {inferred_aligner}")
            if realign_stale and not dry_run:
                from .align_cmd import _impl_align

                realign_res = _impl_align(
                    video,
                    work_dir,
                    aligner=inferred_aligner if (inferred_aligner and inferred_aligner != "auto") else "auto",
                    scoped=True,
                    only_stale=True,
                    stage=target_stage,
                )
                patch_resp["realign"] = realign_res
                patch_resp["stale"] = stale_summary(ws)
                patch_resp["next"] = "run `subhue lint` or continue translating"
                patch_resp.pop("next_action", None)
            else:
                patch_resp["next"] = (
                    f"{len(stale_align_ids)} segment(s) need re-alignment; run "
                    f"`{' '.join(cmd_parts)}` (do NOT run non-scoped `align`)"
                )
                patch_resp["next_action"] = {
                    "command": "align",
                    "args": align_args,
                    "reason": "stale_alignment_after_proofread",
                    "seg_ids": stale_align_ids,
                }
        else:
            # Explicitly confirm if text edits were remapped/interpolated in place without leaving stale cues.
            edited_statuses = {
                d["seg_id"]: d["alignment_status"]
                for d in summary.get("dirty_segments") or []
                if isinstance(d, dict) and d.get("seg_id")
            }
            if edited_statuses:
                patch_resp["align_status_summary"] = edited_statuses
    return patch_resp


def _impl_rollback(video: str | None, work_dir: str | None, to_rev: int) -> dict[str, Any]:
    ws = workspace_required(video, work_dir)
    logs = ws.list_patch_revs()
    if not logs:
        raise SubhueError(
            "NO_PATCHES",
            "no patch history to rollback",
            hint="if you only need to unlock structural edits after `refine-timing`, run `subhue unfreeze`; otherwise re-run the desired stage command",
            options=[
                {"id": "unfreeze", "label": "unlock structure edits", "command": ["subhue", "unfreeze"]},
            ],
        )
    target_stage = None
    next_log = ws.patches_dir() / f"rev_{to_rev + 1:04d}.json"
    if next_log.is_file():
        target_stage = read_json(next_log).get("target_stage")
    if target_stage is None:
        last_log = ws.patches_dir() / f"rev_{to_rev:04d}.json"
        if last_log.is_file():
            target_stage = read_json(last_log).get("target_stage")
    if target_stage is None:
        target_stage = _find_seg_stage(ws)
        latest_ir = ws.load_stage(target_stage)
        if latest_ir.revision == to_rev:
            return {"ok": True, "revision": to_rev, "stage": target_stage, "message": "already at requested revision"}
    with ws.lock():
        ws.load_manifest()
        ir = ws.rollback(target_stage, to_rev)
        ws.write_stage(target_stage, ir)
    return {
        "ok": True,
        "workspace": str(ws.run_dir),
        "stage": target_stage,
        "revision": ir.revision,
        "segments": len(ir.segments),
        "stale": stale_summary(ws),
        "note": f"rolled back {target_stage} to rev {to_rev}; downstream stages (if any) are marked stale while upstream stages are unchanged",
    }


def _state_at_rev(ws: Workspace, rev: int) -> TranscriptIR:
    candidate = ws.find_before_snapshot(rev + 1)
    if candidate is not None:
        return migrate_ir(read_snapshot_json(candidate))
    for stage in reversed(STAGE_ORDER):
        if ws.has_stage(stage):
            ir = ws.load_stage(stage)
            if ir.revision == rev:
                return ir
    raise SubhueError("REVISION_NOT_FOUND", f"no snapshot state for rev {rev}")


def _diff_irs(a: TranscriptIR, b: TranscriptIR) -> dict[str, Any]:
    a_map = {s.id: s for s in a.segments}
    b_map = {s.id: s for s in b.segments}
    added = [sid for sid in b_map if sid not in a_map]
    removed = [sid for sid in a_map if sid not in b_map]
    changed = []
    for sid, sa in a_map.items():
        if sid not in b_map:
            continue
        sb = b_map[sid]
        fields = []
        if sa.text != sb.text:
            fields.append("text")
        if sa.start_ms != sb.start_ms or sa.end_ms != sb.end_ms:
            fields.append("timing")
        if sa.translations != sb.translations:
            fields.append("translations")
        if [c.model_dump() for c in sa.color_spans] != [c.model_dump() for c in sb.color_spans]:
            fields.append("color_spans")
        if sa.speaker_ids != sb.speaker_ids:
            fields.append("speaker_ids")
        if sa.kind != sb.kind:
            fields.append("kind")
        if fields:
            changed.append({"seg_id": sid, "fields": fields})
    return {
        "revision_a": a.revision,
        "revision_b": b.revision,
        "segments_a": len(a.segments),
        "segments_b": len(b.segments),
        "added": added,
        "removed": removed,
        "changed": changed,
        "proposals_a": len(a.reconcile_proposals),
        "proposals_b": len(b.reconcile_proposals),
        "speakers_changed": [k for k in set(a.speakers) | set(b.speakers) if a.speakers.get(k) != b.speakers.get(k)],
    }


def _impl_diff(
    video: str | None,
    work_dir: str | None,
    rev_a: int | None = None,
    rev_b: int | None = None,
    stage: str | None = None,
) -> dict[str, Any]:
    import time

    t0_diff = time.perf_counter()
    ws = workspace_required(video, work_dir)
    if rev_a is not None and rev_b is not None:
        a = _state_at_rev(ws, rev_a)
        b = _state_at_rev(ws, rev_b)
        out_diff: dict[str, Any] = {"ok": True, **(_diff_irs(a, b))}
        record_stage_metric(ws, "diff", duration_ms=round((time.perf_counter() - t0_diff) * 1000))
        return out_diff
    if stage:
        if stage not in STAGE_ORDER or not ws.has_stage(stage):
            raise SubhueError("STAGE_MISSING", f"stage not found: {stage}")
        idx = STAGE_ORDER.index(stage)
        prev = None
        for candidate in reversed(STAGE_ORDER[:idx]):
            if ws.has_stage(candidate):
                prev = candidate
                break
        if prev is None:
            raise SubhueError("STAGE_MISSING", f"no upstream stage before {stage}")
        out_diff = {
            "ok": True,
            "from_stage": prev,
            "to_stage": stage,
            **(_diff_irs(ws.load_stage(prev), ws.load_stage(stage))),
        }
        record_stage_metric(ws, "diff", duration_ms=round((time.perf_counter() - t0_diff) * 1000))
        return out_diff
    present = [s for s in STAGE_ORDER if ws.has_stage(s)]
    if len(present) < 2:
        raise SubhueError("NOTHING_TO_DIFF", "need at least two snapshots or --rev-a/--rev-b")
    prev, cur = present[-2], present[-1]
    out_diff = {"ok": True, "from_stage": prev, "to_stage": cur, **(_diff_irs(ws.load_stage(prev), ws.load_stage(cur)))}
    record_stage_metric(ws, "diff", duration_ms=round((time.perf_counter() - t0_diff) * 1000))
    return out_diff


def _impl_lint(
    video: str | None,
    work_dir: str | None,
    strict: bool = False,
    font: str | None = None,
    fx_plan: str | None = None,
    display_mode: str | None = None,
    max_cps_speech: float | None = None,
    max_cps_singing: float = 16.0,
    fail_on_warning: bool = False,
    energy_qa: bool = False,
    energy_report: bool = False,
    compare_ir: str | None = None,
) -> dict[str, Any]:
    import time

    t0_lint = time.perf_counter()
    ws = workspace_required(video, work_dir)
    stage, ir = load_latest(ws)
    ws.refresh_stale()
    cfg = load_config(project_dir())
    dirs = font_search_dirs(cfg, ws.project_dir)
    all_text = "".join([s.text for s in ir.segments] + [t for s in ir.segments for t in s.translations.values()])
    effective_display_mode = display_mode
    target_language: str | None = None
    font_check = None
    loaded_plan = None
    from .common import resolve_fx_plan_path

    resolved_fx_plan, fx_plan_source = resolve_fx_plan_path(fx_plan, ws=ws)
    try:
        if resolved_fx_plan or display_mode is not None:
            from .common import check_plan_fonts, load_fx_plan, plan_font_families

            plan = load_fx_plan(resolved_fx_plan, display_mode=display_mode, cfg=cfg)
            effective_display_mode = plan.display_mode
            target_language = plan.translation_language
            if resolved_fx_plan:
                loaded_plan = plan
                font_check = check_plan_fonts(ir, plan, plan_font_families(plan), dirs)
            else:
                font_name = font or "Source Han Sans CN"
                font_check = check_fonts([font_name], all_text, dirs)
        else:
            font_name = font or "Source Han Sans CN"
            font_check = check_fonts([font_name], all_text, dirs)
    except SubhueError:
        raise
    except Exception:
        font_check = None
    glossary_data = load_glossary(ws.project_dir, ws=ws)
    transcribe_report = ws.manifest.get("transcribe_report") or {}
    echo_seg_ids = {
        str(e["seg_id"])
        for e in (transcribe_report.get("keyterms_echoes") or [])
        if isinstance(e, dict) and e.get("seg_id")
    }
    result = lint_ir(
        ir,
        manifest_stages=ws.manifest.get("stages"),
        font_check=font_check,
        max_cps_speech=max_cps_speech,
        max_cps_singing=max_cps_singing,
        display_mode=effective_display_mode,
        target_language=target_language,
        strip_trailing_punct=bool(getattr(loaded_plan, "strip_trailing_punct", True))
        if loaded_plan is not None
        else True,
        replace_inner_cjk_punct=bool(getattr(loaded_plan, "replace_inner_cjk_punct", True))
        if loaded_plan is not None
        else True,
        glossary_terms=translated_glossary_terms(glossary_data),
        echo_seg_ids=echo_seg_ids or None,
    )
    if loaded_plan is not None:
        from ..postprocess.linter import lint_fx_plan

        fx_issues = lint_fx_plan(ir, loaded_plan, baseline=ws.manifest.get("fx_plan_baseline"))
        if fx_issues:
            result["issues"].extend(fx_issues)
            for item in fx_issues:
                sev = item["severity"]
                result["counts"][sev] = result["counts"].get(sev, 0) + 1
    energy_qa_result: dict[str, Any] | None = None
    if energy_qa or energy_report or compare_ir:
        from ..align.energy_qa import analyze_energy_qa
        from ..core.cache import find_media_chunk_file

        wav_cand = find_media_chunk_file(
            ws.run_dir,
            "align_16k_vocals.wav",
            "align_16k_center.wav",
            "align_16k.wav",
            "analysis_16k_vocals.wav",
            "analysis_16k_center.wav",
            "analysis_16k.wav",
        )
        ref_segs = None
        if compare_ir:
            cmp_path = Path(compare_ir).expanduser()
            if not cmp_path.is_file():
                raise SubhueError("FILE_NOT_FOUND", f"compare IR file not found: {cmp_path}")
            ref_segs = migrate_ir(read_json(cmp_path)).segments
        if wav_cand is not None and wav_cand.is_file():
            energy_qa_result = analyze_energy_qa(
                ir.segments,
                wav_cand,
                reference_segments=ref_segs,
                include_timeline=energy_report,
            )
            existing_keys = {(i.get("code"), i.get("seg_id")) for i in result["issues"]}
            for iss in energy_qa_result.get("issues") or []:
                if (iss.get("code"), iss.get("seg_id")) in existing_keys:
                    continue
                result["issues"].append(iss)
                sev = iss.get("severity", "warning")
                result["counts"][sev] = result["counts"].get(sev, 0) + 1
        elif ref_segs is not None:
            from ..align.energy_qa import compare_aligner_boundaries

            for iss in compare_aligner_boundaries(ir.segments, ref_segs):
                result["issues"].append(iss)
                sev = iss.get("severity", "warning")
                result["counts"][sev] = result["counts"].get(sev, 0) + 1
    stale_stages = stale_summary(ws)
    out = {
        "ok": result["ok"],
        "stage": stage,
        "revision": ir.revision,
        "fx_plan": resolved_fx_plan,
        "fx_plan_source": fx_plan_source,
        "counts": result["counts"],
        "issues": result["issues"],
        "coverage": result["coverage"],
        "stale": stale_stages,
        "font_check": font_check,
        **({"energy_qa": energy_qa_result} if energy_qa_result is not None else {}),
    }
    record_stage_metric(
        ws,
        "lint",
        duration_ms=round((time.perf_counter() - t0_lint) * 1000),
        extra={
            "stage": stage,
            "errors": result["counts"].get("error", 0),
            "warnings": result["counts"].get("warning", 0),
        },
    )
    if strict and (not result["ok"] or stale_stages):
        if stale_stages and result["ok"]:
            raise SubhueError(
                "STALE_SNAPSHOT",
                f"downstream snapshots are stale: {', '.join(stale_stages)}",
                hint="re-run the affected stages or rollback upstream changes",
                details=out,
            )
        raise SubhueError("LINT_FAILED", "lint found blocking errors", details=out)
    if fail_on_warning and int(result["counts"].get("warning") or 0) > 0:
        raise SubhueError(
            "LINT_WARNINGS",
            f"lint found {result['counts']['warning']} warning(s) (--fail-on-warning)",
            details=out,
        )
    return out


def view_cmd(
    video: str | None = typer.Option(None, "--for"),
    work_dir: str | None = typer.Option(None, "-w"),
    with_ref: bool = typer.Option(False, "--with-ref"),
    compact: bool = typer.Option(False, "--compact"),
    window: str | None = typer.Option(
        None,
        "--window",
        help="segment index slice START:END (0-based, end-exclusive; NOT seconds)",
    ),
    context: int = typer.Option(5, "--context"),
    lang: str = typer.Option("zh-CN", "--lang"),
    with_words: bool = typer.Option(
        False,
        "--with-words",
        help="include aligned word timestamps (dict objects by default, or compact [text, start_ms, end_ms] with --compact)",
    ),
    stage: str | None = typer.Option(None, "--stage", help="explicit stage snapshot to view (e.g. 07_formatted)"),
    untranslated_only: bool = typer.Option(
        False,
        "--untranslated-only",
        help="with --compact, return only segments missing translations for --lang",
    ),
    limit: int | None = typer.Option(
        None,
        "--limit",
        min=1,
        help="with --compact, cap the number of returned segments (useful with --untranslated-only)",
    ),
    with_compare: bool = typer.Option(
        False,
        "--with-compare",
        help="overlay saved compare/*.json ASR candidates side-by-side per segment",
    ),
) -> None:
    return guarded(_impl_view)(
        video,
        work_dir,
        with_ref,
        compact,
        window,
        context,
        lang,
        with_words,
        stage,
        untranslated_only,
        limit,
        with_compare,
    )


def inspect_cmd(
    video: str | None = typer.Option(None, "--for"),
    work_dir: str | None = typer.Option(None, "-w"),
    codes: str | None = typer.Option(None, "--codes"),
    limit: int = typer.Option(50, "--limit"),
    emit_patch: str | None = typer.Option(
        None,
        "--emit-patch",
        help="write a draft proofread patch JSON for mechanical REPEAT_LOOP deletions",
    ),
    unmatched_emit_patch: str | None = typer.Option(
        None,
        "--unmatched-emit-patch",
        help="write a draft proofread add_segment patch JSON from unmatched_candidates.json",
    ),
    unmatched_ids: str | None = typer.Option(
        None,
        "--unmatched-ids",
        help="comma-separated candidate IDs (e.g. unm_001,unm_003) to include with --unmatched-emit-patch",
    ),
) -> None:
    return guarded(_impl_inspect)(video, work_dir, codes, limit, emit_patch, unmatched_emit_patch, unmatched_ids)


def patch_cmd(
    video: str | None = typer.Option(None, "--for"),
    work_dir: str | None = typer.Option(None, "-w"),
    file: str = typer.Option(..., "--file", help="patch JSON path, or '-' to read from stdin"),
    dry_run: bool = typer.Option(False, "--dry-run"),
    rebase: bool = typer.Option(
        False,
        "--rebase",
        help="auto-rebase non-overlapping translation/layout ops when base_revision lags current revision",
    ),
    realign_stale: bool = typer.Option(
        False,
        "--realign-stale",
        help="in proofread mode, automatically run scoped re-alignment for stale segments in the same process",
    ),
) -> None:
    return guarded(_impl_patch)(video, work_dir, file, dry_run, rebase, realign_stale)


def rollback_cmd(
    video: str | None = typer.Option(None, "--for"),
    work_dir: str | None = typer.Option(None, "-w"),
    to_rev: int = typer.Option(..., "--to-rev"),
) -> None:
    return guarded(_impl_rollback)(video, work_dir, to_rev)


def diff_cmd(
    video: str | None = typer.Option(None, "--for"),
    work_dir: str | None = typer.Option(None, "-w"),
    rev_a: int | None = typer.Option(None, "--rev-a"),
    rev_b: int | None = typer.Option(None, "--rev-b"),
    stage: str | None = typer.Option(None, "--stage"),
) -> None:
    return guarded(_impl_diff)(video, work_dir, rev_a, rev_b, stage)


def lint_cmd(
    video: str | None = typer.Option(None, "--for"),
    work_dir: str | None = typer.Option(None, "-w"),
    strict: bool = typer.Option(
        False, "--strict", help="fail on errors or stale snapshots (warnings stay exit 0 unless --fail-on-warning)"
    ),
    font: str | None = typer.Option(None, "--font"),
    fx_plan: str | None = typer.Option(None, "--fx-plan", help="validate fonts/glyphs against an fx_plan.json"),
    display_mode: str | None = typer.Option(None, "--display-mode", help="bilingual | original_only | translated_only"),
    max_cps_speech: float | None = typer.Option(
        None, "--max-cps-speech", help="override speech CPS threshold (default: 10 CJK / 20 Latin)"
    ),
    max_cps_singing: float = typer.Option(16.0, "--max-cps-singing", help="override singing CPS threshold"),
    fail_on_warning: bool = typer.Option(False, "--fail-on-warning", help="exit non-zero when any lint warning exists"),
    energy_qa: bool = typer.Option(
        False, "--energy-qa", help="check silent starts & truncated vocal tails against cached WAV"
    ),
    energy_report: bool = typer.Option(
        False, "--energy-report", help="include ASCII RMS timeline vs subtitle interval report"
    ),
    compare_ir: str | None = typer.Option(
        None, "--compare-ir", help="optional alternate aligned IR JSON to flag >300ms boundary disagreements"
    ),
) -> None:
    return guarded(_impl_lint)(
        video,
        work_dir,
        strict,
        font,
        fx_plan,
        display_mode,
        max_cps_speech,
        max_cps_singing,
        fail_on_warning,
        energy_qa,
        energy_report,
        compare_ir,
    )


def _impl_waive(
    video: str | None,
    work_dir: str | None,
    seg_ids: list[str],
    codes: list[str],
    reason: str | None = None,
    clear: bool = False,
    dry_run: bool = False,
) -> dict[str, Any]:
    cleaned_segs: list[str] = []
    for raw_item in seg_ids:
        for part in str(raw_item).split(","):
            sid = part.strip()
            if sid and sid not in cleaned_segs:
                cleaned_segs.append(sid)
    if not cleaned_segs:
        raise SubhueError("BAD_ARGS", "at least one --seg / --seg-id is required")

    cleaned_codes: list[str] = []
    for raw_code in codes:
        for part in str(raw_code).split(","):
            code = part.strip()
            if code and code not in cleaned_codes:
                cleaned_codes.append(code)
    if not cleaned_codes:
        cleaned_codes = ["*"]

    eff_reason = (reason or "").strip()
    if not clear and not eff_reason:
        raise SubhueError("BAD_ARGS", "waive requires a non-empty --reason (or pass --clear)")

    import time

    t0_waive = time.perf_counter()
    ws = workspace_required(video, work_dir)
    base_stage = _pick_fresh_stage(
        ws, ("06_translated", "05_timed", "04_aligned", "03_resolved", "02_proposed", "01_raw")
    )
    if base_stage is None:
        raise SubhueError("STAGE_MISSING", "no stage available for waive")
    target_stage = "06_translated" if base_stage in {"06_translated", "05_timed"} else base_stage
    if base_stage == "05_timed":
        target_stage = "05_timed"

    op_name = "clear_review" if clear else "accept_review"
    operations: list[dict[str, Any]] = []
    for sid in cleaned_segs:
        op_entry: dict[str, Any] = {"op": op_name, "seg_id": sid, "codes": cleaned_codes}
        if not clear:
            op_entry["reason"] = eff_reason
        operations.append(op_entry)

    if dry_run:
        require_fresh(ws, base_stage)
        ir = ws.load_stage(base_stage)
        raw_req = {"base_revision": ir.revision, "mode": "proofread", "operations": operations}
        request = PatchRequest.model_validate(raw_req)
        new_ir, summary = apply_patch(
            ir,
            request,
            structure_frozen=bool(ws.manifest.get("frozen")),
            min_next_seg_num=ws.next_seg_num(),
        )
        lint_after = lint_ir(new_ir)
        return {
            "ok": True,
            "dry_run": True,
            "workspace": str(ws.run_dir),
            "stage": target_stage,
            "action": op_name,
            "seg_ids": cleaned_segs,
            "codes": cleaned_codes,
            "reason": eff_reason if not clear else None,
            "revision": new_ir.revision,
            "counts": lint_after["counts"],
            "accepted_reviews": lint_after.get("accepted_reviews", 0),
            **summary,
        }

    with ws.lock():
        ws.load_manifest()
        require_fresh(ws, base_stage)
        ir = ws.load_stage(base_stage)
        raw_req = {"base_revision": ir.revision, "mode": "proofread", "operations": operations}
        request = PatchRequest.model_validate(raw_req)
        new_ir, summary = apply_patch(
            ir,
            request,
            structure_frozen=bool(ws.manifest.get("frozen")),
            min_next_seg_num=ws.next_seg_num(),
        )
        rev = len(ws.list_patch_revs()) + 1
        ws.record_patch(rev, raw_req, ir, new_ir, target_stage=target_stage)
        ws.write_stage(target_stage, new_ir)
    record_stage_metric(
        ws,
        "waive",
        duration_ms=round((time.perf_counter() - t0_waive) * 1000),
        extra={"action": op_name, "segments": len(cleaned_segs), "codes": cleaned_codes},
    )
    lint_after = lint_ir(new_ir)
    out: dict[str, Any] = {
        "ok": True,
        "workspace": str(ws.run_dir),
        "base_stage": base_stage,
        "target_stage": target_stage,
        "patch_rev": rev,
        "action": op_name,
        "seg_ids": cleaned_segs,
        "codes": cleaned_codes,
        "reason": eff_reason if not clear else None,
        "revision": new_ir.revision,
        "counts": lint_after["counts"],
        "accepted_reviews": lint_after.get("accepted_reviews", 0),
        "stale": stale_summary(ws),
        **summary,
    }
    if summary.get("warnings"):
        out["warnings"] = list(summary["warnings"])
    return out


def waive_cmd(
    video: str | None = typer.Option(None, "--for"),
    work_dir: str | None = typer.Option(None, "-w"),
    seg: list[str] | None = typer.Option(  # noqa: B008
        None, "--seg", "--seg-id", help="segment ID to waive (repeatable, or comma-separated)"
    ),
    seg_ids: str | None = typer.Option(None, "--seg-ids", help="comma-separated segment IDs to waive"),
    code: list[str] | None = typer.Option(  # noqa: B008
        None, "--code", help="lint warning code to waive (repeatable, e.g. INTERNAL_WORD_GAP, REPEAT_LOOP)"
    ),
    codes: str | None = typer.Option(None, "--codes", help="comma-separated lint warning codes to waive"),
    reason: str | None = typer.Option(None, "--reason", help="short explanation recorded with the waiver"),
    clear: bool = typer.Option(False, "--clear", help="remove matching waivers instead of adding them"),
    dry_run: bool = typer.Option(False, "--dry-run", help="preview waiver result without writing"),
) -> None:
    all_segs = list(seg or [])
    if seg_ids:
        all_segs.append(seg_ids)
    all_codes = list(code or [])
    if codes:
        all_codes.append(codes)
    return guarded(_impl_waive)(video, work_dir, all_segs, all_codes, reason, clear, dry_run)


def _impl_drop_keyterm_echoes(
    video: str | None,
    work_dir: str | None,
    dry_run: bool = False,
) -> dict[str, Any]:
    import time

    t0 = time.perf_counter()
    ws = workspace_required(video, work_dir)
    base_stage = _pick_fresh_stage(
        ws, ("06_translated", "05_timed", "04_aligned", "03_resolved", "02_proposed", "01_raw")
    )
    if base_stage is None:
        raise SubhueError("STAGE_MISSING", "no stage available to drop keyterm echoes")
    target_stage = (
        "06_translated"
        if base_stage in {"06_translated", "05_timed"}
        else ("04_aligned" if base_stage == "04_aligned" else "03_resolved")
    )
    ir = ws.load_stage(base_stage)
    transcribe_report = ws.manifest.get("transcribe_report") or {}
    report_echo_ids = {
        str(e["seg_id"])
        for e in (transcribe_report.get("keyterms_echoes") or [])
        if isinstance(e, dict) and e.get("seg_id")
    }
    lint_res = lint_ir(ir, echo_seg_ids=report_echo_ids or None)
    echo_items = [i for i in lint_res["issues"] if i.get("code") == "KEYTERMS_ECHO" and i.get("seg_id")]
    seen_ids: set[str] = set()
    targets: list[dict[str, Any]] = []
    for item in echo_items:
        sid = str(item["seg_id"])
        if sid in seen_ids:
            continue
        seen_ids.add(sid)
        seg_obj = next((s for s in ir.segments if s.id == sid), None)
        if seg_obj is not None:
            targets.append(
                {"seg_id": sid, "start_ms": seg_obj.start_ms, "end_ms": seg_obj.end_ms, "text": seg_obj.text}
            )
    if not targets:
        return {
            "ok": True,
            "workspace": str(ws.run_dir),
            "stage": base_stage,
            "dry_run": dry_run,
            "deleted_count": 0,
            "targets": [],
        }
    if dry_run:
        return {
            "ok": True,
            "workspace": str(ws.run_dir),
            "base_stage": base_stage,
            "target_stage": target_stage,
            "dry_run": True,
            "deleted_count": len(targets),
            "targets": targets,
            "next": "re-run without `--dry-run` to remove flagged KEYTERMS_ECHO segment(s)",
        }
    operations = [{"op": "delete_segment", "seg_ids": [t["seg_id"] for t in targets]}]
    with ws.lock():
        ws.load_manifest()
        require_fresh(ws, base_stage)
        ir_cur = ws.load_stage(base_stage)
        raw_req = {"base_revision": ir_cur.revision, "mode": "proofread", "operations": operations}
        request = PatchRequest.model_validate(raw_req)
        new_ir, summary = apply_patch(
            ir_cur,
            request,
            structure_frozen=bool(ws.manifest.get("frozen")),
            min_next_seg_num=ws.next_seg_num(),
        )
        rev = len(ws.list_patch_revs()) + 1
        ws.record_patch(rev, raw_req, ir_cur, new_ir, target_stage=target_stage)
        ws.write_stage(target_stage, new_ir)
    record_stage_metric(
        ws,
        "drop-keyterm-echoes",
        duration_ms=round((time.perf_counter() - t0) * 1000),
        extra={"deleted_count": len(targets)},
    )
    return {
        "ok": True,
        "workspace": str(ws.run_dir),
        "base_stage": base_stage,
        "target_stage": target_stage,
        "patch_rev": rev,
        "deleted_count": len(targets),
        "targets": targets,
        "revision": new_ir.revision,
        "stale": stale_summary(ws),
        **summary,
    }


def drop_keyterm_echoes_cmd(
    video: str | None = typer.Option(None, "--for"),
    work_dir: str | None = typer.Option(None, "-w"),
    dry_run: bool = typer.Option(False, "--dry-run", help="preview KEYTERMS_ECHO segments without deleting"),
) -> None:
    return guarded(_impl_drop_keyterm_echoes)(video, work_dir, dry_run)


def register(app: typer.Typer) -> None:
    app.command("view")(view_cmd)
    app.command("inspect")(inspect_cmd)
    app.command("patch")(patch_cmd)
    app.command("waive")(waive_cmd)
    app.command("drop-keyterm-echoes")(drop_keyterm_echoes_cmd)
    app.command("rollback")(rollback_cmd)
    app.command("diff")(diff_cmd)
    app.command("lint")(lint_cmd)
