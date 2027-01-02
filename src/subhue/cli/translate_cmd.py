from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import typer

from ..postprocess.linter import _is_delivery_excluded
from ..schema.patch import PatchRequest, apply_patch
from ..schema.response import SubhueError
from .common import guarded, record_stage_metric, stale_summary, workspace_required
from .edit_cmd import _pick_fresh_stage


def _source_hash(text: str) -> str:
    norm = " ".join((text or "").split())
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()[:12]


def _escape_tsv_field(value: str) -> str:
    return value.replace("\\", "\\\\").replace("\t", "\\t").replace("\r", "").replace("\n", "\\n")


def _unescape_tsv_field(value: str) -> str:
    out: list[str] = []
    idx = 0
    n = len(value)
    while idx < n:
        ch = value[idx]
        if ch == "\\" and idx + 1 < n:
            nxt = value[idx + 1]
            if nxt == "t":
                out.append("\t")
                idx += 2
                continue
            if nxt == "n":
                out.append("\n")
                idx += 2
                continue
            if nxt == "\\":
                out.append("\\")
                idx += 2
                continue
        out.append(ch)
        idx += 1
    return "".join(out)


def _infer_format(path: Path, explicit: str | None) -> str:
    if explicit:
        fmt = explicit.strip().lower()
    else:
        ext = path.suffix.lower().lstrip(".")
        fmt = ext if ext in {"tsv", "jsonl"} else "tsv"
    if fmt not in {"tsv", "jsonl"}:
        raise SubhueError("BAD_FORMAT", f"unsupported translate format: {fmt!r}; expected tsv or jsonl")
    return fmt


def _impl_translate_export(
    video: str | None,
    work_dir: str | None,
    out: str,
    lang: str = "zh-CN",
    fmt: str | None = None,
    untranslated_only: bool = False,
    stage: str | None = None,
) -> dict[str, Any]:
    ws = workspace_required(video, work_dir)
    if stage is None:
        stage = _pick_fresh_stage(
            ws, ("07_formatted", "06_translated", "05_timed", "04_aligned", "03_resolved", "01_raw")
        )
    if stage is None or not ws.has_stage(stage):
        raise SubhueError("STAGE_MISSING", "no transcript stage found for translate export")
    ir = ws.load_stage(stage)
    out_path = Path(out).expanduser()
    resolved_fmt = _infer_format(out_path, fmt)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    for seg in ir.segments:
        if not seg.text.strip() or _is_delivery_excluded(seg):
            continue
        tr = seg.translations.get(lang, "")
        if untranslated_only and tr.strip():
            continue
        rows.append(
            {
                "seg_id": seg.id,
                "start_ms": seg.start_ms,
                "end_ms": seg.end_ms,
                "source_hash": _source_hash(seg.text),
                "source": seg.text,
                "translation": tr,
            }
        )
    if resolved_fmt == "jsonl":
        lines = [json.dumps(r, ensure_ascii=False) for r in rows]
        out_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    else:
        lines = ["seg_id\tstart_ms\tend_ms\tsource_hash\tsource\ttranslation"]
        for r in rows:
            lines.append(
                "\t".join(
                    [
                        r["seg_id"],
                        str(r["start_ms"]),
                        str(r["end_ms"]),
                        str(r["source_hash"]),
                        _escape_tsv_field(str(r["source"])),
                        _escape_tsv_field(str(r["translation"])),
                    ]
                )
            )
        out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {
        "ok": True,
        "workspace": str(ws.run_dir),
        "stage": stage,
        "revision": ir.revision,
        "lang": lang,
        "format": resolved_fmt,
        "output": str(out_path),
        "rows": len(rows),
        "untranslated_only": untranslated_only,
        "next": f"fill translations in {out_path} then run `subhue translate import --file {out_path} --lang {lang}`",
    }


def _read_translation_rows(path: Path, resolved_fmt: str) -> list[dict[str, Any]]:
    raw_text = path.read_text(encoding="utf-8-sig")
    rows: list[dict[str, Any]] = []
    if resolved_fmt == "jsonl":
        for line_no, line in enumerate(raw_text.splitlines(), start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                obj = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise SubhueError("BAD_INPUT", f"invalid JSONL at line {line_no}: {exc}") from exc
            if not isinstance(obj, dict) or not obj.get("seg_id"):
                raise SubhueError("BAD_INPUT", f"line {line_no} must be a JSON object with seg_id")
            if "translation" not in obj:
                continue
            row_out: dict[str, Any] = {
                "seg_id": str(obj["seg_id"]).strip(),
                "translation": str(obj["translation"] or ""),
            }
            if "source_hash" in obj and obj["source_hash"] is not None:
                row_out["source_hash"] = str(obj["source_hash"]).strip()
            if "source" in obj and obj["source"] is not None:
                row_out["source"] = str(obj["source"])
            rows.append(row_out)
        return rows
    lines = [ln for ln in raw_text.splitlines() if ln.strip()]
    if not lines:
        return rows
    header = [h.strip().lower() for h in lines[0].split("\t")]
    has_header = "seg_id" in header
    seg_idx = header.index("seg_id") if has_header else 0
    src_hash_idx = header.index("source_hash") if (has_header and "source_hash" in header) else -1
    src_idx = header.index("source") if (has_header and "source" in header) else -1
    if has_header and "translation" in header:
        tr_idx = header.index("translation")
    else:
        tr_idx = -1
    start_row = 1 if has_header else 0
    for line in lines[start_row:]:
        parts = line.split("\t")
        if len(parts) < 2:
            continue
        sid = parts[seg_idx].strip() if seg_idx < len(parts) else ""
        if not sid:
            continue
        tr_raw = parts[tr_idx] if (tr_idx >= 0 and tr_idx < len(parts)) else (parts[-1] if tr_idx < 0 else "")
        row_out = {"seg_id": sid, "translation": _unescape_tsv_field(tr_raw)}
        if 0 <= src_hash_idx < len(parts) and parts[src_hash_idx].strip():
            row_out["source_hash"] = parts[src_hash_idx].strip()
        if 0 <= src_idx < len(parts):
            row_out["source"] = _unescape_tsv_field(parts[src_idx])
        rows.append(row_out)
    return rows


def _split_translation_by_punct(text: str, count: int) -> list[str] | None:
    """Split a translation into `count` natural clauses only when punctuation matches exactly."""
    import re

    if count < 2 or not text.strip():
        return None
    parts = [p.strip() for p in re.split(r"(?<=[，、。；！？,;!?])\s*", text.strip()) if p.strip()]
    if len(parts) == count:
        return parts
    return None


def _impl_translate_import(
    video: str | None,
    work_dir: str | None,
    file: str,
    lang: str = "zh-CN",
    fmt: str | None = None,
    dry_run: bool = False,
    skip_empty: bool = True,
    migrate_splits: bool = True,
    auto_split_punct: bool = False,
    ignore_source_mismatch: bool = False,
) -> dict[str, Any]:
    import time

    t0_imp = time.perf_counter()
    ws = workspace_required(video, work_dir)
    in_path = Path(file).expanduser()
    if not in_path.is_file():
        raise SubhueError("FILE_NOT_FOUND", f"translation file not found: {in_path}")
    resolved_fmt = _infer_format(in_path, fmt)
    rows = _read_translation_rows(in_path, resolved_fmt)
    base_stage = _pick_fresh_stage(ws, ("06_translated", "05_timed"))
    if base_stage is None:
        raise SubhueError(
            "STRUCTURE_NOT_FROZEN",
            "translate import requires refine-timing to complete first (05_timed)",
            hint="run `subhue refine-timing`",
        )
    target_stage = "06_translated"
    manifest = ws.load_manifest()
    lineage = list(manifest.get("refine_split_lineage") or [])
    children_by_parent: dict[str, list[str]] = {}
    for entry in lineage:
        if isinstance(entry, dict) and entry.get("parent_id") and isinstance(entry.get("children"), list):
            cids = [str(c["seg_id"]) for c in entry["children"] if isinstance(c, dict) and c.get("seg_id")]
            if cids:
                children_by_parent[str(entry["parent_id"])] = cids

    def _build_ops(
        ir_segments: list[Any],
    ) -> tuple[list[dict[str, Any]], list[str], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
        seg_map = {s.id: s for s in ir_segments}
        ir_seg_ids = set(seg_map)
        ops: list[dict[str, Any]] = []
        missing: list[str] = []
        mismatched: list[dict[str, Any]] = []
        migrated: list[dict[str, Any]] = []
        split_review_items: list[dict[str, Any]] = []
        for row in rows:
            sid = row["seg_id"]
            tr = row["translation"]
            if skip_empty and not tr.strip():
                continue
            if sid in ir_seg_ids:
                seg_obj = seg_map[sid]
                expected_hash = row.get("source_hash")
                expected_src = row.get("source")
                actual_hash = _source_hash(seg_obj.text)
                if expected_hash and expected_hash != actual_hash:
                    mismatched.append(
                        {
                            "seg_id": sid,
                            "reason": "source_hash_mismatch",
                            "expected_hash": expected_hash,
                            "actual_hash": actual_hash,
                            "actual_source": seg_obj.text,
                        }
                    )
                elif (
                    not expected_hash
                    and expected_src is not None
                    and " ".join(expected_src.split()) != " ".join(seg_obj.text.split())
                ):
                    mismatched.append(
                        {
                            "seg_id": sid,
                            "reason": "source_text_mismatch",
                            "expected_source": expected_src,
                            "actual_source": seg_obj.text,
                        }
                    )
                ops.append({"op": "set_translation", "seg_id": sid, "lang": lang, "text": tr})
            elif migrate_splits and sid in children_by_parent:
                child_ids = [cid for cid in children_by_parent[sid] if cid in ir_seg_ids]
                if child_ids:
                    punct_parts = _split_translation_by_punct(tr, len(child_ids)) if auto_split_punct else None
                    if punct_parts is not None:
                        for cid, part_tr in zip(child_ids, punct_parts, strict=True):
                            ops.append({"op": "set_translation", "seg_id": cid, "lang": lang, "text": part_tr})
                        mode_used = "punct_presplit"
                    else:
                        ops.append({"op": "set_translation", "seg_id": child_ids[0], "lang": lang, "text": tr})
                        mode_used = "attached_to_first"
                    migrated.append(
                        {"parent_id": sid, "child_ids": child_ids, "assigned_to": child_ids[0], "mode": mode_used}
                    )
                    split_review_items.append(
                        {
                            "parent_id": sid,
                            "original_translation": tr,
                            "mode": mode_used,
                            "children": [{"seg_id": cid, "text": seg_map[cid].text} for cid in child_ids],
                        }
                    )
                else:
                    missing.append(sid)
            else:
                missing.append(sid)
        return ops, missing, migrated, split_review_items, mismatched

    if dry_run:
        ir = ws.load_stage(base_stage)
        ops, missing, migrated, split_review_items, mismatched = _build_ops(ir.segments)
        if missing:
            raise SubhueError(
                "SEGMENT_NOT_FOUND",
                f"translation file references unknown segment(s): {', '.join(missing[:10])}",
                details={"missing_seg_ids": missing[:50], "migrated_splits": migrated},
            )
        if mismatched and not ignore_source_mismatch:
            raise SubhueError(
                "SOURCE_MISMATCH",
                f"source text changed for {len(mismatched)} segment(s) since export: {', '.join(m['seg_id'] for m in mismatched[:10])}",
                hint="re-export translations or pass `--ignore-source-mismatch` to import anyway",
                details={"mismatched": mismatched[:50]},
            )
        req = PatchRequest.model_validate({"base_revision": ir.revision, "mode": "translate_only", "operations": ops})
        new_ir, summary = apply_patch(ir, req, structure_frozen=bool(manifest.get("frozen")))
        out: dict[str, Any] = {
            "ok": True,
            "dry_run": True,
            "workspace": str(ws.run_dir),
            "base_stage": base_stage,
            "target_stage": target_stage,
            "lang": lang,
            "imported": len(ops),
            "revision": new_ir.revision,
            "summary": summary,
        }
        if mismatched:
            out["source_mismatches"] = mismatched
        if migrated:
            out["migrated_splits"] = migrated
            out["split_review_items"] = split_review_items
        return out

    with ws.lock():
        ws.load_manifest()
        ir = ws.load_stage(base_stage)
        ops, missing, migrated, split_review_items, mismatched = _build_ops(ir.segments)
        if missing:
            raise SubhueError(
                "SEGMENT_NOT_FOUND",
                f"translation file references unknown segment(s): {', '.join(missing[:10])}",
                details={"missing_seg_ids": missing[:50], "migrated_splits": migrated},
            )
        if mismatched and not ignore_source_mismatch:
            raise SubhueError(
                "SOURCE_MISMATCH",
                f"source text changed for {len(mismatched)} segment(s) since export: {', '.join(m['seg_id'] for m in mismatched[:10])}",
                hint="re-export translations or pass `--ignore-source-mismatch` to import anyway",
                details={"mismatched": mismatched[:50]},
            )
        raw_req = {"base_revision": ir.revision, "mode": "translate_only", "operations": ops}
        req = PatchRequest.model_validate(raw_req)
        new_ir, summary = apply_patch(ir, req, structure_frozen=bool(ws.manifest.get("frozen")))
        if migrated:
            for item in migrated:
                targets_dirty = set(item["child_ids"])
                for seg in new_ir.segments:
                    if seg.id in targets_dirty:
                        seg.ext["translations_dirty"] = True
        rev = len(ws.list_patch_revs()) + 1
        ws.record_patch(rev, raw_req, ir, new_ir, target_stage=target_stage)
        ws.write_stage(target_stage, new_ir)
    record_stage_metric(
        ws,
        "translate-import",
        duration_ms=round((time.perf_counter() - t0_imp) * 1000),
        extra={"imported": len(ops), "lang": lang},
    )
    resp: dict[str, Any] = {
        "ok": True,
        "workspace": str(ws.run_dir),
        "base_stage": base_stage,
        "target_stage": target_stage,
        "patch_rev": rev,
        "lang": lang,
        "imported": len(ops),
        "revision": new_ir.revision,
        "stale": stale_summary(ws),
        "next": "run `subhue format-layout --lint` to check line breaks and CPS",
    }
    if migrated:
        resp["migrated_splits"] = migrated
        resp["split_review_items"] = split_review_items
        resp["warnings"] = [
            f"{len(migrated)} split parent translation(s) need review across child segments; inspect `split_review_items` and patch as needed"
        ]
    return resp


def register(app: typer.Typer) -> None:
    sub = typer.Typer(add_completion=False, pretty_exceptions_enable=False, help="Batch translation export/import")

    @sub.command("export")
    def export_cmd(
        video: str | None = typer.Option(None, "--for"),
        work_dir: str | None = typer.Option(None, "-w"),
        out: str = typer.Option(..., "--out", "-o", help="output TSV or JSONL file path"),
        lang: str = typer.Option("zh-CN", "--lang"),
        fmt: str | None = typer.Option(None, "--format", help="tsv | jsonl (auto-detected from extension)"),
        untranslated_only: bool = typer.Option(False, "--untranslated-only"),
        stage: str | None = typer.Option(None, "--stage"),
    ) -> None:
        return guarded(_impl_translate_export)(video, work_dir, out, lang, fmt, untranslated_only, stage)

    @sub.command("import")
    def import_cmd(
        video: str | None = typer.Option(None, "--for"),
        work_dir: str | None = typer.Option(None, "-w"),
        file: str = typer.Option(..., "--file", "-f", help="input TSV or JSONL file path"),
        lang: str = typer.Option("zh-CN", "--lang"),
        fmt: str | None = typer.Option(None, "--format", help="tsv | jsonl (auto-detected from extension)"),
        dry_run: bool = typer.Option(False, "--dry-run"),
        skip_empty: bool = typer.Option(True, "--skip-empty/--include-empty"),
        migrate_splits: bool = typer.Option(
            True, "--migrate-splits/--no-migrate-splits", help="map split parent IDs to children using refine lineage"
        ),
        auto_split_punct: bool = typer.Option(
            False,
            "--auto-split-punct",
            help="when split child count matches punctuation clauses, pre-fill children and mark translations_dirty",
        ),
        ignore_source_mismatch: bool = typer.Option(
            False,
            "--ignore-source-mismatch",
            help="proceed even when source_hash/source differs from current IR segment text",
        ),
    ) -> None:
        return guarded(_impl_translate_import)(
            video,
            work_dir,
            file,
            lang,
            fmt,
            dry_run,
            skip_empty,
            migrate_splits,
            auto_split_punct,
            ignore_source_mismatch,
        )

    app.add_typer(sub, name="translate")
