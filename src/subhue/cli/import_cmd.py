from __future__ import annotations

from pathlib import Path
from typing import Any

import typer

from ..core.config import load_config
from ..export.importer import (
    build_ir_from_events,
    parse_subtitle_file,
    preview_import,
    read_subhue_metadata,
)
from ..schema.response import SubhueError
from .common import guarded, load_latest, project_dir, require_fresh, workspace_required


def _load_base_ir_snapshot(ws, base_rev: int | None):
    if base_rev is None:
        return None
    from ..core.workspace import STAGE_ORDER, read_snapshot_json
    from ..schema.ir import migrate_ir

    patches_dir = ws.patches_dir()
    candidate = ws.find_before_snapshot(base_rev + 1)
    if candidate is not None:
        try:
            loaded = migrate_ir(read_snapshot_json(candidate))
            if loaded.revision == base_rev:
                return loaded
        except Exception:
            pass
    if patches_dir.is_dir():
        before_files = sorted(
            [*patches_dir.glob("rev_*.before.json.gz"), *patches_dir.glob("rev_*.before.json")],
            reverse=True,
        )
        for before_file in before_files:
            try:
                raw = read_snapshot_json(before_file)
                if raw.get("revision") == base_rev:
                    return migrate_ir(raw)
            except Exception:
                continue
    for st in reversed(STAGE_ORDER):
        if ws.has_stage(st):
            try:
                loaded = ws.load_stage(st)
                if loaded.revision == base_rev:
                    return loaded
            except Exception:
                continue
    return None


def _impl_import_transcript(
    video: str | None,
    work_dir: str | None,
    file: str,
    language: str | None = None,
    provider: str | None = None,
    kind: str = "speech",
    dry_run: bool = False,
    overwrite: bool = False,
) -> dict[str, Any]:
    from ..export.transcript_import import load_transcript_json_file
    from .ir_builders import build_ir_from_output, ensure_media

    ws = workspace_required(video, work_dir)
    if ws.latest_stage() is not None and not overwrite:
        raise SubhueError(
            "WORKSPACE_ALREADY_INITIALIZED",
            "workspace already contains transcript stages; pass --overwrite to replace 01_raw",
        )
    path = Path(file).expanduser()
    if not path.is_file():
        raise SubhueError("TRANSCRIPT_NOT_FOUND", f"transcript JSON not found: {path}")
    try:
        output = load_transcript_json_file(
            path,
            provider_override=provider,
            default_language=language,
            default_kind=kind,
        )
    except Exception as exc:
        raise SubhueError("TRANSCRIPT_PARSE_ERROR", f"failed to parse transcript JSON: {exc}") from exc

    cfg = load_config(project_dir())
    media = ensure_media(ws, cfg)
    ir = build_ir_from_output(ws, media, output)
    if dry_run:
        return {
            "ok": True,
            "dry_run": True,
            "workspace": str(ws.run_dir),
            "stage": "01_raw",
            "revision": ir.revision,
            "initialized": True,
            "provider": output.provider,
            "capabilities": output.capabilities,
            "report": output.report,
        }
    with ws.lock():
        ws.load_manifest()
        ws.record_next_seg_num(len(ir.segments) + 1)
        ws.manifest["provider"] = output.provider
        ws.manifest["profile"] = "external_transcript"
        ws.manifest["frozen"] = False
        ws.manifest["transcribe_report"] = output.report
        ws.write_stage("01_raw", ir)
    hint = (
        "run `subhue reconcile --ref <lyrics.txt> --propose`, `subhue align`, or `subhue refine-timing`"
        if not output.capabilities.get("has_word_timestamps")
        else "run `subhue resegment`, `subhue refine-timing`, or `subhue format-layout`"
    )
    return {
        "ok": True,
        "workspace": str(ws.run_dir),
        "stage": "01_raw",
        "revision": ir.revision,
        "initialized": True,
        "provider": output.provider,
        "capabilities": output.capabilities,
        "report": output.report,
        "hint": hint,
    }


def _impl_import_sub(
    video: str | None,
    work_dir: str | None,
    file: str,
    init: bool = False,
    language: str | None = None,
    kind: str = "speech",
    dry_run: bool = False,
    base_revision: int | None = None,
    allow_conflicts: bool = False,
) -> dict[str, Any]:
    ws = workspace_required(video, work_dir)
    path = Path(file).expanduser()
    if not path.is_file():
        raise SubhueError("SUBTITLE_NOT_FOUND", f"subtitle file not found: {path}")
    try:
        events = parse_subtitle_file(path)
    except Exception as exc:
        raise SubhueError("SUBTITLE_PARSE_ERROR", f"failed to parse subtitle: {exc}") from exc
    if init:
        if ws.latest_stage() is not None:
            raise SubhueError(
                "WORKSPACE_ALREADY_INITIALIZED",
                "workspace already contains transcript stages; omit --init to round-trip import into existing IR",
            )
        from .ir_builders import ensure_media

        cfg = load_config(project_dir())
        media = ensure_media(ws, cfg)
        new_ir, report = build_ir_from_events(
            events,
            media=media,
            source_file=path,
            language=language,
            default_kind=kind,
            min_next_seg_num=ws.next_seg_num(),
        )
        if dry_run:
            return {
                "ok": True,
                "dry_run": True,
                "workspace": str(ws.run_dir),
                "stage": "05_timed",
                "revision": new_ir.revision,
                "initialized": True,
                "report": report,
            }
        target_stage = "05_timed"
        with ws.lock():
            ws.load_manifest()
            ws.record_next_seg_num(int(report.get("next_seg_num") or 1))
            ws.manifest["provider"] = "import_sub"
            ws.manifest["profile"] = "external_subtitle"
            ws.manifest["frozen"] = False
            ws.write_stage(target_stage, new_ir)
        return {
            "ok": True,
            "workspace": str(ws.run_dir),
            "stage": target_stage,
            "revision": new_ir.revision,
            "initialized": True,
            "report": report,
            "hint": "run `subhue format-layout`, `subhue preview-frame`, `subhue burn`, or `subhue mux` (or translate via `subhue view --compact` + `subhue patch --file <patch.json>`)",
        }
    latest = ws.latest_stage()
    if not latest:
        raise SubhueError(
            "STAGE_MISSING",
            "no transcript snapshots found in workspace",
            hint="run `subhue transcribe` first, or pass `--init` to initialize a workspace from this external subtitle",
        )
    stage, ir = load_latest(ws)
    require_fresh(ws, stage)
    file_meta = read_subhue_metadata(path)
    eff_base_rev = base_revision if base_revision is not None else file_meta.get("base_revision")
    if isinstance(eff_base_rev, str) and eff_base_rev.isdigit():
        eff_base_rev = int(eff_base_rev)
    elif not isinstance(eff_base_rev, int):
        eff_base_rev = None
    ws_fp = str((ws.manifest.get("video") or {}).get("fingerprint") or "") or None
    file_fp = str(file_meta.get("source_fingerprint") or "") or None
    base_ir = (
        _load_base_ir_snapshot(ws, eff_base_rev) if (eff_base_rev is not None and eff_base_rev != ir.revision) else None
    )
    new_ir, report = preview_import(
        ir,
        events,
        base_ir=base_ir,
        base_revision=eff_base_rev,
        source_fingerprint=file_fp,
        expected_fingerprint=ws_fp,
        min_next_seg_num=ws.next_seg_num(),
    )
    if dry_run:
        return {
            "ok": True,
            "dry_run": True,
            "workspace": str(ws.run_dir),
            "stage": stage,
            "revision": ir.revision,
            "next_revision": new_ir.revision,
            "file_meta": file_meta,
            "report": report,
        }
    if report.get("fingerprint_mismatch") and not allow_conflicts:
        raise SubhueError(
            "IMPORT_SOURCE_MISMATCH",
            f"subtitle file fingerprint ({file_fp}) does not match workspace video ({ws_fp})",
            hint="verify you are importing into the right workspace, or pass --allow-conflicts to override",
            details={"report": report},
        )
    if report.get("conflicts") and not allow_conflicts:
        raise SubhueError(
            "IMPORT_CONFLICT",
            f"import conflicts with concurrent edits ({len(report['conflicts'])} segment(s))",
            hint="inspect with `subhue import-sub --dry-run` and resolve conflicts, or pass --allow-conflicts",
            details={"report": report},
        )
    target_stage = "06_translated" if stage == "07_formatted" else stage
    rev = len(ws.list_patch_revs()) + 1
    with ws.lock():
        ws.load_manifest()
        ws.record_next_seg_num(int(report.get("next_seg_num") or 1))
        ws.record_patch(
            rev,
            {"mode": "import_sub", "base_revision": ir.revision, "operations": [], "source_file": str(path)},
            ir,
            new_ir,
            target_stage=target_stage,
        )
        ws.write_stage(target_stage, new_ir)
    return {
        "ok": True,
        "workspace": str(ws.run_dir),
        "stage": target_stage,
        "revision": new_ir.revision,
        "patch_rev": rev,
        "file_meta": file_meta,
        "report": report,
        "hint": "re-run `subhue format-layout` or `subhue export` to bake final effects",
    }


def import_transcript_cmd(
    video: str | None = typer.Option(None, "--for"),
    work_dir: str | None = typer.Option(None, "-w"),
    file: str = typer.Option(..., "--file", help="path to structured JSON transcript (segments/words/speakers)"),
    language: str | None = typer.Option(None, "--language", help="default primary language code"),
    provider: str | None = typer.Option(None, "--provider", help="override source provider label in IR"),
    kind: str = typer.Option("speech", "--kind", help="default segment kind (speech | singing | sound_event | music)"),
    dry_run: bool = typer.Option(False, "--dry-run", help="validate and preview without writing 01_raw"),
    overwrite: bool = typer.Option(False, "--overwrite", help="replace existing 01_raw if workspace is initialized"),
) -> None:
    return guarded(_impl_import_transcript)(video, work_dir, file, language, provider, kind, dry_run, overwrite)


def import_sub_cmd(
    video: str | None = typer.Option(None, "--for"),
    work_dir: str | None = typer.Option(None, "-w"),
    file: str = typer.Option(..., "--file"),
    init: bool = typer.Option(
        False, "--init", help="initialize a new workspace from an external subtitle without running ASR"
    ),
    language: str | None = typer.Option(None, "--language", help="primary language code for --init"),
    kind: str = typer.Option(
        "speech", "--kind", help="default segment kind for --init (speech | singing | sound_event | music)"
    ),
    dry_run: bool = typer.Option(False, "--dry-run", help="preview diff and conflicts without writing workspace"),
    base_revision: int | None = typer.Option(
        None, "--base-revision", help="override expected base revision for conflict detection"
    ),
    allow_conflicts: bool = typer.Option(
        False, "--allow-conflicts", help="force import even when revision/3-way conflicts or source mismatch occur"
    ),
) -> None:
    return guarded(_impl_import_sub)(
        video, work_dir, file, init, language, kind, dry_run, base_revision, allow_conflicts
    )


def register(app: typer.Typer) -> None:
    app.command("import-sub")(import_sub_cmd)
    app.command("import-transcript")(import_transcript_cmd)
