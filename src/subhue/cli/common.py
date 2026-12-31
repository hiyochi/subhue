from __future__ import annotations

import functools
import re
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import typer

from ..core.config import load_config
from ..core.jobs import finish_job_from_env, start_async, update_job_progress_from_env
from ..core.workspace import Workspace
from ..schema.response import EXIT_USAGE, SubhueError, emit_json


def _configure_streams() -> None:
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            try:
                reconfigure(encoding="utf-8")
            except Exception:
                pass


def guarded(fn: Callable[..., Any]) -> Callable[..., Any]:
    @functools.wraps(fn)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        _configure_streams()
        phase_name = str(getattr(fn, "__name__", "command")).removeprefix("_impl_").removeprefix("impl_")
        update_job_progress_from_env({"phase": phase_name})
        try:
            result = fn(*args, **kwargs)
        except typer.Exit:
            raise
        except typer.Abort:
            raise
        except SubhueError as exc:
            payload = exc.to_dict()
            emit_json(payload)
            finish_job_from_env(exc.exit_code, payload)
            raise typer.Exit(exc.exit_code)
        except Exception as exc:  # pragma: no cover - defensive
            import os
            import traceback

            if os.environ.get("SUBHUE_JOB_ID"):
                sys.stderr.write(traceback.format_exc())
                sys.stderr.flush()
            err = SubhueError("INTERNAL_ERROR", f"{type(exc).__name__}: {exc}", exit_code=EXIT_USAGE)
            payload = err.to_dict()
            emit_json(payload)
            finish_job_from_env(EXIT_USAGE, payload, error_summary=f"INTERNAL_ERROR: {type(exc).__name__}: {exc}")
            raise typer.Exit(EXIT_USAGE)
        emit_json(result)
        finish_job_from_env(0, result if isinstance(result, dict) else {"result": result})
        return result

    return wrapper


def project_dir() -> Path:
    return Path.cwd()


def find_workspace(
    video: str | None,
    work_dir: str | None,
) -> Workspace:
    return Workspace.find(project_dir(), video_path=video, work_dir=work_dir)


def parse_time_ms(value: str | float) -> int:
    if isinstance(value, (int, float)):
        return round(float(value))
    text = str(value).strip()
    if not text:
        return 0
    if ":" not in text:
        low = text.lower()
        try:
            if low.endswith("ms"):
                return round(float(low[:-2].strip()))
            if low.endswith("s"):
                return round(float(low[:-1].strip()) * 1000)
            return round(float(low) * 1000)
        except ValueError as exc:
            raise SubhueError("BAD_TIME", f"invalid time value: {value!r}") from exc
    parts = text.split(":")
    try:
        if len(parts) == 2:
            minutes, secs = parts
            return round((int(minutes) * 60 + float(secs)) * 1000)
        if len(parts) == 3:
            hours, minutes, secs = parts
            return round((int(hours) * 3600 + int(minutes) * 60 + float(secs)) * 1000)
    except ValueError as exc:
        raise SubhueError("BAD_TIME", f"invalid time value: {value!r}") from exc
    raise SubhueError("BAD_TIME", f"invalid time value: {value!r}")


def parse_range_ms(value: str) -> tuple[int, int]:
    m = re.match(r"^\s*(.+?)\s*[-–~]\s*(.+?)\s*$", value)
    if not m:
        raise SubhueError("BAD_RANGE", f"range must be START-END, got {value!r}")
    start = parse_time_ms(m.group(1))
    end = parse_time_ms(m.group(2))
    if end <= start:
        raise SubhueError("BAD_RANGE", f"range end must be after start: {value!r}")
    return start, end


def start_background(args: list[str], workspace: Workspace | None = None, description: str = "") -> dict[str, Any]:
    job = start_async(project_dir(), args, workspace=workspace.run_dir if workspace else None, description=description)
    return {
        "ok": True,
        "async": True,
        "job": job,
        "hint": f"poll with `subhue status --job {job['job_id']}` or wait with `subhue wait --job {job['job_id']}`",
    }


def workspace_required(video: str | None, work_dir: str | None) -> Workspace:
    ws = find_workspace(video, work_dir)
    ws.refresh_stale()
    return ws


_STAGE_RERUN_HINTS = {
    "02_proposed": "reconcile",
    "03_resolved": 'patch --file <patch.json> (with "mode": "reconcile_resolve")',
    "04_aligned": "align",
    "05_timed": "refine-timing",
    "06_translated": 'patch --file <patch.json> (with "mode": "translate_only")',
    "07_formatted": "format-layout",
}


def require_fresh(ws: Workspace, stage: str) -> None:
    from ..core.workspace import STAGE_ORDER

    ws.refresh_stale()
    stages = ws.manifest.get("stages", {})
    info = stages.get(stage, {})
    if info.get("stale"):
        stale_stages = [s for s in STAGE_ORDER if ws.has_stage(s) and stages.get(s, {}).get("stale")]
        rerun_cmds = [_STAGE_RERUN_HINTS[s] for s in stale_stages if s in _STAGE_RERUN_HINTS]
        hint = (
            f"re-run stale stages ({', '.join(rerun_cmds)}) or rollback upstream changes"
            if rerun_cmds
            else "re-run the affected stages or rollback upstream changes"
        )
        raise SubhueError(
            "STALE_SNAPSHOT",
            f"stage {stage} is stale relative to upstream",
            hint=hint,
            details={"stage": stage, "stale_stages": stale_stages},
        )


def load_latest(ws: Workspace, candidates: list[str] | None = None) -> tuple[str, Any]:
    stage = ws.latest_stage(candidates)
    if not stage:
        raise SubhueError(
            "STAGE_MISSING",
            "no transcript snapshots found in workspace",
            hint="run `subhue transcribe` first",
        )
    return stage, ws.load_stage(stage)


def translated_glossary_terms(glossary: dict[str, Any]) -> list[str]:
    """Return glossary keys that have a non-empty target translation."""
    terms: list[str] = []
    for key, val in glossary.items():
        if (isinstance(val, str) and val.strip()) or (
            isinstance(val, dict) and str(val.get("translation") or "").strip()
        ):
            terms.append(str(key))
    return terms


def load_glossary(project: Path, *, ws: Workspace | None = None) -> dict[str, Any]:
    from ..core.workspace import read_json

    merged: dict[str, Any] = {}
    candidates: list[Path] = []
    if ws is not None:
        candidates.append(ws.run_dir / "glossary.json")
    candidates.append(project / "glossary.json")
    for path in candidates:
        if not path.is_file():
            continue
        try:
            data = read_json(path)
            if isinstance(data, dict):
                merged.update(data)
        except Exception:
            continue
    return merged


def seed_workspace_glossary(ws: Workspace, keyterms: list[str]) -> int:
    """Seed workspace-level glossary.json with missing keyterms (empty target values)."""
    from ..core.workspace import read_json, write_json_atomic

    cleaned = [t.strip() for t in keyterms if isinstance(t, str) and t.strip()]
    if not cleaned:
        return 0
    path = ws.run_dir / "glossary.json"
    existing: dict[str, Any] = {}
    if path.is_file():
        try:
            raw = read_json(path)
            if isinstance(raw, dict):
                existing = dict(raw)
        except Exception:
            existing = {}
    added = 0
    for term in cleaned:
        if term not in existing:
            existing[term] = ""
            added += 1
    if added > 0:
        write_json_atomic(path, existing)
    return added


def ensure_cfg() -> dict[str, Any]:
    return load_config(project_dir())


def stale_summary(ws: Workspace) -> list[str]:
    ws.refresh_stale()
    return [stage for stage, info in ws.manifest.get("stages", {}).items() if info.get("stale")]


VALID_DISPLAY_MODES = {"bilingual", "original_only", "translated_only"}
VALID_BILINGUAL_ORDERS = {"orig_top", "tr_top"}


def record_decision(
    ws: Workspace,
    stage: str,
    kind: str,
    value: Any,
    *,
    reason: str = "",
    source: str = "auto",
) -> None:
    """Append a structured audit entry to manifest['decisions']."""
    from ..core.workspace import now_iso

    with ws.lock():
        ws.load_manifest()
        decisions = ws.manifest.setdefault("decisions", [])
        if not isinstance(decisions, list):
            decisions = []
            ws.manifest["decisions"] = decisions
        decisions.append(
            {
                "ts": now_iso(),
                "stage": stage,
                "kind": kind,
                "value": value,
                "source": source,
                "reason": reason,
            }
        )
        ws.save_manifest()


def resolve_fx_plan_path(
    file: str | None,
    *,
    ws: Workspace | None = None,
) -> tuple[str | None, str]:
    """Resolve an fx_plan path with precedence: explicit > workspace > default."""
    if file:
        return file, "explicit"
    if ws is not None and ws.fx_plan_path.is_file():
        return str(ws.fx_plan_path), "workspace"
    return None, "default"


def load_fx_plan_with_source(
    file: str | None,
    *,
    ws: Workspace | None = None,
    display_mode: str | None = None,
    bilingual_order: str | None = None,
    cfg: dict[str, Any] | None = None,
):
    from ..core.config import configured_display_mode
    from ..core.workspace import read_json
    from ..schema.fx_plan import FxPlan

    if display_mode is not None and display_mode not in VALID_DISPLAY_MODES:
        raise SubhueError(
            "BAD_DISPLAY_MODE",
            f"unsupported display mode: {display_mode!r}",
            details={"options": sorted(VALID_DISPLAY_MODES)},
        )
    if bilingual_order is not None and bilingual_order not in VALID_BILINGUAL_ORDERS:
        raise SubhueError(
            "BAD_BILINGUAL_ORDER",
            f"unsupported bilingual order: {bilingual_order!r}",
            details={"options": sorted(VALID_BILINGUAL_ORDERS)},
        )
    resolved_file, source = resolve_fx_plan_path(file, ws=ws)
    if not resolved_file:
        plan = FxPlan()
        if cfg is not None:
            updates: dict[str, Any] = {}
            cfg_mode = configured_display_mode(cfg)
            if cfg_mode is not None and display_mode is None:
                updates["display_mode"] = cfg_mode
            cfg_lang = str((cfg.get("defaults") or {}).get("translation_language") or "").strip()
            if cfg_lang:
                updates["translation_language"] = cfg_lang
            if updates:
                plan = plan.model_copy(update=updates)
    else:
        path = Path(resolved_file).expanduser()
        if not path.is_file():
            raise SubhueError("FX_PLAN_NOT_FOUND", f"fx plan not found: {path}")
        try:
            plan = FxPlan.model_validate(read_json(path))
        except Exception as exc:
            raise SubhueError("FX_PLAN_INVALID", f"invalid fx plan: {exc}") from exc
    overrides: dict[str, Any] = {}
    if display_mode is not None:
        overrides["display_mode"] = display_mode
    if bilingual_order is not None:
        overrides["bilingual_order"] = bilingual_order
    if overrides:
        plan = plan.model_copy(update=overrides)
    return plan, resolved_file, source


def load_fx_plan(
    file: str | None,
    *,
    ws: Workspace | None = None,
    display_mode: str | None = None,
    bilingual_order: str | None = None,
    cfg: dict[str, Any] | None = None,
):
    plan, _, _ = load_fx_plan_with_source(
        file,
        ws=ws,
        display_mode=display_mode,
        bilingual_order=bilingual_order,
        cfg=cfg,
    )
    return plan


def all_ir_text(ir) -> str:
    parts: list[str] = []
    for seg in ir.segments:
        parts.append(seg.text)
        parts.extend(seg.translations.values())
    return "".join(parts)


def plan_font_families(plan) -> list[str]:
    families = [plan.font]
    for fam in (plan.translation_font, plan.accent_font, plan.lyric_font, plan.lyric_translation_font):
        if fam and fam not in families:
            families.append(fam)
    return families


def check_plan_fonts(ir, plan, families: list[str], dirs: list[Path]) -> dict[str, Any]:
    from ..export.fonts import check_fonts

    if not any((plan.translation_font, plan.accent_font, plan.lyric_font, plan.lyric_translation_font)):
        return check_fonts(families, all_ir_text(ir), dirs)
    lang = plan.translation_language
    orig_parts: list[str] = []
    tr_parts: list[str] = []
    lyric_orig_parts: list[str] = []
    lyric_tr_parts: list[str] = []
    accent_parts: list[str] = []
    if plan.title_card:
        if plan.accent_font:
            accent_parts.append(plan.title_card.title)
        else:
            orig_parts.append(plan.title_card.title)
        if plan.title_card.subtitle:
            sub_txt = plan.title_card.subtitle
            sub_has_han = any("\u3400" <= ch <= "\u4dbf" or "\u4e00" <= ch <= "\u9fff" for ch in sub_txt)
            sub_has_kana = any("\u3040" <= ch <= "\u30ff" for ch in sub_txt)
            if plan.translation_font and sub_has_han and not sub_has_kana:
                tr_parts.append(sub_txt)
            else:
                orig_parts.append(sub_txt)
    for badge in plan.calls:
        if plan.accent_font:
            accent_parts.append(badge.text)
        else:
            orig_parts.append(badge.text)
    for seg in ir.segments:
        role = plan.segment_roles.get(seg.id) or (seg.fx.get("role") if isinstance(seg.fx, dict) else None)
        is_lyric = seg.kind == "singing" and role not in {"call", "mc", "hook", "comment"}
        if plan.accent_font and role in {"hook", "call"}:
            accent_parts.append(seg.text)
        elif plan.lyric_font and is_lyric:
            lyric_orig_parts.append(seg.text)
        else:
            orig_parts.append(seg.text)
        seg_tr = seg.translations.get(lang, "")
        if seg_tr:
            if plan.lyric_translation_font and is_lyric:
                lyric_tr_parts.append(seg_tr)
            else:
                tr_parts.append(seg_tr)
    orig_text = "".join(orig_parts)
    tr_text = "".join(tr_parts)
    lyric_orig_text = "".join(lyric_orig_parts)
    lyric_tr_text = "".join(lyric_tr_parts)
    accent_text = "".join(accent_parts)
    checks: list[dict[str, Any]] = []
    if plan.display_mode in {"bilingual", "original_only"}:
        if orig_text:
            checks.append(check_fonts([plan.font], orig_text, dirs))
        if plan.lyric_font and lyric_orig_text:
            checks.append(check_fonts([plan.lyric_font], lyric_orig_text, dirs))
    tr_font = plan.translation_font or plan.font
    if plan.display_mode in {"bilingual", "translated_only"}:
        if tr_text:
            checks.append(check_fonts([tr_font], tr_text, dirs))
        if plan.lyric_translation_font and lyric_tr_text:
            checks.append(check_fonts([plan.lyric_translation_font], lyric_tr_text, dirs))
    if plan.accent_font and accent_text:
        checks.append(check_fonts([plan.accent_font], accent_text, dirs))
    if not checks:
        return check_fonts(families, all_ir_text(ir), dirs)
    resolved: dict[str, Any] = {}
    missing_fonts: list[str] = []
    missing_glyphs: list[str] = []
    for chk in checks:
        resolved.update(chk.get("resolved") or {})
        for mf in chk.get("missing_fonts") or []:
            if mf not in missing_fonts:
                missing_fonts.append(mf)
        for mg in chk.get("missing_glyphs") or []:
            if mg not in missing_glyphs:
                missing_glyphs.append(mg)
    return {
        "ok": not missing_fonts and not missing_glyphs,
        "resolved": resolved,
        "missing_fonts": missing_fonts,
        "missing_glyphs": missing_glyphs,
    }


def summarize_fx_plan(plan) -> dict[str, Any]:
    """Return a compact, comparable summary of style-defining FxPlan fields."""
    return {
        "display_mode": plan.display_mode,
        "bilingual_order": plan.bilingual_order,
        "font": plan.font,
        "translation_font": plan.translation_font,
        "strip_trailing_punct": bool(plan.strip_trailing_punct),
        "replace_inner_cjk_punct": bool(plan.replace_inner_cjk_punct),
        "translation_color_mode": plan.translation_style.color_mode,
        "translation_fallback_color": plan.translation_style.fallback_color,
        "glow_fx": bool(plan.glow_fx),
        "karaoke": bool(plan.karaoke),
        "safe_zones.bottom": int(plan.safe_zones.bottom),
        "orig_style.margin_v": int(plan.orig_style.margin_v),
        "translation_style.margin_v": int(plan.translation_style.margin_v),
        "orig_style.font_size": int(plan.orig_style.font_size),
        "translation_style.font_size": int(plan.translation_style.font_size),
        "fade_in_ms": int(plan.fade_in_ms),
        "fade_out_ms": int(plan.fade_out_ms),
    }


def record_fx_plan_usage(
    ws: Workspace,
    action: str,
    fx_plan_path: str | None,
    plan,
) -> dict[str, Any]:
    """Persist a compact summary of the fx_plan used by render/export/suggest commands."""
    from ..core.workspace import file_sha256, now_iso

    resolved_path: str | None = None
    sha256: str | None = None
    if fx_plan_path:
        p = Path(fx_plan_path).expanduser()
        resolved_path = str(p)
        if p.is_file():
            try:
                sha256 = file_sha256(p)
            except Exception:
                sha256 = None
    entry: dict[str, Any] = {
        "action": action,
        "path": resolved_path,
        "sha256": sha256,
        "ts": now_iso(),
        "summary": summarize_fx_plan(plan),
    }
    with ws.lock():
        ws.load_manifest()
        ws.manifest["fx_plan"] = entry
        if action == "suggest_fx":
            ws.manifest["fx_plan_baseline"] = entry
        ws.save_manifest()
    return entry


def record_stage_metric(
    ws: Workspace,
    stage: str,
    *,
    duration_ms: int,
    media_duration_ms: int | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Append a compact timing sample to manifest['metrics']['events'] for `subhue stats`."""
    from ..core.workspace import now_iso

    event: dict[str, Any] = {
        "stage": stage,
        "ts": now_iso(),
        "duration_ms": max(0, int(duration_ms)),
    }
    if media_duration_ms and media_duration_ms > 0:
        event["rtf"] = round(max(0, int(duration_ms)) / float(media_duration_ms), 4)
    if extra:
        event["extra"] = extra
    with ws.lock():
        ws.load_manifest()
        metrics = dict(ws.manifest.get("metrics") or {})
        events = list(metrics.get("events") or [])
        events.append(event)
        if len(events) > 200:
            events = events[-200:]
        metrics["events"] = events
        ws.manifest["metrics"] = metrics
        ws.save_manifest()
    return event
