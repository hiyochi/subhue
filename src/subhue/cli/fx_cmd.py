from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import typer

from ..core.config import load_config
from ..core.workspace import write_json_atomic
from ..export.fonts import font_search_dirs
from ..export.fx_suggest import build_fx_suggestion, list_style_presets, save_style_preset
from ..schema.fx_plan import FxPlan
from ..schema.response import SubhueError
from .common import (
    check_plan_fonts as _check_plan_fonts,
)
from .common import (
    guarded,
    load_latest,
    plan_font_families,
    project_dir,
    record_decision,
    record_fx_plan_usage,
    record_stage_metric,
    require_fresh,
    workspace_required,
)
from .common import (
    load_fx_plan_with_source as _load_plan_with_source,
)


def _impl_suggest_fx(
    video: str | None,
    work_dir: str | None,
    sample_frames: bool = True,
    samples: int = 6,
    out: str | None = None,
    title: str | None = None,
    subtitle: str = "",
    display_mode: str | None = None,
    preset: str | None = None,
    match_bilingual: bool = False,
    match_area_ratio: float = 1.0,
    profile: str | None = None,
    font_style: str | None = None,
    avoid_bottom: int | None = None,
    bilingual_order: str | None = None,
    punctuation: str | None = None,
) -> dict[str, Any]:
    t0_sfx = time.perf_counter()
    ws = workspace_required(video, work_dir)
    proj = project_dir()
    cfg = load_config(proj)
    stage, ir = load_latest(ws)
    require_fresh(ws, stage)
    effective_profile = profile or ws.manifest.get("profile")
    raw_vpath = (ws.manifest.get("video") or {}).get("path")
    video_path = Path(raw_vpath) if raw_vpath else None
    result = build_fx_suggestion(
        ir,
        cfg,
        video_path,
        sample_frames=sample_frames,
        sample_count=samples,
        title=title,
        subtitle=subtitle,
        preset=preset,
        project_dir=ws.project_dir,
        display_mode=display_mode,
        profile=effective_profile,
        font_style=font_style,
    )
    if display_mode is not None:
        from .common import VALID_DISPLAY_MODES

        if display_mode not in VALID_DISPLAY_MODES:
            raise SubhueError(
                "BAD_DISPLAY_MODE",
                f"unsupported display mode: {display_mode!r}",
                details={"options": sorted(VALID_DISPLAY_MODES)},
            )
        result["fx_plan"]["display_mode"] = display_mode
    if bilingual_order is not None:
        from .common import VALID_BILINGUAL_ORDERS

        if bilingual_order not in VALID_BILINGUAL_ORDERS:
            raise SubhueError(
                "BAD_BILINGUAL_ORDER",
                f"unsupported bilingual order: {bilingual_order!r}",
                details={"options": sorted(VALID_BILINGUAL_ORDERS)},
            )
        old_order = result["fx_plan"].get("bilingual_order")
        result["fx_plan"]["bilingual_order"] = bilingual_order
        if old_order != bilingual_order:
            result["adjustments"].append(
                f"set bilingual_order {old_order!r} -> {bilingual_order!r} (--bilingual-order)"
            )
            order_desc = (
                "source text will appear ABOVE translation"
                if bilingual_order == "orig_top"
                else "translation will appear ABOVE source text"
            )
            result["warnings"].append(
                f"overriding preset default bilingual_order {old_order!r} -> {bilingual_order!r}: {order_desc}; "
                "omit --bilingual-order unless the user explicitly requested this vertical order"
            )
    if avoid_bottom is not None:
        safe_zones = dict(result["fx_plan"].get("safe_zones") or {})
        old_bottom = int(safe_zones.get("bottom") or 0)
        new_bottom = max(old_bottom, int(avoid_bottom))
        safe_zones["bottom"] = new_bottom
        result["fx_plan"]["safe_zones"] = safe_zones
        if new_bottom != old_bottom:
            result["adjustments"].append(
                f"raised safe_zones.bottom from {old_bottom}px to {new_bottom}px (--avoid-bottom)"
            )
    if punctuation is not None:
        punct_key = punctuation.strip().lower()
        if punct_key not in {"clean", "preserve_commas", "preserve_all"}:
            raise SubhueError(
                "BAD_PUNCTUATION_MODE",
                f"unsupported punctuation mode: {punctuation!r}",
                details={"options": ["clean", "preserve_commas", "preserve_all"]},
            )
        result["fx_plan"]["punctuation"] = punct_key
        if punct_key == "preserve_commas":
            result["fx_plan"]["strip_trailing_punct"] = True
            result["fx_plan"]["replace_inner_cjk_punct"] = False
        elif punct_key == "preserve_all":
            result["fx_plan"]["strip_trailing_punct"] = False
            result["fx_plan"]["replace_inner_cjk_punct"] = False
        else:
            result["fx_plan"]["strip_trailing_punct"] = True
            result["fx_plan"]["replace_inner_cjk_punct"] = True
        result["adjustments"].append(f"set punctuation={punct_key!r} (--punctuation)")
    plan = FxPlan.model_validate(result["fx_plan"])
    dirs = font_search_dirs(cfg, ws.project_dir)
    font_check = _check_plan_fonts(ir, plan, plan_font_families(plan), dirs)
    warnings = list(result["warnings"])
    adjustments = list(result["adjustments"])
    bilingual_match: dict[str, Any] | None = None
    if match_bilingual:
        from ..export.style_match import apply_bilingual_match_to_plan

        resolved = font_check.get("resolved") or {}
        ref_info = resolved.get(plan.font)
        tr_fam = plan.translation_font or plan.font
        tr_info = resolved.get(tr_fam)
        if isinstance(ref_info, dict) and isinstance(tr_info, dict) and ref_info.get("path") and tr_info.get("path"):
            ref_lang = next((s.language for s in ir.segments if s.language), "ja")
            matched_out = apply_bilingual_match_to_plan(
                result["fx_plan"],
                (ref_info["path"], int(ref_info.get("font_number", 0))),
                (tr_info["path"], int(tr_info.get("font_number", 0))),
                ref_lang=ref_lang,
                target_lang=plan.translation_language,
                area_ratio=match_area_ratio,
                play_res_y=int(ir.media.display_height or 1080),
            )
            result["fx_plan"] = matched_out["plan"]
            plan = FxPlan.model_validate(result["fx_plan"])
            bilingual_match = matched_out["match"]
            matched_key = bilingual_match.get("target_style", "translation_style")
            adjustments.append(
                f"matched {matched_key} optically (font_size={bilingual_match['font_size']}, "
                f"outline_width={bilingual_match['outline_width']}, spacing={bilingual_match['spacing']})"
            )
        else:
            warnings.append("bilingual style match skipped: orig/translation font files not resolved locally")
    elif (
        not preset
        and plan.display_mode == "bilingual"
        and plan.translation_font
        and plan.translation_font.lower() != plan.font.lower()
    ):
        from ..export.style_match import measure_font_ink_metrics

        resolved = font_check.get("resolved") or {}
        ref_info = resolved.get(plan.font)
        tr_info = resolved.get(plan.translation_font)
        if isinstance(ref_info, dict) and isinstance(tr_info, dict) and ref_info.get("path") and tr_info.get("path"):
            try:
                tr_is_primary = plan.bilingual_order == "tr_top"
                prim_info, sec_info = (tr_info, ref_info) if tr_is_primary else (ref_info, tr_info)
                orig_lang_hint = (result.get("font_selection") or {}).get("orig_lang")
                prim_lang = plan.translation_language if tr_is_primary else orig_lang_hint
                sec_lang = orig_lang_hint if tr_is_primary else plan.translation_language
                prim_m = measure_font_ink_metrics(
                    prim_info["path"], int(prim_info.get("font_number", 0)), lang_hint=prim_lang
                )
                sec_m = measure_font_ink_metrics(
                    sec_info["path"], int(sec_info.get("font_number", 0)), lang_hint=sec_lang
                )
                prim_area = max(prim_m["ink_w"] * prim_m["ink_h"], 1e-6)
                sec_area = max(sec_m["ink_w"] * sec_m["ink_h"], 1e-6)
                # Preserve the preset's intentional size ratio while compensating cross-font ink difference (0.85..1.20).
                factor = max(0.85, min(1.20, (prim_area / sec_area) ** 0.5))
                if abs(factor - 1.0) >= 0.05:
                    target_key = "orig_style" if tr_is_primary else "translation_style"
                    sec_style = dict(result["fx_plan"].get(target_key) or {})
                    old_sz = int(sec_style.get("font_size") or 44)
                    new_sz = max(12, round(old_sz * factor))
                    if new_sz != old_sz:
                        sec_style["font_size"] = new_sz
                        result["fx_plan"][target_key] = sec_style
                        plan = FxPlan.model_validate(result["fx_plan"])
                        bilingual_match = {
                            "mode": "auto_mixed_font",
                            "target_style": target_key,
                            "factor": round(factor, 3),
                            "old_font_size": old_sz,
                            "font_size": new_sz,
                        }
                        adjustments.append(
                            f"mixed-font ink compensation on {target_key}: {old_sz} -> {new_sz} ({factor:.2f}x)"
                        )
            except Exception:
                pass
    if font_check.get("missing_fonts") or font_check.get("missing_glyphs"):
        warnings.append("recommended preset has missing fonts/glyphs; update font fields before burn")
    letterbox: dict[str, Any] | None = None
    if sample_frames:
        try:
            from ..media.ffmpeg import detect_letterbox

            vpath = ws.manifest.get("video", {}).get("path")
            if vpath:
                letterbox = detect_letterbox(vpath, cfg, media=ir.media.model_dump())
                if letterbox and letterbox.get("is_letterboxed"):
                    warnings.append(
                        f"letterbox detected: top={letterbox['top_px']}px bottom={letterbox['bottom_px']}px "
                        f"(content y={letterbox['content_top']}..{letterbox['content_bottom']}); "
                        "verify subtitle margins sit cleanly inside bars or content area"
                    )
        except Exception:
            letterbox = None
    out_path = Path(out).expanduser() if out else ws.fx_plan_path
    out_path.parent.mkdir(parents=True, exist_ok=True)
    write_json_atomic(out_path, result["fx_plan"])
    out_path_str = str(out_path)
    fx_plan_source = "explicit" if out else "workspace"
    record_fx_plan_usage(ws, "suggest_fx", out_path_str, plan)
    record_stage_metric(
        ws,
        "suggest-fx",
        duration_ms=round((time.perf_counter() - t0_sfx) * 1000),
        extra={"preset": result["recommended_preset"], "sample_frames": bool(sample_frames)},
    )
    return {
        "ok": True,
        "workspace": str(ws.run_dir),
        "stage": stage,
        "recommended_preset": result["recommended_preset"],
        "preset_path": result["preset_path"],
        "reason": result["reason"],
        "palette": result["palette"],
        "font_selection": result["font_selection"],
        "segment_roles": result["segment_roles"],
        "role_stats": result["role_stats"],
        "review_items": result["review_items"],
        "adjustments": adjustments,
        "bilingual_match": bilingual_match,
        "font_check": font_check,
        "output": out_path_str,
        "fx_plan_source": fx_plan_source,
        "fx_plan": result["fx_plan"],
        **({"letterbox": letterbox} if letterbox is not None else {}),
        "warnings": warnings,
    }


def suggest_fx_cmd(
    video: str | None = typer.Option(None, "--for"),
    work_dir: str | None = typer.Option(None, "-w"),
    sample_frames: bool = typer.Option(True, "--sample/--no-sample"),
    samples: int = typer.Option(6, "--samples", min=1, max=24),
    out: str | None = typer.Option(
        None,
        "--out",
        help="output path (defaults to <workspace>/fx_plan.json)",
    ),
    title: str | None = typer.Option(None, "--title", help="optional song title for title_card"),
    subtitle: str = typer.Option("", "--subtitle", help="optional subtitle for title_card"),
    display_mode: str | None = typer.Option(None, "--display-mode", help="bilingual | original_only | translated_only"),
    preset: str | None = typer.Option(None, "--preset", help="explicit preset name (project > global > builtin)"),
    match_bilingual: bool = typer.Option(
        False, "--match-bilingual", help="optically balance translation_style via fontTools ink metrics"
    ),
    match_area_ratio: float = typer.Option(
        1.0, "--match-area-ratio", min=0.25, max=4.0, help="target/reference glyph ink area ratio"
    ),
    profile: str | None = typer.Option(None, "--profile", help="override active workspace profile for font/preset"),
    font_style: str | None = typer.Option(
        None, "--font-style", help="override preferred font style: rounded | sans | serif | display"
    ),
    avoid_bottom: int | None = typer.Option(
        None,
        "--avoid-bottom",
        min=0,
        help="minimum safe_zones.bottom in pixels to avoid native/hardcoded bottom subtitles",
    ),
    bilingual_order: str | None = typer.Option(
        None,
        "--bilingual-order",
        help="override stacking order: tr_top (translation above source; default for non-singing) | orig_top (source above translation; concerts/MVs)",
    ),
    punctuation: str | None = typer.Option(
        None,
        "--punctuation",
        help="render-time punctuation policy: clean | preserve_commas | preserve_all",
    ),
) -> None:
    return guarded(_impl_suggest_fx)(
        video,
        work_dir,
        sample_frames,
        samples,
        out,
        title,
        subtitle,
        display_mode,
        preset,
        match_bilingual,
        match_area_ratio,
        profile,
        font_style,
        avoid_bottom,
        bilingual_order,
        punctuation,
    )


style_app = typer.Typer(name="style", add_completion=False, no_args_is_help=True, help="Manage reusable FX themes")


@style_app.command("list")
def style_list_cmd() -> None:
    def _run() -> dict[str, Any]:
        proj = project_dir()
        return {"ok": True, "project_dir": str(proj), "styles": list_style_presets(proj)}

    return guarded(_run)()


@style_app.command("save")
def style_save_cmd(
    name: str = typer.Option(..., "--name", help="theme preset name (lowercase letters, digits, '_' or '-')"),
    from_file: str = typer.Option(..., "--from", help="source fx_plan.json file"),
    scope: str = typer.Option("project", "--scope", help="project (.subhue/styles) | global (~/.config/subhue/styles)"),
) -> None:
    def _run() -> dict[str, Any]:
        from ..core.workspace import read_json

        src = Path(from_file).expanduser()
        if not src.is_file():
            raise SubhueError("FX_PLAN_NOT_FOUND", f"fx plan file not found: {src}")
        proj = project_dir()
        saved = save_style_preset(name, read_json(src), scope=scope, project_dir=proj)
        return {"ok": True, "name": name, "scope": scope, "path": str(saved)}

    return guarded(_run)()


@style_app.command("import-ass")
def style_import_ass_cmd(
    file: str = typer.Argument(..., help="source .ass file containing [V4+ Styles]"),
    name: str = typer.Option(..., "--name", help="theme preset name to save"),
    style_name: str = typer.Option("Default", "--style-name", help="ASS Style name to import"),
    base_preset: str | None = typer.Option(None, "--base-preset", help="optional base preset to merge onto"),
    scope: str = typer.Option("project", "--scope", help="project (.subhue/styles) | global (~/.config/subhue/styles)"),
    dry_run: bool = typer.Option(False, "--dry-run", help="preview imported fx_plan JSON without saving"),
) -> None:
    def _run() -> dict[str, Any]:
        from ..export.fx_suggest import parse_ass_style_to_fx_plan

        src = Path(file).expanduser()
        if not src.is_file():
            raise SubhueError("SUBTITLE_NOT_FOUND", f"ASS file not found: {src}")
        proj = project_dir()
        parsed = parse_ass_style_to_fx_plan(
            src.read_text(encoding="utf-8-sig", errors="replace"),
            style_name=style_name,
            base_preset=base_preset,
            project_dir=proj,
        )
        saved_path: str | None = None
        if not dry_run:
            saved = save_style_preset(name, parsed["fx_plan"], scope=scope, project_dir=proj)
            saved_path = str(saved)
        return {
            "ok": True,
            "name": name,
            "scope": scope,
            "dry_run": dry_run,
            "path": saved_path,
            **parsed,
        }

    return guarded(_run)()


def _impl_sample_region(
    video: str | None,
    work_dir: str | None,
    at: str,
    box: str,
    top: int = 6,
) -> dict[str, Any]:
    from ..export.fx_suggest import sample_region_colors
    from .common import parse_time_ms

    cfg = load_config(project_dir())
    if work_dir or not video:
        ws = workspace_required(video, work_dir)
        video_path = Path(ws.manifest["video"]["path"])
    else:
        video_path = Path(video).expanduser()
        if not video_path.is_absolute() and not video_path.exists():
            video_path = (project_dir() / video_path).resolve()
    at_ms = parse_time_ms(at)
    result = sample_region_colors(cfg, video_path, at_ms, box, top=top)
    return {"ok": True, "video": str(video_path), **result}


def sample_region_cmd(
    video: str | None = typer.Option(None, "--for"),
    work_dir: str | None = typer.Option(None, "-w"),
    at: str = typer.Option(..., "--at", help="timestamp (MM:SS, MM:SS.mmm, HH:MM:SS, or seconds)"),
    box: str = typer.Option(..., "--box", help="crop region x1,y1,x2,y2 (normalized 0..1 or pixel coords)"),
    top: int = typer.Option(6, "--top", min=1, max=20, help="top color clusters to return"),
) -> None:
    return guarded(_impl_sample_region)(video, work_dir, at, box, top)


fx_plan_app = typer.Typer(
    name="fx-plan", add_completion=False, no_args_is_help=True, help="Manage per-video fx_plan.json and baseline"
)


@fx_plan_app.command("accept-baseline")
def fx_plan_accept_baseline_cmd(
    video: str | None = typer.Option(None, "--for"),
    work_dir: str | None = typer.Option(None, "-w"),
    fx_plan: str | None = typer.Option(None, "--fx-plan", help="defaults to <workspace>/fx_plan.json"),
    reason: str = typer.Option(..., "--reason", help="short justification recorded with the accepted baseline"),
) -> None:
    def _run() -> dict[str, Any]:
        ws = workspace_required(video, work_dir)
        cfg = load_config(project_dir())
        plan, resolved_path, source = _load_plan_with_source(fx_plan, ws=ws, cfg=cfg)
        if source == "default" or not resolved_path:
            raise SubhueError(
                "FX_PLAN_NOT_FOUND",
                "no fx_plan.json found to accept as baseline",
                hint="run `subhue suggest-fx` first or pass `--fx-plan <path>`",
            )
        entry = record_fx_plan_usage(ws, "suggest_fx", resolved_path, plan)
        with ws.lock():
            ws.load_manifest()
            ws.manifest["fx_plan_baseline"] = {
                **entry,
                "accepted_reason": reason,
                "accepted_via": "fx-plan accept-baseline",
            }
            ws.manifest["fx_plan"] = {**entry, "accepted_reason": reason}
            ws.save_manifest()
        record_decision(ws, "fx_plan", "accept_baseline", {"path": resolved_path}, source="human", reason=reason)
        return {
            "ok": True,
            "workspace": str(ws.run_dir),
            "fx_plan": resolved_path,
            "fx_plan_source": source,
            "reason": reason,
            "baseline": ws.manifest["fx_plan_baseline"],
        }

    return guarded(_run)()


def register(app: typer.Typer) -> None:
    app.command("suggest-fx")(suggest_fx_cmd)
    app.command("sample-region")(sample_region_cmd)
    app.add_typer(style_app, name="style")
    app.add_typer(fx_plan_app, name="fx-plan")
