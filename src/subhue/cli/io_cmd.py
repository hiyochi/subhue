from __future__ import annotations

import json
import os
import re
import time
import uuid
from pathlib import Path
from typing import Any

import typer

from ..core.config import load_config
from ..core.workspace import write_json_atomic
from ..export.ass_renderer import render_ass
from ..export.fonts import (
    font_search_dirs,
    resolve_font_files,
    subset_font,
)
from ..export.srt_vtt import render_srt, render_vtt
from ..media.burner import QUALITY_CRF
from ..media.burner import burn as run_burn
from ..media.ffmpeg import probe_media, run_binary
from ..postprocess.linter import compute_translation_coverage
from ..schema.fx_plan import FxPlan
from ..schema.response import EXIT_DEPENDENCY, SubhueError
from .common import (
    all_ir_text as _all_text,
)
from .common import (
    check_plan_fonts as _check_plan_fonts,
)
from .common import (
    guarded,
    load_latest,
    parse_range_ms,
    plan_font_families,
    project_dir,
    record_decision,
    record_fx_plan_usage,
    record_stage_metric,
    require_fresh,
    start_background,
    workspace_required,
)
from .common import (
    load_fx_plan_with_source as _load_plan_with_source,
)
from .io_preview import run_preview_frame


def _render_with_font_check(
    ir,
    plan: FxPlan,
    cfg: dict[str, Any],
    project: Path,
    *,
    editable: bool = False,
    source_fingerprint: str | None = None,
) -> dict[str, Any]:
    dirs = font_search_dirs(cfg, project)
    font_families_guess = plan_font_families(plan)
    pre_check = _check_plan_fonts(ir, plan, font_families_guess, dirs)
    resolved_map = {
        fam: (info["path"], int(info.get("font_number", 0)))
        for fam, info in (pre_check.get("resolved") or {}).items()
        if isinstance(info, dict) and info.get("path")
    }
    families: list[str] = []
    rendered = render_ass(
        ir,
        plan,
        editable=editable,
        font_families_out=families,
        font_files=resolved_map,
        source_fingerprint=source_fingerprint,
    )
    font_check = (
        pre_check
        if set(rendered["font_families"]) == set(font_families_guess)
        else _check_plan_fonts(ir, plan, rendered["font_families"], dirs)
    )
    warnings: list[str] = []
    degraded = False
    if (
        not editable
        and plan.render_mode == "clip"
        and (font_check.get("missing_fonts") or font_check.get("missing_glyphs"))
    ):
        plan = plan.model_copy(update={"render_mode": "char"})
        families = []
        rendered = render_ass(
            ir,
            plan,
            editable=editable,
            font_families_out=families,
            font_files=resolved_map,
            source_fingerprint=source_fingerprint,
        )
        degraded = True
        warnings.append("clip render degraded to char due to missing font/glyph coverage")
    if font_check.get("missing_fonts"):
        warnings.append(f"missing fonts: {font_check['missing_fonts']}")
    if font_check.get("missing_glyphs"):
        warnings.append(f"missing glyphs: {len(font_check['missing_glyphs'])}")
    font_files = resolve_font_files(rendered["font_families"], dirs)
    try:
        from ..export.ass_fonts import check_ass_fonts

        la_check = check_ass_fonts(
            rendered["ass_text"],
            cfg,
            project,
            use_libass=True,
        )
        if la_check.get("fallbacks"):
            font_check["libass_fallbacks"] = la_check["fallbacks"]
            for msg in la_check.get("warnings") or []:
                if msg not in warnings and msg.startswith("font fallback:"):
                    warnings.append(msg)
    except Exception:
        pass
    return {
        "plan": plan,
        "rendered": rendered,
        "font_check": font_check,
        "font_files": font_files,
        "warnings": warnings,
        "degraded": degraded,
    }


def _sanitize_slug(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", text).strip("._-") or "sub"


def _fmt_range_tag(ms: int) -> str:
    h, rem = divmod(max(0, int(ms)), 3_600_000)
    m, rem = divmod(rem, 60_000)
    s, milli = divmod(rem, 1000)
    base = f"{h:02d}h{m:02d}m{s:02d}s" if h else f"{m:02d}m{s:02d}s"
    return f"{base}{milli:03d}" if milli else base


def _default_burn_path(
    ws,
    plan: FxPlan,
    container_name: str,
    revision: int,
    range_ms: tuple[int, int] | None,
    *,
    ir=None,
) -> Path:
    del revision
    stem = Path(ws.manifest["video"]["name"]).stem
    if ir is not None:
        tag = _subtitle_lang_tag(plan.display_mode, ir, plan.translation_language)
    else:
        tr_tag = _lang_short_tag(plan.translation_language) or "tr"
        tag = (
            tr_tag
            if plan.display_mode == "translated_only"
            else ("orig" if plan.display_mode == "original_only" else f"bi-{tr_tag}")
        )
    if range_ms:
        rtag = f"{_fmt_range_tag(range_ms[0])}-{_fmt_range_tag(range_ms[1])}"
        return ws.project_dir / f"{stem}.preview.{rtag}.{tag}.{container_name}"
    return ws.project_dir / f"{stem}.{tag}.{container_name}"


def _check_delivery_coverage(
    ir,
    plan: FxPlan,
    *,
    allow_incomplete: bool = False,
    context: str = "delivery",
) -> tuple[dict[str, Any], list[str]]:
    coverage = compute_translation_coverage(
        ir,
        display_mode=plan.display_mode,
        target_language=plan.translation_language,
    )
    warnings: list[str] = []
    if plan.display_mode == "original_only":
        return coverage, warnings
    missing = int(coverage["missing_segments"])
    if missing <= 0:
        return coverage, warnings
    lang = coverage["target_language"] or plan.translation_language
    sample_ids = coverage["missing_seg_ids"][:10]
    if plan.display_mode == "translated_only":
        if not allow_incomplete:
            raise SubhueError(
                "INCOMPLETE_TRANSLATION",
                f"{context} blocked: {missing}/{coverage['total_segments']} segment(s) missing [{lang}] translation in translated_only mode",
                hint="translate missing segments or pass --allow-incomplete to generate an incomplete draft",
                details={"coverage": coverage, "missing_sample_ids": sample_ids},
            )
        warnings.append(
            f"incomplete translated_only draft: {missing}/{coverage['total_segments']} segment(s) missing [{lang}] ({', '.join(sample_ids)})"
        )
    else:
        warnings.append(
            f"partial translation coverage: {missing}/{coverage['total_segments']} segment(s) missing [{lang}] ({', '.join(sample_ids)})"
        )
    return coverage, warnings


def _probe_streams_summary(path: str | Path, cfg: dict[str, Any]) -> list[dict[str, Any]]:
    proc = run_binary(
        cfg,
        "ffprobe",
        ["-v", "error", "-print_format", "json", "-show_streams", str(Path(path).resolve())],
    )
    raw = json.loads(proc.stdout or "{}")
    out: list[dict[str, Any]] = []
    for st in raw.get("streams", []) or []:
        tags = st.get("tags") or {}
        out.append(
            {
                "index": st.get("index"),
                "codec_type": st.get("codec_type"),
                "codec_name": st.get("codec_name"),
                "language": tags.get("language"),
                "title": tags.get("title"),
            }
        )
    return out


def _serialize_export_segment(
    seg,
    *,
    target_lang: str,
    with_words: bool,
    compact_words: bool = False,
) -> dict[str, Any]:
    item: dict[str, Any] = {
        "id": seg.id,
        "start_ms": seg.start_ms,
        "end_ms": seg.end_ms,
        "text": seg.text,
        "translation": seg.translations.get(target_lang),
        "translations": dict(seg.translations),
        "kind": seg.kind,
        "track": seg.track,
        "speaker_ids": list(seg.speaker_ids),
        "color_spans": [c.model_dump(mode="json") for c in seg.color_spans],
        "translation_color_spans": {
            k: [c.model_dump(mode="json") for c in v] for k, v in seg.translation_color_spans.items()
        },
    }
    if with_words:
        item["words"] = (
            [[w.text, w.start_ms, w.end_ms] for w in seg.words]
            if compact_words
            else [{"text": w.text, "start_ms": w.start_ms, "end_ms": w.end_ms} for w in seg.words]
        )
    return item


def _lang_short_tag(lang: str | None) -> str:
    raw = (lang or "").strip().lower().replace("_", "-")
    if not raw or raw in {"und", "auto", "mul"}:
        return ""
    if raw in {"zh", "zh-cn", "zh-hans", "zh-sg", "chs", "sc"}:
        return "sc"
    if raw in {"zh-tw", "zh-hk", "zh-mo", "zh-hant", "cht", "tc"}:
        return "tc"
    if raw in {"ja", "jp", "jpn", "japanese"}:
        return "jp"
    if raw in {"en", "eng", "english"}:
        return "en"
    primary = raw.split("-", 1)[0]
    return re.sub(r"[^a-z0-9]", "", primary)


def _subtitle_lang_tag(display_mode: str, ir, translation_language: str) -> str:
    tr_tag = _lang_short_tag(translation_language) or "tr"
    if display_mode == "translated_only":
        return tr_tag
    orig_hint = ir.source.primary_language or next((s.language for s in ir.segments if s.language), None)
    orig_tag = _lang_short_tag(orig_hint)
    if not orig_tag and ir.segments:
        from ..export.fx_suggest import _detect_script_lang

        texts = [s.text for s in ir.segments if s.text]
        weights = [max(1.0, float(s.end_ms - s.start_ms)) for s in ir.segments if s.text]
        orig_tag = _lang_short_tag(_detect_script_lang(texts, weights=weights))
    if display_mode == "original_only":
        return orig_tag or "orig"
    if orig_tag in {"jp", "en"} and tr_tag in {"sc", "tc"}:
        return f"{orig_tag}{tr_tag}"
    if orig_tag and orig_tag != tr_tag:
        return f"{orig_tag}-{tr_tag}"
    return "bi"


def _impl_export(
    video: str | None,
    work_dir: str | None,
    format: str = "ass",
    fx_plan: str | None = None,
    editable: bool = False,
    out: str | None = None,
    display_mode: str | None = None,
    allow_incomplete: bool = False,
    with_words: bool = True,
    compact_words: bool = False,
    overwrite: bool = False,
    bilingual_order: str | None = None,
    plain_name: bool = False,
    dry_run: bool = False,
    codec: str | None = None,
    crf: int | None = None,
    maxrate: str | None = None,
    max_size_ratio: float | None = None,
    rate_cap: bool = True,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    ws = workspace_required(video, work_dir)
    cfg = load_config(project_dir())
    stage, ir = load_latest(ws)
    require_fresh(ws, stage)
    plan, resolved_fx_plan, fx_plan_source = _load_plan_with_source(
        fx_plan,
        ws=ws,
        display_mode=display_mode,
        bilingual_order=bilingual_order,
        cfg=cfg,
    )
    effective_allow_incomplete = allow_incomplete or bool(
        cfg.get("policies", {}).get("allow_incomplete_delivery", False)
    )
    effective_overwrite = overwrite or bool(cfg.get("policies", {}).get("allow_overwrite", False))
    coverage, cov_warnings = _check_delivery_coverage(
        ir, plan, allow_incomplete=effective_allow_incomplete, context="export"
    )
    fmt = format.lower()
    if fmt not in {"ass", "srt", "vtt", "json", "jsonl", "all"}:
        raise SubhueError("BAD_FORMAT", f"unsupported format: {format}")
    formats = ["ass", "srt", "vtt"] if fmt == "all" else [fmt]
    video_stem = Path(ws.manifest["video"]["name"]).stem
    if out:
        out_path = Path(out).expanduser()
        if len(formats) == 1 and out_path.suffix.lower().lstrip(".") == formats[0]:
            out_dir = out_path.parent
            out_dir.mkdir(parents=True, exist_ok=True)
            targets = {formats[0]: out_path}
        else:
            out_dir = out_path
            out_dir.mkdir(parents=True, exist_ok=True)
            targets = {f: out_dir / f"{video_stem}.{f}" for f in formats}
    elif fmt in {"ass", "srt", "vtt", "all"} and not editable:
        out_dir = ws.project_dir
        out_dir.mkdir(parents=True, exist_ok=True)
        if plain_name:
            targets = {f: out_dir / f"{video_stem}.{f}" for f in formats}
        else:
            tag = _subtitle_lang_tag(plan.display_mode, ir, plan.translation_language)
            targets = {f: out_dir / f"{video_stem}.{tag}.{f}" for f in formats}
    else:
        out_dir = ws.run_dir / "exports"
        out_dir.mkdir(parents=True, exist_ok=True)
        targets = {f: out_dir / f"{video_stem}.{f}" for f in formats}

    if fmt in {"ass", "srt", "vtt", "all"} and not editable and not effective_overwrite:
        for target in targets.values():
            if target.exists():
                raise SubhueError(
                    "OUTPUT_EXISTS",
                    f"output file already exists: {target}",
                    hint="pass --overwrite to replace it or choose a different --out path",
                    details={"output": str(target)},
                )

    from ..core.workspace import write_text_atomic

    def _safe_write_export(target_path: Path, content: str, *, encoding: str, allow_overwrite: bool) -> None:
        try:
            write_text_atomic(target_path, content, encoding=encoding, overwrite=allow_overwrite)
        except FileExistsError as exc:
            raise SubhueError(
                "OUTPUT_EXISTS",
                f"output file already exists: {target_path}",
                hint="pass --overwrite to replace it or choose a different --out path",
                details={"output": str(target_path)},
            ) from exc

    if fmt in {"json", "jsonl"}:
        target = targets[fmt]
        target_lang = plan.translation_language
        seg_items = [
            _serialize_export_segment(
                s,
                target_lang=target_lang,
                with_words=with_words,
                compact_words=compact_words,
            )
            for s in ir.segments
        ]
        if fmt == "json":
            doc = {
                "schema_version": "1.0.0",
                "stage": stage,
                "revision": ir.revision,
                "translation_language": target_lang,
                "media": ir.media.model_dump(mode="json"),
                "source": ir.source.model_dump(mode="json"),
                "speakers": {k: v.model_dump(mode="json") for k, v in ir.speakers.items()},
                "segments": seg_items,
            }
            _safe_write_export(
                target,
                json.dumps(doc, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
                allow_overwrite=True,
            )
        else:
            lines = [json.dumps(item, ensure_ascii=False) for item in seg_items]
            _safe_write_export(
                target,
                ("\n".join(lines) + "\n") if lines else "",
                encoding="utf-8",
                allow_overwrite=True,
            )
        return {
            "ok": True,
            "workspace": str(ws.run_dir),
            "stage": stage,
            "revision": ir.revision,
            "format": fmt,
            "files": {fmt: str(target)},
            "segments": len(seg_items),
            "with_words": with_words,
            "compact_words": compact_words if with_words else False,
            "fx_plan": resolved_fx_plan,
            "fx_plan_source": fx_plan_source,
            "coverage": coverage,
            "warnings": cov_warnings,
        }

    source_fp = str((ws.manifest.get("video") or {}).get("fingerprint") or "")
    rendered_info = _render_with_font_check(
        ir, plan, cfg, ws.project_dir, editable=editable, source_fingerprint=source_fp or None
    )
    files: dict[str, str] = {}
    editable_meta: dict[str, Any] | None = None
    allow_export_overwrite = effective_overwrite or editable
    for f in formats:
        target = targets[f]
        if f == "ass":
            _safe_write_export(
                target,
                rendered_info["rendered"]["ass_text"],
                encoding="utf-8-sig",
                allow_overwrite=allow_export_overwrite,
            )
            if editable:
                editable_meta = {
                    "base_revision": ir.revision,
                    "source_fingerprint": source_fp or None,
                    "display_mode": rendered_info["plan"].display_mode,
                    "translation_language": rendered_info["plan"].translation_language,
                    "segment_count": len(ir.segments),
                }
                sidecar = target.with_name(target.name + ".subhue.meta.json")
                write_json_atomic(sidecar, editable_meta)
                files["meta"] = str(sidecar)
        elif f == "srt":
            _safe_write_export(
                target,
                render_srt(ir, rendered_info["plan"]),
                encoding="utf-8",
                allow_overwrite=allow_export_overwrite,
            )
        else:
            _safe_write_export(
                target,
                render_vtt(ir, rendered_info["plan"]),
                encoding="utf-8",
                allow_overwrite=allow_export_overwrite,
            )
        files[f] = str(target)
    payload: dict[str, Any] = {
        "ok": True,
        "workspace": str(ws.run_dir),
        "stage": stage,
        "files": files,
        "display_mode": rendered_info["plan"].display_mode,
        "bilingual_order": rendered_info["plan"].bilingual_order,
        "render_mode": rendered_info["plan"].render_mode,
        "editable": editable,
        "fx_plan": resolved_fx_plan,
        "fx_plan_source": fx_plan_source,
        "stats": rendered_info["rendered"]["stats"],
        "play_res": rendered_info["rendered"]["play_res"],
        "coverage": coverage,
        "font_check": rendered_info["font_check"],
        "degraded": rendered_info["degraded"],
        "warnings": [*cov_warnings, *rendered_info["warnings"]],
    }
    record_fx_plan_usage(ws, "export", resolved_fx_plan, rendered_info["plan"])
    record_stage_metric(ws, "export", duration_ms=round((time.perf_counter() - t0) * 1000), extra={"format": fmt})
    if editable_meta is not None:
        payload["editable_meta"] = editable_meta
    return payload


def _impl_preview_frame(
    video: str | None,
    work_dir: str | None,
    fx_plan: str | None = None,
    at: str | None = None,
    times: str | None = None,
    scale: str | None = None,
    contact_sheet: str | None = None,
    out: str | None = None,
    detect_safe_zones: bool | None = None,
    display_mode: str | None = None,
    bilingual_order: str | None = None,
    sample_strategy: str = "even",
) -> dict[str, Any]:
    t0_prev = time.perf_counter()
    ws = workspace_required(video, work_dir)
    cfg = load_config(project_dir())
    stage, ir = load_latest(ws)
    require_fresh(ws, stage)
    if not ir.media.has_video:
        raise SubhueError(
            "AUDIO_ONLY",
            "preview-frame requires a video stream; audio-only source needs a cover",
        )
    plan, resolved_fx_plan, fx_plan_source = _load_plan_with_source(
        fx_plan,
        ws=ws,
        display_mode=display_mode,
        bilingual_order=bilingual_order,
        cfg=cfg,
    )
    rendered_info = _render_with_font_check(ir, plan, cfg, ws.project_dir)
    record_fx_plan_usage(ws, "preview_frame", resolved_fx_plan, rendered_info["plan"])
    preview_res = run_preview_frame(
        ws,
        cfg,
        stage,
        ir,
        rendered_info,
        at=at,
        times=times,
        scale=scale,
        contact_sheet=contact_sheet,
        out=out,
        detect_safe_zones=detect_safe_zones,
        sample_strategy=sample_strategy,
    )
    prev_extra: dict[str, Any] = {"frames": len(preview_res.get("frames") or [])}
    if isinstance(preview_res.get("timing"), dict):
        prev_extra.update(preview_res["timing"])
    record_stage_metric(
        ws, "preview-frame", duration_ms=round((time.perf_counter() - t0_prev) * 1000), extra=prev_extra
    )
    return {
        **preview_res,
        "fx_plan": resolved_fx_plan,
        "fx_plan_source": fx_plan_source,
    }


def _impl_burn(
    video: str | None,
    work_dir: str | None,
    fx_plan: str | None = None,
    quality: str | None = None,
    hwaccel: str | None = None,
    range_: str | None = None,
    hdr_tonemap: bool = False,
    preserve_hdr: bool = False,
    allow_font_fallback: bool = False,
    cover: str | None = None,
    cfr: float | None = None,
    container: str | None = None,
    editable: bool = False,
    out: str | None = None,
    async_: bool = False,
    display_mode: str | None = None,
    allow_incomplete: bool = False,
    overwrite: bool = False,
    bilingual_order: str | None = None,
    dry_run: bool = False,
    codec: str | None = None,
    crf: int | None = None,
    maxrate: str | None = None,
    max_size_ratio: float | None = None,
    rate_cap: bool = True,
) -> dict[str, Any]:
    t0_burn = time.perf_counter()
    ws = workspace_required(video, work_dir)
    cfg = load_config(project_dir())
    if async_:
        args = ["burn"]
        if video:
            args += ["--for", video]
        if work_dir:
            args += ["-w", work_dir]
        if fx_plan:
            args += ["--fx-plan", fx_plan]
        if display_mode:
            args += ["--display-mode", display_mode]
        if bilingual_order:
            args += ["--bilingual-order", bilingual_order]
        if quality:
            args += ["--quality", quality]
        if hwaccel:
            args += ["--hwaccel", hwaccel]
        if range_:
            args += ["--range", range_]
        if hdr_tonemap:
            args.append("--hdr-tonemap")
        if preserve_hdr:
            args.append("--preserve-hdr")
        if allow_font_fallback:
            args.append("--allow-font-fallback")
        if allow_incomplete:
            args.append("--allow-incomplete")
        if overwrite:
            args.append("--overwrite")
        if cover:
            args += ["--cover", cover]
        if cfr:
            args += ["--cfr", str(cfr)]
        if container:
            args += ["--container", container]
        if editable:
            args.append("--editable")
        if out:
            args += ["--out", out]
        if codec:
            args += ["--codec", codec]
        if crf is not None:
            args += ["--crf", str(crf)]
        if maxrate:
            args += ["--maxrate", str(maxrate)]
        if max_size_ratio is not None:
            args += ["--max-size-ratio", str(max_size_ratio)]
        if not rate_cap:
            args.append("--no-rate-cap")
        return start_background(args, workspace=ws, description=f"burn {ws.manifest.get('video', {}).get('name')}")
    if hdr_tonemap and preserve_hdr:
        raise SubhueError("BAD_HDR_OPTIONS", "choose either --hdr-tonemap or --preserve-hdr, not both")
    stage, ir = load_latest(ws)
    require_fresh(ws, stage)
    media = ir.media.model_dump(mode="json")
    manifest_media = ws.manifest.get("media") or {}
    for _k in ("video_codec", "video_bit_rate", "audio_bit_rate"):
        if media.get(_k) is None and manifest_media.get(_k) is not None:
            media[_k] = manifest_media[_k]
    media["video_path"] = ws.manifest["video"]["path"]
    from ..core.config import configured_hdr_mode
    from ..schema.response import EXIT_POLICY

    auto_decisions: list[dict[str, Any]] = []
    if media.get("is_hdr") and not hdr_tonemap and not preserve_hdr:
        cfg_hdr = configured_hdr_mode(cfg)
        if cfg_hdr == "tonemap":
            hdr_tonemap = True
            auto_decisions.append({"kind": "hdr_mode", "value": "tonemap", "source": "config"})
        elif cfg_hdr == "preserve":
            preserve_hdr = True
            auto_decisions.append({"kind": "hdr_mode", "value": "preserve", "source": "config"})
        else:
            raise SubhueError(
                "HDR_DECISION_REQUIRED",
                "source is HDR; choose an explicit processing mode",
                exit_code=EXIT_POLICY if cfg_hdr == "fail" else 2,
                hint="use --hdr-tonemap for SDR, --preserve-hdr for 10-bit HDR, or set burn.hdr_mode in config.toml",
                options=[
                    {"id": "hdr_tonemap", "label": "tone map to BT.709 SDR", "flag": "--hdr-tonemap"},
                    {
                        "id": "preserve_hdr",
                        "label": "preserve HDR with 203-nit subtitle adaptation",
                        "flag": "--preserve-hdr",
                    },
                ],
            )
    has_video = bool(media.get("has_video"))
    if not has_video and not cover:
        raise SubhueError(
            "AUDIO_ONLY_REQUIRES_COVER",
            "audio-only source requires --cover IMAGE_PATH for burn",
            hint="provide a cover image or use `subhue mux`",
        )
    plan, resolved_fx_plan, fx_plan_source = _load_plan_with_source(
        fx_plan,
        ws=ws,
        display_mode=display_mode,
        bilingual_order=bilingual_order,
        cfg=cfg,
    )
    effective_allow_incomplete = allow_incomplete or bool(
        cfg.get("policies", {}).get("allow_incomplete_delivery", False)
    )
    if not allow_incomplete and effective_allow_incomplete:
        auto_decisions.append({"kind": "allow_incomplete_delivery", "value": True, "source": "config"})
    effective_overwrite = overwrite or bool(cfg.get("policies", {}).get("allow_overwrite", False))
    if not overwrite and effective_overwrite:
        auto_decisions.append({"kind": "allow_overwrite", "value": True, "source": "config"})
    coverage, cov_warnings = _check_delivery_coverage(
        ir, plan, allow_incomplete=effective_allow_incomplete, context="burn"
    )
    rendered_info = _render_with_font_check(ir, plan, cfg, ws.project_dir, editable=editable)
    font_check = rendered_info["font_check"]
    if (font_check.get("missing_fonts") or font_check.get("missing_glyphs")) and not allow_font_fallback:
        raise SubhueError(
            "FONT_MISSING",
            "required fonts or glyphs are missing",
            exit_code=EXIT_DEPENDENCY,
            hint="install fonts / use an available --font, or pass --allow-font-fallback",
            details={"font_check": font_check},
            options=[
                {"id": "allow", "label": "burn with font fallback", "flag": "--allow-font-fallback"},
                {"id": "switch", "label": "switch to char gradient with installed font", "flag": "--fx-plan"},
            ],
        )
    profile_quality = None
    manifest_profile = ws.load_manifest().get("profile")
    if manifest_profile:
        from ..core.config import resolve_profile

        _, resolved_prof = resolve_profile(cfg, str(manifest_profile))
        profile_quality = resolved_prof.get("burn_quality")
    quality_name = quality or profile_quality or cfg["burn"].get("default_quality", "high")
    if quality_name not in QUALITY_CRF:
        raise SubhueError("BAD_QUALITY", f"unknown quality: {quality_name}")
    hwaccel_name = hwaccel or cfg["burn"].get("default_hwaccel", "auto")
    container_name = (container or cfg["burn"].get("default_container", "mp4")).lower()
    if container_name not in {"mp4", "mkv"}:
        raise SubhueError("BAD_CONTAINER", f"unsupported container: {container_name}")
    range_ms = parse_range_ms(range_) if range_ else None
    from ..media.ffmpeg import check_capabilities

    caps = check_capabilities(cfg)
    if not caps["ffmpeg"]["available"]:
        raise SubhueError(
            "BINARY_MISSING",
            "ffmpeg not available",
            exit_code=EXIT_DEPENDENCY,
            hint="run `subhue env install ffmpeg`",
        )
    out_path = (
        Path(out).expanduser() if out else _default_burn_path(ws, plan, container_name, ir.revision, range_ms, ir=ir)
    )
    from ..media.burner import VALID_CODECS, _select_audio_aac_bitrate, estimate_burn_output, parse_bitrate_kbps

    codec_name = (codec or cfg.get("burn", {}).get("default_codec") or "auto").strip().lower()
    if codec_name not in VALID_CODECS:
        raise SubhueError("BAD_CODEC", f"unsupported codec: {codec_name!r}; expected one of {', '.join(VALID_CODECS)}")
    try:
        parsed_maxrate = parse_bitrate_kbps(maxrate)
    except ValueError as exc:
        raise SubhueError("BAD_MAXRATE", str(exc)) from exc
    eff_max_size_ratio = (
        float(max_size_ratio) if max_size_ratio is not None else float(cfg.get("burn", {}).get("max_size_ratio", 1.0))
    )
    eff_rate_cap = rate_cap and bool(cfg.get("burn", {}).get("rate_cap", True))
    hdr_mode = "tonemap" if hdr_tonemap else ("preserve" if preserve_hdr else None)
    burn_estimate = estimate_burn_output(
        ws.manifest["video"]["path"],
        media,
        quality=quality_name,
        range_ms=range_ms,
        codec=codec_name,
        hwaccel=hwaccel_name,
        encoders=caps.get("encoders", {}),
        hdr_preserve=preserve_hdr,
        crf_override=crf,
        maxrate_kbps=parsed_maxrate,
        max_size_ratio=eff_max_size_ratio,
        rate_cap=eff_rate_cap,
    )
    if dry_run:
        return {
            "ok": True,
            "dry_run": True,
            "workspace": str(ws.run_dir),
            "stage": stage,
            "output": str(out_path),
            "is_trial_range": bool(range_ms),
            "fx_plan": resolved_fx_plan,
            "fx_plan_source": fx_plan_source,
            "coverage": coverage,
            "estimate": burn_estimate,
            "warnings": [*cov_warnings, *rendered_info["warnings"], *(burn_estimate.get("warnings") or [])],
        }
    result = run_burn(
        src_video=ws.manifest["video"]["path"],
        out_file=out_path,
        workspace_dir=ws.run_dir,
        ass_text=rendered_info["rendered"]["ass_text"],
        font_files=rendered_info["font_files"],
        cfg=cfg,
        media=media,
        capabilities=caps,
        quality=quality_name,
        hwaccel=hwaccel_name,
        container=container_name,
        hdr_mode=hdr_mode,
        cfr=cfr,
        range_ms=range_ms,
        cover_image=cover,
        overwrite=effective_overwrite,
        codec=codec_name,
        crf_override=crf,
        maxrate_kbps=parsed_maxrate,
        max_size_ratio=eff_max_size_ratio,
        rate_cap=eff_rate_cap,
    )
    for dec in auto_decisions:
        record_decision(ws, "burn", dec["kind"], dec["value"], source=dec["source"])
    record_fx_plan_usage(ws, "burn", resolved_fx_plan, rendered_info["plan"])
    record_stage_metric(ws, "burn", duration_ms=round((time.perf_counter() - t0_burn) * 1000))
    warnings = [*cov_warnings, *rendered_info["warnings"], *(burn_estimate.get("warnings") or [])]
    if media.get("is_vfr") and not cfr:
        warnings.append("VFR source: fps passthrough enabled")
    if media.get("audio_codec") and container_name == "mp4":
        from ..media.ffmpeg import is_incompatible_mp4_audio

        if is_incompatible_mp4_audio(media.get("audio_codec")):
            aac_br = _select_audio_aac_bitrate(media)
            warnings.append(f"audio {media.get('audio_codec')} incompatible with mp4; transcoded to AAC {aac_br}")
    burn_payload: dict[str, Any] = {
        "ok": True,
        "workspace": str(ws.run_dir),
        "stage": stage,
        "is_trial_range": bool(range_ms),
        "fx_plan": resolved_fx_plan,
        "fx_plan_source": fx_plan_source,
        "coverage": coverage,
        "estimate": burn_estimate,
        "warnings": warnings,
        "hdr_reference_white_nits": cfg["burn"].get("hdr_reference_white_nits", 203) if preserve_hdr else None,
        **result,
    }
    if auto_decisions:
        burn_payload["auto_decisions"] = auto_decisions
    return burn_payload


def _impl_mux(
    video: str | None,
    work_dir: str | None,
    fx_plan: str | None = None,
    editable: bool = False,
    out: str | None = None,
    display_mode: str | None = None,
    allow_incomplete: bool = False,
    overwrite: bool = False,
    bilingual_order: str | None = None,
    dry_run: bool = False,
    codec: str | None = None,
    crf: int | None = None,
    maxrate: str | None = None,
    max_size_ratio: float | None = None,
    rate_cap: bool = True,
) -> dict[str, Any]:
    t0_mux = time.perf_counter()
    ws = workspace_required(video, work_dir)
    cfg = load_config(project_dir())
    stage, ir = load_latest(ws)
    require_fresh(ws, stage)
    plan, resolved_fx_plan, fx_plan_source = _load_plan_with_source(
        fx_plan,
        ws=ws,
        display_mode=display_mode,
        bilingual_order=bilingual_order,
        cfg=cfg,
    )
    effective_allow_incomplete = allow_incomplete or bool(
        cfg.get("policies", {}).get("allow_incomplete_delivery", False)
    )
    effective_overwrite = overwrite or bool(cfg.get("policies", {}).get("allow_overwrite", False))
    coverage, cov_warnings = _check_delivery_coverage(
        ir, plan, allow_incomplete=effective_allow_incomplete, context="mux"
    )
    rendered_info = _render_with_font_check(ir, plan, cfg, ws.project_dir, editable=editable)
    font_check = rendered_info["font_check"]
    if font_check.get("missing_fonts"):
        raise SubhueError(
            "FONT_MISSING",
            f"required fonts missing: {font_check['missing_fonts']}",
            exit_code=EXIT_DEPENDENCY,
            hint="install fonts or specify an available font in fx_plan.json",
        )
    from ..export.ass_fx import escape_ass_text

    text_parts = [_all_text(ir)]
    if plan.title_card:
        text_parts.append(plan.title_card.title)
        if plan.title_card.subtitle:
            text_parts.append(plan.title_card.subtitle)
    for badge in plan.calls:
        text_parts.append(badge.text)
    raw_text = "".join(text_parts)
    text = raw_text + escape_ass_text(raw_text)
    mux_fonts_parent = ws.run_dir / "mux_fonts"
    subset_dir = mux_fonts_parent / uuid.uuid4().hex[:8]
    subset_dir.mkdir(parents=True, exist_ok=True)
    import shutil

    try:
        attachments: list[tuple[Path, str]] = []
        families_meta = font_check.get("resolved", {})
        for family, meta in families_meta.items():
            safe_name = "".join(ch if ch.isalnum() else "_" for ch in family)
            target = subset_font(
                meta["path"],
                text,
                subset_dir / f"{safe_name}.ttf",
                font_number=meta.get("font_number", 0),
                family_hint=family,
            )
            mime = "font/otf" if target.suffix.lower() == ".otf" else "font/ttf"
            attachments.append((target, mime))
        sub_path = subset_dir / "sub.ass"
        sub_path.write_text(rendered_info["rendered"]["ass_text"], encoding="utf-8-sig")
        src = str(Path(ws.manifest["video"]["path"]).resolve())
        src_streams = _probe_streams_summary(src, cfg)
        existing_sub_count = sum(1 for s in src_streams if s.get("codec_type") == "subtitle")
        if out:
            out_path = Path(out).expanduser()
        else:
            tag = _subtitle_lang_tag(plan.display_mode, ir, plan.translation_language)
            out_path = ws.project_dir / f"{Path(ws.manifest['video']['name']).stem}.{tag}.mux.mkv"
        if out_path.resolve() == Path(src).resolve():
            raise SubhueError("OUTPUT_OVERWRITES_SOURCE", "refusing to overwrite source")
        if out_path.exists() and not effective_overwrite:
            raise SubhueError(
                "OUTPUT_EXISTS",
                f"output file already exists: {out_path}",
                hint="pass --overwrite to replace it or choose a different --out path",
                details={"output": str(out_path)},
            )
        out_path.parent.mkdir(parents=True, exist_ok=True)
        part = out_path.with_name(f"{out_path.name}.{uuid.uuid4().hex[:8]}.part.mkv")
        args: list[str] = ["-y", "-v", "error", "-i", src, "-i", str(sub_path)]
        # Copy all input streams verbatim; only encode & tag the newly appended subtitle track.
        args += ["-map", "0", "-map", "1:0", "-c", "copy", f"-c:s:{existing_sub_count}", "ass"]
        new_sub_lang = _sanitize_slug(plan.translation_language) if plan.display_mode == "translated_only" else "und"
        args += [
            f"-metadata:s:s:{existing_sub_count}",
            f"language={new_sub_lang}",
            f"-metadata:s:s:{existing_sub_count}",
            f"title=Subhue ({plan.display_mode})",
        ]
        for att, mime in attachments:
            args += [
                "-attach",
                str(att),
                "-metadata:s:t",
                f"mimetype={mime}",
                "-metadata:s:t",
                f"filename={att.name}",
            ]
        args += ["-map_chapters", "0", "-map_metadata", "0", str(part)]
        run_binary(cfg, "ffmpeg", args, timeout=7200)
        if not part.is_file():
            raise SubhueError("MUX_FAILED", "ffmpeg produced no output")
        probed = probe_media(part, cfg)
        if probed.get("duration_ms", 0) <= 0:
            part.unlink(missing_ok=True)
            raise SubhueError("MUX_VERIFY_FAILED", "muxed output has zero duration")
        out_tracks = _probe_streams_summary(part, cfg)
        total_sub_count = sum(1 for s in out_tracks if s.get("codec_type") == "subtitle")
        if not effective_overwrite and out_path.exists():
            part.unlink(missing_ok=True)
            raise SubhueError(
                "OUTPUT_EXISTS",
                f"output file already exists: {out_path}",
                hint="pass --overwrite to replace it or choose a different --out path",
                details={"output": str(out_path)},
            )
        os.replace(part, out_path)
    finally:
        shutil.rmtree(subset_dir, ignore_errors=True)
        try:
            if mux_fonts_parent.is_dir() and not any(mux_fonts_parent.iterdir()):
                mux_fonts_parent.rmdir()
        except OSError:
            pass
    record_fx_plan_usage(ws, "mux", resolved_fx_plan, rendered_info["plan"])
    record_stage_metric(ws, "mux", duration_ms=round((time.perf_counter() - t0_mux) * 1000))
    return {
        "ok": True,
        "workspace": str(ws.run_dir),
        "stage": stage,
        "output": str(out_path),
        "size_bytes": out_path.stat().st_size,
        "fx_plan": resolved_fx_plan,
        "fx_plan_source": fx_plan_source,
        "attachments": [str(a) for a, _ in attachments],
        "existing_subtitle_streams": existing_sub_count,
        "added_subtitle_streams": 1,
        "subtitle_streams": total_sub_count,
        "tracks": out_tracks,
        "coverage": coverage,
        "font_check": font_check,
        "warnings": [*cov_warnings, *rendered_info["warnings"]],
    }


def export_cmd(
    video: str | None = typer.Option(None, "--for"),
    work_dir: str | None = typer.Option(None, "-w"),
    format: str = typer.Option("ass", "--format", help="ass | srt | vtt | json | jsonl | all"),
    fx_plan: str | None = typer.Option(None, "--fx-plan"),
    editable: bool = typer.Option(False, "--editable"),
    out: str | None = typer.Option(None, "--out"),
    display_mode: str | None = typer.Option(None, "--display-mode", help="bilingual | original_only | translated_only"),
    allow_incomplete: bool = typer.Option(
        False, "--allow-incomplete", help="allow exporting translated_only drafts with missing translations"
    ),
    with_words: bool = typer.Option(
        True,
        "--with-words/--no-with-words",
        help="include aligned word timestamps in json/jsonl exports",
    ),
    compact_words: bool = typer.Option(
        False,
        "--compact-words",
        help="encode words as [text, start_ms, end_ms] tuples in json/jsonl exports",
    ),
    overwrite: bool = typer.Option(False, "--overwrite", help="overwrite existing exported subtitle file(s)"),
    bilingual_order: str | None = typer.Option(
        None,
        "--bilingual-order",
        help="tr_top (translation above source; default for non-singing/Chinese-primary) | orig_top (source above translation; typical for concerts/MVs)",
    ),
    plain_name: bool = typer.Option(
        False,
        "--plain-name",
        "--auto-load-name",
        help="write standalone outputs as {video_stem}.{ext} without compact fansub suffix (e.g. .ensc)",
    ),
) -> None:
    return guarded(_impl_export)(
        video,
        work_dir,
        format,
        fx_plan,
        editable,
        out,
        display_mode,
        allow_incomplete,
        with_words,
        compact_words,
        overwrite,
        bilingual_order,
        plain_name,
        False,
    )


def preview_frame_cmd(
    video: str | None = typer.Option(None, "--for"),
    work_dir: str | None = typer.Option(None, "-w"),
    fx_plan: str | None = typer.Option(None, "--fx-plan"),
    at: str | None = typer.Option(
        None,
        "--at",
        help="single timestamp: MM:SS, HH:MM:SS.mmm, 12.5s, or explicit 12500ms (bare numbers are seconds)",
    ),
    times: str | None = typer.Option(
        None,
        "--times",
        help="comma-separated timestamps: MM:SS, HH:MM:SS.mmm, 12.5s, or explicit 12500ms (bare numbers are seconds)",
    ),
    scale: str | None = typer.Option(None, "--scale"),
    contact_sheet: str | None = typer.Option(None, "--contact-sheet"),
    out: str | None = typer.Option(None, "--out"),
    detect_safe_zones: bool | None = typer.Option(None, "--detect-safe-zones/--no-detect-safe-zones"),
    display_mode: str | None = typer.Option(None, "--display-mode", help="bilingual | original_only | translated_only"),
    bilingual_order: str | None = typer.Option(
        None,
        "--bilingual-order",
        help="tr_top (translation above source; default for non-singing/Chinese-primary) | orig_top (source above translation; typical for concerts/MVs)",
    ),
    sample_strategy: str = typer.Option(
        "even",
        "--sample-strategy",
        help="even (default) | bright (probe candidate frames and pick brightest bottom-band backgrounds)",
    ),
) -> None:
    return guarded(_impl_preview_frame)(
        video,
        work_dir,
        fx_plan,
        at,
        times,
        scale,
        contact_sheet,
        out,
        detect_safe_zones,
        display_mode,
        bilingual_order,
        sample_strategy,
    )


def burn_cmd(
    video: str | None = typer.Option(None, "--for"),
    work_dir: str | None = typer.Option(None, "-w"),
    fx_plan: str | None = typer.Option(None, "--fx-plan"),
    quality: str | None = typer.Option(None, "--quality"),
    hwaccel: str | None = typer.Option(None, "--hwaccel"),
    range_: str | None = typer.Option(None, "--range"),
    hdr_tonemap: bool = typer.Option(False, "--hdr-tonemap"),
    preserve_hdr: bool = typer.Option(False, "--preserve-hdr"),
    allow_font_fallback: bool = typer.Option(False, "--allow-font-fallback"),
    cover: str | None = typer.Option(None, "--cover"),
    cfr: float | None = typer.Option(None, "--cfr"),
    container: str | None = typer.Option(None, "--container"),
    editable: bool = typer.Option(False, "--editable"),
    out: str | None = typer.Option(None, "--out"),
    async_: bool = typer.Option(False, "--async"),
    display_mode: str | None = typer.Option(None, "--display-mode", help="bilingual | original_only | translated_only"),
    allow_incomplete: bool = typer.Option(
        False, "--allow-incomplete", help="allow burning translated_only drafts with missing translations"
    ),
    overwrite: bool = typer.Option(False, "--overwrite", help="allow overwriting an existing output file"),
    bilingual_order: str | None = typer.Option(
        None,
        "--bilingual-order",
        help="tr_top (translation above source; default for non-singing/Chinese-primary) | orig_top (source above translation; typical for concerts/MVs)",
    ),
    dry_run: bool = typer.Option(False, "--dry-run", help="estimate bitrate/size and validate without burning"),
    codec: str | None = typer.Option(
        None, "--codec", help="target video codec: auto | h264 | hevc | av1 (auto prefers hevc for hevc/av1/1440p+)"
    ),
    crf: int | None = typer.Option(None, "--crf", min=0, max=51, help="explicit CRF/CQ/QP override for video encoder"),
    maxrate: str | None = typer.Option(None, "--maxrate", help="explicit max bitrate cap (e.g. 6000k or 8M)"),
    max_size_ratio: float | None = typer.Option(
        None, "--max-size-ratio", help="multiplier on automatic codec-adjusted source bitrate cap (default 1.0)"
    ),
    rate_cap: bool = typer.Option(
        True, "--rate-cap/--no-rate-cap", help="cap VBR maxrate relative to source bitrate to prevent bloat"
    ),
) -> None:
    return guarded(_impl_burn)(
        video,
        work_dir,
        fx_plan,
        quality,
        hwaccel,
        range_,
        hdr_tonemap,
        preserve_hdr,
        allow_font_fallback,
        cover,
        cfr,
        container,
        editable,
        out,
        async_,
        display_mode,
        allow_incomplete,
        overwrite,
        bilingual_order,
        dry_run,
        codec,
        crf,
        maxrate,
        max_size_ratio,
        rate_cap,
    )


def mux_cmd(
    video: str | None = typer.Option(None, "--for"),
    work_dir: str | None = typer.Option(None, "-w"),
    fx_plan: str | None = typer.Option(None, "--fx-plan"),
    editable: bool = typer.Option(False, "--editable"),
    out: str | None = typer.Option(None, "--out"),
    display_mode: str | None = typer.Option(None, "--display-mode", help="bilingual | original_only | translated_only"),
    allow_incomplete: bool = typer.Option(
        False, "--allow-incomplete", help="allow muxing translated_only drafts with missing translations"
    ),
    overwrite: bool = typer.Option(False, "--overwrite", help="allow overwriting an existing output file"),
    bilingual_order: str | None = typer.Option(
        None,
        "--bilingual-order",
        help="tr_top (translation above source; default for non-singing/Chinese-primary) | orig_top (source above translation; typical for concerts/MVs)",
    ),
) -> None:
    return guarded(_impl_mux)(
        video, work_dir, fx_plan, editable, out, display_mode, allow_incomplete, overwrite, bilingual_order
    )


def register(app: typer.Typer) -> None:
    app.command("export")(export_cmd)
    app.command("preview-frame")(preview_frame_cmd)
    app.command("burn")(burn_cmd)
    app.command("mux")(mux_cmd)
