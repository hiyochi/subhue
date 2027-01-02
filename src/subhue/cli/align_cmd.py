"""Forced alignment command and audio preparation helpers."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import typer

from ..align import resolve_aligner, run_alignment
from ..core.config import load_config, resolve_profile
from ..core.decision_matrix import normalize_decided_by
from ..core.workspace import Workspace
from ..media.chunker import detect_speech_intervals_auto
from ..media.ffmpeg import extract_audio
from ..media.vocal_sep import separate_vocals
from ..providers.base import _audio_cache_matches, _write_audio_cache_sig
from ..providers.qwen_asr import select_qwen_asr_model
from ..schema.response import EXIT_POLICY, SubhueError
from .common import (
    guarded,
    project_dir,
    record_decision,
    record_stage_metric,
    require_fresh,
    start_background,
    workspace_required,
)
from .ir_builders import (
    apply_default_qwen_asr_model as _apply_default_qwen_asr_model,
)
from .ir_builders import (
    ensure_media as _ensure_media,
)
from .ir_builders import (
    resolve_center_channel as _resolve_center_channel,
)
from .ir_builders import (
    resolve_vocal_sep_engine as _resolve_vocal_sep_engine,
)
from .pipeline_stages import impl_refine_timing as _impl_refine_timing


def _prepare_align_audio(
    ws: Workspace,
    media: dict[str, Any],
    cfg: dict[str, Any],
    *,
    want_vocal_sep: bool,
    center: bool = False,
    dynaudnorm: bool | None = None,
    vocal_sep_engine: str | None = None,
    vocal_sep_model: str | None = None,
) -> dict[str, Any]:
    video_path = Path(ws.manifest["video"]["path"])
    source = video_path
    offset_ms = int(media.get("audio_start_offset_ms") or 0)
    stems_info = None
    if want_vocal_sep:
        sep_kwargs: dict[str, Any] = {
            "offset_ms": offset_ms,
            "audio_stream_index": media.get("audio_stream_index"),
        }
        if vocal_sep_engine is not None:
            sep_kwargs["engine"] = vocal_sep_engine
        if vocal_sep_model is not None:
            sep_kwargs["model_filename"] = vocal_sep_model
        stems_info = separate_vocals(ws.run_dir, video_path, cfg, **sep_kwargs)
        source = Path(stems_info["path"])
        offset_ms = 0
        center = False
    if want_vocal_sep:
        wav_name = "align_16k_vocals.wav"
        analysis_wav_name = "analysis_16k_vocals.wav"
    elif center:
        wav_name = "align_16k_center.wav"
        analysis_wav_name = "analysis_16k_center.wav"
    else:
        wav_name = "align_16k.wav"
        analysis_wav_name = "analysis_16k.wav"
    from ..core.cache import atomic_media_output, find_media_chunk_file, media_chunks_dir, merge_json_locked, path_lock

    align_wav = media_chunks_dir(ws.run_dir) / wav_name
    use_dynaudnorm = (not want_vocal_sep) if dynaudnorm is None else (dynaudnorm and not want_vocal_sep)
    stream_index = media.get("audio_stream_index") if source == video_path else None
    st = source.stat() if source.is_file() else None
    sig = {
        "source": str(source.resolve()),
        "size": st.st_size if st else 0,
        "mtime_ns": st.st_mtime_ns if st else 0,
        "audio_stream_index": stream_index,
        "offset_ms": offset_ms,
        "center": center,
        "dynaudnorm": use_dynaudnorm,
    }
    audio_extract_ms = 0
    audio_reused = False
    existing_wav = find_media_chunk_file(ws.run_dir, wav_name, analysis_wav_name)
    if existing_wav is not None and _audio_cache_matches(existing_wav, sig, require_newer_than_source=want_vocal_sep):
        align_wav = existing_wav
        audio_reused = True
    elif not _audio_cache_matches(align_wav, sig, require_newer_than_source=want_vocal_sep):
        with path_lock(align_wav, timeout=1800):
            existing_wav = find_media_chunk_file(ws.run_dir, wav_name, analysis_wav_name)
            if existing_wav is not None and _audio_cache_matches(
                existing_wav, sig, require_newer_than_source=want_vocal_sep
            ):
                align_wav = existing_wav
                audio_reused = True
            elif not _audio_cache_matches(align_wav, sig, require_newer_than_source=want_vocal_sep):
                t_extract = time.perf_counter()
                with atomic_media_output(align_wav) as staged:
                    extract_audio(
                        source,
                        staged,
                        cfg,
                        sample_rate=16000,
                        mono=True,
                        audio_stream_index=stream_index,
                        offset_ms=offset_ms,
                        center=center,
                        dynaudnorm=use_dynaudnorm,
                    )
                audio_extract_ms = round((time.perf_counter() - t_extract) * 1000)
                _write_audio_cache_sig(align_wav, sig)
            else:
                audio_reused = True
    else:
        audio_reused = True
    from ..core.workspace import read_json
    from .pipeline_stages import _file_sig

    cache_path = ws.run_dir / "chunks" / "meta" / "refine_cache.json"
    cache_data: dict[str, Any] = {}
    if cache_path.is_file():
        try:
            raw_cache = read_json(cache_path)
            if isinstance(raw_cache, dict):
                cache_data = raw_cache
        except Exception:
            cache_data = {}
    wsig = _file_sig(align_wav)
    cached_vad = cache_data.get("vad")
    vad_cached = False
    vad_ms = 0
    t_vad = time.perf_counter()
    if isinstance(cached_vad, dict) and cached_vad.get("sig") == wsig and isinstance(cached_vad.get("intervals"), list):
        intervals = [(int(pair[0]), int(pair[1])) for pair in cached_vad["intervals"]]
        vad_cached = True
    else:
        intervals = detect_speech_intervals_auto(align_wav, cfg)
        vad_entry = {"sig": wsig, "intervals": [[s, e] for s, e in intervals]}
        cache_data["vad"] = vad_entry
        try:
            merge_json_locked(cache_path, {"vad": vad_entry})
        except Exception:
            pass
    vad_ms = round((time.perf_counter() - t_vad) * 1000)
    return {
        "wav": align_wav,
        "intervals": intervals,
        "stems": stems_info,
        "center_channel": center,
        "audio_extract_ms": audio_extract_ms,
        "audio_reused": audio_reused,
        "vad_cached": vad_cached,
        "vad_ms": vad_ms,
    }


def _impl_align(
    video: str | None,
    work_dir: str | None,
    aligner: str = "auto",
    scoped: bool = False,
    section: str | None = None,
    degrade: bool = False,
    vocal_sep: bool | None = None,
    center_channel: bool | None = None,
    async_: bool = False,
    vocal_sep_engine: str | None = None,
    vocal_sep_model: str | None = None,
    refine_timing: bool = False,
    aligner_model: str | None = None,
    resegment: bool = False,
    decided_by: str | None = None,
    decision_reason: str | None = None,
    only_stale: bool = False,
    seg_ids: str | None = None,
    force: bool = False,
    stage: str | None = None,
    allow_invalidate_downstream: bool = False,
    auto_retry_anomalies: bool = False,
) -> dict[str, Any]:
    from ..core.workspace import STAGE_ORDER

    ws = workspace_required(video, work_dir)
    cfg = load_config(project_dir())
    t0_align = time.perf_counter()
    parsed_seg_ids = {s.strip() for s in seg_ids.split(",") if s.strip()} if seg_ids else None
    is_partial = bool(scoped or section or only_stale or parsed_seg_ids)
    if stage is not None and stage not in STAGE_ORDER:
        raise SubhueError(
            "BAD_STAGE",
            f"unknown stage: {stage!r}",
            details={"options": list(STAGE_ORDER)},
        )
    if async_:
        return start_background(
            [
                "align",
                *(["--for", video] if video else []),
                *(["-w", work_dir] if work_dir else []),
                "--aligner",
                aligner,
                *(["--scoped"] if scoped else []),
                *(["--section", section] if section else []),
                *(["--degrade"] if degrade else []),
                *(["--vocal-sep"] if vocal_sep is True else (["--no-vocal-sep"] if vocal_sep is False else [])),
                *(
                    ["--center-channel"]
                    if center_channel is True
                    else (["--no-center-channel"] if center_channel is False else [])
                ),
                *(["--vocal-sep-engine", vocal_sep_engine] if vocal_sep_engine else []),
                *(["--vocal-sep-model", vocal_sep_model] if vocal_sep_model else []),
                *(["--resegment"] if resegment else []),
                *(["--refine-timing"] if refine_timing else []),
                *(["--aligner-model", aligner_model] if aligner_model else []),
                *(["--decided-by", decided_by] if decided_by else []),
                *(["--decision-reason", decision_reason] if decision_reason else []),
                *(["--only-stale"] if only_stale else []),
                *(["--seg-ids", seg_ids] if seg_ids else []),
                *(["--stage", stage] if stage else []),
                *(["--allow-invalidate-downstream"] if allow_invalidate_downstream else []),
                *(["--auto-retry-anomalies"] if auto_retry_anomalies else []),
                *(["--force"] if force else []),
            ],
            workspace=ws,
            description=f"align {ws.manifest.get('video', {}).get('name')}",
        )
    ws.refresh_stale()
    stages_meta = ws.manifest.get("stages", {})
    if stage is not None:
        if not ws.has_stage(stage):
            raise SubhueError("STAGE_MISSING", f"stage {stage} not found in workspace")
        base_stage = stage
    elif is_partial:
        active_stage = None
        for cand in reversed(STAGE_ORDER):
            if ws.has_stage(cand) and not stages_meta.get(cand, {}).get("stale"):
                active_stage = cand
                break
        if active_stage is None:
            raise SubhueError("STAGE_MISSING", "no transcript found; run transcribe first")
        base_stage = active_stage
    elif ws.has_stage("03_resolved"):
        base_stage = "03_resolved"
    elif ws.has_stage("02_proposed"):
        base_stage = "02_proposed"
    elif ws.has_stage("01_raw"):
        base_stage = "01_raw"
    else:
        raise SubhueError("STAGE_MISSING", "no transcript found; run transcribe first")
    target_stage = base_stage if is_partial else "04_aligned"
    if is_partial:
        stage_idx = STAGE_ORDER.index(target_stage)
        fresh_downstream = [
            ds for ds in STAGE_ORDER[stage_idx + 1 :] if ws.has_stage(ds) and not stages_meta.get(ds, {}).get("stale")
        ]
        if fresh_downstream and not (allow_invalidate_downstream or force):
            latest_active = fresh_downstream[-1]
            raise SubhueError(
                "ALIGN_WOULD_INVALIDATE_DOWNSTREAM",
                f"scoped align on {target_stage} would mark downstream stage(s) stale: {', '.join(fresh_downstream)}",
                hint=(
                    f"pass `--stage {latest_active}` to re-align in place without invalidating downstream, "
                    "or pass `--allow-invalidate-downstream` to proceed"
                ),
                details={
                    "target_stage": target_stage,
                    "downstream_stages": fresh_downstream,
                },
            )
    require_fresh(ws, base_stage)
    media = _ensure_media(ws, cfg)
    ir = ws.load_stage(base_stage)
    manifest = ws.load_manifest()
    # Guard against accidental non-scoped overwrite of an edited/translated 04_aligned stage.
    overwrote_backup: str | None = None
    overwrote_segments: int | None = None
    if not is_partial and ws.has_stage("04_aligned") and base_stage != "04_aligned":
        existing_aligned = ws.load_stage("04_aligned")
        existing_ids = [s.id for s in existing_aligned.segments]
        base_ids = [s.id for s in ir.segments]
        has_translations = any(any(v.strip() for v in s.translations.values()) for s in existing_aligned.segments)
        structure_differs = existing_ids != base_ids
        has_edits = existing_aligned.revision > ir.revision
        if (structure_differs or has_translations or has_edits or manifest.get("frozen")) and not force:
            reasons: list[str] = []
            if structure_differs:
                reasons.append(f"segment count/ids differ ({len(existing_aligned.segments)} vs {len(ir.segments)})")
            if has_translations:
                reasons.append("existing 04_aligned has translations")
            if has_edits:
                reasons.append(f"revision would regress ({existing_aligned.revision} -> {ir.revision})")
            if manifest.get("frozen"):
                reasons.append("workspace is frozen")
            raise SubhueError(
                "ALIGN_WOULD_OVERWRITE",
                f"non-scoped align from {base_stage} would overwrite 04_aligned ({'; '.join(reasons)})",
                hint="use `subhue align --scoped --only-stale` (or `--seg-ids seg_XXXX`) to preserve existing segments and translations, or pass `--force` to rebuild and overwrite 04_aligned",
                details={
                    "base_stage": base_stage,
                    "existing_segments": len(existing_aligned.segments),
                    "base_segments": len(ir.segments),
                    "existing_revision": existing_aligned.revision,
                    "base_revision": ir.revision,
                    "has_translations": has_translations,
                    "reasons": reasons,
                },
            )
        overwrote_segments = len(existing_aligned.segments)
    manifest_profile = manifest.get("profile") or "auto"
    manifest_align_mode = manifest.get("align_mode")
    _profile_name, profile = resolve_profile(cfg, str(manifest_profile))
    if manifest.get("qwen_asr_model"):
        profile["qwen_asr_model"] = manifest["qwen_asr_model"]
    _apply_default_qwen_asr_model(profile, cfg)
    allow_noncommercial = bool(cfg.get("policies", {}).get("allow_noncommercial_models", True))
    align_decisions: list[dict[str, Any]] = []
    explicit_aligner = aligner
    if aligner == "auto":
        default_aligner = cfg["defaults"].get("aligner", "auto")
        if default_aligner != "auto":
            aligner = default_aligner
        elif profile.get("aligner"):
            aligner = str(profile["aligner"])
            if aligner == "ctc" and ir.source.provider == "reference":
                # Equal-weight reference lyrics need qwen3-asr anchor chunking before forced alignment.
                aligner = "qwen3"
        elif manifest_align_mode == "anchor":
            aligner = "anchor"
        elif ir.source.provider == "reference":
            aligner = "qwen3"
        else:
            aligner = "auto"
    resolved_aligner = resolve_aligner(ir, aligner)
    if not allow_noncommercial and resolved_aligner == "ctc":
        if explicit_aligner == "ctc":
            raise SubhueError(
                "NONCOMMERCIAL_MODEL_BLOCKED",
                "MMS_FA (ctc aligner default weights) is licensed CC BY-NC 4.0 while policies.allow_noncommercial_models=false",
                exit_code=EXIT_POLICY,
                hint="pass --aligner qwen3 or --aligner cohere, or enable policies.allow_noncommercial_models",
            )
        aligner = "qwen3"
        resolved_aligner = "qwen3"
        align_decisions.append(
            {
                "kind": "aligner_license_switch",
                "value": "qwen3",
                "source": "config",
                "reason": "avoided ctc (MMS_FA CC BY-NC 4.0) because policies.allow_noncommercial_models=false",
            }
        )
    if vocal_sep is None:
        cached_stem = ws.run_dir / "stems" / "vocals_stereo.wav"
        has_audio = bool(media.get("has_video") or media.get("audio_stream_index") is not None)
        if cached_stem.is_file() and cached_stem.stat().st_size > 0:
            vocal_sep = True
        else:
            vocal_sep = bool(profile.get("vocal_sep")) and has_audio
    sep_engine = _resolve_vocal_sep_engine(cfg, profile, vocal_sep_engine or manifest.get("vocal_sep_engine"))
    sep_model = (
        vocal_sep_model
        or manifest.get("vocal_sep_model")
        or profile.get("vocal_sep_model")
        or cfg.get("defaults", {}).get("vocal_sep_model")
    )
    use_center = _resolve_center_channel(media, profile, center_channel)
    use_dynaudnorm = profile.get("dynaudnorm") if isinstance(profile.get("dynaudnorm"), bool) else None
    prep = None
    wav_path: Path | None = None
    intervals: list[tuple[int, int]] = []
    if media.get("has_video") or media.get("audio_stream_index") is not None:
        try:
            prep_kwargs: dict[str, Any] = {
                "want_vocal_sep": bool(vocal_sep),
                "center": use_center,
                "dynaudnorm": use_dynaudnorm,
            }
            if vocal_sep_engine is not None or vocal_sep_model is not None or sep_engine != "demucs" or sep_model:
                prep_kwargs["vocal_sep_engine"] = sep_engine
                prep_kwargs["vocal_sep_model"] = str(sep_model) if sep_model else None
            prep = _prepare_align_audio(ws, media, cfg, **prep_kwargs)
            wav_path = prep["wav"]
            intervals = prep["intervals"]
        except SubhueError as exc:
            if exc.error_code not in {"BINARY_MISSING"}:
                raise
    effective_align_model = aligner_model or (
        str(profile["model"]) if profile.get("model") and resolved_aligner in {"anchor", "dtw"} else None
    )
    from ..schema.ir import is_segment_alignment_dirty

    subset_ids: set[str] | None = None
    realigned_segments: list[str] = []
    interpolated_segments: list[str] = []
    if parsed_seg_ids is not None or only_stale:
        subset_ids = set()
        for seg in ir.segments:
            match_id = parsed_seg_ids is None or seg.id in parsed_seg_ids
            match_stale = (not only_stale) or is_segment_alignment_dirty(seg)
            if match_id and match_stale:
                subset_ids.add(seg.id)
        if not subset_ids:
            other_stale_stages: dict[str, list[str]] = {}
            if only_stale:
                for cand in STAGE_ORDER:
                    if cand == base_stage or not ws.has_stage(cand):
                        continue
                    if stages_meta.get(cand, {}).get("stale"):
                        continue
                    cand_ir = ws.load_stage(cand)
                    sids = [s.id for s in cand_ir.segments if is_segment_alignment_dirty(s)]
                    if sids:
                        other_stale_stages[cand] = sids
            out_skip: dict[str, Any] = {
                "ok": True,
                "workspace": str(ws.run_dir),
                "base_stage": base_stage,
                "stage": target_stage,
                "target_stage": target_stage,
                "aligner": aligner,
                "aligned": 0,
                "interpolated": 0,
                "targeted_segments": [],
                "realigned_segments": [],
                "interpolated_segments": [],
                "skipped_segments": [],
                "skipped": "no_matching_segments" if parsed_seg_ids else "no_stale_segments",
                "next": (
                    f"no stale segments in {base_stage}, but found stale segments in "
                    + ", ".join(f"{st} ({len(ids)})" for st, ids in other_stale_stages.items())
                    if other_stale_stages
                    else "no segments required re-alignment (already aligned or diff-remapped)"
                ),
            }
            if other_stale_stages:
                out_skip["stale_in_other_stages"] = other_stale_stages
            return out_skip
    if subset_ids is not None:
        subset_ir = ir.model_copy(
            update={"segments": [s.model_copy(deep=True) for s in ir.segments if s.id in subset_ids]}
        )
        report = run_alignment(
            subset_ir,
            cfg,
            aligner=aligner,
            audio_path=wav_path,
            speech_intervals=intervals,
            scoped=True,
            section=section,
            degrade=degrade,
            model=effective_align_model,
            qwen_asr_model=select_qwen_asr_model(profile),
        )
        updated_by_id = {s.id: s for s in subset_ir.segments}
        for orig_seg in ir.segments:
            upd = updated_by_id.get(orig_seg.id)
            if upd is None:
                continue
            orig_seg.words = upd.words
            orig_seg.start_ms = upd.start_ms
            orig_seg.end_ms = upd.end_ms
            for k in ("alignment_status", "align_note", "aligner", "words_dirty"):
                if k in upd.ext:
                    orig_seg.ext[k] = upd.ext[k]
                elif k in {"words_dirty", "align_note"}:
                    orig_seg.ext.pop(k, None)
            if orig_seg.ext.get("alignment_status") == "aligned":
                orig_seg.ext.pop("words_dirty", None)
                realigned_segments.append(orig_seg.id)
            elif orig_seg.ext.get("alignment_status") == "interpolated":
                interpolated_segments.append(orig_seg.id)
    else:
        report = run_alignment(
            ir,
            cfg,
            aligner=aligner,
            audio_path=wav_path,
            speech_intervals=intervals,
            scoped=scoped,
            section=section,
            degrade=degrade,
            model=effective_align_model,
            qwen_asr_model=select_qwen_asr_model(profile),
        )
    with ws.lock():
        ws.load_manifest()
        if not is_partial and ws.has_stage("04_aligned") and base_stage != "04_aligned":
            overwrote_backup = ws.backup_stage("04_aligned", "align_overwrite")
        ws.write_stage(target_stage, ir)
        chosen_aligner_name = str(report.get("aligner") or resolved_aligner)
        if not is_partial and target_stage == "04_aligned":
            ws.manifest.pop("pre_resegment_backup", None)
        if chosen_aligner_name:
            ws.manifest["aligner"] = chosen_aligner_name
            ws.save_manifest()
        elif not is_partial and target_stage == "04_aligned":
            ws.save_manifest()
    durations = [max(0, s.end_ms - s.start_ms) for s in ir.segments if s.text.strip()]
    speech_durations = [max(0, s.end_ms - s.start_ms) for s in ir.segments if s.text.strip() and s.kind == "speech"]
    avg_segment_ms = round(sum(durations) / len(durations)) if durations else 0
    max_segment_ms = max(durations) if durations else 0
    avg_speech_ms = round(sum(speech_durations) / len(speech_durations)) if speech_durations else 0
    max_speech_ms = max(speech_durations) if speech_durations else 0
    long_speech_count = sum(1 for d in speech_durations if d > 7000)
    needs_resegment = long_speech_count > 0 and (avg_speech_ms > 7000 or max_speech_ms > 10000)

    align_chosen = str(report.get("aligner") or resolved_aligner)
    align_default_source = "policy" if (explicit_aligner != "auto" or align_decisions) else "default"
    align_decided_by = normalize_decided_by(decided_by, fallback=align_default_source)
    align_reason = str(
        decision_reason or (align_decisions[0]["reason"] if align_decisions else f"aligner={align_chosen}")
    ).strip()
    align_license_map: dict[str, tuple[str, bool | None]] = {
        "ctc": ("CC-BY-NC-4.0", False),
        "qwen3": ("Apache-2.0", True),
        "cohere": ("Apache-2.0", True),
        "sofa": ("MIT (code) / model-dependent (weights)", None),
        "dtw": ("MIT", True),
        "anchor": ("MIT", True),
    }
    lic_name, comm_ok = align_license_map.get(align_chosen, ("unknown", True))
    align_decision_summary = {
        "aligner": align_chosen,
        "license": lic_name,
        "commercial_ok": comm_ok,
        "decided_by": align_decided_by,
        "reason": align_reason,
    }
    record_decision(
        ws,
        "align",
        "aligner_selection",
        {"aligner": align_chosen, "license": lic_name, "commercial_ok": comm_ok},
        source=align_decided_by,
        reason=align_reason,
    )
    preserved_downstream = is_partial and STAGE_ORDER.index(target_stage) >= STAGE_ORDER.index("05_timed")
    _recommended_reseg_hint = "subhue resegment --pause-ms 700 --max-duration-ms 7500 --merge-short"
    _reseg_args: dict[str, Any] = {"pause_ms": 700, "max_duration_ms": 7500, "merge_short": True}
    align_result: dict[str, Any] = {
        "ok": True,
        "workspace": str(ws.run_dir),
        "base_stage": base_stage,
        "stage": target_stage,
        "target_stage": target_stage,
        "preserved_downstream": preserved_downstream,
        "aligner": report.get("aligner"),
        "decision": align_decision_summary,
        "align_mode": manifest_align_mode,
        "aligned": report.get("aligned"),
        "interpolated": report.get("interpolated"),
        "tracks": report.get("tracks"),
        "windows": report.get("windows"),
        "anchored_chunks": report.get("anchored_chunks"),
        "bridged_singing_gaps": report.get("bridged_singing_gaps"),
        "trimmed_tail_ms": report.get("trimmed_tail_ms"),
        "tightened_segments": report.get("tightened_segments"),
        "overlapping_tracks": report.get("overlapping_tracks"),
        "center_channel": bool(prep.get("center_channel")) if prep else False,
        "stems": prep.get("stems") if prep else None,
        "degraded": report.get("degraded", False),
        "segment_stats": {
            "count": len(durations),
            "avg_segment_ms": avg_segment_ms,
            "max_segment_ms": max_segment_ms,
            "avg_speech_ms": avg_speech_ms,
            "long_speech_count": long_speech_count,
            "needs_resegment": needs_resegment,
        },
        "next": (
            f"segments look chunk-level (avg {avg_speech_ms / 1000:.1f}s, {long_speech_count} speech cues > 7s); "
            f"run `{_recommended_reseg_hint}` before `subhue refine-timing --preserve-cues`"
            if needs_resegment and not resegment
            else "if you need sentence splitting / reconcile / merge / split, do it before `subhue refine-timing` (which freezes structure unless `--no-freeze` is passed)"
        ),
        "next_action": (
            {"command": "resegment", "args": _reseg_args, "reason": "chunk_level_speech_segments"}
            if needs_resegment and not resegment
            else {"command": "refine-timing", "args": {}, "reason": "ready_for_timing_refinement"}
        ),
    }
    if report.get("unaligned_words"):
        align_result["unaligned_word_count"] = len(report["unaligned_words"])
        align_result["unaligned_words"] = report["unaligned_words"]
    if subset_ids is not None:
        align_result["targeted_segments"] = sorted(subset_ids)
        align_result["realigned_segments"] = sorted(realigned_segments)
        align_result["interpolated_segments"] = sorted(interpolated_segments)
        handled = set(realigned_segments) | set(interpolated_segments)
        align_result["skipped_segments"] = sorted(subset_ids - handled)
    warnings = list(report.get("warnings") or [])
    if overwrote_backup is not None:
        align_result["overwrote_backup"] = overwrote_backup
        warnings.append(
            f"overwrote 04_aligned (previously {overwrote_segments} segment(s)); backup saved to {overwrote_backup}"
        )
    if needs_resegment and not resegment:
        warnings.append(
            f"chunk-level speech segments detected (avg {avg_speech_ms / 1000:.1f}s, max {max_speech_ms / 1000:.1f}s, "
            f"{long_speech_count} > 7s); run `{_recommended_reseg_hint}` (or pass `align --resegment`) before translating"
        )
    if ws.load_manifest().get("frozen") and STAGE_ORDER.index(target_stage) <= STAGE_ORDER.index("04_aligned"):
        warnings.append(
            "workspace structure is frozen; downstream 05_timed may be stale. Run `subhue unfreeze` to unlock structural edits."
        )
    if warnings:
        align_result["warnings"] = warnings
    from ..postprocess.linter import has_repetition_loop, lint_ir

    anomaly_lint = lint_ir(ir)
    anomaly_codes = {
        "STRETCHED_WORD",
        "ALIGN_COLLAPSED",
        "INTERNAL_WORD_GAP",
        "TIMING_SQUEEZE",
        "ZERO_DURATION_WORD",
    }
    anomaly_seg_ids = sorted(
        {str(i["seg_id"]) for i in anomaly_lint["issues"] if i.get("seg_id") and i.get("code") in anomaly_codes}
    )
    if anomaly_seg_ids:
        has_singing_anom = any(s.id in set(anomaly_seg_ids) and s.kind == "singing" for s in ir.segments)
        fallback_aligner = "ctc" if has_singing_anom else "cohere"
        if auto_retry_anomalies and not report.get("degraded") and align_chosen != fallback_aligner:
            try:
                retry_ir = ir.model_copy(
                    update={"segments": [s.model_copy(deep=True) for s in ir.segments if s.id in set(anomaly_seg_ids)]}
                )
                retry_report = run_alignment(
                    retry_ir,
                    cfg,
                    aligner=fallback_aligner,
                    audio_path=wav_path,
                    speech_intervals=intervals,
                    scoped=True,
                    section=section,
                    degrade=False,
                    model=effective_align_model,
                    qwen_asr_model=select_qwen_asr_model(profile),
                )
                retry_by_id = {s.id: s for s in retry_ir.segments}
                for orig_seg in ir.segments:
                    upd = retry_by_id.get(orig_seg.id)
                    if upd is None:
                        continue
                    orig_seg.words = upd.words
                    orig_seg.start_ms = upd.start_ms
                    orig_seg.end_ms = upd.end_ms
                    for k in ("alignment_status", "align_note", "aligner", "words_dirty"):
                        if k in upd.ext:
                            orig_seg.ext[k] = upd.ext[k]
                        elif k in {"words_dirty", "align_note"}:
                            orig_seg.ext.pop(k, None)
                with ws.lock():
                    ws.load_manifest()
                    ws.write_stage(target_stage, ir)
                align_result["anomaly_auto_retry"] = {
                    "aligner": fallback_aligner,
                    "attempted_seg_ids": anomaly_seg_ids,
                    "aligned": retry_report.get("aligned"),
                    "interpolated": retry_report.get("interpolated"),
                }
                anomaly_lint = lint_ir(ir)
                anomaly_seg_ids = sorted(
                    {
                        str(i["seg_id"])
                        for i in anomaly_lint["issues"]
                        if i.get("seg_id") and i.get("code") in anomaly_codes
                    }
                )
            except Exception as exc:
                align_result.setdefault("warnings", []).append(
                    f"anomaly auto-retry with {fallback_aligner} skipped ({type(exc).__name__}): {exc}"
                )
        if anomaly_seg_ids:
            retry_cmd = (
                f"subhue align --scoped --seg-ids {','.join(anomaly_seg_ids[:20])} "
                f"--stage {target_stage} --aligner {fallback_aligner}"
            )
            align_result["anomaly_seg_ids"] = anomaly_seg_ids
            align_result["anomaly_retry_command"] = retry_cmd
            align_result.setdefault("warnings", []).append(
                f"{len(anomaly_seg_ids)} alignment anomaly segment(s) detected ({', '.join(anomaly_seg_ids[:8])}); "
                f"run `{retry_cmd}` or verify with `review-clips`"
            )

    loop_seg_ids = [s.id for s in ir.segments if has_repetition_loop(s.text)]
    if loop_seg_ids:
        align_result.setdefault("warnings", []).append(
            f"{len(loop_seg_ids)} input segment(s) contain repetition loops (e.g. {', '.join(loop_seg_ids[:5])}); "
            "review or delete before `refine-timing` to avoid collapsed duplicates"
        )
    for dec in align_decisions:
        record_decision(ws, "align", dec["kind"], dec["value"], source=dec["source"], reason=dec["reason"])
    if align_decisions:
        align_result["auto_decisions"] = align_decisions
    align_extra: dict[str, Any] = {"aligner": align_chosen}
    if prep:
        if prep.get("audio_extract_ms") is not None:
            align_extra["audio_extract_ms"] = int(prep["audio_extract_ms"])
        if prep.get("audio_reused") is not None:
            align_extra["audio_reused"] = bool(prep["audio_reused"])
        if prep.get("vad_cached") is not None:
            align_extra["vad_cached"] = bool(prep["vad_cached"])
        if prep.get("vad_ms") is not None:
            align_extra["vad_ms"] = int(prep["vad_ms"])
    if isinstance(report.get("worker_metrics"), dict):
        align_extra.update(report["worker_metrics"])
    record_stage_metric(
        ws,
        "align",
        duration_ms=round((time.perf_counter() - t0_align) * 1000),
        media_duration_ms=int((ws.manifest.get("media") or {}).get("duration_ms") or 0) or None,
        extra=align_extra,
    )
    if resegment:
        from .pipeline_stages import impl_resegment

        reseg_res = impl_resegment(
            video,
            str(ws.run_dir),
            max_duration_ms=7500,
            pause_ms=700,
            merge_short=True,
        )
        align_result["resegment"] = reseg_res
        align_result["next"] = reseg_res["next"]
        # Refresh segment_stats to reflect the resegmented 04_aligned stage.
        reseg_ir = ws.load_stage("04_aligned")
        r_durs = [max(0, s.end_ms - s.start_ms) for s in reseg_ir.segments if s.text.strip()]
        r_speech = [max(0, s.end_ms - s.start_ms) for s in reseg_ir.segments if s.text.strip() and s.kind == "speech"]
        r_avg_speech = round(sum(r_speech) / len(r_speech)) if r_speech else 0
        r_max_speech = max(r_speech) if r_speech else 0
        r_long = sum(1 for d in r_speech if d > 7000)
        align_result["segment_stats"] = {
            "count": len(r_durs),
            "avg_segment_ms": round(sum(r_durs) / len(r_durs)) if r_durs else 0,
            "max_segment_ms": max(r_durs) if r_durs else 0,
            "avg_speech_ms": r_avg_speech,
            "long_speech_count": r_long,
            "needs_resegment": r_long > 0 and (r_avg_speech > 7000 or r_max_speech > 10000),
        }
    if refine_timing:
        refine_res = _impl_refine_timing(video, str(ws.run_dir))
        align_result["refine_timing"] = refine_res
        align_result["next"] = refine_res["next"]
    return align_result


def align_cmd(
    video: str | None = typer.Option(None, "--for"),
    work_dir: str | None = typer.Option(None, "-w"),
    aligner: str = typer.Option("auto", "--aligner"),
    scoped: bool = typer.Option(False, "--scoped"),
    section: str | None = typer.Option(None, "--section"),
    degrade: bool = typer.Option(False, "--degrade"),
    vocal_sep: bool | None = typer.Option(None, "--vocal-sep/--no-vocal-sep"),
    center_channel: bool | None = typer.Option(None, "--center-channel/--no-center-channel"),
    async_: bool = typer.Option(False, "--async"),
    vocal_sep_engine: str | None = typer.Option(None, "--vocal-sep-engine", help="demucs | audio-separator"),
    vocal_sep_model: str | None = typer.Option(None, "--vocal-sep-model", help="model filename for audio-separator"),
    refine_timing: bool = typer.Option(False, "--refine-timing", help="chain `refine-timing` immediately after align"),
    resegment: bool = typer.Option(
        False, "--resegment", help="chain `resegment` immediately after align (before `refine-timing`)"
    ),
    aligner_model: str | None = typer.Option(
        None, "--aligner-model", help="optional model override for cohere/anchor/dtw aligners"
    ),
    decided_by: str | None = typer.Option(
        None, "--decided-by", help="decision actor for manifest audit: human | agent | policy | default"
    ),
    decision_reason: str | None = typer.Option(
        None, "--decision-reason", help="optional short reason recorded with the aligner selection decision"
    ),
    only_stale: bool = typer.Option(
        False, "--only-stale", help="only re-align segments marked stale/words_dirty (preserves all other segments)"
    ),
    seg_ids: str | None = typer.Option(
        None, "--seg-ids", help="comma-separated segment IDs to re-align in place (e.g. seg_0014,seg_0015)"
    ),
    force: bool = typer.Option(
        False, "--force", help="allow non-scoped align to rebuild and overwrite an edited/translated 04_aligned"
    ),
    stage: str | None = typer.Option(
        None,
        "--stage",
        help="explicit stage snapshot for scoped align (defaults to the latest fresh active stage)",
    ),
    allow_invalidate_downstream: bool = typer.Option(
        False,
        "--allow-invalidate-downstream",
        help="allow scoped align on an upstream stage to mark downstream stages stale",
    ),
    auto_retry_anomalies: bool = typer.Option(
        False,
        "--auto-retry-anomalies",
        help="automatically retry stretched/collapsed/squeezed anomaly segments once with a fallback aligner (cohere/ctc)",
    ),
) -> None:
    return guarded(_impl_align)(
        video,
        work_dir,
        aligner,
        scoped,
        section,
        degrade,
        vocal_sep,
        center_channel,
        async_,
        vocal_sep_engine,
        vocal_sep_model,
        refine_timing,
        aligner_model,
        resegment,
        decided_by,
        decision_reason,
        only_stale,
        seg_ids,
        force,
        stage,
        allow_invalidate_downstream,
        auto_retry_anomalies,
    )


def register(app: typer.Typer) -> None:
    app.command("align")(align_cmd)
