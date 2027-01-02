from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from ..align.reconcile import propose_matches
from ..core.config import load_config, resolve_profile
from ..core.workers.diarize import assign_speaker_for_word
from ..core.workspace import Workspace
from ..media.chunker import detect_speech_intervals_auto
from ..media.ffmpeg import detect_shots
from ..postprocess.layout import format_layout
from ..postprocess.shift import shift_timeline
from ..postprocess.timing import refine_timing
from ..providers.cloud_asr import MOSS_MAX_KEYTERM_LEN, MOSS_MAX_KEYTERMS, extract_keyterms_from_ref
from ..providers.diarize import (
    assign_default_speaker_colors,
    diarize_segments,
    resolve_diarize_audio,
)
from ..schema.ir import ReconcileProposal, Speaker, SpeakerStyle
from ..schema.response import SubhueError
from .common import load_latest, project_dir, record_stage_metric, require_fresh, stale_summary, workspace_required
from .ir_builders import ensure_media


def parse_keyterms(
    raw_keyterms: str | None,
    ref: str | None = None,
    *,
    limit: int = MOSS_MAX_KEYTERMS,
    max_len: int = MOSS_MAX_KEYTERM_LEN,
) -> list[str]:
    """Merge explicit comma-separated keyterms with auto-extracted reference terms."""
    terms: list[str] = []
    seen: set[str] = set()
    if raw_keyterms:
        for item in raw_keyterms.split(","):
            term = item.strip()
            if not term or len(term) > max_len:
                continue
            low = term.lower()
            if low not in seen:
                seen.add(low)
                terms.append(term)
            if len(terms) >= limit:
                return terms
    if ref:
        ref_path = Path(ref).expanduser()
        if ref_path.is_file():
            text = ref_path.read_text(encoding="utf-8-sig", errors="replace")
            for term in extract_keyterms_from_ref(text, limit=limit, max_len=max_len):
                low = term.lower()
                if low not in seen:
                    seen.add(low)
                    terms.append(term)
                if len(terms) >= limit:
                    break
    return terms


def workspace_for_transcribe(
    video: str | None,
    work_dir: str | None,
    *,
    run_name: str | None = None,
) -> Workspace:
    """Return existing workspace, or auto-probe initialize one for --for <video>."""
    if work_dir or not video:
        return workspace_required(video, work_dir)
    if run_name:
        vpath = Path(video).expanduser()
        if not vpath.is_file():
            raise SubhueError("VIDEO_NOT_FOUND", f"video file not found: {vpath}")
        return Workspace.create(project_dir(), vpath, run_name=run_name)
    try:
        return workspace_required(video, None)
    except SubhueError as exc:
        if exc.error_code != "WORKSPACE_NOT_FOUND":
            raise
    vpath = Path(video).expanduser()
    if not vpath.is_file():
        raise SubhueError("VIDEO_NOT_FOUND", f"video file not found: {vpath}")
    return Workspace.create(project_dir(), vpath)


def impl_reconcile(
    video: str | None,
    work_dir: str | None,
    ref: str,
    ref_format: str = "inline",
    ref_kind: str = "auto",
) -> dict[str, Any]:
    ws = workspace_required(video, work_dir)
    if not ws.has_stage("01_raw"):
        raise SubhueError("STAGE_MISSING", "01_raw not found; run transcribe first")
    run_manifest = ws.load_manifest()
    if run_manifest.get("frozen"):
        raise SubhueError(
            "STRUCTURE_FROZEN",
            "structure is frozen; reconcile must run before refine-timing",
            hint="run `subhue unfreeze` to unlock structure edits, then re-run `subhue refine-timing` afterward",
            options=[
                {"id": "unfreeze", "label": "unlock structure edits", "command": ["subhue", "unfreeze"]},
            ],
        )
    if ref_kind not in {"auto", "speech", "singing"}:
        raise SubhueError(
            "INVALID_REF_KIND",
            f"unsupported ref_kind {ref_kind!r}; expected auto | speech | singing",
        )
    ref_path = Path(ref).expanduser()
    if not ref_path.is_file():
        raise SubhueError("REFERENCE_NOT_FOUND", f"reference file not found: {ref_path}")
    text = ref_path.read_text(encoding="utf-8-sig", errors="replace")
    ir = ws.load_stage("01_raw")
    cfg = load_config(project_dir())
    manifest_profile = str(run_manifest.get("profile") or "auto")
    _profile_name, profile = resolve_profile(cfg, manifest_profile)
    if ref_kind == "auto":
        if ir.segments and all(s.kind == "singing" for s in ir.segments):
            default_kind = "singing"
        elif ir.segments and all(s.kind == "speech" for s in ir.segments):
            default_kind = "speech"
        else:
            default_kind = "singing" if profile.get("lock_singing_boundaries") else "speech"
        inherit_source_kind = True
    else:
        default_kind = ref_kind
        inherit_source_kind = False
    try:
        result = propose_matches(
            ir,
            text,
            ref_format=ref_format,
            default_kind=default_kind,
            inherit_source_kind=inherit_source_kind,
        )
    except ValueError as exc:
        raise SubhueError("REFERENCE_PARSE_ERROR", str(exc)) from exc
    proposals = [ReconcileProposal.model_validate(p) for p in result.proposals]
    ir.reconcile_proposals = proposals
    with ws.lock():
        ws.load_manifest()
        ws.write_stage("02_proposed", ir)
        ws.manifest["reconcile_summary"] = result.summary
        ws.manifest["reference_file"] = str(ref_path)
        ws.save_manifest()
    return {
        "ok": True,
        "workspace": str(ws.run_dir),
        "stage": "02_proposed",
        "revision": ir.revision,
        "ref_kind": ref_kind,
        "default_kind": default_kind,
        **result.summary,
        "next": 'run `subhue view --with-ref` then `subhue patch --file <patch.json>` (with "mode": "reconcile_resolve")',
    }


def _file_sig(path: str | Path) -> dict[str, Any]:
    p = Path(path)
    try:
        st = p.stat()
        return {"path": str(p.resolve()), "size": st.st_size, "mtime_ns": st.st_mtime_ns}
    except OSError:
        return {"path": str(p), "size": 0, "mtime_ns": 0}


def resolve_shots_cached(
    ws: Workspace,
    cfg: dict[str, Any],
    vpath: str | Path,
    *,
    threshold: float = 5.0,
    scale_width: int = 320,
    fps: float | None = 10.0,
    cache_data: dict[str, Any] | None = None,
) -> tuple[list[int], bool, str, int, bool]:
    """Resolve shot cuts via per-run cache, cross-run shared cache, or detect_shots.

    Returns (points, cached, cache_scope, elapsed_ms, cache_dirty).
    """
    import sys

    from ..core.cache import load_shared_shots, save_shared_shots

    t_shots = time.perf_counter()
    vsig = _file_sig(vpath)
    fingerprint = str((ws.manifest.get("video") or {}).get("fingerprint") or "")
    eff_fps = float(fps) if (fps is not None and fps > 0) else None
    if cache_data is not None:
        cached_shots = cache_data.get("shots")
        if (
            isinstance(cached_shots, dict)
            and cached_shots.get("sig") == vsig
            and isinstance(cached_shots.get("points"), list)
        ):
            saved_fps = cached_shots.get("fps")
            saved_fps_norm = float(saved_fps) if (saved_fps is not None and float(saved_fps) > 0) else None
            # Accept legacy cache entries (no fps key) when using default fps=10.0, or exact parameter matches.
            params_match = ("fps" not in cached_shots and eff_fps == 10.0) or (
                saved_fps_norm == eff_fps
                and float(cached_shots.get("threshold", 5.0)) == float(threshold)
                and int(cached_shots.get("scale_width", 320)) == int(scale_width)
            )
            if params_match:
                pts = [int(x) for x in cached_shots["points"]]
                print(f"[refine-timing] loaded {len(pts)} cached shot cut(s)", file=sys.stderr, flush=True)
                return pts, True, "run", round((time.perf_counter() - t_shots) * 1000), False

    shared_pts = load_shared_shots(
        ws.project_dir,
        fingerprint=fingerprint or None,
        size=int(vsig.get("size") or 0),
        mtime_ns=int(vsig.get("mtime_ns") or 0),
        threshold=threshold,
        scale_width=scale_width,
        fps=eff_fps,
    )
    if shared_pts is not None:
        if cache_data is not None:
            cache_data["shots"] = {
                "sig": vsig,
                "points": shared_pts,
                "threshold": float(threshold),
                "scale_width": int(scale_width),
                "fps": eff_fps,
            }
        print(f"[refine-timing] loaded {len(shared_pts)} shared cached shot cut(s)", file=sys.stderr, flush=True)
        return shared_pts, True, "shared", round((time.perf_counter() - t_shots) * 1000), cache_data is not None

    print("[refine-timing] detecting shot cuts...", file=sys.stderr, flush=True)
    try:
        if threshold == 5.0 and scale_width == 320 and eff_fps == 10.0:
            shot_points = detect_shots(vpath, cfg)
        else:
            shot_points = detect_shots(vpath, cfg, threshold=threshold, scale_width=scale_width, fps=eff_fps)
        if cache_data is not None:
            cache_data["shots"] = {
                "sig": vsig,
                "points": shot_points,
                "threshold": float(threshold),
                "scale_width": int(scale_width),
                "fps": eff_fps,
            }
        save_shared_shots(
            ws.project_dir,
            shot_points,
            fingerprint=fingerprint or None,
            size=int(vsig.get("size") or 0),
            mtime_ns=int(vsig.get("mtime_ns") or 0),
            threshold=threshold,
            scale_width=scale_width,
            fps=eff_fps,
        )
        dirty = cache_data is not None
    except SubhueError:
        shot_points = []
        dirty = False
    print(f"[refine-timing] detected {len(shot_points)} shot cut(s)", file=sys.stderr, flush=True)
    return shot_points, False, "computed", round((time.perf_counter() - t_shots) * 1000), dirty


def impl_prefetch_shots(
    video: str | None,
    work_dir: str | None,
    *,
    threshold: float = 5.0,
    scale_width: int = 320,
    fps: float = 10.0,
    async_: bool = False,
) -> dict[str, Any]:
    from ..core.workspace import read_json
    from .common import start_background

    t0 = time.perf_counter()
    ws = workspace_for_transcribe(video, work_dir)
    if async_:
        return start_background(
            [
                "prefetch-shots",
                *(["--for", video] if video else []),
                *(["-w", work_dir] if work_dir else []),
                "--threshold",
                str(threshold),
                "--scale-width",
                str(scale_width),
                "--fps",
                str(fps),
            ],
            workspace=ws,
            description=f"prefetch-shots {ws.manifest.get('video', {}).get('name')}",
        )
    cfg = load_config(project_dir())
    media = ensure_media(ws, cfg)
    if not media.get("has_video") or media.get("is_vfr"):
        return {
            "ok": True,
            "workspace": str(ws.run_dir),
            "shot_cuts": 0,
            "shots_cached": False,
            "skipped": "no_video" if not media.get("has_video") else "vfr",
        }
    cache_path = ws.run_dir / "chunks" / "meta" / "refine_cache.json"
    cache_data: dict[str, Any] = {}
    if cache_path.is_file():
        try:
            raw_cache = read_json(cache_path)
            if isinstance(raw_cache, dict):
                cache_data = raw_cache
        except Exception:
            cache_data = {}
    vpath = ws.manifest["video"]["path"]
    eff_fps: float | None = float(fps) if fps > 0 else None
    points, cached, cache_scope, shots_ms, dirty = resolve_shots_cached(
        ws,
        cfg,
        vpath,
        threshold=threshold,
        scale_width=scale_width,
        fps=eff_fps,
        cache_data=cache_data,
    )
    if dirty:
        from ..core.cache import merge_json_locked

        try:
            merge_json_locked(cache_path, cache_data)
        except Exception:
            pass
    total_ms = round((time.perf_counter() - t0) * 1000)
    record_stage_metric(
        ws,
        "prefetch-shots",
        duration_ms=total_ms,
        media_duration_ms=int(media.get("duration_ms") or 0) or None,
        extra={
            "shots_ms": shots_ms,
            "shots_cached": cached,
            "shots_cache_scope": cache_scope,
            "shot_cuts": len(points),
        },
    )
    return {
        "ok": True,
        "workspace": str(ws.run_dir),
        "shot_cuts": len(points),
        "shots_cached": cached,
        "shots_cache_scope": cache_scope,
        "shots_ms": shots_ms,
        "fps": eff_fps,
    }


def impl_refine_timing(
    video: str | None,
    work_dir: str | None,
    lock_singing: bool | None = None,
    shots: bool = True,
    freeze: bool = True,
    preserve_cues: bool = False,
    pause_ms: int = 300,
    async_: bool = False,
    resplit: bool = False,
    shots_fps: float = 10.0,
) -> dict[str, Any]:
    import sys

    from ..core.workspace import read_json
    from .common import start_background

    t0 = time.perf_counter()
    ws = workspace_required(video, work_dir)
    if async_:
        return start_background(
            [
                "refine-timing",
                *(["--for", video] if video else []),
                *(["-w", work_dir] if work_dir else []),
                *(
                    ["--lock-singing"]
                    if lock_singing is True
                    else (["--no-lock-singing"] if lock_singing is False else [])
                ),
                *(["--shots"] if shots else ["--no-shots"]),
                *(["--freeze"] if freeze else ["--no-freeze"]),
                *(["--preserve-cues"] if preserve_cues else []),
                *(["--resplit"] if resplit else []),
                "--pause-ms",
                str(pause_ms),
                "--shots-fps",
                str(shots_fps),
            ],
            workspace=ws,
            description=f"refine-timing {ws.manifest.get('video', {}).get('name')}",
        )
    cfg = load_config(project_dir())
    base_stage = None
    for candidate in ("04_aligned", "03_resolved", "02_proposed", "01_raw"):
        if ws.has_stage(candidate):
            base_stage = candidate
            break
    if base_stage is None:
        raise SubhueError("STAGE_MISSING", "no stage found for refine-timing")
    require_fresh(ws, base_stage)
    ir = ws.load_stage(base_stage)
    media = ensure_media(ws, cfg)
    manifest_profile = ws.load_manifest().get("profile") or "auto"
    _profile_name, profile = resolve_profile(cfg, str(manifest_profile))
    effective_lock_singing = (
        lock_singing if lock_singing is not None else bool(profile.get("lock_singing_boundaries", True))
    )
    cache_path = ws.run_dir / "chunks" / "meta" / "refine_cache.json"
    cache_data: dict[str, Any] = {}
    if cache_path.is_file():
        try:
            raw_cache = read_json(cache_path)
            if isinstance(raw_cache, dict):
                cache_data = raw_cache
        except Exception:
            cache_data = {}
    cache_dirty = False
    shot_points: list[int] = []
    shots_cached = False
    shots_cache_scope = "skipped"
    shots_ms = 0
    eff_shots_fps: float | None = float(shots_fps) if shots_fps > 0 else None
    if shots and media.get("has_video") and not media.get("is_vfr"):
        vpath = ws.manifest["video"]["path"]
        shot_points, shots_cached, shots_cache_scope, shots_ms, shots_dirty = resolve_shots_cached(
            ws,
            cfg,
            vpath,
            fps=eff_shots_fps,
            cache_data=cache_data,
        )
        cache_dirty = cache_dirty or shots_dirty
    from ..core.cache import find_media_chunk_file

    intervals: list[tuple[int, int]] = []
    vad_cached = False
    vad_ms = 0
    candidate_wav = find_media_chunk_file(
        ws.run_dir,
        "align_16k_vocals.wav",
        "align_16k_center.wav",
        "align_16k.wav",
        "analysis_16k_vocals.wav",
        "analysis_16k_center.wav",
        "analysis_16k.wav",
    )
    if candidate_wav is not None:
        t_vad = time.perf_counter()
        wsig = _file_sig(candidate_wav)
        cached_vad = cache_data.get("vad")
        if (
            isinstance(cached_vad, dict)
            and cached_vad.get("sig") == wsig
            and isinstance(cached_vad.get("intervals"), list)
        ):
            intervals = [(int(pair[0]), int(pair[1])) for pair in cached_vad["intervals"]]
            vad_cached = True
            print(f"[refine-timing] loaded {len(intervals)} cached VAD interval(s)", file=sys.stderr, flush=True)
        else:
            print("[refine-timing] running VAD speech interval detection...", file=sys.stderr, flush=True)
            intervals = detect_speech_intervals_auto(candidate_wav, cfg)
            cache_data["vad"] = {"sig": wsig, "intervals": [[s, e] for s, e in intervals]}
            cache_dirty = True
            print(f"[refine-timing] detected {len(intervals)} VAD interval(s)", file=sys.stderr, flush=True)
        vad_ms = round((time.perf_counter() - t_vad) * 1000)
    if cache_dirty:
        from ..core.cache import merge_json_locked

        try:
            merge_json_locked(cache_path, cache_data)
        except Exception:
            pass
    t_refine = time.perf_counter()
    report = refine_timing(
        ir,
        speech_intervals=intervals,
        shots=shot_points,
        lock_singing=effective_lock_singing,
        pause_ms=pause_ms,
        preserve_cues=preserve_cues,
        resplit=resplit,
    )
    refine_ms = round((time.perf_counter() - t_refine) * 1000)
    zero_dur_ids = [s.id for s in ir.segments if s.end_ms <= s.start_ms and s.kind not in {"sound_event", "music"}]
    repeat_loop_ids: list[str] = []
    by_track_check: dict[int, list[Any]] = {}
    for seg in ir.segments:
        by_track_check.setdefault(seg.track, []).append(seg)
    for segs in by_track_check.values():
        segs.sort(key=lambda s: (s.start_ms, s.end_ms, s.id))
        run_len = 0
        prev_txt = None
        for seg in segs:
            txt = seg.text.strip()
            if txt and txt == prev_txt:
                run_len += 1
            else:
                run_len = 0
                prev_txt = txt
            if run_len >= 2:
                repeat_loop_ids.append(seg.id)
    preflight_warnings: list[str] = []
    if repeat_loop_ids:
        preflight_warnings.append(
            f"{len(repeat_loop_ids)} repeat-loop segment(s) detected; inspect or delete via `proofread` `delete_segment`"
        )
    if zero_dur_ids:
        preflight_warnings.append(
            f"{len(zero_dur_ids)} zero-duration segment(s) detected (end_ms <= start_ms); repair timing or delete via `delete_segment`"
        )
    with ws.lock():
        ws.load_manifest()
        ws.write_stage("05_timed", ir)
        ws.manifest["frozen"] = bool(freeze)
        if report.get("split_lineage"):
            ws.manifest["refine_split_lineage"] = report["split_lineage"]
        ws.save_manifest()
    record_stage_metric(
        ws,
        "refine-timing",
        duration_ms=round((time.perf_counter() - t0) * 1000),
        media_duration_ms=int(media.get("duration_ms") or 0) or None,
        extra={
            "shots_ms": shots_ms,
            "shots_cached": shots_cached,
            "shots_cache_scope": shots_cache_scope,
            "shot_cuts": len(shot_points),
            "vad_ms": vad_ms,
            "vad_cached": vad_cached,
            "refine_ms": refine_ms,
        },
    )
    payload: dict[str, Any] = {
        "ok": True,
        "workspace": str(ws.run_dir),
        "base_stage": base_stage,
        "stage": "05_timed",
        "shot_cuts": len(shot_points),
        "shots_cached": shots_cached,
        "shots_cache_scope": shots_cache_scope,
        "shots_ms": shots_ms,
        "vad_cached": vad_cached,
        "vad_ms": vad_ms,
        "refine_ms": refine_ms,
        **report,
        "frozen": bool(freeze),
        "zero_duration_count": len(zero_dur_ids),
        "repeat_loop_count": len(repeat_loop_ids),
        "next": 'run `subhue view --compact` then `subhue patch --file <patch.json>` (with "mode": "translate_only", "base_revision": <rev>) (run `subhue unfreeze` if you still need structural edits)',
    }
    if preflight_warnings:
        payload["warnings"] = preflight_warnings
        if zero_dur_ids:
            payload["zero_duration_seg_ids"] = zero_dur_ids[:50]
        if repeat_loop_ids:
            payload["repeat_loop_seg_ids"] = repeat_loop_ids[:50]
    return payload


def impl_unfreeze(video: str | None, work_dir: str | None) -> dict[str, Any]:
    ws = workspace_required(video, work_dir)
    with ws.lock():
        ws.load_manifest()
        was_frozen = bool(ws.manifest.get("frozen", False))
        ws.manifest["frozen"] = False
        ws.save_manifest()
    return {
        "ok": True,
        "workspace": str(ws.run_dir),
        "was_frozen": was_frozen,
        "frozen": False,
        "next": "structural edits (`reconcile`, `resegment`, `split_segment`, `merge_segments`) are unlocked; re-run `subhue refine-timing` afterward",
    }


def impl_resegment(
    video: str | None,
    work_dir: str | None,
    max_duration_ms: int = 5500,
    pause_ms: int = 450,
    min_duration_ms: int = 600,
    max_chars: int = 0,
    include_singing: bool = False,
    use_sbd: bool = False,
    sbd_model: str | None = None,
    strategy: str = "auto",
    prepare: bool = False,
    apply_path: str | None = None,
    fx_plan: str | None = None,
    only_long: bool = False,
    dry_run: bool = False,
    merge_short: bool = True,
    from_aligned: bool = False,
    style: str | None = None,
    use_boundary_model: bool = True,
    boundary_model: str | None = None,
    regroup: bool | None = None,
    use_prosody: bool = True,
) -> dict[str, Any]:
    from ..core.config import load_config
    from ..core.workspace import read_json
    from ..postprocess.prosody import resolve_prosody_wav
    from ..postprocess.resegment import apply_agent_resegment, prepare_agent_resegment, resegment_ir
    from ..postprocess.sbd import resolve_boundary_model_dir
    from ..schema.ir import migrate_ir

    semantic_merge = False
    eff_regroup = bool(regroup) if regroup is not None else False
    if style is not None:
        style_key = style.strip().lower()
        if style_key == "commentary":
            if max_duration_ms == 5500:
                max_duration_ms = 7500
            if pause_ms == 450:
                pause_ms = 700
            merge_short = True
            semantic_merge = True
            if regroup is None:
                eff_regroup = True
        elif style_key not in {"default", "standard"}:
            raise SubhueError(
                "BAD_STYLE",
                f"unsupported resegment style: {style!r}",
                details={"options": ["default", "commentary"]},
            )

    t0 = time.perf_counter()
    chosen_strategy = strategy.strip().lower()
    if chosen_strategy not in {"auto", "agent"}:
        raise SubhueError(
            "BAD_STRATEGY",
            f"unsupported resegment strategy: {strategy!r}",
            details={"options": ["auto", "agent"]},
        )
    if prepare and apply_path:
        raise SubhueError("BAD_ARGS", "cannot pass both --prepare and --apply")
    if chosen_strategy == "agent" and not prepare and not apply_path:
        raise SubhueError("BAD_ARGS", "strategy 'agent' requires either --prepare or --apply <boundaries.json>")

    ws = workspace_required(video, work_dir)
    base_stage = None
    for candidate in ("04_aligned", "03_resolved", "02_proposed", "01_raw"):
        if ws.has_stage(candidate):
            base_stage = candidate
            break
    if base_stage is None:
        raise SubhueError("STAGE_MISSING", "no stage found for resegment; run transcribe first")
    run_manifest = ws.load_manifest()
    backup_raw = run_manifest.get("pre_resegment_backup")
    restored_from_backup = False
    if from_aligned:
        if not backup_raw or not Path(str(backup_raw)).is_file():
            raise SubhueError(
                "BACKUP_NOT_FOUND",
                "no pre-resegment 04_aligned backup found in workspace",
                hint="run `subhue align --force` to rebuild 04_aligned from audio",
            )
        ir = migrate_ir(read_json(Path(str(backup_raw))))
        base_stage = "04_aligned"
        restored_from_backup = True
    else:
        require_fresh(ws, base_stage)
        ir = ws.load_stage(base_stage)

    cfg = load_config() if (use_sbd or use_boundary_model or boundary_model) else None
    if boundary_model and resolve_boundary_model_dir(boundary_model, cfg) is None:
        raise SubhueError(
            "MODEL_NOT_FOUND",
            f"boundary model directory not found or missing tokenizer.json/config.json/ONNX weights: {boundary_model}",
            hint="run `subhue models pull punct-multilingual-small` or omit `--boundary-model` to use fallback DP",
        )

    prosody_wav = resolve_prosody_wav(ws.run_dir) if use_prosody else None
    cached_shots: list[int] = []
    cache_path = ws.run_dir / "chunks" / "meta" / "refine_cache.json"
    if cache_path.is_file():
        try:
            raw_rc = read_json(cache_path)
            if isinstance(raw_rc, dict) and isinstance((raw_rc.get("shots") or {}).get("points"), list):
                cached_shots = [int(x) for x in raw_rc["shots"]["points"]]
        except Exception:
            cached_shots = []
    if not cached_shots:
        try:
            from ..core.cache import load_shared_shots

            vinfo = ws.manifest.get("video") or {}
            vpath_raw = vinfo.get("path")
            vsig = _file_sig(vpath_raw) if vpath_raw else {"size": 0, "mtime_ns": 0}
            shared_pts = load_shared_shots(
                ws.project_dir,
                fingerprint=str(vinfo.get("fingerprint") or "") or None,
                size=int(vsig.get("size") or 0),
                mtime_ns=int(vsig.get("mtime_ns") or 0),
                threshold=5.0,
                scale_width=320,
                fps=10.0,
            )
            if shared_pts:
                cached_shots = shared_pts
        except Exception:
            cached_shots = []
    if chosen_strategy == "agent" and prepare:
        prep = prepare_agent_resegment(
            ir,
            include_singing=include_singing,
            only_long=only_long,
            max_duration_ms=max_duration_ms,
            pause_ms=pause_ms,
            min_duration_ms=min_duration_ms,
            max_chars=max_chars,
            use_boundary_model=use_boundary_model,
            boundary_model=boundary_model,
            use_prosody=use_prosody,
            audio_path=prosody_wav,
            shot_cuts=cached_shots or None,
            cfg=cfg,
        )
        record_stage_metric(
            ws,
            "resegment-prepare",
            duration_ms=round((time.perf_counter() - t0) * 1000),
            extra={
                "strategy": "agent",
                "scorer_mode": prep.get("scorer_mode"),
                "prosody_scorer": prep.get("prosody_scorer"),
                "shot_cuts_used": len(cached_shots),
            },
        )
        return {
            "ok": True,
            "workspace": str(ws.run_dir),
            "base_stage": base_stage,
            "strategy": "agent",
            "mode": "prepare",
            **prep,
            "next": "review suggested_groups / boundary_warnings and run `subhue resegment --strategy agent --apply boundaries.json`",
        }

    if not dry_run and run_manifest.get("frozen"):
        raise SubhueError(
            "STRUCTURE_FROZEN",
            "structure is frozen; resegment must run before refine-timing",
            hint="run `subhue unfreeze` to unlock structural edits, then re-run `subhue refine-timing` afterward",
            options=[
                {"id": "unfreeze", "label": "unlock structure edits", "command": ["subhue", "unfreeze"]},
            ],
        )
    before_preview = [(s.id, s.text) for s in ir.segments]

    if chosen_strategy == "agent" and apply_path:
        bpath = Path(apply_path).expanduser()
        if not bpath.is_file():
            raise SubhueError("FILE_NOT_FOUND", f"boundaries file not found: {bpath}")
        report = apply_agent_resegment(ir, read_json(bpath), include_singing=include_singing)
    else:
        effective_max_chars = max_chars
        max_chars_source = "cli" if max_chars > 0 else "default"
        if effective_max_chars == 0:
            from .common import load_fx_plan_with_source

            loaded_plan, _, plan_src = load_fx_plan_with_source(fx_plan, ws=ws)
            if plan_src != "default" and loaded_plan.display_mode == "bilingual":
                from ..postprocess.layout import compute_dynamic_line_limits
                from ..postprocess.resegment import _is_cjk_text

                dyn = compute_dynamic_line_limits(
                    ir,
                    aspect_profile=ir.media.aspect_profile,
                    fx_plan=loaded_plan,
                )
                if dyn is not None:
                    orig_units, _, _ = dyn
                    sample_text = " ".join(s.text for s in ir.segments[:10] if s.text.strip())
                    is_cjk = _is_cjk_text(sample_text, ir.source.primary_language)
                    # Rough unit->char conversion: CJK chars are ~1 unit, Latin avg ~0.5 unit.
                    derived = round(orig_units) if is_cjk else round(orig_units * 1.85)
                    effective_max_chars = max(16, min(32, derived)) if is_cjk else max(36, min(68, derived))
                    max_chars_source = f"fx_plan:{plan_src}"
        report = resegment_ir(
            ir,
            max_duration_ms=max_duration_ms,
            pause_ms=pause_ms,
            min_duration_ms=min_duration_ms,
            max_chars=effective_max_chars,
            include_singing=include_singing,
            use_sbd=use_sbd,
            sbd_model=sbd_model,
            cfg=cfg,
            merge_short=merge_short,
            semantic_merge=semantic_merge,
            use_boundary_model=use_boundary_model,
            boundary_model=boundary_model,
            use_prosody=use_prosody,
            audio_path=prosody_wav,
            shot_cuts=cached_shots or None,
            regroup=eff_regroup,
        )
        report["effective_max_chars"] = effective_max_chars
        report["max_chars_source"] = max_chars_source
    target_stage = "04_aligned" if base_stage == "04_aligned" else "03_resolved"
    if dry_run:
        after_map = {s.id: s.text for s in ir.segments}
        before_map = dict(before_preview)
        diff_preview = []
        for sid, txt in before_preview:
            if sid not in after_map or after_map[sid] != txt:
                diff_preview.append({"seg_id": sid, "before": txt, "after": after_map.get(sid)})
        for s in ir.segments:
            if s.id not in before_map:
                diff_preview.append({"seg_id": s.id, "before": None, "after": s.text})
        dry_payload: dict[str, Any] = {
            "ok": True,
            "dry_run": True,
            "workspace": str(ws.run_dir),
            "base_stage": base_stage,
            "stage": target_stage,
            "restored_from_backup": restored_from_backup,
            "diff_count": len(diff_preview),
            "diff_preview": diff_preview[:30],
            **report,
            "next": "re-run without `--dry-run` (and run `subhue unfreeze` if frozen) to write changes",
        }
        if chosen_strategy == "agent" and apply_path:
            dry_payload["cues_preview"] = [
                {
                    "seg_id": s.id,
                    "start_ms": s.start_ms,
                    "end_ms": s.end_ms,
                    "duration_ms": max(0, s.end_ms - s.start_ms),
                    "word_count": len(s.words),
                    "first_word": s.words[0].text if s.words else None,
                    "last_word": s.words[-1].text if s.words else None,
                    **(
                        {"global_word_range": s.ext["lineage"]["global_word_range"]}
                        if isinstance(s.ext.get("lineage"), dict) and "global_word_range" in s.ext["lineage"]
                        else {}
                    ),
                    "text": s.text,
                }
                for s in ir.segments
            ]
        return dry_payload
    with ws.lock():
        ws.load_manifest()
        if (
            target_stage == "04_aligned"
            and not restored_from_backup
            and not ws.manifest.get("pre_resegment_backup")
            and ws.has_stage("04_aligned")
        ):
            saved_backup = ws.backup_stage("04_aligned", "pre_resegment")
            if saved_backup:
                ws.manifest["pre_resegment_backup"] = saved_backup
                ws.save_manifest()
        ws.write_stage(target_stage, ir)
    record_stage_metric(
        ws,
        "resegment",
        duration_ms=round((time.perf_counter() - t0) * 1000),
        extra={
            "strategy": chosen_strategy,
            **{
                k: report[k]
                for k in (
                    "boundary_scorer",
                    "prosody_scorer",
                    "prosody_confidence",
                    "prosody_snr_db",
                    "prosody_engine",
                    "shot_cuts_used",
                    "boundary_ms",
                    "prosody_ms",
                    "dp_ms",
                )
                if k in report
            },
        },
    )
    next_cmd = (
        "run `subhue refine-timing --preserve-cues`"
        if target_stage == "04_aligned"
        else "run `subhue align` then `subhue refine-timing --preserve-cues`"
    )
    out: dict[str, Any] = {
        "ok": True,
        "workspace": str(ws.run_dir),
        "base_stage": base_stage,
        "stage": target_stage,
        "revision": ir.revision,
        **report,
        "next": next_cmd,
    }
    if restored_from_backup:
        out["restored_from_backup"] = True
    if ws.manifest.get("pre_resegment_backup"):
        out["pre_resegment_backup"] = ws.manifest["pre_resegment_backup"]
    return out


def impl_format_layout(
    video: str | None,
    work_dir: str | None,
    aspect: str | None = None,
    max_units: float | None = None,
    orig_max_units: float | None = None,
    tr_max_units: float | None = None,
    run_lint: bool = False,
    fx_plan: str | None = None,
    cps_relief: bool = False,
    cps_relief_max_ms: int = 1200,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    ws = workspace_required(video, work_dir)
    cfg = load_config(project_dir())
    candidates = ["06_translated", "05_timed", "04_aligned", "03_resolved", "02_proposed", "01_raw"]
    base_stage = None
    for candidate in candidates:
        if ws.has_stage(candidate):
            base_stage = candidate
            break
    if base_stage is None:
        raise SubhueError("STAGE_MISSING", "no stage found for format-layout")
    require_fresh(ws, base_stage)
    ir = ws.load_stage(base_stage)
    overrides = cfg.get("layout", {})
    from .common import load_fx_plan_with_source

    loaded_plan, resolved_fx_plan, fx_plan_source = load_fx_plan_with_source(fx_plan, ws=ws)
    if fx_plan_source == "default":
        loaded_plan = None
    report = format_layout(
        ir,
        aspect_profile=aspect,
        max_units=max_units,
        orig_max_units=orig_max_units,
        tr_max_units=tr_max_units,
        max_units_override=overrides if overrides else None,
        fx_plan=loaded_plan,
    )
    cps_report: dict[str, Any] | None = None
    if cps_relief:
        from ..postprocess.layout import apply_cps_relief

        cps_report = apply_cps_relief(
            ir,
            target_language=getattr(loaded_plan, "translation_language", None) if loaded_plan is not None else None,
            max_extend_ms=cps_relief_max_ms,
            strip_trailing_punct=bool(getattr(loaded_plan, "strip_trailing_punct", True))
            if loaded_plan is not None
            else True,
            replace_inner_cjk_punct=bool(getattr(loaded_plan, "replace_inner_cjk_punct", True))
            if loaded_plan is not None
            else True,
        )
    with ws.lock():
        ws.load_manifest()
        ws.write_stage("07_formatted", ir)
    record_stage_metric(ws, "format-layout", duration_ms=round((time.perf_counter() - t0) * 1000))
    result: dict[str, Any] = {
        "ok": True,
        "workspace": str(ws.run_dir),
        "base_stage": base_stage,
        "stage": "07_formatted",
        "fx_plan": resolved_fx_plan,
        "fx_plan_source": fx_plan_source,
        **report,
        **({"cps_relief": cps_report} if cps_report is not None else {}),
        "next": "run `subhue lint`, then `subhue preview-frame` and `subhue burn` / `subhue mux`",
    }
    if run_lint:
        from ..postprocess.linter import lint_ir

        ws.refresh_stale()
        result["lint"] = lint_ir(ir, manifest_stages=ws.manifest.get("stages"))
        result["next"] = "review `lint` issues, then run `subhue preview-frame` and `subhue burn` / `subhue mux`"
    return result


def _find_or_extract_diarize_audio(ws: Workspace, media: dict[str, Any], cfg: dict[str, Any]) -> Path:
    from ..core.cache import media_chunks_dir

    return resolve_diarize_audio(
        media_chunks_dir(ws.run_dir),
        Path(ws.manifest["video"]["path"]),
        media,
        cfg,
    )


def impl_diarize(
    video: str | None,
    work_dir: str | None,
    *,
    num_speakers: int | None = None,
    threshold: float = 0.55,
    max_speakers: int = 12,
    auto_color: bool = False,
    diarize_model: str = "cam++",
    cluster_method: str = "ward",
) -> dict[str, Any]:
    ws = workspace_required(video, work_dir)
    cfg = load_config(project_dir())
    stage, ir = load_latest(ws)
    if stage is None or ir is None:
        raise SubhueError("STAGE_MISSING", "no transcript stage found to diarize; run transcribe first")
    require_fresh(ws, stage)
    if not ir.segments:
        return {
            "ok": True,
            "workspace": str(ws.run_dir),
            "stage": stage,
            "revision": ir.revision,
            "speakers": [],
            "num_speakers": 0,
            "turns": 0,
        }
    media = ensure_media(ws, cfg)
    audio_path = _find_or_extract_diarize_audio(ws, media, cfg)
    seg_windows = [{"start_ms": s.start_ms, "end_ms": s.end_ms} for s in ir.segments]
    diar = diarize_segments(
        audio_path,
        seg_windows,
        cfg,
        num_speakers=num_speakers,
        max_speakers=max_speakers,
        similarity_threshold=threshold,
        model=diarize_model,
        cluster_method=cluster_method,
    )
    seg_speakers = diar.get("segment_speakers") or []
    turns = diar.get("turns") or []
    raw_speakers = diar.get("speakers") or {}

    new_speakers: dict[str, Speaker] = {}
    for sid, sp in raw_speakers.items():
        existing = ir.speakers.get(sid)
        if existing is not None:
            new_speakers[sid] = existing
        else:
            raw_style = sp.get("style") if isinstance(sp, dict) else None
            color = raw_style.get("color") if isinstance(raw_style, dict) else "#FFFFFF"
            name = str(sp.get("name") or sid) if isinstance(sp, dict) else str(sid)
            new_speakers[sid] = Speaker(name=name, style=SpeakerStyle(color=color or "#FFFFFF"))

    for idx, seg in enumerate(ir.segments):
        if idx >= len(seg_speakers):
            continue
        spk_id = str(seg_speakers[idx].get("speaker_id") or "")
        if not spk_id:
            continue
        seg.speaker_ids = [spk_id]
        new_speakers.setdefault(
            spk_id,
            Speaker(name=spk_id.replace("spk_", "Speaker "), style=SpeakerStyle(color="#FFFFFF")),
        )
        for word in seg.words:
            word.speaker_id = assign_speaker_for_word(word.start_ms, word.end_ms, turns, spk_id)

    if auto_color:
        speaker_dicts: dict[str, dict[str, Any]] = {
            sid: {"name": sp.name, "style": {"color": sp.style.color}} for sid, sp in new_speakers.items()
        }
        assign_default_speaker_colors(speaker_dicts, preserve_existing=True)
        for sid, sp_dict in speaker_dicts.items():
            color = sp_dict["style"]["color"]
            new_speakers[sid] = Speaker(
                name=new_speakers[sid].name,
                visual_cue=new_speakers[sid].visual_cue,
                style=SpeakerStyle(**{**new_speakers[sid].style.model_dump(), "color": color}),
            )

    ir.speakers = new_speakers
    ir.source.capabilities.has_diarization = True
    with ws.lock():
        ws.load_manifest()
        ws.write_stage(stage, ir)
    diar_out: dict[str, Any] = {
        "ok": True,
        "workspace": str(ws.run_dir),
        "stage": stage,
        "revision": ir.revision,
        "engine": diar.get("engine", "campplus"),
        "model": diar.get("model", "cam++"),
        "cluster_method": diar.get("cluster_method", "spectral"),
        "speakers": list(ir.speakers),
        "speaker_colors": {sid: sp.style.color for sid, sp in ir.speakers.items()},
        "num_speakers": len(ir.speakers),
        "turns": len(turns),
        "stale": stale_summary(ws),
        "next": "use `subhue patch` (rename_speaker) to assign speaker names and colors",
    }
    if diar.get("overlapping_turns") is not None:
        diar_out["overlapping_turns"] = int(diar["overlapping_turns"])
    return diar_out


def impl_shift(
    video: str | None,
    work_dir: str | None,
    offset_ms: int,
    section: str | None = None,
) -> dict[str, Any]:
    ws = workspace_required(video, work_dir)
    stage, ir = load_latest(ws)
    if stage is None or ir is None:
        raise SubhueError("STAGE_MISSING", "no stage found to shift")
    require_fresh(ws, stage)
    report = shift_timeline(ir, offset_ms=offset_ms, section=section)
    with ws.lock():
        ws.load_manifest()
        ws.write_stage(stage, ir)
    return {
        "ok": True,
        "workspace": str(ws.run_dir),
        "stage": stage,
        **report,
        "stale": stale_summary(ws),
    }
