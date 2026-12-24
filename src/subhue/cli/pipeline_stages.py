from __future__ import annotations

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
from .common import load_latest, project_dir, require_fresh, stale_summary, workspace_required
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


def workspace_for_transcribe(video: str | None, work_dir: str | None) -> Workspace:
    """Return existing workspace, or auto-probe initialize one for --for <video>."""
    if work_dir or not video:
        return workspace_required(video, work_dir)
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
) -> dict[str, Any]:
    ws = workspace_required(video, work_dir)
    if not ws.has_stage("01_raw"):
        raise SubhueError("STAGE_MISSING", "01_raw not found; run transcribe first")
    run_manifest = ws.load_manifest()
    if run_manifest.get("frozen"):
        raise SubhueError("STRUCTURE_FROZEN", "structure is frozen; reconcile must run before refine-timing")
    ref_path = Path(ref).expanduser()
    if not ref_path.is_file():
        raise SubhueError("REFERENCE_NOT_FOUND", f"reference file not found: {ref_path}")
    text = ref_path.read_text(encoding="utf-8-sig", errors="replace")
    ir = ws.load_stage("01_raw")
    try:
        result = propose_matches(ir, text, ref_format=ref_format)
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
        **result.summary,
        "next": "run `subhue view --with-ref` then `subhue patch --mode reconcile_resolve`",
    }


def impl_refine_timing(
    video: str | None,
    work_dir: str | None,
    lock_singing: bool | None = None,
    shots: bool = True,
) -> dict[str, Any]:
    ws = workspace_required(video, work_dir)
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
    shot_points: list[int] = []
    if shots and media.get("has_video") and not media.get("is_vfr"):
        try:
            shot_points = detect_shots(ws.manifest["video"]["path"], cfg)
        except SubhueError:
            shot_points = []
    intervals: list[tuple[int, int]] = []
    chunks_dir = ws.run_dir / "chunks"
    for wav_name in ("align_16k_vocals.wav", "align_16k_center.wav", "align_16k.wav"):
        candidate_wav = chunks_dir / wav_name
        if candidate_wav.is_file():
            intervals = detect_speech_intervals_auto(candidate_wav, cfg)
            break
    report = refine_timing(
        ir,
        speech_intervals=intervals,
        shots=shot_points,
        lock_singing=effective_lock_singing,
    )
    with ws.lock():
        ws.load_manifest()
        ws.write_stage("05_timed", ir)
        ws.manifest["frozen"] = True
        ws.save_manifest()
    return {
        "ok": True,
        "workspace": str(ws.run_dir),
        "base_stage": base_stage,
        "stage": "05_timed",
        "frozen": True,
        "shot_cuts": len(shot_points),
        **report,
        "next": "run `subhue view --compact` then `subhue patch --mode translate_only`",
    }


def impl_format_layout(
    video: str | None,
    work_dir: str | None,
    aspect: str | None = None,
    max_units: float | None = None,
) -> dict[str, Any]:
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
    report = format_layout(
        ir,
        aspect_profile=aspect,
        max_units=max_units,
        max_units_override=overrides if overrides else None,
    )
    with ws.lock():
        ws.load_manifest()
        ws.write_stage("07_formatted", ir)
    return {
        "ok": True,
        "workspace": str(ws.run_dir),
        "base_stage": base_stage,
        "stage": "07_formatted",
        **report,
        "next": "run `subhue lint`, then `subhue preview-frame` and `subhue burn` / `subhue mux`",
    }


def _find_or_extract_diarize_audio(ws: Workspace, media: dict[str, Any], cfg: dict[str, Any]) -> Path:
    return resolve_diarize_audio(
        ws.run_dir / "chunks",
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
    return {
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
