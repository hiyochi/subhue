"""Lyrics-first alignment and unmatched vocal region scanning."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import typer

from ..align import run_alignment
from ..core.config import CLOUD_PROVIDERS, load_config
from ..core.workspace import Workspace
from ..providers.base import ProviderContext
from ..schema.response import EXIT_POLICY, SubhueError
from .align_cmd import _prepare_align_audio
from .common import guarded, project_dir, record_stage_metric, start_background
from .ir_builders import (
    build_ir_from_reference as _build_ir_from_reference,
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
from .pipeline_stages import (
    impl_refine_timing as _impl_refine_timing,
)
from .pipeline_stages import (
    workspace_for_transcribe as _workspace_for_transcribe,
)


def _distribute_segments_over_regions(
    segments: list[Any],
    regions: list[tuple[int, int]],
) -> None:
    """Assign coarse initial boundaries across active vocal regions weighted by grapheme length."""
    from ..schema.ir import grapheme_len

    if not segments or not regions:
        return
    total_active = sum(max(0, e - s) for s, e in regions)
    if total_active <= 0:
        return
    # Only distribute segments that lack explicit timestamps from LRC/SRT/etc.
    weights = [max(grapheme_len(str(s.text)), 1) for s in segments]
    total_w = sum(weights) or 1

    def _map_pos(pos: float) -> int:
        rem = max(0.0, pos)
        for idx, (rs, re_) in enumerate(regions):
            span = float(max(0, re_ - rs))
            if rem < span or idx == len(regions) - 1:
                return min(re_, round(rs + rem))
            rem -= span
        return regions[-1][1]

    cum = 0.0
    for idx, (seg, w) in enumerate(zip(segments, weights)):
        p_start = total_active * (cum / total_w)
        cum += w
        p_end = total_active if idx == len(segments) - 1 else total_active * (cum / total_w)
        s_ms = _map_pos(p_start)
        e_ms = _map_pos(p_end)
        seg.start_ms = max(0, s_ms)
        seg.end_ms = max(seg.start_ms + 1, e_ms)


def _resolve_scan_unmatched_provider(
    cfg: dict[str, Any],
    requested: str,
) -> str | None:
    """Resolve --scan-unmatched provider name; 'auto' picks the best ready local ASR backend."""
    raw = requested.strip().lower()
    if not raw or raw in {"none", "off", "false"}:
        return None
    if raw != "auto":
        return raw
    from ..core.config import LOCAL_PROVIDER_ENVS, _local_env_installed
    from ..core.local_select import local_provider_has_cached_model

    for cand in ("qwen3-asr", "faster-whisper", "funasr-nano", "cohere-asr", "funasr", "kanaria", "haas-ja"):
        if (
            cand in LOCAL_PROVIDER_ENVS
            and _local_env_installed(cfg, cand)
            and local_provider_has_cached_model(cfg, cand, {})
        ):
            return cand
    return None


def _scan_unmatched_vocal_regions(
    *,
    ws: Workspace,
    cfg: dict[str, Any],
    media: dict[str, Any],
    wav_path: Path,
    lyric_segments: list[Any],
    raw_regions: list[dict[str, Any]],
    requested_provider: str,
    language: str | None = None,
    pad_ms: int = 250,
    min_ms: int = 500,
) -> dict[str, Any]:
    """Slice unmatched vocal regions, optionally filter via Silero VAD, and run keyterm-free local ASR proposals."""
    from ..align.energy_qa import filter_regions_with_vad, is_likely_asr_hallucination, slice_wav_range
    from ..core.workspace import write_json_atomic
    from ..media.chunker import detect_speech_intervals_silero

    if requested_provider.strip().lower() in CLOUD_PROVIDERS and not bool(
        cfg.get("policies", {}).get("allow_cloud_upload", True)
    ):
        raise SubhueError(
            "CLOUD_UPLOAD_DISABLED",
            f"--scan-unmatched {requested_provider!r} requires cloud upload, which is disabled",
            exit_code=EXIT_POLICY,
            hint="use a local provider (e.g. qwen3-asr, faster-whisper) or enable policies.allow_cloud_upload",
        )

    chosen = _resolve_scan_unmatched_provider(cfg, requested_provider)
    if not chosen:
        return {
            "enabled": True,
            "provider": None,
            "vad_filter": "skipped",
            "regions_total": len(raw_regions),
            "regions_scanned": 0,
            "candidates": [],
            "dropped_hallucinations": [],
            "warnings": [
                "no ready local ASR backend found for `--scan-unmatched auto`; install/pull one or specify --scan-unmatched <provider>"
            ],
        }

    if chosen in CLOUD_PROVIDERS and not bool(cfg.get("policies", {}).get("allow_cloud_upload", True)):
        raise SubhueError(
            "CLOUD_UPLOAD_DISABLED",
            f"--scan-unmatched {chosen!r} requires cloud upload, which is disabled",
            exit_code=EXIT_POLICY,
        )

    eligible = [r for r in raw_regions if int(r.get("duration_ms") or 0) >= min_ms]
    if not eligible:
        return {
            "enabled": True,
            "provider": chosen,
            "vad_filter": "skipped",
            "regions_total": len(raw_regions),
            "regions_scanned": 0,
            "candidates": [],
            "dropped_hallucinations": [],
            "warnings": [],
        }

    silero_intervals = detect_speech_intervals_silero(wav_path, cfg)
    if silero_intervals:
        to_scan, vad_rejected = filter_regions_with_vad(
            eligible, silero_intervals, min_overlap_ms=min(200, min_ms // 2)
        )
        vad_mode = "silero"
    else:
        to_scan = [{**r, "vad_overlap_ms": None, "vad_passed": None} for r in eligible]
        vad_rejected = []
        vad_mode = "skipped_unavailable"

    clips_dir = ws.run_dir / "unmatched_clips"
    from .pipeline_cmd import _provider_for

    prov = _provider_for(chosen, cfg)
    candidates: list[dict[str, Any]] = []
    dropped: list[dict[str, Any]] = []
    warnings: list[str] = []

    for idx, reg in enumerate(to_scan, start=1):
        r_start = int(reg.get("start_ms") or 0)
        r_end = int(reg.get("end_ms") or 0)
        clip_wav = clips_dir / f"unmatched_{idx:02d}_{r_start}_{r_end}.wav"
        clip_start_ms, clip_end_ms = slice_wav_range(wav_path, clip_wav, r_start, r_end, pad_ms=pad_ms)
        clip_dur = max(1, clip_end_ms - clip_start_ms)
        ctx = ProviderContext(
            cfg=cfg,
            profile={"provider": chosen, "vocal_sep": False},
            workspace_dir=ws.run_dir,
            media_path=clip_wav,
            media={**media, "duration_ms": clip_dur, "audio_start_offset_ms": 0},
            profile_name="unmatched_scan",
            project_dir=ws.project_dir,
            # Explicitly omit keyterms to prevent lyrics prompt-echo hallucinations on short clips.
            extra={"language": language, "audio_path_override": str(clip_wav), "center_channel": False},
        )
        try:
            out = prov.transcribe(ctx)
        except Exception as exc:
            warnings.append(f"unmatched clip {r_start}-{r_end}ms scan failed ({type(exc).__name__}): {exc}")
            continue
        for seg in out.segments:
            txt = (seg.text or "").strip()
            s_ms = clip_start_ms + max(0, int(seg.start_ms))
            e_ms = min(clip_end_ms, clip_start_ms + max(0, int(seg.end_ms)))
            if e_ms <= s_ms:
                e_ms = min(clip_end_ms, s_ms + 200)
            if is_likely_asr_hallucination(txt):
                dropped.append(
                    {
                        "start_ms": s_ms,
                        "end_ms": e_ms,
                        "text": txt,
                        "clip_path": str(clip_wav),
                        "reason": "hallucination_or_noise_filter",
                    }
                )
                continue
            overlaps_lyric = any(
                min(e_ms, ls.end_ms) > max(s_ms, ls.start_ms)
                for ls in lyric_segments
                if getattr(ls, "text", "").strip()
            )
            candidates.append(
                {
                    "id": f"unm_{len(candidates) + 1:03d}",
                    "start_ms": s_ms,
                    "end_ms": e_ms,
                    "duration_ms": max(0, e_ms - s_ms),
                    "text": txt,
                    "provider": chosen,
                    "clip_path": str(clip_wav),
                    "vad_overlap_ms": reg.get("vad_overlap_ms"),
                    "suggested_kind": "speech",
                    "suggested_track": 1 if overlaps_lyric else 0,
                    "overlaps_lyrics": overlaps_lyric,
                }
            )

    out_path = ws.run_dir / "unmatched_candidates.json"
    scan_doc: dict[str, Any] = {
        "enabled": True,
        "provider": chosen,
        "keyterms_injected": 0,
        "vad_filter": vad_mode,
        "regions_total": len(raw_regions),
        "regions_eligible": len(eligible),
        "regions_vad_rejected": len(vad_rejected),
        "regions_scanned": len(to_scan),
        "candidates": candidates,
        "vad_rejected_regions": vad_rejected,
        "dropped_hallucinations": dropped,
        "output_path": str(out_path),
        "warnings": warnings,
    }
    write_json_atomic(out_path, scan_doc)
    return scan_doc


def _impl_align_lyrics(
    video: str | None,
    work_dir: str | None,
    ref: str,
    ref_format: str = "inline",
    language: str | None = None,
    aligner: str = "auto",
    vocal_sep: bool | None = None,
    vocal_sep_engine: str | None = None,
    vocal_sep_model: str | None = None,
    center_channel: bool | None = None,
    energy_snap: bool = True,
    energy_report: bool = False,
    detect_adlibs: bool = False,
    scan_unmatched: str | None = None,
    scan_pad_ms: int = 250,
    scan_min_ms: int = 500,
    cross_aligner: str | None = None,
    refine_timing: bool = False,
    degrade: bool = False,
    overwrite: bool = False,
    async_: bool = False,
) -> dict[str, Any]:
    """Lyrics-first alignment: use reference lyrics as the sole text source, skip silent intro/outro, and run energy QA."""
    from ..align.energy_qa import (
        analyze_energy_qa,
        compute_rms_envelope,
        find_active_vocal_regions,
        snap_segments_to_energy,
    )

    t0 = time.perf_counter()
    ws = _workspace_for_transcribe(video, work_dir)
    if async_:
        return start_background(
            [
                "align-lyrics",
                *(["--for", video] if video else []),
                *(["-w", work_dir] if work_dir else []),
                "--ref",
                ref,
                "--ref-format",
                ref_format,
                *(["--language", language] if language else []),
                "--aligner",
                aligner,
                *(["--vocal-sep"] if vocal_sep is True else (["--no-vocal-sep"] if vocal_sep is False else [])),
                *(["--vocal-sep-engine", vocal_sep_engine] if vocal_sep_engine else []),
                *(["--vocal-sep-model", vocal_sep_model] if vocal_sep_model else []),
                *(["--energy-snap"] if energy_snap else ["--no-energy-snap"]),
                *(["--energy-report"] if energy_report else []),
                *(["--detect-adlibs"] if detect_adlibs else []),
                *(["--scan-unmatched", scan_unmatched] if scan_unmatched else []),
                *(["--scan-pad-ms", str(scan_pad_ms)] if scan_unmatched else []),
                *(["--scan-min-ms", str(scan_min_ms)] if scan_unmatched else []),
                *(["--cross-aligner", cross_aligner] if cross_aligner else []),
                *(["--refine-timing"] if refine_timing else []),
                *(["--degrade"] if degrade else []),
                *(["--overwrite"] if overwrite else []),
            ],
            workspace=ws,
            description=f"align-lyrics {ws.manifest.get('video', {}).get('name')}",
        )

    cfg = load_config(project_dir())
    ref_path = Path(ref).expanduser()
    if not ref_path.is_file():
        raise SubhueError("REFERENCE_NOT_FOUND", f"reference file not found: {ref_path}")
    effective_overwrite = overwrite or bool(cfg.get("policies", {}).get("allow_overwrite", False))
    if ws.has_stage("04_aligned") and not effective_overwrite:
        raise SubhueError(
            "STAGE_EXISTS",
            "04_aligned already exists; pass `--overwrite` to replace it (a backup snapshot is saved)",
            details={"stage": "04_aligned"},
        )

    media = _ensure_media(ws, cfg)
    ir, ref_warnings = _build_ir_from_reference(ws, media, ref_path, language=language, ref_format=ref_format)

    # Reuse existing separated vocals stem when present; otherwise honor explicit flag or auto-separate for singing.
    cached_stem = ws.run_dir / "stems" / "vocals_stereo.wav"
    has_audio = bool(media.get("has_video") or media.get("audio_stream_index") is not None)
    want_vocal_sep = vocal_sep if vocal_sep is not None else (cached_stem.is_file() and cached_stem.stat().st_size > 0)
    use_center = _resolve_center_channel(media, {}, center_channel)
    sep_engine = _resolve_vocal_sep_engine(cfg, {}, vocal_sep_engine)
    sep_model = vocal_sep_model or cfg.get("defaults", {}).get("vocal_sep_model")

    prep: dict[str, Any] | None = None
    wav_path: Path | None = None
    intervals: list[tuple[int, int]] = []
    if has_audio:
        prep = _prepare_align_audio(
            ws,
            media,
            cfg,
            want_vocal_sep=bool(want_vocal_sep),
            center=use_center,
            vocal_sep_engine=sep_engine,
            vocal_sep_model=str(sep_model) if sep_model else None,
        )
        wav_path = prep["wav"]
        intervals = prep["intervals"]

    active_regions: list[tuple[int, int]] = []
    envelope: dict[str, Any] | None = None
    if wav_path is not None and wav_path.is_file():
        envelope = compute_rms_envelope(wav_path)
        active_regions = find_active_vocal_regions(envelope)
        # Distribute untimed reference lyrics strictly over active vocal regions so silent intro/outro are skipped.
        has_explicit_ts = False
        try:
            from ..align.color_markup import parse_reference

            parsed_ref = parse_reference(
                ref_path.read_text(encoding="utf-8-sig", errors="replace"), ref_format=ref_format
            )
            has_explicit_ts = any(e.get("start_ms") is not None for e in parsed_ref)
        except Exception:
            has_explicit_ts = False
        if not has_explicit_ts and active_regions:
            _distribute_segments_over_regions(ir.segments, active_regions)

    effective_aligner = aligner
    if effective_aligner == "auto":
        default_aligner = str(cfg.get("defaults", {}).get("aligner") or "auto")
        if default_aligner != "auto":
            effective_aligner = default_aligner
        else:
            effective_aligner = "qwen3"

    align_report = run_alignment(
        ir,
        cfg,
        aligner=effective_aligner,
        audio_path=wav_path,
        speech_intervals=intervals or active_regions or None,
        degrade=degrade,
    )

    snap_report: dict[str, Any] | None = None
    if energy_snap and envelope is not None:
        snap_report = snap_segments_to_energy(ir.segments, envelope)

    energy_qa: dict[str, Any] | None = None
    unmatched_scan: dict[str, Any] | None = None
    cross_check_report: dict[str, Any] | None = None
    cross_segments: list[Any] | None = None
    if cross_aligner and wav_path is not None and wav_path.is_file():
        cross_name = cross_aligner.strip().lower()
        primary_name = str(align_report.get("aligner") or effective_aligner).strip().lower()
        if cross_name and cross_name != primary_name:
            try:
                cross_ir = ir.model_copy(deep=True)
                cross_res = run_alignment(
                    cross_ir,
                    cfg,
                    aligner=cross_name,
                    audio_path=wav_path,
                    speech_intervals=intervals or active_regions or None,
                    degrade=False,
                )
                cross_segments = cross_ir.segments
                cross_check_report = {
                    "aligner": cross_res.get("aligner") or cross_name,
                    "aligned": cross_res.get("aligned"),
                    "interpolated": cross_res.get("interpolated"),
                }
            except Exception as exc:
                cross_check_report = {"aligner": cross_name, "error": f"{type(exc).__name__}: {exc}"}
    if wav_path is not None and wav_path.is_file():
        energy_qa = analyze_energy_qa(
            ir.segments,
            wav_path,
            reference_segments=cross_segments,
            include_timeline=energy_report,
        )
        if cross_check_report is not None:
            cross_check_report["disagreement_count"] = int(
                (energy_qa.get("issue_counts") or {}).get("aligner_disagreement") or 0
            )
        if scan_unmatched:
            unmatched_scan = _scan_unmatched_vocal_regions(
                ws=ws,
                cfg=cfg,
                media=media,
                wav_path=wav_path,
                lyric_segments=ir.segments,
                raw_regions=list(energy_qa.get("unmatched_vocal_regions") or []),
                requested_provider=scan_unmatched,
                language=language,
                pad_ms=scan_pad_ms,
                min_ms=scan_min_ms,
            )

    backup_path: str | None = None
    with ws.lock():
        ws.load_manifest()
        if ws.has_stage("04_aligned"):
            backup_path = ws.backup_stage("04_aligned", "align_lyrics_overwrite")
        ws.write_stage("01_raw", ir)
        ws.write_stage("04_aligned", ir)
        ws.manifest["provider"] = "reference"
        ws.manifest["align_mode"] = "lyrics_first"
        ws.manifest["aligner"] = str(align_report.get("aligner") or effective_aligner)
        ws.manifest["reference_file"] = str(ref_path)
        ws.manifest["ref_format"] = ref_format
        ws.manifest["transcribe_report"] = {
            "skipped": True,
            "mode": "lyrics_first",
            "reference_file": str(ref_path),
            "ref_format": ref_format,
            "active_regions": len(active_regions),
        }
        if unmatched_scan and unmatched_scan.get("output_path"):
            ws.manifest["unmatched_candidates_path"] = unmatched_scan["output_path"]
        ws.save_manifest()

    warnings = list(ref_warnings) + list(align_report.get("warnings") or [])
    if unmatched_scan:
        warnings.extend(unmatched_scan.get("warnings") or [])
        n_cands = len(unmatched_scan.get("candidates") or [])
        if n_cands > 0:
            warnings.append(
                f"{n_cands} unmatched speech/ad-lib candidate(s) found and saved to "
                f"{unmatched_scan.get('output_path')} (NOT auto-inserted into 04_aligned); "
                "review and add confirmed lines via `proofread` patch"
            )
    if energy_qa:
        for iss in energy_qa.get("issues") or []:
            if iss.get("code") in {
                "ZERO_DURATION_WORD",
                "COMPRESSED_SEGMENT",
                "TAIL_TRUNCATED",
                "START_IN_SILENCE",
                "ALIGNER_DISAGREEMENT",
            }:
                warnings.append(f"[{iss['code']}] {iss['message']}")
        if detect_adlibs and energy_qa.get("unmatched_vocal_regions"):
            n_unm = len(energy_qa["unmatched_vocal_regions"])
            warnings.append(
                f"{n_unm} unmatched vocal energy region(s) detected outside reference lyrics; "
                "inspect `unmatched_vocal_regions` for possible ad-libs or backing vocals"
            )

    record_stage_metric(
        ws,
        "align-lyrics",
        duration_ms=round((time.perf_counter() - t0) * 1000),
        media_duration_ms=int(media.get("duration_ms") or 0) or None,
        extra={"aligner": str(align_report.get("aligner") or effective_aligner), "mode": "lyrics_first"},
    )
    payload: dict[str, Any] = {
        "ok": True,
        "mode": "lyrics_first",
        "workspace": str(ws.run_dir),
        "stage": "04_aligned",
        "reference_file": str(ref_path),
        "ref_format": ref_format,
        "segments": len(ir.segments),
        "aligner": align_report.get("aligner") or effective_aligner,
        "aligned": align_report.get("aligned"),
        "interpolated": align_report.get("interpolated"),
        "reused_vocals_stem": bool(want_vocal_sep and cached_stem.is_file()),
        "active_vocal_regions": [[s, e] for s, e in active_regions],
        "skipped_intro_ms": energy_qa.get("leading_silence_ms") if energy_qa else 0,
        "skipped_outro_ms": energy_qa.get("trailing_silence_ms") if energy_qa else 0,
        **({"energy_snap": snap_report} if snap_report is not None else {}),
        **({"energy_qa": energy_qa} if energy_qa is not None else {}),
        **({"cross_aligner": cross_check_report} if cross_check_report is not None else {}),
        **({"unmatched_scan": unmatched_scan} if unmatched_scan is not None else {}),
        **({"backup": backup_path} if backup_path else {}),
        "next": "review `energy_qa` warnings, then run `subhue refine-timing` or export timing with `subhue export --format json`",
    }
    if warnings:
        payload["warnings"] = warnings
    if refine_timing:
        refine_res = _impl_refine_timing(video, str(ws.run_dir))
        payload["refine_timing"] = refine_res
        payload["next"] = refine_res["next"]
    return payload


def align_lyrics_cmd(
    video: str | None = typer.Option(None, "--for", help="source video or audio file"),
    work_dir: str | None = typer.Option(None, "-w", help="explicit workspace run directory"),
    ref: str = typer.Option(..., "--ref", help="official/complete lyrics file (sole text source)"),
    ref_format: str = typer.Option("inline", "--ref-format", help="inline | interleaved | monolingual"),
    language: str | None = typer.Option(None, "--language", help="lyrics language code (e.g. ja, zh, en)"),
    aligner: str = typer.Option("auto", "--aligner", help="auto | qwen3 | ctc | cohere | sofa"),
    vocal_sep: bool | None = typer.Option(None, "--vocal-sep/--no-vocal-sep", help="auto-reuses existing vocals stem"),
    vocal_sep_engine: str | None = typer.Option(None, "--vocal-sep-engine", help="demucs | audio-separator"),
    vocal_sep_model: str | None = typer.Option(None, "--vocal-sep-model", help="model filename for audio-separator"),
    center_channel: bool | None = typer.Option(None, "--center-channel/--no-center-channel"),
    energy_snap: bool = typer.Option(
        True, "--energy-snap/--no-energy-snap", help="snap silent starts & truncated tails using RMS envelope"
    ),
    energy_report: bool = typer.Option(False, "--energy-report", help="include ASCII RMS timeline report"),
    detect_adlibs: bool = typer.Option(
        False, "--detect-adlibs", help="highlight active vocal regions outside reference lyrics"
    ),
    scan_unmatched: str | None = typer.Option(
        None,
        "--scan-unmatched",
        help="slice unmatched vocal regions, filter via Silero VAD, and propose ad-libs with keyterm-free ASR (auto | qwen3-asr | faster-whisper | ...)",
    ),
    scan_pad_ms: int = typer.Option(250, "--scan-pad-ms", min=0, help="padding added around each unmatched clip (ms)"),
    scan_min_ms: int = typer.Option(
        500, "--scan-min-ms", min=100, help="minimum unmatched region duration to scan (ms)"
    ),
    cross_aligner: str | None = typer.Option(
        None,
        "--cross-aligner",
        help="optional alternate aligner (e.g. ctc, cohere, qwen3) to flag >300ms boundary disagreements",
    ),
    refine_timing: bool = typer.Option(False, "--refine-timing", help="chain `refine-timing` after alignment"),
    degrade: bool = typer.Option(False, "--degrade", help="fall back to VAD interpolation if aligner env is missing"),
    overwrite: bool = typer.Option(False, "--overwrite", help="replace existing 04_aligned (with backup)"),
    async_: bool = typer.Option(False, "--async", help="run in background"),
) -> None:
    return guarded(_impl_align_lyrics)(
        video,
        work_dir,
        ref,
        ref_format,
        language,
        aligner,
        vocal_sep,
        vocal_sep_engine,
        vocal_sep_model,
        center_channel,
        energy_snap,
        energy_report,
        detect_adlibs,
        scan_unmatched,
        scan_pad_ms,
        scan_min_ms,
        cross_aligner,
        refine_timing,
        degrade,
        overwrite,
        async_,
    )


def register(app: typer.Typer) -> None:
    app.command("align-lyrics")(align_lyrics_cmd)
