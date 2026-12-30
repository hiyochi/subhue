from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import typer

from ..core.cache import atomic_media_output
from ..core.config import load_config, resolve_profile
from ..core.workspace import write_json_atomic
from ..export.fx_suggest import collect_review_items
from ..media.chunker import encode_audio_chunk_capped, encode_proxy_chunk_capped, make_keyframe_sheet
from ..media.vocal_sep import separate_vocals
from ..postprocess.linter import lint_ir
from ..schema.response import EXIT_USAGE, SubhueError
from .common import guarded, load_latest, parse_range_ms, project_dir, workspace_required
from .edit_cmd import _USER_REVIEW_CODES, _fmt_ms_tc
from .ir_builders import ensure_media, resolve_center_channel, resolve_vocal_sep_engine

_VALID_MODALITIES = {"audio", "audio+keyframes", "video"}
_REASON_PRIORITY = {
    "HALLUCINATION": 0,
    "REPEAT_LOOP": 0,
    "ALIGN_COLLAPSED": 1,
    "ALIGN_LONG_CUE": 1,
    "ALIGNMENT_STALE": 1,
    "overlapping_tracks": 2,
    "vocalization": 3,
    "long_cue": 4,
    "mc_verify": 5,
}


def _collect_flagged_segments(ir, *, codes_filter: set[str] | None = None) -> list[dict[str, Any]]:
    by_seg: dict[str, dict[str, Any]] = {}

    def _add(seg_id: str, reason: str, hint: str | None = None) -> None:
        if codes_filter is not None and reason.lower() not in codes_filter:
            return
        entry = by_seg.setdefault(seg_id, {"reasons": [], "hints": []})
        if reason not in entry["reasons"]:
            entry["reasons"].append(reason)
        if hint and hint not in entry["hints"]:
            entry["hints"].append(hint)

    lint = lint_ir(ir)
    for issue in lint.get("issues") or []:
        seg_id = issue.get("seg_id")
        code = str(issue.get("code") or "")
        if seg_id and code in _USER_REVIEW_CODES:
            _add(seg_id, code, str(issue.get("message") or ""))

    for item in collect_review_items(ir):
        seg_id = str(item.get("seg_id") or "")
        if seg_id:
            _add(seg_id, str(item.get("reason") or "review"), str(item.get("hint") or ""))

    for seg in ir.segments:
        if seg.ext.get("overlapping_tracks"):
            _add(seg.id, "overlapping_tracks", "verify simultaneous speaker assignment and track split")

    flagged: list[dict[str, Any]] = []
    for seg in ir.segments:
        meta = by_seg.get(seg.id)
        if not meta:
            continue
        priority = min(_REASON_PRIORITY.get(r, 9) for r in meta["reasons"])
        flagged.append(
            {
                "seg_id": seg.id,
                "start_ms": seg.start_ms,
                "end_ms": seg.end_ms,
                "text": seg.text,
                "speaker_ids": list(seg.speaker_ids),
                "track": seg.track,
                "kind": seg.kind,
                "reasons": meta["reasons"],
                "hints": meta["hints"],
                "priority": priority,
            }
        )
    return flagged


def _merge_clip_windows(
    flagged: list[dict[str, Any]],
    *,
    duration_ms: int,
    pad_ms: int,
    merge_gap_ms: int,
    max_duration_ms: int,
) -> list[dict[str, Any]]:
    ordered = sorted(flagged, key=lambda x: (int(x["start_ms"]), int(x["end_ms"])))
    windows: list[dict[str, Any]] = []
    for item in ordered:
        ws = max(0, int(item["start_ms"]) - pad_ms)
        we = int(item["end_ms"]) + pad_ms
        if duration_ms > 0:
            we = min(duration_ms, we)
        we = max(ws + 1, we)
        if windows:
            prev = windows[-1]
            merged_end = max(prev["end_ms"], we)
            if ws - prev["end_ms"] <= merge_gap_ms and merged_end - prev["start_ms"] <= max_duration_ms:
                prev["end_ms"] = merged_end
                prev["items"].append(item)
                prev["priority"] = min(prev["priority"], item["priority"])
                continue
        windows.append({"start_ms": ws, "end_ms": we, "items": [item], "priority": item["priority"]})
    return windows


def _fmt_file_tc(ms: int) -> str:
    total_s = max(0, ms // 1000)
    m, s = divmod(total_s, 60)
    return f"{m:02d}m{s:02d}s"


def _impl_review_clips(
    video: str | None = None,
    work_dir: str | None = None,
    modality: str = "audio",
    codes: str | None = None,
    pad_ms: int = 1500,
    merge_gap_ms: int = 2000,
    max_clips: int = 12,
    max_duration_ms: int = 25000,
    fps: float = 0.5,
    out_dir: str | None = None,
    vocal_sep: bool | None = None,
    vocal_sep_engine: str | None = None,
    vocal_sep_model: str | None = None,
    range_: str | None = None,
) -> dict[str, Any]:
    chosen_modality = modality.strip().lower()
    if chosen_modality not in _VALID_MODALITIES:
        raise SubhueError(
            "BAD_MODALITY",
            f"unsupported modality: {modality!r}",
            exit_code=EXIT_USAGE,
            details={"options": sorted(_VALID_MODALITIES)},
        )
    ws = workspace_required(video, work_dir)
    cfg = load_config(project_dir())
    stage, ir = load_latest(ws)
    media = ensure_media(ws, cfg)
    has_video = bool(media.get("has_video"))
    if chosen_modality in {"video", "audio+keyframes"} and not has_video:
        chosen_modality = "audio"
    duration_ms = int(media.get("duration_ms") or 0)
    if range_:
        req_start, req_end = parse_range_ms(range_)
        start_clamped = max(0, req_start)
        end_clamped = min(duration_ms, req_end) if duration_ms > 0 else req_end
        if end_clamped <= start_clamped:
            raise SubhueError(
                "BAD_RANGE",
                f"range {range_!r} is outside media duration ({duration_ms} ms)",
                exit_code=EXIT_USAGE,
            )
        overlap_items: list[dict[str, Any]] = [
            {
                "seg_id": seg.id,
                "start_ms": seg.start_ms,
                "end_ms": seg.end_ms,
                "text": seg.text,
                "speaker_ids": list(seg.speaker_ids),
                "track": seg.track,
                "kind": seg.kind,
                "reasons": ["manual_range"],
                "hints": [],
                "priority": 0,
            }
            for seg in ir.segments
            if seg.end_ms > start_clamped and seg.start_ms < end_clamped
        ]
        windows: list[dict[str, Any]] = [
            {"start_ms": start_clamped, "end_ms": end_clamped, "items": overlap_items, "priority": 0}
        ]
        total_candidates = 1
        truncated = False
    else:
        codes_filter = {c.strip().lower() for c in codes.split(",") if c.strip()} if codes else None
        flagged = _collect_flagged_segments(ir, codes_filter=codes_filter)
        windows = _merge_clip_windows(
            flagged,
            duration_ms=duration_ms,
            pad_ms=max(0, pad_ms),
            merge_gap_ms=max(0, merge_gap_ms),
            max_duration_ms=max(1000, max_duration_ms),
        )
        total_candidates = len(windows)
        truncated = total_candidates > max_clips
        if truncated:
            windows = sorted(
                sorted(windows, key=lambda w: (w["priority"], w["start_ms"]))[:max_clips],
                key=lambda w: w["start_ms"],
            )

    target_dir = Path(out_dir).expanduser() if out_dir else ws.run_dir / "review_clips"
    target_dir.mkdir(parents=True, exist_ok=True)
    video_path = Path(ws.manifest["video"]["path"])
    manifest_profile = str(ws.manifest.get("profile") or "auto")
    _profile_name, profile = resolve_profile(cfg, manifest_profile)
    use_center = resolve_center_channel(media, profile, None)

    existing_stem = ws.run_dir / "stems" / "vocals_stereo.wav"
    vocal_stem_path: Path | None = None
    if vocal_sep is True:
        sep_engine = resolve_vocal_sep_engine(cfg, profile, vocal_sep_engine)
        sep_model = vocal_sep_model or profile.get("vocal_sep_model") or cfg.get("defaults", {}).get("vocal_sep_model")
        stems_info = separate_vocals(
            ws.run_dir,
            video_path,
            cfg,
            offset_ms=int(media.get("audio_start_offset_ms") or 0),
            audio_stream_index=media.get("audio_stream_index"),
            engine=sep_engine,
            model_filename=str(sep_model) if sep_model else None,
        )
        vocal_stem_path = Path(stems_info["path"])
    elif vocal_sep is None and existing_stem.is_file() and existing_stem.stat().st_size > 0:
        vocal_stem_path = existing_stem

    audio_src = vocal_stem_path if vocal_stem_path is not None else video_path
    audio_offset_ms = 0 if vocal_stem_path is not None else int(media.get("audio_start_offset_ms") or 0)
    audio_stream_index = None if vocal_stem_path is not None else media.get("audio_stream_index")
    audio_center = False if vocal_stem_path is not None else use_center

    clips: list[dict[str, Any]] = []
    total_clip_ms = 0
    for idx, win in enumerate(windows, start=1):
        start_ms = int(win["start_ms"])
        end_ms = int(win["end_ms"])
        total_clip_ms += max(0, end_ms - start_ms)
        stem = f"clip_{idx:03d}_{_fmt_file_tc(start_ms)}"
        entry: dict[str, Any] = {
            "index": idx,
            "start_ms": start_ms,
            "end_ms": end_ms,
            "timecode": f"{_fmt_ms_tc(start_ms)}–{_fmt_ms_tc(end_ms)}",
            "duration_ms": max(0, end_ms - start_ms),
            "seg_ids": [it["seg_id"] for it in win["items"]],
            "reasons": sorted({r for it in win["items"] for r in it["reasons"]}),
            "segments": [
                {
                    "id": it["seg_id"],
                    "start_ms": it["start_ms"],
                    "end_ms": it["end_ms"],
                    "text": it["text"],
                    "speaker_ids": it["speaker_ids"],
                    "track": it["track"],
                    "reasons": it["reasons"],
                }
                for it in win["items"]
            ],
        }
        if chosen_modality == "video":
            clip_path = target_dir / f"{stem}.mp4"
            with atomic_media_output(clip_path) as staged:
                encode_proxy_chunk_capped(
                    video_path,
                    staged,
                    cfg,
                    start_ms=start_ms,
                    end_ms=end_ms,
                    max_chunk_mb=4.0,
                    fps=fps,
                    center=audio_center,
                    offset_ms=audio_offset_ms,
                    audio_stream_index=audio_stream_index,
                    audio_src=vocal_stem_path,
                )
            entry["media_path"] = str(clip_path)
        else:
            clip_path = target_dir / f"{stem}.m4a"
            with atomic_media_output(clip_path) as staged:
                encode_audio_chunk_capped(
                    audio_src,
                    staged,
                    cfg,
                    start_ms=start_ms,
                    end_ms=end_ms,
                    max_chunk_mb=2.0,
                    center=audio_center,
                    offset_ms=audio_offset_ms,
                    audio_stream_index=audio_stream_index,
                )
            entry["audio_path"] = str(clip_path)
            if chosen_modality == "audio+keyframes":
                sheet_path = target_dir / f"{stem}_keyframes.png"
                if range_:
                    frame_count = max(2, min(24, round((end_ms - start_ms) / 1000.0 * fps)))
                    kf_cols = 4 if frame_count > 4 else min(frame_count, 2)
                    kf_rows = math.ceil(frame_count / kf_cols)
                else:
                    kf_cols, kf_rows = 2, 1
                with atomic_media_output(sheet_path) as staged:
                    make_keyframe_sheet(
                        video_path,
                        staged,
                        cfg,
                        start_ms=start_ms,
                        end_ms=end_ms,
                        cols=kf_cols,
                        rows=kf_rows,
                    )
                entry["keyframes_path"] = str(sheet_path)
                entry["keyframe_grid"] = [kf_cols, kf_rows]
        clips.append(entry)

    ratio = round(total_clip_ms / duration_ms, 4) if duration_ms > 0 else 0.0
    manifest_payload: dict[str, Any] = {
        "stage": stage,
        "base_revision": ir.revision,
        "modality": chosen_modality,
        "vocal_stem_used": str(vocal_stem_path) if vocal_stem_path is not None else None,
        "total_candidates": total_candidates,
        "exported_clips": len(clips),
        "truncated": truncated,
        "total_clip_duration_ms": total_clip_ms,
        "source_duration_ms": duration_ms,
        "duration_ratio": ratio,
        "clips": clips,
    }
    if range_:
        manifest_payload["range"] = range_
    manifest_path = target_dir / "manifest.json"
    write_json_atomic(manifest_path, manifest_payload)
    return {
        "ok": True,
        "workspace": str(ws.run_dir),
        "output_dir": str(target_dir),
        "manifest_path": str(manifest_path),
        **manifest_payload,
        "next": (
            f"spot-check these clips with the host agent and apply fixes via "
            f'`subhue patch --file <patch.json>` ({{"mode": "proofread", "base_revision": {ir.revision}}})'
            if clips
            else "no flagged segments matched the filter"
        ),
    }


def review_clips_cmd(
    video: str | None = typer.Option(None, "--for"),
    work_dir: str | None = typer.Option(None, "-w"),
    modality: str = typer.Option("audio", "--modality", help="audio | audio+keyframes | video"),
    codes: str | None = typer.Option(
        None, "--codes", help="comma-separated lint codes or review reasons (e.g. mc_verify,ALIGN_COLLAPSED)"
    ),
    pad_ms: int = typer.Option(1500, "--pad-ms", min=0, help="context padding before/after each flagged segment"),
    merge_gap_ms: int = typer.Option(2000, "--merge-gap-ms", min=0, help="merge nearby flagged segments within gap"),
    max_clips: int = typer.Option(12, "--max-clips", min=1, help="maximum clips to export"),
    max_duration_ms: int = typer.Option(25000, "--max-duration-ms", min=1000, help="maximum merged clip length"),
    fps: float = typer.Option(0.5, "--fps", min=0.1, help="frame rate for --modality video"),
    out_dir: str | None = typer.Option(None, "--out-dir", help="custom output directory for review clips"),
    vocal_sep: bool | None = typer.Option(
        None, "--vocal-sep/--no-vocal-sep", help="reuse cached vocals stem (default) or separate vocals first"
    ),
    vocal_sep_engine: str | None = typer.Option(None, "--vocal-sep-engine", help="demucs | audio-separator"),
    vocal_sep_model: str | None = typer.Option(None, "--vocal-sep-model", help="model filename for audio-separator"),
    range_: str | None = typer.Option(None, "--range", help="explicit time range START-END (e.g. 00:19-00:27)"),
) -> None:
    return guarded(_impl_review_clips)(
        video,
        work_dir,
        modality,
        codes,
        pad_ms,
        merge_gap_ms,
        max_clips,
        max_duration_ms,
        fps,
        out_dir,
        vocal_sep,
        vocal_sep_engine,
        vocal_sep_model,
        range_,
    )


def register(app: typer.Typer) -> None:
    app.command("review-clips")(review_clips_cmd)
