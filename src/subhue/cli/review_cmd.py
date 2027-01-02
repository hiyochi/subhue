from __future__ import annotations

import difflib
import math
import re
import tempfile
from pathlib import Path
from typing import Any

import typer

from ..core.cache import atomic_media_output
from ..core.config import load_config, resolve_profile
from ..core.workspace import write_json_atomic
from ..export.fx_suggest import collect_review_items
from ..media.chunker import encode_audio_chunk_capped, encode_proxy_chunk_capped, make_keyframe_sheet
from ..media.ffmpeg import run_binary
from ..media.vocal_sep import separate_vocals
from ..postprocess.linter import lint_ir
from ..providers.base import ProviderContext
from ..providers.registry import canonical_provider_name
from ..schema.response import EXIT_USAGE, SubhueError
from .common import guarded, load_latest, parse_range_ms, project_dir, workspace_required
from .edit_cmd import _USER_REVIEW_CODES, _fmt_ms_tc
from .ir_builders import ensure_media, resolve_center_channel, resolve_vocal_sep_engine

_VALID_MODALITIES = {"audio", "keyframes", "audio+keyframes", "video"}
_DIFF_TOKEN_RE = re.compile(r"[A-Za-z0-9]+(?:'[A-Za-z0-9]+)?|[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7af]")
_REASON_PRIORITY = {
    "HALLUCINATION": 0,
    "REPEAT_LOOP": 0,
    "ALIGN_COLLAPSED": 1,
    "ALIGN_LONG_CUE": 1,
    "ALIGNMENT_STALE": 1,
    "LOW_CONFIDENCE": 1,
    "overlapping_tracks": 2,
    "proper_noun_check": 3,
    "vocalization": 3,
    "long_cue": 4,
    "mc_verify": 5,
}


def _tokenize_for_diff(text: str) -> list[tuple[str, str]]:
    tokens: list[tuple[str, str]] = []
    for raw in _DIFF_TOKEN_RE.findall(text or ""):
        norm = raw.lower().replace("’", "'")
        tokens.append((raw, norm))
    return tokens


def diff_transcripts(original: str, alternative: str) -> dict[str, Any]:
    """Compare original IR text against a second ASR pass, separating spelling/proper-noun variants."""
    from .compare_helpers import _is_proper_noun_variant

    orig_toks = _tokenize_for_diff(original)
    alt_toks = _tokenize_for_diff(alternative)
    orig_norm = [t[1] for t in orig_toks]
    alt_norm = [t[1] for t in alt_toks]
    if not orig_norm and not alt_norm:
        return {"similarity": 1.0, "disagreements": [], "proper_noun_variants": []}
    matcher = difflib.SequenceMatcher(a=orig_norm, b=alt_norm, autojunk=False)
    disagreements: list[dict[str, str]] = []
    proper_noun_variants: list[dict[str, str]] = []
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            continue
        orig_slice = " ".join(t[0] for t in orig_toks[i1:i2]).strip()
        alt_slice = " ".join(t[0] for t in alt_toks[j1:j2]).strip()
        item = {"type": tag, "original": orig_slice, "alternative": alt_slice}
        if tag == "replace" and _is_proper_noun_variant(orig_slice, alt_slice):
            proper_noun_variants.append(item)
        else:
            disagreements.append(item)
    return {
        "similarity": round(matcher.ratio(), 3),
        "disagreements": disagreements,
        "proper_noun_variants": proper_noun_variants,
    }


def _run_clip_cross_check(
    clip_media_path: Path,
    orig_text: str,
    *,
    provider_name: str,
    model_override: str | None,
    language: str | None,
    cfg: dict[str, Any],
    base_profile: dict[str, Any],
    profile_name: str,
    project_root: Path,
    duration_ms: int,
) -> dict[str, Any]:
    from .pipeline_cmd import _provider_for

    canonical = canonical_provider_name(provider_name)
    provider = _provider_for(canonical, cfg)
    profile = dict(base_profile)
    profile["vocal_sep"] = False
    if model_override:
        profile["model"] = model_override
    with tempfile.TemporaryDirectory(prefix="subhue_cc_") as tmp_str:
        tmp_dir = Path(tmp_str)
        wav_path = tmp_dir / "clip_16k.wav"
        run_binary(
            cfg,
            "ffmpeg",
            [
                "-y",
                "-v",
                "error",
                "-i",
                str(clip_media_path),
                "-vn",
                "-ac",
                "1",
                "-ar",
                "16000",
                "-c:a",
                "pcm_s16le",
                str(wav_path),
            ],
        )
        ctx = ProviderContext(
            workspace_dir=tmp_dir,
            project_dir=project_root,
            media_path=wav_path,
            media={
                "has_video": False,
                "duration_ms": duration_ms,
                "audio_start_offset_ms": 0,
                "audio_stream_index": 0,
            },
            cfg=cfg,
            profile_name=profile_name,
            profile=profile,
            extra={
                "language": language,
                "audio_path_override": str(wav_path),
            },
        )
        output = provider.transcribe(ctx)
    alt_text = " ".join(s.text.strip() for s in output.segments if s.text and s.text.strip()).strip()
    diff = diff_transcripts(orig_text, alt_text)
    orig_wc = len(orig_text.split())
    alt_wc = len(alt_text.split())
    possible_drop = bool(orig_wc >= 4 and diff["similarity"] < 0.45 and (alt_wc == 0 or alt_wc * 2 < orig_wc))
    cc_payload: dict[str, Any] = {
        "provider": output.provider or canonical,
        "model": output.model or model_override,
        "text": alt_text,
        "similarity": diff["similarity"],
        "disagreements": diff["disagreements"],
    }
    if diff.get("proper_noun_variants"):
        cc_payload["proper_noun_variants"] = diff["proper_noun_variants"]
    if possible_drop:
        cc_payload["possible_drop"] = True
        cc_payload["hint"] = (
            "alternative ASR returned much less text; likely missed singing/quiet speech rather than hallucination"
        )
    return cc_payload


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
    cross_check: str | None = None,
    cross_check_model: str | None = None,
    non_primary_script: bool = False,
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
    elif chosen_modality == "keyframes" and not has_video:
        raise SubhueError(
            "NO_VIDEO_STREAM",
            "cannot export --modality keyframes for an audio-only media file",
            exit_code=EXIT_USAGE,
        )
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
        if non_primary_script:
            from ..export.fx_suggest import _detect_script_lang

            primary_lang = str(ir.source.primary_language or "und").strip().lower().split("-")[0]
            flagged = []
            for seg in ir.segments:
                if not seg.text.strip():
                    continue
                seg_lang = _detect_script_lang([seg.text], seg.language or primary_lang)
                if primary_lang and primary_lang not in {"und", "auto", "mul"} and seg_lang != primary_lang:
                    flagged.append(
                        {
                            "seg_id": seg.id,
                            "start_ms": seg.start_ms,
                            "end_ms": seg.end_ms,
                            "text": seg.text,
                            "speaker_ids": list(seg.speaker_ids),
                            "track": seg.track,
                            "kind": seg.kind,
                            "reasons": [f"non_primary_script:{seg_lang}"],
                            "hints": [f"verify embedded {seg_lang!r} clip against audio"],
                            "priority": 1,
                        }
                    )
        else:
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

    start_idx = 1
    if range_:
        existing_nums: list[int] = []
        for existing_file in target_dir.glob("clip_*"):
            m_clip = re.match(r"clip_(\d+)_", existing_file.name)
            if m_clip:
                existing_nums.append(int(m_clip.group(1)))
        if existing_nums:
            start_idx = max(existing_nums) + 1

    clips: list[dict[str, Any]] = []
    total_clip_ms = 0
    for idx, win in enumerate(windows, start=start_idx):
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
            if chosen_modality in {"audio", "audio+keyframes"}:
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
            if chosen_modality in {"keyframes", "audio+keyframes"}:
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

    cross_check_summary: dict[str, Any] | None = None
    if cross_check and clips:
        raw_providers = [p.strip() for p in cross_check.split(",") if p.strip()]
        cc_providers = [canonical_provider_name(p) for p in raw_providers]
        raw_models = [m.strip() or None for m in cross_check_model.split(",")] if cross_check_model else []
        cc_models: list[str | None] = [
            raw_models[i]
            if i < len(raw_models)
            else (raw_models[0] if len(raw_models) == 1 and len(cc_providers) == 1 else None)
            for i in range(len(cc_providers))
        ]
        per_provider_stats: list[dict[str, Any]] = []
        clips_with_diff_any = 0
        total_diffs_all = 0
        for p_idx, (cc_provider, cc_model) in enumerate(zip(cc_providers, cc_models, strict=True)):
            p_clips_diff = 0
            p_total_diffs = 0
            p_total_variants = 0
            resolved_model: str | None = cc_model
            for entry in clips:
                clip_media_raw = entry.get("audio_path") or entry.get("media_path")
                if not clip_media_raw:
                    tmp_m4a = target_dir / f"clip_{entry['index']:03d}_{_fmt_file_tc(int(entry['start_ms']))}.m4a"
                    with atomic_media_output(tmp_m4a) as staged:
                        encode_audio_chunk_capped(
                            audio_src,
                            staged,
                            cfg,
                            start_ms=int(entry["start_ms"]),
                            end_ms=int(entry["end_ms"]),
                            max_chunk_mb=2.0,
                            center=audio_center,
                            offset_ms=audio_offset_ms,
                            audio_stream_index=audio_stream_index,
                        )
                    entry["audio_path"] = str(tmp_m4a)
                    clip_media_raw = str(tmp_m4a)
                clip_media = Path(clip_media_raw)
                orig_text = " ".join(s["text"].strip() for s in entry["segments"] if s.get("text"))
                cc_result = _run_clip_cross_check(
                    clip_media,
                    orig_text,
                    provider_name=cc_provider,
                    model_override=cc_model,
                    language=ir.source.primary_language,
                    cfg=cfg,
                    base_profile=profile,
                    profile_name=_profile_name,
                    project_root=ws.project_dir,
                    duration_ms=int(entry["duration_ms"]),
                )
                if p_idx == 0:
                    entry["cross_check"] = cc_result
                if len(cc_providers) > 1:
                    entry.setdefault("cross_checks", []).append(cc_result)
                if cc_result.get("model"):
                    resolved_model = str(cc_result["model"])
                n_diff = len(cc_result["disagreements"])
                if n_diff > 0:
                    p_clips_diff += 1
                    p_total_diffs += n_diff
                p_total_variants += len(cc_result.get("proper_noun_variants") or [])
            p_stat: dict[str, Any] = {
                "provider": cc_provider,
                "model": resolved_model,
                "clips_checked": len(clips),
                "clips_with_disagreements": p_clips_diff,
                "total_disagreements": p_total_diffs,
            }
            if p_total_variants > 0:
                p_stat["total_proper_noun_variants"] = p_total_variants
            per_provider_stats.append(p_stat)
            total_diffs_all += p_total_diffs
        if len(cc_providers) == 1:
            cross_check_summary = per_provider_stats[0]
        else:
            clips_with_diff_any = sum(
                1
                for entry in clips
                if any(len(cc.get("disagreements") or []) > 0 for cc in entry.get("cross_checks") or [])
            )
            cross_check_summary = {
                "providers": cc_providers,
                "clips_checked": len(clips),
                "clips_with_disagreements": clips_with_diff_any,
                "total_disagreements": total_diffs_all,
                "by_provider": per_provider_stats,
            }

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
    if cross_check_summary is not None:
        manifest_payload["cross_check"] = cross_check_summary
    if range_:
        manifest_payload["range"] = range_
    manifest_path = target_dir / "manifest.json"
    if range_ and manifest_path.is_file():
        from ..core.workspace import read_json

        try:
            prev_manifest = read_json(manifest_path)
            if isinstance(prev_manifest, dict):
                history = list(prev_manifest.get("history") or [])
                if prev_manifest.get("clips"):
                    history.append(
                        {
                            "range": prev_manifest.get("range"),
                            "base_revision": prev_manifest.get("base_revision"),
                            "clips": [
                                {
                                    "index": c.get("index"),
                                    "timecode": c.get("timecode"),
                                    "seg_ids": c.get("seg_ids"),
                                    "audio_path": c.get("audio_path") or c.get("media_path"),
                                }
                                for c in prev_manifest.get("clips") or []
                                if isinstance(c, dict)
                            ],
                        }
                    )
                if history:
                    manifest_payload["history"] = history[-50:]
        except Exception:
            pass
    write_json_atomic(manifest_path, manifest_payload)
    next_msg = "no flagged segments matched the filter"
    if clips:
        if cross_check_summary is not None:
            next_msg = (
                f"cross-check found {cross_check_summary['total_disagreements']} disagreement(s) across "
                f"{cross_check_summary['clips_with_disagreements']}/{cross_check_summary['clips_checked']} clip(s); "
                f'review audio/keyframes and apply confirmed fixes via `subhue patch --file <patch.json>` ({{"mode": "proofread", "base_revision": {ir.revision}}})'
            )
        else:
            next_msg = (
                f"spot-check these clips with the host agent and apply fixes via "
                f'`subhue patch --file <patch.json>` ({{"mode": "proofread", "base_revision": {ir.revision}}})'
            )
    return {
        "ok": True,
        "workspace": str(ws.run_dir),
        "output_dir": str(target_dir),
        "manifest_path": str(manifest_path),
        **manifest_payload,
        "next": next_msg,
    }


def review_clips_cmd(
    video: str | None = typer.Option(None, "--for"),
    work_dir: str | None = typer.Option(None, "-w"),
    modality: str = typer.Option("audio", "--modality", help="audio | keyframes | audio+keyframes | video"),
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
    cross_check: str | None = typer.Option(
        None,
        "--cross-check",
        help="re-transcribe exported clips with one or more comma-separated ASR providers (e.g. cohere-asr,faster-whisper) and report word diffs",
    ),
    cross_check_model: str | None = typer.Option(
        None, "--cross-check-model", help="optional model override for --cross-check provider"
    ),
    non_primary_script: bool = typer.Option(
        False,
        "--non-primary-script",
        help="export review clips for segments written in a different script than primary_language (e.g. Japanese clips in an English video)",
    ),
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
        cross_check,
        cross_check_model,
        non_primary_script,
    )


def register(app: typer.Typer) -> None:
    app.command("review-clips")(review_clips_cmd)
