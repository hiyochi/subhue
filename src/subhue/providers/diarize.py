from __future__ import annotations

from pathlib import Path
from typing import Any

from ..core.runner import run_worker
from ..core.workers.diarize import assign_speaker_for_word, normalize_diarize_model
from ..media.ffmpeg import extract_audio
from ..schema.response import SubhueError
from .base import ProviderContext, ProviderOutput

DEFAULT_SPEAKER_PALETTE: tuple[str, ...] = (
    "#FFD166",  # warm amber yellow
    "#44DDFF",  # cyan
    "#FF6B9D",  # sakura pink
    "#8CE99A",  # mint green
    "#C792EA",  # soft violet
    "#FF9F43",  # orange
    "#74C0FC",  # sky blue
    "#F78FB3",  # rose
)

DIARIZE_AUDIO_CANDIDATES: tuple[str, ...] = (
    "analysis_16k_center.wav",
    "align_16k_center.wav",
    "analysis_16k.wav",
    "align_16k.wav",
    "analysis_16k_vocals.wav",
    "align_16k_vocals.wav",
)


def should_diarize(ctx: ProviderContext) -> bool:
    explicit = ctx.extra.get("diarize")
    if isinstance(explicit, bool):
        return explicit
    return bool(ctx.profile.get("diarize"))


def should_auto_color(ctx: ProviderContext) -> bool:
    explicit = ctx.extra.get("auto_color")
    if isinstance(explicit, bool):
        return explicit
    return bool(ctx.profile.get("auto_color"))


def requested_num_speakers(ctx: ProviderContext) -> int | None:
    raw = ctx.extra.get("num_speakers")
    if raw is None:
        raw = ctx.profile.get("num_speakers")
    if raw is None:
        return None
    val = int(raw)
    return val if val >= 1 else None


def requested_diarize_model(ctx: ProviderContext) -> str:
    raw = ctx.extra.get("diarize_model") or ctx.profile.get("diarize_model") or "cam++"
    return normalize_diarize_model(str(raw))


def requested_cluster_method(ctx: ProviderContext) -> str:
    raw = ctx.extra.get("cluster_method") or ctx.profile.get("cluster_method") or "ward"
    return str(raw).strip().lower()


def assign_default_speaker_colors(
    speakers: dict[str, Any],
    *,
    preserve_existing: bool = True,
    palette: tuple[str, ...] = DEFAULT_SPEAKER_PALETTE,
) -> dict[str, Any]:
    """Assign high-contrast default colors to speakers whose color is unset or pure white."""
    used: set[str] = set()
    if preserve_existing:
        for sp in speakers.values():
            if not isinstance(sp, dict):
                continue
            style = sp.get("style")
            raw_color = str(style.get("color") or "").strip().upper() if isinstance(style, dict) else ""
            if raw_color and raw_color != "#FFFFFF":
                used.add(raw_color)

    palette_idx = 0
    for sp in speakers.values():
        if not isinstance(sp, dict):
            continue
        style = dict(sp.get("style") or {}) if isinstance(sp.get("style"), dict) else {}
        raw_color = str(style.get("color") or "").strip().upper()
        if preserve_existing and raw_color and raw_color != "#FFFFFF":
            continue
        chosen: str | None = None
        for offset in range(len(palette)):
            cand = palette[(palette_idx + offset) % len(palette)]
            if cand.upper() not in used:
                chosen = cand
                palette_idx = (palette_idx + offset + 1) % len(palette)
                break
        if chosen is None:
            chosen = palette[palette_idx % len(palette)]
            palette_idx += 1
        used.add(chosen.upper())
        style["color"] = chosen
        sp["style"] = style
    return speakers


def _extract_raw_diarize_wav(
    chunks_dir: Path,
    media_path: Path,
    media: dict[str, Any],
    cfg: dict[str, Any],
) -> Path:
    out_wav = chunks_dir / "analysis_16k.wav"
    extract_audio(
        media_path,
        out_wav,
        cfg,
        sample_rate=16000,
        mono=True,
        audio_stream_index=media.get("audio_stream_index") or 0,
        offset_ms=int(media.get("audio_start_offset_ms") or 0),
        dynaudnorm=True,
    )
    return out_wav


def resolve_diarize_audio(
    chunks_dir: Path,
    media_path: Path,
    media: dict[str, Any],
    cfg: dict[str, Any],
    *,
    fallback: Path | None = None,
) -> Path:
    """Prefer unseparated/center 16 kHz audio over Demucs vocal stems for speaker diarization."""
    for name in DIARIZE_AUDIO_CANDIDATES[:4]:
        cand = chunks_dir / name
        if cand.is_file():
            return cand
    if media_path.is_file():
        try:
            return _extract_raw_diarize_wav(chunks_dir, media_path, media, cfg)
        except SubhueError:
            pass
    if fallback is not None and fallback.is_file():
        return fallback
    for name in DIARIZE_AUDIO_CANDIDATES[4:]:
        cand = chunks_dir / name
        if cand.is_file():
            return cand
    return _extract_raw_diarize_wav(chunks_dir, media_path, media, cfg)


def diarize_segments(
    audio_path: Path,
    segments: list[dict[str, int]],
    cfg: dict[str, Any],
    *,
    num_speakers: int | None = None,
    max_speakers: int = 12,
    similarity_threshold: float = 0.55,
    model: str = "cam++",
    cluster_method: str = "ward",
) -> dict[str, Any]:
    normalized = normalize_diarize_model(model)
    task = "diarize_nemotron" if normalized == "nemotron-3-diarization" else "diarize_campplus"
    payload: dict[str, Any] = {
        "audio_path": str(audio_path),
        "segments": segments,
        "model": normalized,
        "cluster_method": cluster_method,
        "max_speakers": max_speakers,
        "similarity_threshold": similarity_threshold,
    }
    if num_speakers is not None:
        payload["num_speakers"] = num_speakers
    return run_worker("local-asr", task, payload, cfg, timeout=3600)


def apply_diarization_to_output(
    output: ProviderOutput,
    diar_result: dict[str, Any],
    *,
    auto_color: bool = False,
) -> ProviderOutput:
    seg_speakers = diar_result.get("segment_speakers") or []
    turns = diar_result.get("turns") or []
    speakers: dict[str, Any] = {
        sid: (dict(sp) if isinstance(sp, dict) else {"name": str(sp), "style": {"color": "#FFFFFF"}})
        for sid, sp in (diar_result.get("speakers") or {}).items()
    }

    for idx, seg in enumerate(output.segments):
        if idx >= len(seg_speakers):
            continue
        spk_id = str(seg_speakers[idx].get("speaker_id") or "")
        if not spk_id:
            continue
        seg.speaker_ids = [spk_id]
        speakers.setdefault(spk_id, {"name": spk_id.replace("spk_", "Speaker "), "style": {"color": "#FFFFFF"}})
        for word in seg.words:
            ws = int(word.get("start_ms", seg.start_ms))
            we = int(word.get("end_ms", seg.end_ms))
            word["speaker_id"] = assign_speaker_for_word(ws, we, turns, spk_id)

    if auto_color:
        assign_default_speaker_colors(speakers, preserve_existing=True)

    output.speakers = speakers
    output.capabilities = {**output.capabilities, "has_diarization": True}
    diar_report: dict[str, Any] = {
        "engine": diar_result.get("engine", "campplus"),
        "model": diar_result.get("model", "cam++"),
        "cluster_method": diar_result.get("cluster_method", "spectral"),
        "speakers": len(speakers),
        "turns": len(turns),
    }
    if diar_result.get("overlapping_turns") is not None:
        diar_report["overlapping_turns"] = int(diar_result["overlapping_turns"])
    output.report = {
        **output.report,
        "diarization": diar_report,
    }
    return output


def diarize_provider_output(
    ctx: ProviderContext,
    audio_path: Path,
    output: ProviderOutput,
) -> ProviderOutput:
    if not output.segments or not should_diarize(ctx):
        return output
    diarize_audio = resolve_diarize_audio(
        ctx.workspace_dir / "chunks",
        ctx.media_path,
        ctx.media,
        ctx.cfg,
        fallback=audio_path,
    )
    seg_windows = [{"start_ms": s.start_ms, "end_ms": s.end_ms} for s in output.segments]
    diar_result = diarize_segments(
        diarize_audio,
        seg_windows,
        ctx.cfg,
        num_speakers=requested_num_speakers(ctx),
        max_speakers=int(ctx.profile.get("max_speakers") or 12),
        similarity_threshold=float(ctx.profile.get("diarize_threshold") or 0.55),
        model=requested_diarize_model(ctx),
        cluster_method=requested_cluster_method(ctx),
    )
    return apply_diarization_to_output(output, diar_result, auto_color=should_auto_color(ctx))
