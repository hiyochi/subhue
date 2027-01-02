from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any

from ..core.runner import run_worker
from ..core.workers.diarize import assign_speaker_for_word, normalize_diarize_model
from ..media.ffmpeg import extract_audio
from ..schema.response import SubhueError
from .base import ProviderContext, ProviderOutput

_LOCAL_CHUNK_SPK_RE = re.compile(r"^c\d+_spk_\d+$")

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
    from ..core.cache import atomic_media_output, path_lock

    out_wav = chunks_dir / "analysis_16k.wav"
    with path_lock(out_wav, timeout=1800), atomic_media_output(out_wav) as staged:
        extract_audio(
            media_path,
            staged,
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
    search_dirs = [chunks_dir]
    if chunks_dir.name == "media" and chunks_dir.parent.name == "chunks":
        search_dirs.append(chunks_dir.parent)
    for name in DIARIZE_AUDIO_CANDIDATES[:4]:
        for base in search_dirs:
            cand = base / name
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
        for base in search_dirs:
            cand = base / name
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
    from ..core.cache import media_chunks_dir

    diarize_audio = resolve_diarize_audio(
        media_chunks_dir(ctx.workspace_dir),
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


def _l2_normalize_vec(vec: list[float]) -> list[float]:
    norm = math.sqrt(sum(v * v for v in vec))
    if norm <= 1e-12:
        return [0.0 for _ in vec]
    return [v / norm for v in vec]


def _cosine_similarity(a: list[float], b: list[float]) -> float:
    if len(a) != len(b) or not a:
        return 0.0
    return sum(x * y for x, y in zip(a, b))


def compute_speaker_centroids(embeddings_by_speaker: dict[str, list[list[float]]]) -> dict[str, list[float]]:
    """Compute L2-normalized centroid vectors for each speaker."""
    centroids: dict[str, list[float]] = {}
    for spk_id, vecs in embeddings_by_speaker.items():
        valid = [_l2_normalize_vec(v) for v in vecs if v]
        if not valid:
            continue
        dim = len(valid[0])
        acc = [0.0] * dim
        count = 0
        for v in valid:
            if len(v) != dim:
                continue
            for i in range(dim):
                acc[i] += v[i]
            count += 1
        if count > 0:
            centroids[spk_id] = _l2_normalize_vec(acc)
    return centroids


def relink_speakers_by_voiceprint(
    target_embeddings: dict[str, list[list[float]]],
    reference_centroids: dict[str, list[float]],
    *,
    threshold: float = 0.65,
    top_k: int = 3,
    one_to_one: bool = False,
) -> dict[str, dict[str, Any]]:
    """Match target speaker IDs to reference centroids using cosine similarity."""
    target_centroids = compute_speaker_centroids(target_embeddings)
    ref_norm = {k: _l2_normalize_vec(v) for k, v in reference_centroids.items() if v}
    if not target_centroids or not ref_norm:
        return {}

    scored_by_target: dict[str, list[tuple[str, float]]] = {}
    for t_spk, t_vec in target_centroids.items():
        ranked = sorted(
            ((r_spk, _cosine_similarity(t_vec, r_vec)) for r_spk, r_vec in ref_norm.items()),
            key=lambda pair: pair[1],
            reverse=True,
        )
        scored_by_target[t_spk] = ranked

    assigned_refs: set[str] = set()
    order = sorted(
        scored_by_target,
        key=lambda t: scored_by_target[t][0][1] if scored_by_target[t] else -2.0,
        reverse=True,
    )
    matches: dict[str, dict[str, Any]] = {}
    for t_spk in order:
        ranked = scored_by_target[t_spk]
        candidates = [{"speaker_id": r_spk, "similarity": round(sim, 4)} for r_spk, sim in ranked[:top_k]]
        chosen_id: str | None = None
        chosen_sim = ranked[0][1] if ranked else 0.0
        for r_spk, sim in ranked:
            if one_to_one and r_spk in assigned_refs:
                continue
            if sim >= threshold:
                chosen_id = r_spk
                chosen_sim = sim
                if one_to_one:
                    assigned_refs.add(r_spk)
                break
        matches[t_spk] = {
            "matched_speaker_id": chosen_id,
            "similarity": round(chosen_sim, 4),
            "auto_linked": chosen_id is not None,
            "candidates": candidates,
        }
    return matches


def assign_unlabeled_segments_by_voiceprint(
    segment_embeddings: dict[int, list[float]],
    reference_centroids: dict[str, list[float]],
    *,
    threshold: float = 0.60,
) -> dict[int, dict[str, Any]]:
    """Assign speaker IDs to unlabeled segments via cosine similarity against reference centroids."""
    ref_norm = {k: _l2_normalize_vec(v) for k, v in reference_centroids.items() if v}
    if not segment_embeddings or not ref_norm:
        return {}
    assignments: dict[int, dict[str, Any]] = {}
    for idx, vec in segment_embeddings.items():
        if not vec:
            continue
        v_norm = _l2_normalize_vec(vec)
        best_spk, best_sim = max(
            ((r_spk, _cosine_similarity(v_norm, r_vec)) for r_spk, r_vec in ref_norm.items()),
            key=lambda pair: pair[1],
        )
        assignments[idx] = {
            "speaker_id": best_spk if best_sim >= threshold else None,
            "best_candidate": best_spk,
            "similarity": round(best_sim, 4),
            "auto_linked": best_sim >= threshold,
        }
    return assignments


def _is_local_chunk_speaker(speaker_id: str) -> bool:
    return bool(_LOCAL_CHUNK_SPK_RE.match(speaker_id.strip()))


def relink_chunk_speakers(
    segments: list[Any],
    speakers: dict[str, Any],
    audio_path: Path,
    cfg: dict[str, Any],
    *,
    model: str = "wespeaker-resnet293",
    speaker_threshold: float = 0.65,
    segment_threshold: float = 0.60,
    min_duration_ms: int = 400,
    apply: bool = True,
) -> dict[str, Any]:
    """Relink local chunk speaker IDs (cN_spk_M) and unlabeled segments back to canonical speakers.

    Uses WeSpeaker (default) ONNX embeddings in the `local-asr` environment.
    Returns a structured report and skips cleanly when the env/model is unavailable.
    """
    ref_indices: list[tuple[int, str]] = []
    local_indices: list[tuple[int, str]] = []
    unlabeled_indices: list[int] = []
    for idx, seg in enumerate(segments):
        s_ms = int(seg.start_ms)
        e_ms = int(seg.end_ms)
        if e_ms - s_ms < min_duration_ms:
            continue
        spks = list(seg.speaker_ids or [])
        if not spks:
            unlabeled_indices.append(idx)
        elif len(spks) == 1:
            spk = str(spks[0]).strip()
            if _is_local_chunk_speaker(spk):
                local_indices.append((idx, spk))
            else:
                ref_indices.append((idx, spk))

    if not ref_indices or (not local_indices and not unlabeled_indices):
        return {
            "status": "skipped",
            "reason": "no_relink_candidates",
            "speaker_matches": {},
            "segments_relinked": 0,
        }

    req_indices: list[int] = [idx for idx, _ in ref_indices] + [idx for idx, _ in local_indices] + unlabeled_indices
    req_windows = [
        {"start_ms": int(segments[idx].start_ms), "end_ms": int(segments[idx].end_ms)} for idx in req_indices
    ]
    try:
        res = run_worker(
            "local-asr",
            "extract_speaker_embeddings",
            {
                "audio_path": str(audio_path),
                "segments": req_windows,
                "model": normalize_diarize_model(model),
                "min_embed_ms": min_duration_ms,
            },
            cfg,
            timeout=1800,
        )
    except SubhueError as exc:
        return {
            "status": "skipped",
            "reason": f"{exc.error_code}: {exc.message}",
            "speaker_matches": {},
            "segments_relinked": 0,
        }

    emb_by_seg_idx: dict[int, list[float]] = {}
    for entry in res.get("embeddings") or []:
        pos = int(entry.get("index", -1))
        vec = entry.get("embedding") or []
        if 0 <= pos < len(req_indices) and vec:
            emb_by_seg_idx[req_indices[pos]] = [float(v) for v in vec]

    ref_embs: dict[str, list[list[float]]] = {}
    for idx, spk in ref_indices:
        vec = emb_by_seg_idx.get(idx)
        if vec:
            ref_embs.setdefault(spk, []).append(vec)
    ref_centroids = compute_speaker_centroids(ref_embs)
    if not ref_centroids:
        return {
            "status": "skipped",
            "reason": "no_reference_embeddings",
            "speaker_matches": {},
            "segments_relinked": 0,
        }

    local_embs: dict[str, list[list[float]]] = {}
    for idx, spk in local_indices:
        vec = emb_by_seg_idx.get(idx)
        if vec:
            local_embs.setdefault(spk, []).append(vec)
    speaker_matches = relink_speakers_by_voiceprint(local_embs, ref_centroids, threshold=speaker_threshold)

    unlabeled_embs = {idx: emb_by_seg_idx[idx] for idx in unlabeled_indices if idx in emb_by_seg_idx}
    seg_assignments = assign_unlabeled_segments_by_voiceprint(
        unlabeled_embs, ref_centroids, threshold=segment_threshold
    )

    segments_relinked = 0
    if apply:
        spk_remap = {
            t_spk: info["matched_speaker_id"]
            for t_spk, info in speaker_matches.items()
            if info.get("auto_linked") and info.get("matched_speaker_id")
        }
        for idx, seg in enumerate(segments):
            spks = list(seg.speaker_ids or [])
            if len(spks) == 1 and spks[0] in spk_remap:
                new_spk = str(spk_remap[spks[0]])
                seg.speaker_ids = [new_spk]
                speakers.setdefault(new_spk, {"name": new_spk, "style": {"color": "#FFFFFF"}})
                segments_relinked += 1
            elif not spks and idx in seg_assignments:
                assigned = seg_assignments[idx].get("speaker_id")
                if assigned:
                    seg.speaker_ids = [str(assigned)]
                    speakers.setdefault(str(assigned), {"name": str(assigned), "style": {"color": "#FFFFFF"}})
                    segments_relinked += 1
        for old_spk in spk_remap:
            speakers.pop(old_spk, None)

    return {
        "status": "applied" if apply else "suggested",
        "model": res.get("model", model),
        "reference_speakers": sorted(ref_centroids),
        "speaker_matches": speaker_matches,
        "unlabeled_evaluated": len(seg_assignments),
        "segments_relinked": segments_relinked,
    }
