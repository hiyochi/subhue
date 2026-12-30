from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from .common import _fail, _load_wav_mono16, _ort_providers, _resolve_funasr_model, _resolve_hf_model_path

_WESPEAKER_REPOS = {
    "wespeaker-resnet293": ("Wespeaker/wespeaker-voxceleb-resnet293-LM", "voxceleb_resnet293_LM.onnx"),
    "resnet293": ("Wespeaker/wespeaker-voxceleb-resnet293-LM", "voxceleb_resnet293_LM.onnx"),
    "wespeaker": ("Wespeaker/wespeaker-voxceleb-resnet293-LM", "voxceleb_resnet293_LM.onnx"),
    "wespeaker/wespeaker-voxceleb-resnet293-lm": (
        "Wespeaker/wespeaker-voxceleb-resnet293-LM",
        "voxceleb_resnet293_LM.onnx",
    ),
}
_CAMPPLUS_ALIASES = {"", "cam++", "campplus", "funasr-campplus"}
_NEMOTRON_ALIASES = {
    "nemotron",
    "nemotron-3-diarization",
    "nemotron3-diarization",
    "sortformer",
    "nvidia/nemotron-3-diarization",
}
_VALID_CLUSTER_METHODS = {"ward", "spectral", "kmeans", "agglomerative"}


def normalize_diarize_model(value: str | None) -> str:
    low = str(value or "").strip().lower()
    if low in _CAMPPLUS_ALIASES:
        return "cam++"
    if low in _WESPEAKER_REPOS:
        return "wespeaker-resnet293"
    if low in _NEMOTRON_ALIASES:
        return "nemotron-3-diarization"
    return str(value).strip()


def smooth_turns(
    turns: list[dict[str, Any]],
    *,
    merge_gap_ms: int = 120,
    min_turn_ms: int = 100,
) -> list[dict[str, Any]]:
    """Merge short same-speaker gaps and drop ultra-short flicker blips from frame-level diarization."""
    by_spk: dict[str, list[tuple[int, int]]] = {}
    for t in turns:
        spk = str(t.get("speaker_id") or "")
        s = max(0, int(t.get("start_ms", 0)))
        e = max(s, int(t.get("end_ms", s)))
        if e > s:
            by_spk.setdefault(spk, []).append((s, e))
    smoothed: list[dict[str, Any]] = []
    for spk, intervals in by_spk.items():
        intervals.sort()
        merged: list[list[int]] = []
        for s, e in intervals:
            if merged and s <= merged[-1][1] + merge_gap_ms:
                merged[-1][1] = max(merged[-1][1], e)
            else:
                merged.append([s, e])
        for s, e in merged:
            if e - s >= min_turn_ms:
                smoothed.append({"start_ms": s, "end_ms": e, "speaker_id": spk})
    smoothed.sort(key=lambda t: (int(t["start_ms"]), int(t["end_ms"]), str(t["speaker_id"])))
    return smoothed


def count_overlapping_turns(turns: list[dict[str, Any]]) -> int:
    """Count pairs of speaker turns from different speakers that overlap in time."""
    ordered = sorted(turns, key=lambda t: (int(t.get("start_ms", 0)), int(t.get("end_ms", 0))))
    overlaps = 0
    for i in range(len(ordered)):
        a_end = int(ordered[i].get("end_ms", 0))
        a_spk = str(ordered[i].get("speaker_id") or "")
        for j in range(i + 1, len(ordered)):
            b_start = int(ordered[j].get("start_ms", 0))
            if b_start >= a_end:
                break
            b_spk = str(ordered[j].get("speaker_id") or "")
            if b_spk != a_spk:
                overlaps += 1
    return overlaps


def _is_wespeaker_model(model_name: str) -> bool:
    low = model_name.strip().lower()
    return low in _WESPEAKER_REPOS or low.endswith(".onnx")


def _resolve_wespeaker_onnx(model_name: str) -> Path:
    path = Path(model_name)
    if path.is_file() and path.suffix.lower() == ".onnx":
        return path
    spec = _WESPEAKER_REPOS.get(model_name.strip().lower())
    if spec is None:
        _fail("UNKNOWN_DIARIZE_MODEL", f"unknown speaker diarization model: {model_name!r}")
    repo_id, filename = spec
    snap_dir = Path(_resolve_hf_model_path(repo_id, required=True))
    onnx_path = snap_dir / filename
    if not onnx_path.is_file():
        _fail(
            "MODEL_NOT_CACHED",
            f"{filename} missing in snapshot {snap_dir}; run `subhue models pull wespeaker-resnet293`",
        )
    return onnx_path


def _extract_wespeaker_embeddings(
    samples: Any,
    sr: int,
    windows: list[tuple[int, int, int, bool]],
    model_name: str,
) -> list[tuple[int, int, int, list[float], bool]]:
    try:
        import numpy as np  # ty: ignore[import-not-found]
        import onnxruntime as ort  # ty: ignore[import-not-found]
        import torch  # ty: ignore[import-not-found]
        import torchaudio  # ty: ignore[import-not-found]
    except Exception as exc:
        _fail(
            "DEPENDENCY_MISSING",
            f"wespeaker-resnet293 requires onnxruntime, torch, torchaudio in local-asr: {exc}",
        )

    onnx_path = _resolve_wespeaker_onnx(model_name)
    sess = ort.InferenceSession(str(onnx_path), providers=_ort_providers("cpu", ort))
    in_name = sess.get_inputs()[0].name
    out_name = sess.get_outputs()[0].name
    total_samples = len(samples)

    out: list[tuple[int, int, int, list[float], bool]] = []
    for seg_idx, ws, we, is_core in windows:
        s_idx = max(0, min(total_samples, int(ws / 1000.0 * sr)))
        e_idx = max(s_idx, min(total_samples, int(we / 1000.0 * sr)))
        wav_slice = np.asarray(samples[s_idx:e_idx], dtype=np.float32) * 32768.0
        wav_tensor = torch.from_numpy(wav_slice).unsqueeze(0)
        feat = torchaudio.compliance.kaldi.fbank(
            wav_tensor,
            num_mel_bins=80,
            frame_length=25,
            frame_shift=10,
            dither=0.0,
            sample_frequency=sr,
            window_type="hamming",
            use_energy=False,
        )
        feat = feat - feat.mean(dim=0, keepdim=True)
        emb = sess.run([out_name], {in_name: feat.numpy().astype(np.float32)[None, :, :]})[0][0]
        vec = [float(x) for x in emb.reshape(-1).tolist()]
        if vec:
            out.append((seg_idx, ws, we, vec, is_core))
    return out


def _extract_campplus_embeddings(
    samples: Any,
    sr: int,
    windows: list[tuple[int, int, int, bool]],
    model_name: str,
) -> list[tuple[int, int, int, list[float], bool]]:
    try:
        from funasr import AutoModel  # ty: ignore[import-not-found]
    except Exception as exc:
        _fail("DEPENDENCY_MISSING", f"funasr unavailable for diarization: {exc}")

    model_path = _resolve_funasr_model(model_name)
    model = AutoModel(model=model_path, hub="hf", disable_update=True)
    total_samples = len(samples)
    out: list[tuple[int, int, int, list[float], bool]] = []
    for seg_idx, ws, we, is_core in windows:
        s_idx = max(0, min(total_samples, int(ws / 1000.0 * sr)))
        e_idx = max(s_idx, min(total_samples, int(we / 1000.0 * sr)))
        wav_slice = samples[s_idx:e_idx]
        res = model.generate(input=wav_slice, fs=sr, disable_pbar=True)
        vec = _extract_embedding_vector(res)
        if vec:
            out.append((seg_idx, ws, we, vec, is_core))
    return out


def _l2_normalize(vec: list[float]) -> list[float]:
    norm = math.sqrt(sum(v * v for v in vec))
    if norm <= 1e-12:
        return [0.0 for _ in vec]
    return [v / norm for v in vec]


def _cosine_sim(a: list[float], b: list[float]) -> float:
    if len(a) != len(b) or not a:
        return 0.0
    return sum(x * y for x, y in zip(a, b))


def _mean_normalized(vectors: list[list[float]]) -> list[float]:
    if not vectors:
        return []
    dim = len(vectors[0])
    acc = [0.0] * dim
    for v in vectors:
        for i in range(dim):
            acc[i] += v[i]
    return _l2_normalize(acc)


def reindex_speakers_by_order(labels: list[int]) -> list[int]:
    """Relabel cluster IDs to 0, 1, ... in order of first appearance."""
    mapping: dict[int, int] = {}
    out: list[int] = []
    for label in labels:
        if label not in mapping:
            mapping[label] = len(mapping)
        out.append(mapping[label])
    return out


def cluster_embeddings(
    embeddings: list[list[float]],
    *,
    num_speakers: int | None = None,
    similarity_threshold: float = 0.55,
    max_speakers: int = 12,
) -> list[int]:
    """Agglomerative centroid clustering on L2-normalized speaker embeddings.

    Pure stdlib so unit tests run in the main lightweight environment without numpy/torch.
    """
    n = len(embeddings)
    if n == 0:
        return []
    if n == 1:
        return [0]

    normed = [_l2_normalize(list(v)) for v in embeddings]
    if num_speakers is not None and num_speakers <= 1:
        return [0] * n

    clusters: list[list[int]] = [[i] for i in range(n)]
    centroids: list[list[float]] = [normed[i] for i in range(n)]
    target_k = max(1, min(num_speakers, n)) if num_speakers is not None else None
    cap_k = max(1, min(max_speakers, n))

    def _best_pair() -> tuple[int, int, float]:
        best_i, best_j, best_sim = 0, 1, -2.0
        count = len(clusters)
        for i in range(count):
            ci = centroids[i]
            for j in range(i + 1, count):
                sim = _cosine_sim(ci, centroids[j])
                if sim > best_sim:
                    best_i, best_j, best_sim = i, j, sim
        return best_i, best_j, best_sim

    def _merge(i: int, j: int) -> None:
        clusters[i].extend(clusters[j])
        centroids[i] = _mean_normalized([normed[idx] for idx in clusters[i]])
        del clusters[j]
        del centroids[j]

    if target_k is not None:
        while len(clusters) > target_k:
            i, j, _ = _best_pair()
            _merge(i, j)
    else:
        while len(clusters) > 1:
            i, j, sim = _best_pair()
            if sim < similarity_threshold and len(clusters) <= cap_k:
                break
            _merge(i, j)

    raw_labels = [0] * n
    for cid, members in enumerate(clusters):
        for idx in members:
            raw_labels[idx] = cid
    return reindex_speakers_by_order(raw_labels)


def split_segment_windows(
    start_ms: int,
    end_ms: int,
    *,
    window_ms: int = 1500,
    hop_ms: int = 750,
    max_split_ms: int = 3000,
) -> list[tuple[int, int]]:
    """Split long segments into overlapping sub-windows for speaker embedding extraction."""
    s = max(0, int(start_ms))
    e = max(s, int(end_ms))
    dur = e - s
    if dur <= max_split_ms:
        return [(s, e)]
    windows: list[tuple[int, int]] = []
    cur = s
    while cur < e:
        w_end = min(e, cur + window_ms)
        if e - w_end < 500 and windows:
            windows.append((cur, e))
            break
        windows.append((cur, w_end))
        if w_end >= e:
            break
        cur += hop_ms
    return windows


def merge_speaker_turns(windows: list[tuple[int, int, int]]) -> list[dict[str, Any]]:
    """Merge consecutive window labels belonging to the same speaker into turn intervals."""
    if not windows:
        return []
    ordered = sorted(windows, key=lambda item: (item[0], item[1]))
    turns: list[dict[str, Any]] = []
    for s, e, label in ordered:
        spk_id = f"spk_{label}"
        if turns and turns[-1]["speaker_id"] == spk_id and s <= turns[-1]["end_ms"] + 200:
            turns[-1]["end_ms"] = max(turns[-1]["end_ms"], e)
        else:
            turns.append({"start_ms": s, "end_ms": e, "speaker_id": spk_id})
    return turns


def aggregate_segment_speaker(
    window_labels: list[tuple[int, int, int]],
    seg_start_ms: int,
    seg_end_ms: int,
) -> int:
    """Choose the dominant speaker label for a segment weighted by overlap duration."""
    if not window_labels:
        return 0
    weights: dict[int, int] = {}
    first_seen: dict[int, int] = {}
    for idx, (ws, we, label) in enumerate(window_labels):
        overlap = max(0, min(seg_end_ms, we) - max(seg_start_ms, ws))
        weight = overlap if overlap > 0 else 1
        weights[label] = weights.get(label, 0) + weight
        first_seen.setdefault(label, idx)
    return min(weights, key=lambda lbl: (-weights[lbl], first_seen[lbl]))


def assign_speaker_for_word(
    word_start_ms: int,
    word_end_ms: int,
    turns: list[dict[str, Any]],
    fallback_speaker_id: str,
) -> str:
    """Map a word interval onto the speaker turn with maximum overlap (midpoint fallback)."""
    if not turns:
        return fallback_speaker_id
    best_spk: str | None = None
    best_overlap = 0
    for turn in turns:
        overlap = max(0, min(word_end_ms, int(turn["end_ms"])) - max(word_start_ms, int(turn["start_ms"])))
        if overlap > best_overlap:
            best_overlap = overlap
            best_spk = str(turn["speaker_id"])
    if best_spk is not None:
        return best_spk
    mid = (word_start_ms + word_end_ms) / 2.0
    nearest = min(
        turns,
        key=lambda t: (
            0.0
            if float(t["start_ms"]) <= mid <= float(t["end_ms"])
            else min(abs(mid - float(t["start_ms"])), abs(mid - float(t["end_ms"])))
        ),
    )
    return str(nearest["speaker_id"])


def _assign_nearest_centroid(emb: list[float], centroids: list[list[float]]) -> int:
    normed = _l2_normalize(emb)
    best_idx = 0
    best_sim = -2.0
    for cid, centroid in enumerate(centroids):
        sim = _cosine_sim(normed, centroid)
        if sim > best_sim:
            best_idx = cid
            best_sim = sim
    return best_idx


def _extract_embedding_vector(res: Any) -> list[float] | None:
    if isinstance(res, list):
        item = res[0] if res else None
    else:
        item = res
    if not isinstance(item, dict):
        return None
    emb = item.get("spk_embedding")
    if emb is None:
        return None
    if hasattr(emb, "detach"):
        emb = emb.detach().cpu().float().numpy()
    if hasattr(emb, "reshape"):
        arr = emb.reshape(-1)
        return [float(x) for x in arr.tolist()]
    return [float(x) for x in emb]


def _segment_centroids(
    core_vecs: list[list[float]],
    core_seg_ids: list[int] | None,
) -> list[list[float]]:
    """Average window embeddings per segment so overlapping sub-windows do not inflate auto-k."""
    if not core_seg_ids or len(core_seg_ids) != len(core_vecs):
        return [_l2_normalize(v) for v in core_vecs]
    grouped: dict[int, list[list[float]]] = {}
    for seg_id, vec in zip(core_seg_ids, core_vecs):
        grouped.setdefault(seg_id, []).append(_l2_normalize(vec))
    return [_mean_normalized(grouped[seg_id]) for seg_id in sorted(grouped)]


def _ward_auto_labels(
    x: Any,
    *,
    max_speakers: int,
    similarity_threshold: float,
    min_silhouette: float = 0.055,
    seg_x: Any = None,
) -> list[int]:
    """Select Ward cluster count automatically using cosine silhouette score on segment centroids."""
    import numpy as np  # ty: ignore[import-not-found]
    from sklearn.cluster import AgglomerativeClustering  # ty: ignore[import-not-found]

    probe = seg_x if seg_x is not None and len(seg_x) >= 2 else x
    n_probe = len(probe)
    if n_probe <= 1:
        return [0] * len(x)
    if n_probe == 2:
        sim_01 = float((probe[0] * probe[1]).sum())
        target_k = 1 if sim_01 >= similarity_threshold else 2
        if target_k == 1:
            return [0] * len(x)
        raw = AgglomerativeClustering(n_clusters=2, linkage="ward").fit_predict(x)
        return reindex_speakers_by_order([int(lbl) for lbl in raw])
    sim = probe @ probe.T
    tri = sim[np.triu_indices(n_probe, k=1)]
    if float(np.median(tri)) >= 0.72:
        return [0] * len(x)
    try:
        from sklearn.metrics import silhouette_score  # ty: ignore[import-not-found]
    except Exception:
        dist_thr = math.sqrt(max(0.0, 2.0 * (1.0 - max(-1.0, min(1.0, similarity_threshold)))))
        raw = AgglomerativeClustering(n_clusters=None, distance_threshold=dist_thr, linkage="ward").fit_predict(x)
        labels = [int(lbl) for lbl in raw]
        if len(set(labels)) > max_speakers:
            raw_capped = AgglomerativeClustering(
                n_clusters=max(1, min(max_speakers, len(x))), linkage="ward"
            ).fit_predict(x)
            labels = [int(lbl) for lbl in raw_capped]
        return reindex_speakers_by_order(labels)

    upper = min(max_speakers, n_probe - 1, max(2, n_probe // 4) if n_probe >= 12 else n_probe - 1)
    upper = max(2, min(upper, n_probe - 1))
    best_k = 1
    best_score = min_silhouette
    for k in range(2, upper + 1):
        raw = AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(probe)
        labels = [int(lbl) for lbl in raw]
        if n_probe >= 12:
            counts: dict[int, int] = {}
            for lbl in labels:
                counts[lbl] = counts.get(lbl, 0) + 1
            if min(counts.values()) < 2:
                continue
        score = float(silhouette_score(probe, labels, metric="cosine"))
        if score >= min_silhouette and (best_k == 1 or score > best_score):
            best_score = score
            best_k = k
    if best_k == 1:
        return [0] * len(x)
    final_raw = AgglomerativeClustering(n_clusters=min(best_k, len(x)), linkage="ward").fit_predict(x)
    return reindex_speakers_by_order([int(lbl) for lbl in final_raw])


def _spectral_or_fallback_cluster(
    core_vecs: list[list[float]],
    *,
    num_speakers: int | None = None,
    similarity_threshold: float = 0.55,
    max_speakers: int = 12,
    method: str = "ward",
    core_seg_ids: list[int] | None = None,
) -> tuple[list[int], str]:
    """Cluster L2-normalized speaker embeddings using Ward/Spectral/KMeans when available."""
    n = len(core_vecs)
    if n == 0:
        return [], "none"
    if n == 1 or (num_speakers is not None and num_speakers <= 1):
        return [0] * n, "trivial"
    method_norm = method.strip().lower() if method else "ward"
    if method_norm not in _VALID_CLUSTER_METHODS:
        method_norm = "ward"
    if method_norm == "agglomerative":
        return (
            cluster_embeddings(
                core_vecs,
                num_speakers=num_speakers,
                similarity_threshold=similarity_threshold,
                max_speakers=max_speakers,
            ),
            "agglomerative",
        )
    normed = [_l2_normalize(v) for v in core_vecs]
    target_k = max(1, min(num_speakers, n)) if num_speakers is not None else None
    try:
        import numpy as np  # ty: ignore[import-not-found]

        x = np.asarray(normed, dtype=np.float32)
        if method_norm == "ward":
            from sklearn.cluster import AgglomerativeClustering  # ty: ignore[import-not-found]

            if target_k is not None:
                raw = AgglomerativeClustering(n_clusters=target_k, linkage="ward").fit_predict(x)
                return reindex_speakers_by_order([int(lbl) for lbl in raw]), "ward"
            seg_x = None
            if core_seg_ids:
                seg_x = np.asarray(_segment_centroids(normed, core_seg_ids), dtype=np.float32)
            return (
                _ward_auto_labels(
                    x,
                    max_speakers=max_speakers,
                    similarity_threshold=similarity_threshold,
                    seg_x=seg_x,
                ),
                "ward",
            )
        if method_norm == "kmeans" and target_k is not None:
            from sklearn.cluster import KMeans  # ty: ignore[import-not-found]

            raw = KMeans(n_clusters=target_k, n_init=20, random_state=0).fit_predict(x)
            return reindex_speakers_by_order([int(lbl) for lbl in raw]), "kmeans"
        if n >= 6:
            from funasr.models.campplus.cluster_backend import SpectralCluster  # ty: ignore[import-not-found]

            sc = SpectralCluster(min_num_spks=1, max_num_spks=max(1, min(max_speakers, n)))
            raw = sc(x, oracle_num=target_k)
            return reindex_speakers_by_order([int(lbl) for lbl in raw]), "spectral"
        if target_k is not None:
            from sklearn.cluster import KMeans  # ty: ignore[import-not-found]

            raw = KMeans(n_clusters=target_k, n_init=20, random_state=0).fit_predict(x)
            return reindex_speakers_by_order([int(lbl) for lbl in raw]), "kmeans"
    except Exception:
        pass
    return (
        cluster_embeddings(
            normed,
            num_speakers=num_speakers,
            similarity_threshold=similarity_threshold,
            max_speakers=max_speakers,
        ),
        "agglomerative",
    )


def _task_diarize_campplus(payload: dict[str, Any]) -> dict[str, Any]:
    audio_path = str(payload.get("audio_path") or "")
    raw_segments = payload.get("segments") or []
    model_name = normalize_diarize_model(payload.get("model"))
    engine = "wespeaker" if _is_wespeaker_model(model_name) else "campplus"
    if not audio_path or not raw_segments:
        return {
            "segment_speakers": [],
            "turns": [],
            "speakers": {},
            "num_speakers_detected": 0,
            "engine": engine,
            "model": model_name,
        }

    num_speakers_raw = payload.get("num_speakers")
    num_speakers = int(num_speakers_raw) if num_speakers_raw is not None else None
    if num_speakers is not None and num_speakers < 1:
        num_speakers = 1
    max_speakers = max(1, int(payload.get("max_speakers") or 12))
    similarity_threshold = float(payload.get("similarity_threshold") or 0.55)
    min_embed_ms = int(payload.get("min_embed_ms") or 300)
    min_cluster_ms = int(payload.get("min_cluster_ms") or 1000)
    cluster_method = str(payload.get("cluster_method") or "ward").strip().lower()

    samples = _load_wav_mono16(audio_path)
    sr = 16000
    total_samples = len(samples)

    segments: list[tuple[int, int]] = []
    for seg in raw_segments:
        s = max(0, int(seg.get("start_ms", 0)))
        e = max(s, int(seg.get("end_ms", s)))
        segments.append((s, e))

    if len(segments) == 1 and (segments[0][1] - segments[0][0]) <= 3000:
        s, e = segments[0]
        return {
            "segment_speakers": [{"index": 0, "start_ms": s, "end_ms": e, "speaker_id": "spk_0"}],
            "turns": [{"start_ms": s, "end_ms": e, "speaker_id": "spk_0"}],
            "speakers": {"spk_0": {"name": "Speaker 0", "style": {"color": "#FFFFFF"}}},
            "num_speakers_detected": 1,
            "cluster_method": "trivial",
            "engine": engine,
            "model": model_name,
        }

    pending_windows: list[tuple[int, int, int, bool]] = []
    for seg_idx, (s, e) in enumerate(segments):
        for ws, we in split_segment_windows(s, e):
            dur = we - ws
            if dur < min_embed_ms:
                continue
            s_idx = max(0, min(total_samples, int(ws / 1000.0 * sr)))
            e_idx = max(s_idx, min(total_samples, int(we / 1000.0 * sr)))
            if e_idx - s_idx < int(min_embed_ms / 1000.0 * sr):
                continue
            pending_windows.append((seg_idx, ws, we, dur >= min_cluster_ms))

    if _is_wespeaker_model(model_name):
        window_embs = _extract_wespeaker_embeddings(samples, sr, pending_windows, model_name)
    else:
        window_embs = _extract_campplus_embeddings(samples, sr, pending_windows, model_name)

    if not window_embs:
        return {
            "segment_speakers": [
                {"index": i, "start_ms": s, "end_ms": e, "speaker_id": "spk_0"} for i, (s, e) in enumerate(segments)
            ],
            "turns": [
                {"start_ms": segments[0][0], "end_ms": segments[-1][1], "speaker_id": "spk_0"},
            ],
            "speakers": {"spk_0": {"name": "Speaker 0", "style": {"color": "#FFFFFF"}}},
            "num_speakers_detected": 1,
            "cluster_method": "trivial",
            "engine": engine,
            "model": model_name,
        }

    core_indices = [i for i, item in enumerate(window_embs) if item[4]]
    if not core_indices:
        core_indices = list(range(len(window_embs)))

    core_vecs = [window_embs[i][3] for i in core_indices]
    core_seg_ids = [window_embs[i][0] for i in core_indices]
    core_labels, used_method = _spectral_or_fallback_cluster(
        core_vecs,
        num_speakers=num_speakers,
        similarity_threshold=similarity_threshold,
        max_speakers=max_speakers,
        method=cluster_method,
        core_seg_ids=core_seg_ids,
    )

    k = max(core_labels) + 1
    centroids: list[list[float]] = []
    for cid in range(k):
        members = [_l2_normalize(core_vecs[j]) for j, lbl in enumerate(core_labels) if lbl == cid]
        centroids.append(_mean_normalized(members))

    all_window_labels: list[int] = [0] * len(window_embs)
    core_pos = {idx: core_labels[pos] for pos, idx in enumerate(core_indices)}
    for i, item in enumerate(window_embs):
        if i in core_pos:
            all_window_labels[i] = core_pos[i]
        else:
            all_window_labels[i] = _assign_nearest_centroid(item[3], centroids)

    # Relabel chronologically across the entire audio timeline.
    chrono_order = sorted(range(len(window_embs)), key=lambda i: (window_embs[i][1], window_embs[i][2]))
    reindexed_chrono = reindex_speakers_by_order([all_window_labels[i] for i in chrono_order])
    final_win_labels = [0] * len(window_embs)
    for pos, idx in enumerate(chrono_order):
        final_win_labels[idx] = reindexed_chrono[pos]

    windows_by_seg: dict[int, list[tuple[int, int, int]]] = {}
    all_turn_windows: list[tuple[int, int, int, int]] = []
    for i, (seg_idx, ws, we, _vec, _is_core) in enumerate(window_embs):
        lbl = final_win_labels[i]
        windows_by_seg.setdefault(seg_idx, []).append((ws, we, lbl))
        all_turn_windows.append((seg_idx, ws, we, lbl))

    seg_labels: list[int | None] = [None] * len(segments)
    for seg_idx, (s, e) in enumerate(segments):
        if seg_idx in windows_by_seg:
            seg_labels[seg_idx] = aggregate_segment_speaker(windows_by_seg[seg_idx], s, e)

    diarized_indices = [i for i, lbl in enumerate(seg_labels) if lbl is not None]
    for seg_idx, (s, e) in enumerate(segments):
        if seg_labels[seg_idx] is None:
            mid = (s + e) / 2.0
            nearest = min(
                diarized_indices,
                key=lambda j: abs((segments[j][0] + segments[j][1]) / 2.0 - mid),
            )
            seg_labels[seg_idx] = seg_labels[nearest]

    resolved_labels = reindex_speakers_by_order([int(lbl or 0) for lbl in seg_labels])
    # Map segment-level reindexing back onto turns consistently when possible.
    speakers: dict[str, Any] = {}
    segment_speakers: list[dict[str, Any]] = []
    for i, ((s, e), lbl) in enumerate(zip(segments, resolved_labels)):
        spk_id = f"spk_{lbl}"
        speakers.setdefault(spk_id, {"name": f"Speaker {lbl}", "style": {"color": "#FFFFFF"}})
        segment_speakers.append({"index": i, "start_ms": s, "end_ms": e, "speaker_id": spk_id})

    # Re-map raw turn windows through the same old->new speaker ID map so turns match segment IDs.
    old_to_new: dict[int, int] = {}
    for seg_idx in diarized_indices:
        old_lbl = int(seg_labels[seg_idx] or 0)
        old_to_new.setdefault(old_lbl, resolved_labels[seg_idx])
    remapped_windows = [
        (ws, we, old_to_new.get(lbl, resolved_labels[seg_idx])) for seg_idx, ws, we, lbl in all_turn_windows
    ]
    turns = merge_speaker_turns(remapped_windows)

    return {
        "segment_speakers": segment_speakers,
        "turns": turns,
        "speakers": speakers,
        "num_speakers_detected": len(speakers),
        "cluster_method": used_method,
        "engine": engine,
        "model": model_name,
    }


def map_turns_to_segments(
    segments: list[tuple[int, int]],
    turns: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Assign each segment the speaker with maximum temporal overlap across diarization turns."""
    speakers: dict[str, Any] = {}
    segment_speakers: list[dict[str, Any]] = []
    for idx, (s, e) in enumerate(segments):
        best_spk = assign_speaker_for_word(s, e, turns, "spk_0")
        speakers.setdefault(best_spk, {"name": best_spk.replace("spk_", "Speaker "), "style": {"color": "#FFFFFF"}})
        segment_speakers.append({"index": idx, "start_ms": s, "end_ms": e, "speaker_id": best_spk})
    return segment_speakers, speakers


def _task_diarize_nemotron(payload: dict[str, Any]) -> dict[str, Any]:
    """End-to-end overlap-capable speaker diarization via nvidia/Nemotron-3-Diarization (up to 8 speakers)."""
    audio_path = str(payload.get("audio_path") or "")
    raw_segments = payload.get("segments") or []
    repo_id = "nvidia/Nemotron-3-Diarization"
    if not audio_path or not raw_segments:
        return {
            "segment_speakers": [],
            "turns": [],
            "speakers": {},
            "num_speakers_detected": 0,
            "overlapping_turns": 0,
            "engine": "nemotron",
            "model": "nemotron-3-diarization",
        }
    try:
        import torch  # ty: ignore[import-not-found]
        from transformers import AutoModelForAudioFrameClassification, AutoProcessor  # ty: ignore[import-not-found]
    except Exception as exc:
        _fail("DEPENDENCY_MISSING", f"transformers>=5.27.0 / torch unavailable for Nemotron diarization: {exc}")

    model_path = _resolve_hf_model_path(repo_id, required=True)
    threshold = float(payload.get("threshold") or payload.get("similarity_threshold") or 0.5)
    samples = _load_wav_mono16(audio_path)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    processor = AutoProcessor.from_pretrained(model_path, local_files_only=True)
    model = AutoModelForAudioFrameClassification.from_pretrained(model_path, local_files_only=True).to(device).eval()
    sr = int(getattr(getattr(processor, "feature_extractor", None), "sampling_rate", 16000) or 16000)
    inputs = processor(samples, sampling_rate=sr, return_tensors="pt").to(device)
    with torch.inference_mode():
        logits = model(**inputs).logits
    raw_turns = processor.extract_speaker_dict(logits, inputs.get("attention_mask"), threshold=threshold)[0]
    raw_out_turns: list[dict[str, Any]] = []
    for entry in raw_turns:
        if not isinstance(entry, dict):
            continue
        s_ms = max(0, round(float(entry.get("Start", 0.0)) * 1000.0))
        e_ms = max(s_ms, round(float(entry.get("End", 0.0)) * 1000.0))
        spk_idx = int(entry.get("Speaker", 0))
        raw_out_turns.append({"start_ms": s_ms, "end_ms": e_ms, "speaker_id": f"spk_{spk_idx}"})
    turns = smooth_turns(raw_out_turns)
    segments = [(max(0, int(seg.get("start_ms", 0))), max(0, int(seg.get("end_ms", 0)))) for seg in raw_segments]
    segment_speakers, speakers = map_turns_to_segments(segments, turns)
    return {
        "segment_speakers": segment_speakers,
        "turns": turns,
        "speakers": speakers,
        "num_speakers_detected": len(speakers),
        "overlapping_turns": count_overlapping_turns(turns),
        "cluster_method": "end_to_end",
        "engine": "nemotron",
        "model": "nemotron-3-diarization",
    }


def _task_extract_speaker_embeddings(payload: dict[str, Any]) -> dict[str, Any]:
    """Extract L2-normalized speaker embeddings for requested audio segments."""
    audio_path = str(payload.get("audio_path") or "")
    raw_segments = payload.get("segments") or []
    model_name = normalize_diarize_model(payload.get("model") or "wespeaker-resnet293")
    engine = "wespeaker" if _is_wespeaker_model(model_name) else "campplus"
    if not audio_path or not raw_segments:
        return {"embeddings": [], "engine": engine, "model": model_name}

    min_embed_ms = int(payload.get("min_embed_ms") or 300)
    samples = _load_wav_mono16(audio_path)
    sr = 16000
    total_samples = len(samples)

    pending_windows: list[tuple[int, int, int, bool]] = []
    for seg_idx, seg in enumerate(raw_segments):
        s = max(0, int(seg.get("start_ms", 0)))
        e = max(s, int(seg.get("end_ms", s)))
        if e - s < min_embed_ms:
            continue
        s_idx = max(0, min(total_samples, int(s / 1000.0 * sr)))
        e_idx = max(s_idx, min(total_samples, int(e / 1000.0 * sr)))
        if e_idx - s_idx < int(min_embed_ms / 1000.0 * sr):
            continue
        pending_windows.append((seg_idx, s, e, True))

    if not pending_windows:
        return {"embeddings": [], "engine": engine, "model": model_name}

    if _is_wespeaker_model(model_name):
        window_embs = _extract_wespeaker_embeddings(samples, sr, pending_windows, model_name)
    else:
        window_embs = _extract_campplus_embeddings(samples, sr, pending_windows, model_name)

    results = [
        {
            "index": seg_idx,
            "start_ms": ws,
            "end_ms": we,
            "embedding": _l2_normalize(vec),
        }
        for seg_idx, ws, we, vec, _is_core in window_embs
    ]
    return {"embeddings": results, "engine": engine, "model": model_name}
