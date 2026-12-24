from __future__ import annotations

import math
from typing import Any

from .common import _fail, _load_wav_mono16, _resolve_funasr_model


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


def _spectral_or_fallback_cluster(
    core_vecs: list[list[float]],
    *,
    num_speakers: int | None = None,
    similarity_threshold: float = 0.55,
    max_speakers: int = 12,
    method: str = "spectral",
) -> tuple[list[int], str]:
    """Cluster L2-normalized speaker embeddings using SpectralCluster/KMeans when available."""
    n = len(core_vecs)
    if n == 0:
        return [], "none"
    if n == 1 or (num_speakers is not None and num_speakers <= 1):
        return [0] * n, "trivial"
    if method == "agglomerative":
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
        if method == "kmeans" and target_k is not None:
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
    try:
        from funasr import AutoModel  # ty: ignore[import-not-found]
    except Exception as exc:
        _fail("DEPENDENCY_MISSING", f"funasr unavailable for diarization: {exc}")

    audio_path = str(payload.get("audio_path") or "")
    raw_segments = payload.get("segments") or []
    if not audio_path or not raw_segments:
        return {
            "segment_speakers": [],
            "turns": [],
            "speakers": {},
            "num_speakers_detected": 0,
            "engine": "campplus",
        }

    model_name = str(payload.get("model") or "cam++")
    model_path = _resolve_funasr_model(model_name)
    num_speakers_raw = payload.get("num_speakers")
    num_speakers = int(num_speakers_raw) if num_speakers_raw is not None else None
    if num_speakers is not None and num_speakers < 1:
        num_speakers = 1
    max_speakers = max(1, int(payload.get("max_speakers") or 12))
    similarity_threshold = float(payload.get("similarity_threshold") or 0.55)
    min_embed_ms = int(payload.get("min_embed_ms") or 300)
    min_cluster_ms = int(payload.get("min_cluster_ms") or 1000)
    cluster_method = str(payload.get("cluster_method") or "spectral").strip().lower()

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
            "engine": "campplus",
            "model": model_name,
        }

    model = AutoModel(model=model_path, hub="hf", disable_update=True)

    # Extract embeddings for every usable sub-window.
    # Each entry: (seg_idx, win_start_ms, win_end_ms, embedding, is_core)
    window_embs: list[tuple[int, int, int, list[float], bool]] = []
    for seg_idx, (s, e) in enumerate(segments):
        for ws, we in split_segment_windows(s, e):
            dur = we - ws
            if dur < min_embed_ms:
                continue
            s_idx = max(0, min(total_samples, int(ws / 1000.0 * sr)))
            e_idx = max(s_idx, min(total_samples, int(we / 1000.0 * sr)))
            if e_idx - s_idx < int(min_embed_ms / 1000.0 * sr):
                continue
            wav_slice = samples[s_idx:e_idx]
            res = model.generate(input=wav_slice, fs=sr, disable_pbar=True)
            vec = _extract_embedding_vector(res)
            if vec:
                window_embs.append((seg_idx, ws, we, vec, dur >= min_cluster_ms))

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
            "engine": "campplus",
            "model": model_name,
        }

    core_indices = [i for i, item in enumerate(window_embs) if item[4]]
    if not core_indices:
        core_indices = list(range(len(window_embs)))

    core_vecs = [window_embs[i][3] for i in core_indices]
    core_labels, used_method = _spectral_or_fallback_cluster(
        core_vecs,
        num_speakers=num_speakers,
        similarity_threshold=similarity_threshold,
        max_speakers=max_speakers,
        method=cluster_method,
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
        "engine": "campplus",
        "model": model_name,
    }
