from __future__ import annotations

import os
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

from ..schema.ir import Segment

_HARD_PUNCT_CHARS_RE = re.compile(r"[。！？!?；;।॥۔؟።]")
_ASCII_SENT_DOT_RE = re.compile(r"\.(?![0-9])(?=\s|$)")

DEFAULT_BOUNDARY_REPO = "Horizon-Labs/punctuation-restoration-small"
BOUNDARY_MODEL_REPOS = (
    "Horizon-Labs/punctuation-restoration-small",
    "Horizon-Labs/punctuation-restoration-base",
)

SbdRunner = Callable[[str], list[float]]
BoundaryProb = tuple[float, float]  # (p_hard, p_soft)
BoundaryScorer = Callable[[list[str], bool], list[BoundaryProb] | None]


def is_boundary_model_dir(path: Path) -> bool:
    """Return True if path contains a Hugging Face multilingual ONNX punctuation/boundary model."""
    if not path.is_dir():
        return False
    if not (path / "tokenizer.json").is_file() or not (path / "config.json").is_file():
        return False
    return any(
        cand.is_file()
        for cand in (
            path / "onnx" / "model_quantized.onnx",
            path / "onnx" / "model.onnx",
            path / "model_quantized.onnx",
            path / "model.onnx",
        )
    )


def _hf_cache_roots(cfg: dict[str, Any] | None = None) -> list[Path]:
    roots: list[Path] = []
    seen: set[str] = set()

    def _add(raw: str | Path | None) -> None:
        if not raw:
            return
        base = Path(str(raw)).expanduser()
        for cand in (base, base / "hub"):
            key = os.path.normcase(str(cand))
            if key not in seen:
                seen.add(key)
                roots.append(cand)

    explicit_env_cache = os.environ.get("SUBHUE_MODEL_CACHE", "").strip()
    if explicit_env_cache:
        _add(explicit_env_cache)
        return roots
    if cfg:
        _add((cfg.get("models") or {}).get("cache_dir"))
    for env_name in ("HF_HUB_CACHE", "HF_HOME"):
        _add(os.environ.get(env_name, "").strip())
    return roots


def resolve_boundary_model_dir(
    model_path: str | Path | None = None,
    cfg: dict[str, Any] | None = None,
) -> Path | None:
    """Resolve an optional multilingual ONNX boundary/punctuation model directory."""
    if model_path:
        raw = Path(model_path).expanduser()
        cand = (
            raw.parent.parent if raw.is_file() and raw.parent.name == "onnx" else (raw.parent if raw.is_file() else raw)
        )
        return cand if is_boundary_model_dir(cand) else None

    candidates: list[Path] = []
    env_path = os.environ.get("SUBHUE_SBD_MODEL", "").strip()
    if env_path:
        ep = Path(env_path).expanduser()
        candidates.append(
            ep.parent.parent if ep.is_file() and ep.parent.name == "onnx" else (ep.parent if ep.is_file() else ep)
        )
    if cfg:
        reseg_cfg = cfg.get("resegment") or {}
        for key in ("boundary_model", "sbd_model"):
            cfg_val = reseg_cfg.get(key)
            if cfg_val:
                cp = Path(str(cfg_val)).expanduser()
                candidates.append(
                    cp.parent.parent
                    if cp.is_file() and cp.parent.name == "onnx"
                    else (cp.parent if cp.is_file() else cp)
                )
    for root in _hf_cache_roots(cfg):
        for repo_id in BOUNDARY_MODEL_REPOS:
            snaps = root / ("models--" + repo_id.replace("/", "--")) / "snapshots"
            if snaps.is_dir():
                candidates.extend(
                    sorted((p for p in snaps.iterdir() if p.is_dir()), key=lambda p: p.stat().st_mtime, reverse=True)
                )
    for cand in candidates:
        if is_boundary_model_dir(cand):
            return cand
    return None


def _select_boundary_worker_env(cfg: dict[str, Any]) -> str | None:
    from ..core.runner import env_python

    for env_name in ("align-qwen", "local-asr"):
        if env_python(cfg, env_name).is_file():
            return env_name
    return None


def score_word_streams(
    items: list[tuple[list[str], bool]],
    *,
    model_dir: str | Path | None = None,
    cfg: dict[str, Any] | None = None,
    scorer: BoundaryScorer | None = None,
    chunk_tokens: int = 400,
    overlap_tokens: int = 50,
) -> tuple[list[list[BoundaryProb] | None], str]:
    """Score per-word (p_hard, p_soft) boundary probabilities across one or more word streams.

    Returns (per_item_probs, scorer_mode). Never fails if optional model or worker env is absent.
    """
    if not items:
        return [], "none"
    if scorer is not None:
        out: list[list[BoundaryProb] | None] = []
        for words, cjk in items:
            try:
                raw = scorer(words, cjk)
            except Exception:
                raw = None
            if raw is not None and len(raw) == len(words):
                out.append([(float(p[0]), float(p[1])) for p in raw])
            else:
                out.append(None)
        mode = "neural:custom" if any(x is not None for x in out) else "acoustic_prosodic_fallback"
        return out, mode

    resolved_cfg = cfg
    if resolved_cfg is None:
        from ..core.config import load_config

        resolved_cfg = load_config()
    resolved_dir = resolve_boundary_model_dir(model_dir, resolved_cfg)
    if resolved_dir is None:
        return [None] * len(items), "acoustic_prosodic_fallback"
    worker_env = _select_boundary_worker_env(resolved_cfg)
    if worker_env is None:
        return [None] * len(items), "acoustic_prosodic_fallback"

    from ..core.runner import run_worker

    payload = {
        "model_path": str(resolved_dir),
        "items": [{"words": words, "cjk": cjk} for words, cjk in items],
        "chunk_tokens": chunk_tokens,
        "overlap_tokens": overlap_tokens,
        "onnx_provider": "cpu",
    }
    try:
        resp = run_worker(worker_env, "score_boundaries", payload, resolved_cfg, timeout=300.0)
    except Exception:
        return [None] * len(items), "acoustic_prosodic_fallback"

    raw_scores = resp.get("scores")
    if not isinstance(raw_scores, list) or len(raw_scores) != len(items):
        return [None] * len(items), "acoustic_prosodic_fallback"
    parsed: list[list[BoundaryProb] | None] = []
    for (words, _cjk), item_scores in zip(items, raw_scores, strict=True):
        if isinstance(item_scores, list) and len(item_scores) == len(words):
            parsed.append([(float(pair[0]), float(pair[1])) for pair in item_scores])
        else:
            parsed.append(None)
    if not any(x is not None for x in parsed):
        return parsed, "acoustic_prosodic_fallback"
    resolved_low = str(resolved_dir).lower()
    if "punctuation-restoration-base" in resolved_low:
        label = "punct-multilingual-base"
    elif "punctuation-restoration-small" in resolved_low:
        label = "punct-multilingual-small"
    else:
        label = resolved_dir.name
    return parsed, f"neural:{label}"


def resolve_sbd_model_path(
    model_path: str | Path | None = None,
    cfg: dict[str, Any] | None = None,
) -> Path | None:
    """Resolve an optional local ONNX sentence-boundary detection (SBD) model."""
    candidates: list[Path] = []
    if model_path:
        candidates.append(Path(model_path).expanduser())
    env_path = os.environ.get("SUBHUE_SBD_MODEL", "").strip()
    if env_path:
        candidates.append(Path(env_path).expanduser())
    if cfg:
        cfg_path = (cfg.get("resegment") or {}).get("sbd_model")
        if cfg_path:
            candidates.append(Path(str(cfg_path)).expanduser())
    cache_root = os.environ.get("SUBHUE_MODEL_CACHE", "").strip()
    if cache_root:
        sbd_dir = Path(cache_root).expanduser() / "sbd"
        if sbd_dir.is_dir():
            candidates.extend(sorted(sbd_dir.glob("*.onnx")))
    for cand in candidates:
        if cand.is_file():
            return cand
    return None


def needs_sbd_split(
    seg: Segment,
    *,
    max_duration_ms: int,
    max_chars: int,
) -> bool:
    """Return True only for overlong, punctuation-sparse segments suitable for SBD."""
    text = seg.text.strip()
    if len(text) < 4:
        return False
    dur = max(0, seg.end_ms - seg.start_ms)
    overlong = dur >= max_duration_ms or len(text) >= max_chars
    if not overlong:
        return False
    # Skip segments that already contain internal hard sentence endings.
    inner = text[:-1].rstrip()
    return not (_HARD_PUNCT_CHARS_RE.search(inner) or _ASCII_SENT_DOT_RE.search(inner))


def _run_onnx_sbd(text: str, model_path: Path) -> list[float] | None:
    try:
        import numpy as np  # ty: ignore[import-not-found]
        import onnxruntime as ort  # ty: ignore[import-not-found]
    except Exception:
        return None
    sess = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
    in_meta = sess.get_inputs()[0]
    in_name = in_meta.name
    out_name = sess.get_outputs()[0].name
    if "string" in str(in_meta.type).lower():
        inp = np.asarray([text], dtype=object)
    else:
        ids = np.asarray([[ord(ch) for ch in text]], dtype=np.int64)
        inp = ids
    raw = sess.run([out_name], {in_name: inp})[0]
    arr = np.asarray(raw, dtype=np.float32).reshape(-1)
    if arr.size < len(text):
        return None
    return [float(x) for x in arr[: len(text)].tolist()]


def detect_sentence_boundaries(
    text: str,
    *,
    model_path: Path | None = None,
    threshold: float = 0.5,
    runner: SbdRunner | None = None,
) -> list[int]:
    """Return 1-based end indices (exclusive) where sentence boundaries occur inside text."""
    if not text or len(text) < 4:
        return []
    probs: list[float] | None
    if runner is not None:
        probs = runner(text)
    elif model_path is not None:
        probs = _run_onnx_sbd(text, model_path)
    else:
        return []
    if not probs or len(probs) < len(text):
        return []
    boundaries: list[int] = []
    for idx in range(len(text) - 1):
        if float(probs[idx]) >= threshold:
            boundaries.append(idx + 1)
    return boundaries


def split_text_by_indices(text: str, boundary_indices: list[int]) -> list[str]:
    """Split text at sorted exclusive end indices, returning non-empty trimmed chunks."""
    if not boundary_indices:
        return [text.strip()] if text.strip() else []
    n = len(text)
    cuts = sorted({idx for idx in boundary_indices if 0 < idx < n})
    if not cuts:
        return [text.strip()] if text.strip() else []
    pieces: list[str] = []
    start = 0
    for cut in cuts:
        chunk = text[start:cut].strip()
        if chunk:
            pieces.append(chunk)
        start = cut
    tail = text[start:].strip()
    if tail:
        pieces.append(tail)
    return pieces if len(pieces) > 1 else ([text.strip()] if text.strip() else [])
