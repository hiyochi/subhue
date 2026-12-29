from __future__ import annotations

import os
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

from ..schema.ir import Segment

_HARD_PUNCT_CHARS_RE = re.compile(r"[。！？!?；;]")
_ASCII_SENT_DOT_RE = re.compile(r"\.(?![0-9])(?=\s|$)")

SbdRunner = Callable[[str], list[float]]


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
