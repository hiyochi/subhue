from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any

from .common import (
    _fail,
    _ort_providers,
    _resolve_hf_model_path,
    get_cached_model,
    last_model_cache_hit,
    put_cached_model,
)

DEFAULT_BOUNDARY_REPO = "Horizon-Labs/punctuation-restoration-small"
_STRIP_MARKS_RE = re.compile(r"[.,;:!?。，、；：！？؟،¿¡…।॥۔።፣፧]")
_HARD_LABELS = frozenset({".", "?", "!", "。", "？", "！", "।", "॥", "۔", "؟", "።"})
_SOFT_LABELS = frozenset({",", ":", "-", ";", "，", "：", "；", "،", "፣"})


def _strip_existing_marks(text: str) -> str:
    """Strip punctuation marks except ., : surrounded by digits (matches Horizon-Labs model training)."""

    def _replace(match: re.Match[str]) -> str:
        ch = match.group()
        start = match.start()
        if ch in ".,:" and 0 < start < len(text) - 1 and text[start - 1].isdigit() and text[start + 1].isdigit():
            return ch
        return ""

    return _STRIP_MARKS_RE.sub(_replace, text)


def _join_cleaned_words(words: list[str], *, cjk: bool) -> tuple[str, list[int | None]]:
    """Clean words, join them into a single text string, and record each word's exclusive char end."""
    parts: list[str] = []
    word_ends: list[int | None] = []
    cursor = 0
    for raw in words:
        cleaned = re.sub(r"\s+", "", _strip_existing_marks(str(raw or "")))
        if not cleaned or not any(ch.isalnum() for ch in cleaned):
            word_ends.append(None)
            continue
        if parts and not cjk:
            parts.append(" ")
            cursor += 1
        parts.append(cleaned)
        cursor += len(cleaned)
        word_ends.append(cursor)
    return "".join(parts), word_ends


def _resolve_special_token_id(
    tokenizer: Any,
    tok_cfg: dict[str, Any],
    model_cfg: dict[str, Any],
    *,
    role_keys: tuple[str, ...],
    cfg_id_keys: tuple[str, ...],
    fallback: int,
) -> int:
    for key in role_keys:
        val = tok_cfg.get(key)
        content = val.get("content") if isinstance(val, dict) else val
        if isinstance(content, str) and content:
            tid = tokenizer.token_to_id(content)
            if tid is not None:
                return int(tid)
    for key in cfg_id_keys:
        val = model_cfg.get(key)
        if isinstance(val, int):
            return val
    return fallback


def _softmax_rows(logits: Any, np_mod: Any) -> Any:
    shifted = logits - np_mod.max(logits, axis=-1, keepdims=True)
    exp = np_mod.exp(shifted)
    return exp / np_mod.sum(exp, axis=-1, keepdims=True)


def _load_boundary_model(model_dir: Path, onnx_provider: str) -> tuple[Any, Any, dict[str, Any]]:
    try:
        import onnxruntime as ort  # ty: ignore[import-not-found]
    except Exception as exc:
        _fail("DEPENDENCY_MISSING", f"onnxruntime unavailable: {exc}")

    onnx_candidates = (
        model_dir / "onnx" / "model_quantized.onnx",
        model_dir / "onnx" / "model.onnx",
        model_dir / "model_quantized.onnx",
        model_dir / "model.onnx",
    )
    onnx_path = next((p for p in onnx_candidates if p.is_file()), None)
    if onnx_path is None:
        _fail("MODEL_NOT_CACHED", f"no ONNX punctuation model found in {model_dir}")
    tok_path = model_dir / "tokenizer.json"
    cfg_path = model_dir / "config.json"
    if not tok_path.is_file() or not cfg_path.is_file():
        _fail("MODEL_NOT_CACHED", f"tokenizer.json or config.json missing in {model_dir}")

    cache_key = (str(onnx_path), str(tok_path), str(onnx_provider or "cpu").lower())
    cached = get_cached_model("score_boundaries", cache_key)
    if cached is not None:
        return cached

    try:
        from tokenizers import Tokenizer  # ty: ignore[import-not-found]
    except Exception as exc:
        _fail("DEPENDENCY_MISSING", f"tokenizers library unavailable: {exc}")

    tokenizer = Tokenizer.from_file(str(tok_path))
    if hasattr(tokenizer, "no_padding"):
        tokenizer.no_padding()
    if hasattr(tokenizer, "no_truncation"):
        tokenizer.no_truncation()

    model_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    tok_cfg_path = model_dir / "tokenizer_config.json"
    tok_cfg = json.loads(tok_cfg_path.read_text(encoding="utf-8")) if tok_cfg_path.is_file() else {}

    # Prefer tokenizer_config.json special-token mapping (e.g. mmBERT maps cls_token=<bos>, sep_token=<eos>,
    # whereas config.json sets cls_token_id=1 equal to eos_token_id).
    cls_id = _resolve_special_token_id(
        tokenizer,
        tok_cfg,
        model_cfg,
        role_keys=("cls_token", "bos_token"),
        cfg_id_keys=("bos_token_id", "cls_token_id"),
        fallback=2,
    )
    sep_id = _resolve_special_token_id(
        tokenizer,
        tok_cfg,
        model_cfg,
        role_keys=("sep_token", "eos_token"),
        cfg_id_keys=("eos_token_id", "sep_token_id"),
        fallback=1,
    )
    id2label = {int(k): str(v) for k, v in (model_cfg.get("id2label") or {}).items()}
    hard_ids = sorted(k for k, v in id2label.items() if v in _HARD_LABELS)
    soft_ids = sorted(k for k, v in id2label.items() if v in _SOFT_LABELS)
    session = ort.InferenceSession(str(onnx_path), providers=_ort_providers(onnx_provider or "cpu", ort))
    meta = {
        "cls_id": cls_id,
        "sep_id": sep_id,
        "hard_ids": hard_ids,
        "soft_ids": soft_ids,
        "inputs": [(inp.name, str(inp.type).lower()) for inp in session.get_inputs()],
        "output_name": session.get_outputs()[0].name,
    }
    bundle = (tokenizer, session, meta)
    put_cached_model("score_boundaries", cache_key, bundle)
    return bundle


def _score_text_char_ends(
    text: str,
    *,
    tokenizer: Any,
    session: Any,
    meta: dict[str, Any],
    np_mod: Any,
    chunk_tokens: int,
    overlap_tokens: int,
) -> dict[int, tuple[float, float]]:
    if not text:
        return {}
    enc = tokenizer.encode(text, add_special_tokens=False)
    ids = list(enc.ids)
    offsets = list(enc.offsets)
    if not ids:
        return {}
    cls_id = int(meta["cls_id"])
    sep_id = int(meta["sep_id"])
    hard_ids = list(meta["hard_ids"])
    soft_ids = list(meta["soft_ids"])
    input_specs: list[tuple[str, str]] = list(meta["inputs"])
    out_name = str(meta["output_name"])

    out: dict[int, tuple[float, float]] = {}
    start = 0
    step_overlap = max(0, min(overlap_tokens, chunk_tokens // 3))
    while start < len(ids):
        end = min(len(ids), start + chunk_tokens)
        seq = [cls_id, *ids[start:end], sep_id]
        feeds: dict[str, Any] = {}
        for name, dtype_str in input_specs:
            np_dtype = np_mod.int32 if "int32" in dtype_str else np_mod.int64
            if name == "input_ids":
                feeds[name] = np_mod.asarray([seq], dtype=np_dtype)
            elif name == "attention_mask":
                feeds[name] = np_mod.ones((1, len(seq)), dtype=np_dtype)
            elif name == "token_type_ids":
                feeds[name] = np_mod.zeros((1, len(seq)), dtype=np_dtype)
            else:
                feeds[name] = np_mod.asarray([seq], dtype=np_dtype)
        raw_logits = session.run([out_name], feeds)[0]
        token_logits = np_mod.asarray(raw_logits, dtype=np_mod.float32)[0, 1:-1]
        probs = _softmax_rows(token_logits, np_mod)
        keep_to = end if end == len(ids) else end - step_overlap
        if keep_to <= start:
            keep_to = end
        for k in range(start, keep_to):
            s, e = offsets[k]
            if e <= s or s >= len(text):
                continue
            slice_txt = text[s : min(e, len(text))]
            trimmed_len = len(slice_txt.rstrip())
            if trimmed_len <= 0:
                continue
            eff_end = s + trimmed_len
            row = probs[k - start]
            p_hard = float(sum(float(row[i]) for i in hard_ids if i < len(row)))
            p_soft = float(sum(float(row[i]) for i in soft_ids if i < len(row)))
            out[eff_end] = (min(1.0, max(0.0, p_hard)), min(1.0, max(0.0, p_soft)))
        if end == len(ids):
            break
        start = keep_to
    return out


def _task_score_boundaries(payload: dict[str, Any]) -> dict[str, Any]:
    """Score per-word (p_hard, p_soft) boundary probabilities with a multilingual ONNX model."""
    try:
        import numpy as np  # ty: ignore[import-not-found]
    except Exception as exc:
        _fail("DEPENDENCY_MISSING", f"numpy unavailable: {exc}")

    items = payload.get("items")
    if not isinstance(items, list):
        _fail("WORKER_BAD_REQUEST", "score_boundaries requires 'items': [{'words': [...], 'cjk': bool}]")

    raw_model = str(payload.get("model_path") or DEFAULT_BOUNDARY_REPO)
    model_path = Path(_resolve_hf_model_path(raw_model, required=True))
    if model_path.is_file():
        model_path = model_path.parent.parent if model_path.parent.name == "onnx" else model_path.parent

    chunk_tokens = max(32, int(payload.get("chunk_tokens", 400)))
    overlap_tokens = max(0, int(payload.get("overlap_tokens", 50)))
    onnx_provider = str(payload.get("onnx_provider") or "cpu")

    t_load = time.perf_counter()
    tokenizer, session, meta = _load_boundary_model(model_path, onnx_provider)
    load_ms = round((time.perf_counter() - t_load) * 1000)
    model_cached = last_model_cache_hit("score_boundaries")

    t_infer = time.perf_counter()
    results: list[list[list[float]]] = []
    for item in items:
        if not isinstance(item, dict):
            results.append([])
            continue
        words = [str(w) for w in (item.get("words") or [])]
        cjk = bool(item.get("cjk", False))
        if not words:
            results.append([])
            continue
        joined, word_ends = _join_cleaned_words(words, cjk=cjk)
        end_probs = _score_text_char_ends(
            joined,
            tokenizer=tokenizer,
            session=session,
            meta=meta,
            np_mod=np,
            chunk_tokens=chunk_tokens,
            overlap_tokens=overlap_tokens,
        )
        word_probs: list[list[float]] = []
        for we in word_ends:
            if we is None:
                word_probs.append([0.0, 0.0])
            else:
                ph, ps = end_probs.get(we, (0.0, 0.0))
                word_probs.append([round(ph, 5), round(ps, 5)])
        results.append(word_probs)
    infer_ms = round((time.perf_counter() - t_infer) * 1000)
    return {
        "scores": results,
        "model_path": str(model_path),
        "worker_metrics": {
            "load_ms": load_ms,
            "inference_ms": infer_ms,
            "model_cached": model_cached,
            "doc_count": len(items),
        },
    }
