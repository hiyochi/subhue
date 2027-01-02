from __future__ import annotations

import math
import time
from typing import Any

from .common import (
    _apply_attn_impl,
    _fail,
    _load_wav_mono16,
    _ort_providers,
    _qwen_language_name,
    _resolve_cohere_asr_repo,
    _resolve_ct2_device_compute,
    _resolve_faster_whisper_model,
    _resolve_funasr_model,
    _resolve_funasr_nano_repo,
    _resolve_hf_model_path,
    _resolve_kanaria_repo,
    _resolve_moss_local_repo,
    _resolve_qwen_asr_repo,
    _resolve_torch_device,
    _resolve_torch_dtype,
    get_cached_model,
    put_cached_model,
)


def _task_transcribe_faster_whisper(payload: dict[str, Any]) -> dict[str, Any]:
    try:
        from faster_whisper import WhisperModel  # ty: ignore[import-not-found]
    except Exception as exc:
        _fail("DEPENDENCY_MISSING", f"faster-whisper unavailable: {exc}")
    model_name = str(payload.get("model") or "small")
    device, compute_type = _resolve_ct2_device_compute(payload)
    model = WhisperModel(_resolve_faster_whisper_model(model_name), device=device, compute_type=compute_type)
    transcribe_kwargs: dict[str, Any] = {
        "word_timestamps": True,
        "language": payload.get("language"),
        "vad_filter": bool(payload.get("vad_filter", True)),
        "condition_on_previous_text": bool(payload.get("condition_on_previous_text", False)),
    }
    if payload.get("hotwords"):
        transcribe_kwargs["hotwords"] = str(payload["hotwords"])
    segments, info = model.transcribe(
        _load_wav_mono16(str(payload["audio_path"])),
        **transcribe_kwargs,
    )
    out = []
    for seg in segments:
        words = [
            {
                "text": w.word,
                "start_ms": round(w.start * 1000),
                "end_ms": round(w.end * 1000),
                "confidence": float(w.probability) if w.probability is not None else None,
            }
            for w in (seg.words or [])
        ]
        out.append(
            {
                "start_ms": round(seg.start * 1000),
                "end_ms": round(seg.end * 1000),
                "text": seg.text.strip(),
                "language": info.language,
                "words": words,
            }
        )
    return {"segments": out, "language": info.language, "model": payload.get("model", "small")}


def _task_asr_funasr(payload: dict[str, Any]) -> dict[str, Any]:
    try:
        from funasr import AutoModel  # ty: ignore[import-not-found]
    except Exception as exc:
        _fail("DEPENDENCY_MISSING", f"funasr unavailable: {exc}")
    model_path = _resolve_funasr_model(str(payload.get("model") or "paraformer-zh"))
    vad_path = _resolve_funasr_model(str(payload.get("vad_model") or "fsmn-vad"))
    diarize = bool(payload.get("diarize"))
    model_kwargs: dict[str, Any] = {
        "model": model_path,
        "vad_model": vad_path,
        "hub": "hf",
        "disable_update": True,
    }
    requested_device = str(payload.get("device") or "").strip().lower()
    if requested_device and requested_device != "auto":
        model_kwargs["device"] = requested_device
    else:
        try:
            import torch  # ty: ignore[import-not-found]

            model_kwargs["device"] = _resolve_torch_device(requested_device, torch)
        except Exception:
            pass
    gen_kwargs: dict[str, Any] = {"input": payload["audio_path"], "pred_timestamp": True}
    if payload.get("hotword"):
        gen_kwargs["hotword"] = str(payload["hotword"])
    if diarize:
        spk_path = _resolve_funasr_model(str(payload.get("spk_model") or "cam++"))
        model_kwargs["spk_model"] = spk_path
        model_kwargs["spk_mode"] = str(payload.get("spk_mode") or "vad_segment")
        if payload.get("num_speakers") is not None:
            gen_kwargs["preset_spk_num"] = max(1, int(payload["num_speakers"]))
    model = AutoModel(**model_kwargs)
    res = model.generate(**gen_kwargs)
    return {"raw": res, "diarized": diarize}


def _apply_qwen_decode_guards(model: Any, payload: dict[str, Any]) -> dict[str, Any]:
    """Configure HuggingFace generation_config repetition guard when exposed by Qwen3ASRModel."""
    raw_penalty = payload.get("repetition_penalty")
    rep_penalty = 1.08 if raw_penalty is None else float(raw_penalty)
    applied: dict[str, Any] = {}
    inner = getattr(model, "model", None)
    gen_cfg = getattr(inner, "generation_config", None)
    if gen_cfg is None:
        return applied
    if rep_penalty > 1.0 and hasattr(gen_cfg, "repetition_penalty"):
        gen_cfg.repetition_penalty = rep_penalty
        applied["repetition_penalty"] = rep_penalty
    raw_ngram = payload.get("no_repeat_ngram_size")
    if raw_ngram is not None and int(raw_ngram) > 0 and hasattr(gen_cfg, "no_repeat_ngram_size"):
        gen_cfg.no_repeat_ngram_size = int(raw_ngram)
        applied["no_repeat_ngram_size"] = int(raw_ngram)
    return applied


def _task_qwen_asr(payload: dict[str, Any]) -> dict[str, Any]:
    try:
        import soundfile as sf  # ty: ignore[import-not-found]
        import torch  # ty: ignore[import-not-found]
        from qwen_asr import Qwen3ASRModel  # type: ignore
    except Exception as exc:
        _fail("DEPENDENCY_MISSING", f"qwen-asr unavailable: {exc}")
    repo_or_path = _resolve_qwen_asr_repo(payload.get("model_path"))
    model_path = _resolve_hf_model_path(repo_or_path, required=True)
    device = _resolve_torch_device(payload.get("device"), torch)
    dtype = _resolve_torch_dtype(payload.get("dtype"), device, torch)
    load_kwargs: dict[str, Any] = (
        {"device_map": f"{device}:0" if device == "cuda" else device, "dtype": dtype}
        if device.startswith("cuda")
        else {"device_map": device}
    )
    if dtype != torch.float32 and not device.startswith("cuda"):
        load_kwargs["dtype"] = dtype
    _apply_attn_impl(load_kwargs, payload)
    cache_key = (
        model_path,
        str(load_kwargs.get("device_map") or device),
        str(load_kwargs.get("dtype") or dtype),
        str(load_kwargs.get("attn_implementation") or ""),
    )
    t_load = time.perf_counter()
    cached = get_cached_model("qwen_asr", cache_key)
    model_cached = cached is not None
    if cached is not None:
        model = cached
    else:
        model = put_cached_model("qwen_asr", cache_key, Qwen3ASRModel.from_pretrained(model_path, **load_kwargs))
    decode_guards = _apply_qwen_decode_guards(model, payload)
    model_load_ms = round((time.perf_counter() - t_load) * 1000)
    lang_name = _qwen_language_name(payload.get("language"))
    audio_path = str(payload["audio_path"])
    duration_ms = 1000
    try:
        info = sf.info(audio_path)
        if info.frames > 0 and info.samplerate > 0:
            duration_ms = round(info.frames / info.samplerate * 1000)
    except Exception:
        pass
    context_text = str(payload.get("context") or "").strip()
    t_inf = time.perf_counter()
    result = model.transcribe(audio=audio_path, context=context_text, language=lang_name)
    inference_ms = round((time.perf_counter() - t_inf) * 1000)
    items = result if isinstance(result, list) else [result]
    segments: list[dict[str, Any]] = []
    detected_lang: str | None = None
    for item in items:
        text = str(getattr(item, "text", "") if not isinstance(item, dict) else item.get("text", "")).strip()
        lang = str(getattr(item, "language", "") if not isinstance(item, dict) else item.get("language", "")).strip()
        if lang and not detected_lang:
            detected_lang = lang
        if text:
            segments.append({"start_ms": 0, "end_ms": duration_ms, "text": text, "language": lang or None})
    return {
        "raw": {"segments": segments, "language": detected_lang},
        "decode_guards": decode_guards,
        "worker_metrics": {
            "model_load_ms": model_load_ms,
            "model_cached": model_cached,
            "inference_ms": inference_ms,
        },
    }


def _rms_frames(data: Any, lo_idx: int, hi_idx: int, frame_len: int) -> list[float]:
    seg = data[lo_idx:hi_idx]
    n_frames = len(seg) // frame_len
    if n_frames <= 0:
        return []
    try:
        import numpy as np  # ty: ignore[import-not-found]

        arr = np.asarray(seg[: n_frames * frame_len], dtype=np.float32).reshape(n_frames, frame_len)
        return np.sqrt(np.mean(arr * arr, axis=1)).tolist()
    except Exception:
        out: list[float] = []
        for i in range(n_frames):
            chunk = seg[i * frame_len : (i + 1) * frame_len]
            mean_sq = sum(float(x) * float(x) for x in chunk) / float(frame_len)
            out.append(math.sqrt(mean_sq))
        return out


def _find_energy_valley_ms(
    data: Any,
    sr: int,
    low_ms: int,
    high_ms: int,
    fallback_ms: int,
    *,
    frame_ms: int = 50,
    smooth_frames: int = 6,
) -> int:
    if sr <= 0 or high_ms <= low_ms:
        return fallback_ms
    lo_idx = max(0, min(len(data), int(low_ms / 1000.0 * sr)))
    hi_idx = max(lo_idx, min(len(data), int(high_ms / 1000.0 * sr)))
    frame_len = max(1, int(sr * frame_ms / 1000.0))
    rms = _rms_frames(data, lo_idx, hi_idx, frame_len)
    if not rms:
        return fallback_ms
    win = max(1, min(smooth_frames, len(rms)))
    if win > 1:
        half = win // 2
        smooth: list[float] = []
        for i in range(len(rms)):
            window = rms[max(0, i - half) : min(len(rms), i - half + win)]
            smooth.append(sum(window) / float(len(window)))
    else:
        smooth = rms
    best_frame = min(range(len(smooth)), key=smooth.__getitem__)
    return round((lo_idx + best_frame * frame_len + frame_len * 0.5) / sr * 1000.0)


def _plan_energy_valley_spans(
    data: Any,
    sr: int,
    chunk_ms: int,
    *,
    search_ms: int = 4_000,
    min_chunk_ms: int | None = None,
) -> list[tuple[int, int]]:
    dur_ms = int(len(data) / sr * 1000) if sr > 0 else 0
    if dur_ms <= 0:
        return []
    if dur_ms <= chunk_ms:
        return [(0, dur_ms)]
    min_ms = max(4_000, min_chunk_ms if min_chunk_ms is not None else chunk_ms // 2)
    spans: list[tuple[int, int]] = []
    start = 0
    while start < dur_ms:
        remaining = dur_ms - start
        if remaining <= int(chunk_ms * 1.15):
            if remaining < 2_000 and spans:
                spans[-1] = (spans[-1][0], dur_ms)
            else:
                spans.append((start, dur_ms))
            break
        target = start + chunk_ms
        low = max(start + min_ms, target - search_ms)
        high = min(dur_ms - 2_000, target + search_ms)
        cut = _find_energy_valley_ms(data, sr, low, high, target) if high > low else target
        cut = max(start + 2_000, min(dur_ms - 2_000, cut))
        spans.append((start, cut))
        start = cut
    return spans


def _chunk_active_stats(
    data: Any,
    sr: int,
    start_ms: int,
    end_ms: int,
    *,
    frame_ms: int = 100,
    active_rms: float = 0.03,
) -> tuple[float, float]:
    if sr <= 0 or end_ms <= start_ms:
        return 0.0, 0.0
    s_idx = max(0, min(len(data), int(start_ms / 1000.0 * sr)))
    e_idx = max(s_idx, min(len(data), int(end_ms / 1000.0 * sr)))
    frame_len = max(1, int(sr * frame_ms / 1000.0))
    rms = _rms_frames(data, s_idx, e_idx, frame_len)
    if not rms:
        return 0.0, 0.0
    active_count = sum(1 for v in rms if v > active_rms)
    return active_count * (frame_ms / 1000.0), active_count / float(len(rms))


def _count_meaningful_chars(text: str) -> int:
    return sum(1 for ch in text if ch.isalnum())


def _has_repetition_loop(text: str) -> bool:
    """Detect ASR repetition loops (repeated short n-grams or repeated sentence/phrase clauses)."""
    import re

    cleaned = " ".join((text or "").split())
    if len(cleaned) < 12:
        return False
    # Character/CJK short-loop check (e.g. "ああああ" or "そうですね" x4).
    if re.search(r"(.{2,8})\1{3,}", cleaned):
        return True
    # Word-phrase loop check (e.g. "Yeah, I'm starting to get jealous." x3+).
    words = [re.sub(r"^[^\w]+|[^\w]+$", "", w.lower()) for w in cleaned.split()]
    words = [w for w in words if w]
    if len(words) >= 6:
        for size in range(2, min(10, len(words) // 3) + 1):
            for idx in range(len(words) - size * 3 + 1):
                phrase = words[idx : idx + size]
                if words[idx + size : idx + size * 2] == phrase and words[idx + size * 2 : idx + size * 3] == phrase:
                    return True
    return False


def _is_collapsed_asr_chunk(
    data: Any,
    sr: int,
    start_ms: int,
    end_ms: int,
    text: str,
    *,
    min_active_ratio: float = 0.35,
    min_chars_per_active_sec: float = 0.8,
) -> tuple[bool, float, int]:
    active_sec, active_ratio = _chunk_active_stats(data, sr, start_ms, end_ms)
    n_chars = _count_meaningful_chars(text)
    if end_ms - start_ms < 6_000 or active_sec < 5.0 or active_ratio < min_active_ratio:
        return False, active_sec, n_chars
    threshold = max(4, int(active_sec * min_chars_per_active_sec))
    return n_chars < threshold, active_sec, n_chars


def _task_qwen_asr_chunks(payload: dict[str, Any]) -> dict[str, Any]:
    try:
        import numpy as np  # ty: ignore[import-not-found]
        import soundfile as sf  # ty: ignore[import-not-found]
        import torch  # ty: ignore[import-not-found]
        from qwen_asr import Qwen3ASRModel  # type: ignore
    except Exception as exc:
        _fail("DEPENDENCY_MISSING", f"qwen-asr unavailable: {exc}")
    repo_or_path = _resolve_qwen_asr_repo(payload.get("model_path"))
    model_path = _resolve_hf_model_path(repo_or_path, required=True)
    device = _resolve_torch_device(payload.get("device"), torch)
    dtype = _resolve_torch_dtype(payload.get("dtype"), device, torch)
    load_kwargs: dict[str, Any] = (
        {"device_map": f"{device}:0" if device == "cuda" else device, "dtype": dtype}
        if device.startswith("cuda")
        else {"device_map": device}
    )
    if dtype != torch.float32 and not device.startswith("cuda"):
        load_kwargs["dtype"] = dtype
    _apply_attn_impl(load_kwargs, payload)
    cache_key = (
        model_path,
        str(load_kwargs.get("device_map") or device),
        str(load_kwargs.get("dtype") or dtype),
        str(load_kwargs.get("attn_implementation") or ""),
    )
    t_load = time.perf_counter()
    cached = get_cached_model("qwen_asr", cache_key)
    model_cached = cached is not None
    if cached is not None:
        model = cached
    else:
        model = put_cached_model("qwen_asr", cache_key, Qwen3ASRModel.from_pretrained(model_path, **load_kwargs))
    decode_guards = _apply_qwen_decode_guards(model, payload)
    model_load_ms = round((time.perf_counter() - t_load) * 1000)
    lang_name = _qwen_language_name(payload.get("language"))
    audio_path = str(payload["audio_path"])
    chunk_ms = max(4_000, int(payload.get("chunk_ms") or 12_000))
    batch_size_raw = payload.get("batch_size")
    batch_size = max(1, int(batch_size_raw)) if batch_size_raw else (4 if device.startswith("cuda") else 1)
    t_prep = time.perf_counter()
    data, sr = sf.read(audio_path, dtype="float32")
    if getattr(data, "ndim", 1) > 1:
        data = np.mean(data, axis=1)
    dur_ms = int(len(data) / sr * 1000) if sr > 0 else 0
    if dur_ms <= 0:
        return {"chunks": [], "duration_ms": 0, "chunk_strategy": "energy_valley"}
    spans = _plan_energy_valley_spans(data, int(sr), chunk_ms)
    chunk_prep_ms = round((time.perf_counter() - t_prep) * 1000)
    chunks: list[dict[str, Any]] = []
    retried_chunks: list[dict[str, Any]] = []
    collapsed_chunks: list[dict[str, Any]] = []
    repeated_chunks: list[dict[str, Any]] = []
    warnings: list[str] = []

    context_text = str(payload.get("context") or "").strip()

    def _extract_item_text(item: Any) -> str:
        return str(getattr(item, "text", "") if not isinstance(item, dict) else item.get("text", "")).strip()

    def _slice_span(s: int, e: int) -> tuple[Any, int]:
        s_idx = max(0, min(len(data), int(s / 1000.0 * sr)))
        e_idx = max(s_idx + 1, min(len(data), int(e / 1000.0 * sr)))
        return (data[s_idx:e_idx], int(sr))

    def _run_span(s: int, e: int) -> str:
        res = model.transcribe(audio=_slice_span(s, e), context=context_text, language=lang_name)
        first = res[0] if isinstance(res, list) and res else res
        return _extract_item_text(first)

    def _run_batch(batch_spans: list[tuple[int, int]]) -> list[str]:
        if len(batch_spans) == 1:
            return [_run_span(batch_spans[0][0], batch_spans[0][1])]
        audio_batch = [_slice_span(s, e) for s, e in batch_spans]
        try:
            res = model.transcribe(audio=audio_batch, context=context_text, language=lang_name)
            items = list(res) if isinstance(res, (list, tuple)) else [res]
            if len(items) == len(batch_spans):
                return [_extract_item_text(it) for it in items]
        except Exception as exc:
            is_oom = "out of memory" in str(exc).lower() or type(exc).__name__ == "OutOfMemoryError"
            if is_oom and device.startswith("cuda"):
                try:
                    torch.cuda.empty_cache()
                except Exception:
                    pass
        return [_run_span(s, e) for s, e in batch_spans]

    def _process_result(s: int, e: int, text: str, depth: int = 0) -> None:
        collapsed, active_sec, n_chars = _is_collapsed_asr_chunk(data, int(sr), s, e, text)
        repeated = _has_repetition_loop(text)
        if (collapsed or repeated) and (e - s) >= 10_000 and depth < 2:
            mid = (s + e) // 2
            cut = _find_energy_valley_ms(data, int(sr), max(s + 4_000, mid - 3_000), min(e - 4_000, mid + 3_000), mid)
            if cut - s >= 4_000 and e - cut >= 4_000:
                retried_chunks.append(
                    {
                        "start_ms": s,
                        "end_ms": e,
                        "split_ms": cut,
                        "reason": "repetition_loop" if repeated else "collapsed",
                        "prev_chars": n_chars,
                        "active_sec": round(active_sec, 1),
                    }
                )
                _process_result(s, cut, _run_span(s, cut), depth + 1)
                _process_result(cut, e, _run_span(cut, e), depth + 1)
                return
        if collapsed:
            collapsed_chunks.append(
                {"start_ms": s, "end_ms": e, "chars": n_chars, "active_sec": round(active_sec, 1), "text": text}
            )
            warnings.append(
                f"qwen3-asr chunk {s}-{e}ms remained short ({n_chars} chars over {active_sec:.1f}s active audio)"
            )
        if repeated:
            repeated_chunks.append({"start_ms": s, "end_ms": e, "chars": n_chars, "text": text})
            warnings.append(f"qwen3-asr chunk {s}-{e}ms contains repetition loop; inspect before refine-timing")
        chunks.append({"start_ms": s, "end_ms": e, "text": text})

    t_inf = time.perf_counter()
    for offset in range(0, len(spans), batch_size):
        batch_spans = spans[offset : offset + batch_size]
        texts = _run_batch(batch_spans)
        for (s, e), text in zip(batch_spans, texts, strict=True):
            _process_result(s, e, text, 0)
    inference_ms = round((time.perf_counter() - t_inf) * 1000)
    return {
        "chunks": chunks,
        "duration_ms": dur_ms,
        "chunk_strategy": "energy_valley",
        "batch_size": batch_size,
        "retried_chunks": retried_chunks,
        "collapsed_chunks": collapsed_chunks,
        "repeated_chunks": repeated_chunks,
        "decode_guards": decode_guards,
        "warnings": warnings,
        "worker_metrics": {
            "model_load_ms": model_load_ms,
            "model_cached": model_cached,
            "chunk_prep_ms": chunk_prep_ms,
            "inference_ms": inference_ms,
        },
    }


_COHERE_SUPPORTED_LANGUAGES = frozenset(
    {"ar", "de", "el", "en", "es", "fr", "it", "ja", "ko", "nl", "pl", "pt", "vi", "zh"}
)


def _normalize_cohere_language(code: Any) -> str | None:
    if code is None:
        return None
    raw = str(code).strip().lower().replace("_", "-")
    if not raw or raw == "auto":
        return None
    if raw in _COHERE_SUPPORTED_LANGUAGES:
        return raw
    base = raw.split("-")[0]
    if base in _COHERE_SUPPORTED_LANGUAGES:
        return base
    _fail(
        "COHERE_UNSUPPORTED_LANGUAGE",
        f"cohere-asr does not support language {code!r}; supported: {sorted(_COHERE_SUPPORTED_LANGUAGES)}",
    )


def _task_transcribe_cohere_asr(payload: dict[str, Any]) -> dict[str, Any]:
    try:
        import soundfile as sf  # ty: ignore[import-not-found]
        import torch  # ty: ignore[import-not-found]
        from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor  # ty: ignore[import-not-found]
    except Exception as exc:
        _fail("DEPENDENCY_MISSING", f"transformers>=5.27.0 / torch / soundfile unavailable: {exc}")

    repo_or_path = _resolve_cohere_asr_repo(payload.get("model_path"))
    model_path = _resolve_hf_model_path(repo_or_path, required=True)
    language = _normalize_cohere_language(payload.get("language"))
    audio_path = str(payload["audio_path"])
    duration_ms = 0
    try:
        info = sf.info(audio_path)
        if info.frames > 0 and info.samplerate > 0:
            duration_ms = round(info.frames / info.samplerate * 1000)
    except Exception:
        pass

    device = _resolve_torch_device(payload.get("device"), torch)
    dtype = _resolve_torch_dtype(payload.get("dtype"), device, torch)
    load_kwargs: dict[str, Any] = {"dtype": dtype, "local_files_only": True}
    _apply_attn_impl(load_kwargs, payload)
    processor = AutoProcessor.from_pretrained(model_path, local_files_only=True)
    model = AutoModelForSpeechSeq2Seq.from_pretrained(model_path, **load_kwargs)
    model = model.to(device).eval()

    inputs = processor.apply_transcription_request(audio_path, language=language).to(device, dtype=dtype)
    with torch.inference_mode():
        outputs = model.generate(**inputs, return_alignment_logits=True)

    full_text = str(
        processor.decode(
            outputs.sequences,
            skip_special_tokens=True,
            audio_chunk_index=inputs["audio_chunk_index"],
        )[0]
    ).strip()
    chunk_transcripts = processor.decode(outputs.sequences, skip_special_tokens=True)

    words: list[dict[str, Any]] = []
    ts_error: str | None = None
    try:
        timestamps = processor.align_word_timestamps(
            chunk_transcripts,
            outputs.alignment_logits,
            inputs["attention_mask"],
            language=language,
            audio_chunk_index=inputs["audio_chunk_index"],
        )
        raw_chunks = timestamps[0].get("chunks", []) if isinstance(timestamps, list) and timestamps else []
        for item in raw_chunks:
            if not isinstance(item, dict):
                continue
            ts = item.get("timestamp")
            if not (isinstance(ts, (tuple, list)) and len(ts) == 2 and ts[0] is not None and ts[1] is not None):
                continue
            s_ms = max(0, round(float(ts[0]) * 1000))
            e_ms = max(s_ms, round(float(ts[1]) * 1000))
            words.append({"text": str(item.get("text") or ""), "start_ms": s_ms, "end_ms": e_ms, "confidence": None})
    except Exception as exc:
        ts_error = f"{type(exc).__name__}: {exc}"

    return {
        "text": full_text,
        "words": words,
        "duration_ms": duration_ms,
        "language": language,
        "model": repo_or_path,
        "ts_error": ts_error,
    }


def _load_moss_local_bundle(
    model_path: str, dtype: Any, device: str, attn_implementation: str | None = None
) -> tuple[Any, Any]:
    """Load MOSS-Transcribe-Diarize with native transformers classes (no trust_remote_code)."""
    import json
    from pathlib import Path

    from safetensors.torch import load_file  # ty: ignore[import-not-found]
    from transformers import (  # ty: ignore[import-not-found]
        GenerationConfig,
        MossTranscribeDiarizeConfig,
        MossTranscribeDiarizeForConditionalGeneration,
        MossTranscribeDiarizeProcessor,
        PreTrainedTokenizerFast,
    )
    from transformers.models.moss_transcribe_diarize.feature_extraction_moss_transcribe_diarize import (  # ty: ignore[import-not-found]
        MossTranscribeDiarizeFeatureExtractor,
    )

    snap = Path(model_path)
    cfg_path = snap / "config.json"
    raw_cfg = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.is_file() else {}
    is_legacy_repo = "adaptor_input_dim" in raw_cfg
    if not is_legacy_repo:
        processor = MossTranscribeDiarizeProcessor.from_pretrained(model_path, local_files_only=True)
        load_kwargs: dict[str, Any] = {"dtype": dtype, "local_files_only": True}
        if attn_implementation:
            load_kwargs["attn_implementation"] = attn_implementation
        model = (
            MossTranscribeDiarizeForConditionalGeneration.from_pretrained(model_path, **load_kwargs).to(device).eval()
        )
        return processor, model

    raw_cfg.pop("adaptor_input_dim", None)
    raw_cfg.pop("auto_map", None)
    config = MossTranscribeDiarizeConfig.from_dict(raw_cfg)
    fe = MossTranscribeDiarizeFeatureExtractor.from_pretrained(model_path, local_files_only=True)
    tok = PreTrainedTokenizerFast.from_pretrained(model_path, local_files_only=True)
    processor = MossTranscribeDiarizeProcessor(feature_extractor=fe, tokenizer=tok)
    chat_tpl = snap / "chat_template.jinja"
    if chat_tpl.is_file():
        processor.chat_template = chat_tpl.read_text(encoding="utf-8")

    state_dict: dict[str, Any] = {}
    for sf_file in sorted(snap.glob("*.safetensors")):
        for key, tensor in load_file(str(sf_file), device="cpu").items():
            new_key = key
            if new_key.startswith("model.whisper_encoder."):
                new_key = "model.audio_tower." + new_key[len("model.whisper_encoder.") :]
            elif new_key.startswith("model.vq_adaptor.layers.0."):
                new_key = "model.multi_modal_projector.linear_1." + new_key[len("model.vq_adaptor.layers.0.") :]
            elif new_key.startswith("model.vq_adaptor.layers.2."):
                new_key = "model.multi_modal_projector.linear_2." + new_key[len("model.vq_adaptor.layers.2.") :]
            elif new_key.startswith("model.vq_adaptor.layers.3."):
                new_key = "model.multi_modal_projector.norm." + new_key[len("model.vq_adaptor.layers.3.") :]
            state_dict[new_key] = tensor

    model = MossTranscribeDiarizeForConditionalGeneration(config)
    model.load_state_dict(state_dict, strict=False)
    model.tie_weights()
    if (snap / "generation_config.json").is_file():
        model.generation_config = GenerationConfig.from_pretrained(model_path, local_files_only=True)
    model = model.to(device=device, dtype=dtype).eval()
    return processor, model


_MOSS_LOCAL_DEFAULT_PROMPT = (
    "请将音频转写为文本，每一段需以起始时间戳和说话人编号（[S01]、[S02]、[S03]…）开头，"
    "正文为对应的语音内容，并在段末标注结束时间戳，以清晰标明该段语音范围。"
)


def _task_transcribe_moss_local(payload: dict[str, Any]) -> dict[str, Any]:
    """Local end-to-end ASR + speaker diarization via OpenMOSS-Team/MOSS-Transcribe-Diarize (0.9B, Apache-2.0)."""
    try:
        import soundfile as sf  # ty: ignore[import-not-found]
        import torch  # ty: ignore[import-not-found]
    except Exception as exc:
        _fail("DEPENDENCY_MISSING", f"transformers>=5.27.0 / torch / soundfile unavailable for moss-local: {exc}")

    repo_or_path = _resolve_moss_local_repo(payload.get("model_path"))
    model_path = _resolve_hf_model_path(repo_or_path, required=True)
    audio_path = str(payload["audio_path"])
    duration_ms = 0
    try:
        info = sf.info(audio_path)
        if info.frames > 0 and info.samplerate > 0:
            duration_ms = round(info.frames / info.samplerate * 1000)
    except Exception:
        pass

    device = _resolve_torch_device(payload.get("device"), torch)
    dtype = _resolve_torch_dtype(payload.get("dtype"), device, torch)
    attn_impl = str(payload.get("attn_implementation") or "").strip() or None
    processor, model = _load_moss_local_bundle(model_path, dtype, device, attn_implementation=attn_impl)
    prompt = str(payload.get("prompt") or _MOSS_LOCAL_DEFAULT_PROMPT)
    keywords = payload.get("keywords")
    if keywords:
        kw_str = ", ".join(str(k) for k in keywords) if isinstance(keywords, list) else str(keywords)
        if kw_str.strip():
            prompt = f"{prompt}热词提示：{kw_str}"
    req_kwargs: dict[str, Any] = {"return_tensors": "pt", "prompt": prompt}
    inputs = processor.apply_transcription_request(audio_path, **req_kwargs).to(device)
    if "input_features" in inputs and hasattr(inputs["input_features"], "to"):
        inputs["input_features"] = inputs["input_features"].to(dtype=dtype)
    max_new_tokens = max(256, int(payload.get("max_new_tokens") or 4096))
    with torch.inference_mode():
        generated = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
        )
    in_len = inputs["input_ids"].shape[1] if "input_ids" in inputs else 0
    trimmed = generated[:, in_len:] if in_len else generated
    raw_text = processor.decode(trimmed[0], skip_special_tokens=True, return_format="raw")
    parsed = processor.extract_speaker_dict(str(raw_text))
    segments: list[dict[str, Any]] = []
    if isinstance(parsed, list):
        for seg in parsed:
            if not isinstance(seg, dict):
                continue
            text = str(seg.get("Content") or "").strip()
            if not text:
                continue
            s_ms = max(0, round(float(seg.get("Start", 0.0)) * 1000.0))
            e_ms = max(s_ms, round(float(seg.get("End", 0.0)) * 1000.0))
            spk_idx = int(seg.get("Speaker", 0))
            segments.append({"start_ms": s_ms, "end_ms": e_ms, "speaker_id": f"spk_{spk_idx}", "text": text})
    elif str(parsed).strip():
        segments.append(
            {"start_ms": 0, "end_ms": max(0, duration_ms), "speaker_id": "spk_0", "text": str(parsed).strip()}
        )

    return {
        "segments": segments,
        "raw_text": str(raw_text),
        "duration_ms": duration_ms,
        "model": repo_or_path,
    }


def _task_transcribe_funasr_nano(payload: dict[str, Any]) -> dict[str, Any]:
    """Local multilingual ASR via FunAudioLLM/Fun-ASR-Nano-2512-hf (0.8B, Apache-2.0)."""
    try:
        import soundfile as sf  # ty: ignore[import-not-found]
        import torch  # ty: ignore[import-not-found]
        from transformers import (  # ty: ignore[import-not-found]
            FunAsrNanoForConditionalGeneration,
            FunAsrNanoProcessor,
        )
    except Exception as exc:
        _fail("DEPENDENCY_MISSING", f"transformers>=5.27.0 / torch / soundfile unavailable for funasr-nano: {exc}")

    repo_or_path = _resolve_funasr_nano_repo(payload.get("model_path"))
    model_path = _resolve_hf_model_path(repo_or_path, required=True)
    audio_path = str(payload["audio_path"])
    duration_ms = 0
    try:
        info = sf.info(audio_path)
        if info.frames > 0 and info.samplerate > 0:
            duration_ms = round(info.frames / info.samplerate * 1000)
    except Exception:
        pass
    samples = _load_wav_mono16(audio_path)
    device = _resolve_torch_device(payload.get("device"), torch)
    dtype = _resolve_torch_dtype(payload.get("dtype"), device, torch)
    processor = FunAsrNanoProcessor.from_pretrained(model_path, local_files_only=True)
    load_kwargs: dict[str, Any] = {"dtype": dtype, "local_files_only": True}
    _apply_attn_impl(load_kwargs, payload)
    model = FunAsrNanoForConditionalGeneration.from_pretrained(model_path, **load_kwargs).to(device).eval()
    req_kwargs: dict[str, Any] = {}
    lang_raw = payload.get("language")
    if lang_raw:
        req_kwargs["language"] = str(lang_raw)
    if payload.get("keywords"):
        req_kwargs["keywords"] = payload["keywords"]
    chunk_ms = max(10_000, min(30_000, int(payload.get("chunk_ms") or 25_000)))
    spans = _plan_energy_valley_spans(samples, 16000, chunk_ms) if duration_ms > chunk_ms else [(0, duration_ms)]
    max_new_tokens = max(128, int(payload.get("max_new_tokens") or 512))
    segments: list[dict[str, Any]] = []
    texts: list[str] = []
    for s_ms, e_ms in spans:
        s_idx = max(0, min(len(samples), int(s_ms / 1000.0 * 16000)))
        e_idx = max(s_idx + 1, min(len(samples), int(e_ms / 1000.0 * 16000)))
        chunk = samples[s_idx:e_idx]
        inputs = processor.apply_transcription_request(audio=chunk, **req_kwargs).to(device)
        if "input_features" in inputs and hasattr(inputs["input_features"], "to"):
            inputs["input_features"] = inputs["input_features"].to(dtype=dtype)
        chunk_max_tokens = min(max_new_tokens, max(128, int((e_ms - s_ms) / 1000.0 * 16)))
        with torch.inference_mode():
            generated = model.generate(
                **inputs,
                max_new_tokens=chunk_max_tokens,
                repetition_penalty=float(payload.get("repetition_penalty") or 1.05),
            )
        in_len = inputs["input_ids"].shape[1] if "input_ids" in inputs else 0
        trimmed = generated[:, in_len:] if in_len else generated
        piece = str(processor.decode(trimmed, skip_special_tokens=True, strip_prefix=True)[0]).strip()
        if piece:
            segments.append({"start_ms": s_ms, "end_ms": e_ms, "text": piece})
            texts.append(piece)
    text = " ".join(texts).strip()
    return {
        "segments": segments,
        "text": text,
        "duration_ms": duration_ms,
        "language": lang_raw,
        "model": repo_or_path,
        "chunk_strategy": "energy_valley" if len(spans) > 1 else "single",
        "chunks": len(spans),
    }


def _task_transcribe_kanaria(payload: dict[str, Any]) -> dict[str, Any]:
    """Japanese lightweight CPU RNN-T ONNX ASR via Parakeet-Inc/kanaria (Apache-2.0, ~275 MB INT8)."""
    try:
        from pathlib import Path

        import numpy as np  # ty: ignore[import-not-found]
        import onnxruntime as ort  # ty: ignore[import-not-found]
        import torch  # ty: ignore[import-not-found]
        import torchaudio  # ty: ignore[import-not-found]
    except Exception as exc:
        _fail("DEPENDENCY_MISSING", f"onnxruntime / torch / torchaudio / numpy unavailable for kanaria: {exc}")

    repo_or_path = _resolve_kanaria_repo(payload.get("model_path"))
    snap = Path(_resolve_hf_model_path(repo_or_path, required=True))
    model_dir = snap / "onnx" / "v1_0" if (snap / "onnx" / "v1_0").is_dir() else snap
    enc_path = model_dir / "encoder.q8.onnx"
    if not enc_path.is_file():
        enc_path = model_dir / "encoder.onnx"
    dec_path = model_dir / "decoder.onnx"
    join_path = model_dir / "joiner.onnx"
    tok_path = model_dir / "tokens.txt"
    for p in (enc_path, dec_path, join_path, tok_path):
        if not p.is_file():
            _fail("MODEL_NOT_CACHED", f"missing Kanaria ONNX file {p.name}; run `subhue models pull kanaria`")

    tokens = {
        int(i): tok
        for tok, i in (
            line.rsplit(" ", 1) for line in tok_path.read_text(encoding="utf-8").splitlines() if line.strip()
        )
    }
    ort_providers = _ort_providers(payload.get("onnx_provider") or "cpu", ort)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = max(1, int(payload.get("threads") or 4))
    enc_sess = ort.InferenceSession(str(enc_path), opts, providers=ort_providers)
    dec_opts = ort.SessionOptions()
    dec_opts.intra_op_num_threads = 1
    dec_sess = ort.InferenceSession(str(dec_path), dec_opts, providers=ort_providers)
    join_sess = ort.InferenceSession(str(join_path), dec_opts, providers=ort_providers)

    samples = np.asarray(_load_wav_mono16(str(payload["audio_path"])), dtype=np.float32)
    dur_ms = int(len(samples) / 16000 * 1000)
    if dur_ms <= 0 or not samples.any():
        return {"segments": [], "text": "", "duration_ms": dur_ms, "language": "ja", "model": repo_or_path}

    dec_cache: dict[tuple[int, int], Any] = {}

    def _predict(ctx: tuple[int, int]) -> Any:
        if ctx not in dec_cache:
            y = np.asarray([ctx], dtype=np.int64)
            dec_cache[ctx] = dec_sess.run(["decoder_out"], {"y": y})[0]
        return dec_cache[ctx]

    chunk_ms = max(10_000, min(55_000, int(payload.get("chunk_ms") or 25_000)))
    spans = _plan_energy_valley_spans(samples, 16000, chunk_ms) if dur_ms > chunk_ms else [(0, dur_ms)]
    frame_shift_ms = 40
    segments: list[dict[str, Any]] = []
    texts: list[str] = []

    for s_ms, e_ms in spans:
        s_idx = max(0, min(len(samples), int(s_ms / 1000.0 * 16000)))
        e_idx = max(s_idx + 1, min(len(samples), int(e_ms / 1000.0 * 16000)))
        seg_wav = samples[s_idx:e_idx]
        if not seg_wav.any():
            continue
        peak = float(np.max(np.abs(seg_wav)))
        if peak > 0:
            seg_wav = seg_wav * (0.9 / peak) if peak < 0.05 or peak > 1.0 else seg_wav
        feats = (
            torchaudio.compliance.kaldi.fbank(
                torch.from_numpy(seg_wav).unsqueeze(0),
                num_mel_bins=80,
                frame_length=25.0,
                frame_shift=10.0,
                dither=0.0,
                snip_edges=False,
                window_type="povey",
                preemphasis_coefficient=0.97,
                low_freq=20.0,
                high_freq=7600.0,
                sample_frequency=16000.0,
                use_energy=False,
            )
            .numpy()
            .astype(np.float32)
        )
        if feats.shape[0] < 10:
            continue
        enc_out, enc_lens = enc_sess.run(
            ["encoder_out", "encoder_out_lens"],
            {"x": feats[None], "x_lens": np.array([feats.shape[0]], dtype=np.int64)},
        )
        frames = enc_out[0, : int(enc_lens[0])]
        context = (-1, 0)
        dec_out = _predict(context)
        emitted: list[tuple[int, int]] = []
        for f_idx, frame in enumerate(frames):
            logit = join_sess.run(["logit"], {"encoder_out": frame[None], "decoder_out": dec_out})[0]
            tok = int(np.argmax(logit[0]))
            if tok != 0:
                emitted.append((tok, s_ms + f_idx * frame_shift_ms))
                context = (context[1], tok)
                dec_out = _predict(context)
        if not emitted:
            continue
        words: list[dict[str, Any]] = []
        for idx, (tok, t_ms) in enumerate(emitted):
            piece = tokens.get(tok, "").replace("\u2581", "")
            if not piece:
                continue
            next_ms = emitted[idx + 1][1] if idx + 1 < len(emitted) else min(e_ms, t_ms + frame_shift_ms * 4)
            words.append({"text": piece, "start_ms": t_ms, "end_ms": max(t_ms + 40, min(e_ms, next_ms))})
        seg_text = "".join(tokens.get(tok, "") for tok, _ in emitted).replace("\u2581", " ").strip()
        if seg_text:
            segments.append({"start_ms": s_ms, "end_ms": e_ms, "text": seg_text, "words": words})
            texts.append(seg_text)

    return {
        "segments": segments,
        "text": " ".join(texts).strip(),
        "duration_ms": dur_ms,
        "language": "ja",
        "model": repo_or_path,
        "chunk_strategy": "energy_valley" if len(spans) > 1 else "single",
        "chunks": len(spans),
    }
