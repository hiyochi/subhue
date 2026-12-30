from __future__ import annotations

from typing import Any

from .common import _fail, _load_wav_mono16, _resolve_ct2_device_compute, _resolve_faster_whisper_model

_WHISPER_HOP_MS = 20.0
_MAX_CHUNK_FRAMES = 3000  # 30 s at 100 fps mel frames


def _build_tokenizer(model: Any, language: str | None) -> Any:
    from faster_whisper.tokenizer import Tokenizer  # ty: ignore[import-not-found]

    lang = (language or "").strip().lower().split("-")[0] or "en"
    try:
        return Tokenizer(
            model.hf_tokenizer,
            model.model.is_multilingual,
            task="transcribe",
            language=lang if model.model.is_multilingual else None,
        )
    except Exception:
        return Tokenizer(
            model.hf_tokenizer,
            model.model.is_multilingual,
            task="transcribe",
            language=None,
        )


def _align_single_span(
    model: Any,
    tokenizer: Any,
    samples: Any,
    sr: int,
    text: str,
    start_ms: int,
    end_ms: int,
    *,
    pad_ms: int = 250,
    median_filter_width: int = 7,
) -> list[dict[str, Any]]:
    import numpy as np  # ty: ignore[import-not-found]

    total_samples = len(samples)
    win_start_ms = max(0, start_ms - pad_ms)
    win_end_ms = min(round(total_samples / sr * 1000.0), end_ms + pad_ms)
    if win_end_ms <= win_start_ms:
        return []
    s_idx = max(0, min(total_samples, int(win_start_ms / 1000.0 * sr)))
    e_idx = max(s_idx, min(total_samples, int(win_end_ms / 1000.0 * sr)))
    clip = np.asarray(samples[s_idx:e_idx], dtype=np.float32)
    if clip.size < int(sr * 0.08):
        return []

    features = model.feature_extractor(clip)
    num_frames = min(int(features.shape[-1]), _MAX_CHUNK_FRAMES)
    if num_frames <= 0:
        return []
    encoder_output = model.encode(features[:, :num_frames])
    text_tokens = list(tokenizer.encode(" " + text.strip()))
    if not text_tokens:
        return []

    result = model.model.align(
        encoder_output,
        tokenizer.sot_sequence,
        [text_tokens],
        num_frames,
        median_filter_width=median_filter_width,
    )
    if not result:
        return []
    item = result[0]
    alignments = getattr(item, "alignments", None) or []
    if not alignments:
        return []
    word_list, word_tokens = tokenizer.split_to_word_tokens(text_tokens + [tokenizer.eot])
    token_scores = list(getattr(item, "text_token_probs", None) or [])

    # Map each text token index to aligned mel frame index (each Whisper token frame ≈ 20 ms).
    frame_by_tok: dict[int, int] = {}
    for text_idx, time_idx in alignments:
        ti = int(text_idx)
        if ti < len(text_tokens) and ti not in frame_by_tok:
            frame_by_tok[ti] = int(time_idx)

    # Group aligned frames per decoded word chunk.
    out: list[dict[str, Any]] = []
    tok_cursor = 0
    prev_end_ms = win_start_ms
    for word_text, w_toks in zip(word_list, word_tokens, strict=True):
        clean = str(word_text).strip()
        n_wt = len(w_toks)
        tok_range = range(tok_cursor, min(tok_cursor + n_wt, len(text_tokens)))
        tok_cursor += n_wt
        if not clean:
            continue
        frames = [frame_by_tok[i] for i in tok_range if i in frame_by_tok]
        if not frames:
            continue
        raw_s = win_start_ms + round(frames[0] * _WHISPER_HOP_MS)
        raw_e = win_start_ms + round((frames[-1] + 1) * _WHISPER_HOP_MS)
        # Keep token times anchored inside segment neighborhood while preserving monotonicity.
        s_ms = max(prev_end_ms, min(win_end_ms, raw_s))
        e_ms = max(s_ms, min(win_end_ms, raw_e))
        prev_end_ms = e_ms
        probs = [float(token_scores[i]) for i in tok_range if i < len(token_scores)]
        conf = sum(probs) / len(probs) if probs else None
        out.append({"text": clean, "start_ms": s_ms, "end_ms": e_ms, "confidence": conf})
    return out


def _is_collapsed_span(words: list[dict[str, Any]], seg_start_ms: int, seg_end_ms: int) -> bool:
    if not words:
        return True
    dur = max(0, seg_end_ms - seg_start_ms)
    span = max(int(w["end_ms"]) for w in words) - min(int(w["start_ms"]) for w in words)
    if dur >= 400 and span < 80:
        return True
    if len(words) >= 3:
        zero_cnt = sum(1 for w in words if int(w["end_ms"]) <= int(w["start_ms"]))
        if zero_cnt / len(words) > 0.8:
            return True
    return False


def _task_align_whisper_dtw(payload: dict[str, Any]) -> dict[str, Any]:
    """Teacher-forced Whisper cross-attention DTW alignment via faster-whisper/ctranslate2."""
    try:
        from faster_whisper import WhisperModel  # ty: ignore[import-not-found]
    except Exception as exc:
        _fail("DEPENDENCY_MISSING", f"faster-whisper unavailable: {exc}")

    audio_path = str(payload.get("audio_path") or "")
    items = payload.get("items") or []
    if not audio_path or not items:
        return {"available": True, "results": []}

    model_name = str(payload.get("model") or "small")
    device, compute_type = _resolve_ct2_device_compute(payload)
    model = WhisperModel(_resolve_faster_whisper_model(model_name), device=device, compute_type=compute_type)
    if not (hasattr(model, "encode") and hasattr(model, "feature_extractor") and hasattr(model.model, "align")):
        return {
            "available": False,
            "reason": "installed faster-whisper/ctranslate2 lacks encoder cross-attention align()",
            "results": [],
        }

    samples = _load_wav_mono16(audio_path)
    sr = 16000
    pad_ms = int(payload.get("pad_ms") or 250)
    retry_pad_ms = int(payload.get("retry_pad_ms") or 800)
    default_lang = payload.get("language")
    tokenizer_cache: dict[str | None, Any] = {}

    results: list[dict[str, Any]] = []
    for item in items:
        seg_id = item.get("segment_id")
        text = str(item.get("text") or "").strip()
        start_ms = max(0, int(item.get("offset_ms", 0)))
        end_ms = max(start_ms, int(item.get("end_ms", start_ms)))
        lang = item.get("language") or default_lang
        if not text:
            results.append({"segment_id": seg_id, "words": [], "method": "whisper_cross_attention"})
            continue
        if lang not in tokenizer_cache:
            tokenizer_cache[lang] = _build_tokenizer(model, lang)
        tokenizer = tokenizer_cache[lang]
        try:
            words = _align_single_span(model, tokenizer, samples, sr, text, start_ms, end_ms, pad_ms=pad_ms)
            retried = False
            if _is_collapsed_span(words, start_ms, end_ms):
                retried = True
                retry_words = _align_single_span(
                    model,
                    tokenizer,
                    samples,
                    sr,
                    text,
                    start_ms,
                    end_ms,
                    pad_ms=retry_pad_ms,
                    median_filter_width=5,
                )
                if retry_words and not _is_collapsed_span(retry_words, start_ms, end_ms):
                    words = retry_words
            results.append(
                {
                    "segment_id": seg_id,
                    "words": words,
                    "method": "whisper_cross_attention",
                    "retried": retried,
                }
            )
        except Exception as exc:
            results.append(
                {
                    "segment_id": seg_id,
                    "words": [],
                    "method": "whisper_cross_attention",
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )
    return {"available": True, "model": model_name, "results": results}
