from __future__ import annotations

import os
import shutil
import struct
import wave
from collections.abc import Callable
from pathlib import Path
from typing import Any

from .common import (
    _fail,
    _ort_providers,
    _qwen_language_name,
    _resolve_hf_model_path,
    get_cached_model,
    last_model_cache_hit,
    put_cached_model,
)

DEFAULT_AUDIO_SEPARATOR_MODEL = "UVR-MDX-NET-Voc_FT.onnx"

_AUDIO_SEPARATOR_MODEL_ALIASES = {
    "mdx": "UVR-MDX-NET-Voc_FT.onnx",
    "mdx-net": "UVR-MDX-NET-Voc_FT.onnx",
    "bs-roformer": "model_bs_roformer_ep_317_sdr_12.9755.ckpt",
    "bs_roformer": "model_bs_roformer_ep_317_sdr_12.9755.ckpt",
    "mel-band-roformer": "vocals_mel_band_roformer.ckpt",
    "mel_band_roformer": "vocals_mel_band_roformer.ckpt",
    "melband-roformer": "vocals_mel_band_roformer.ckpt",
    "melband-roformer-bleedless": "mel_band_roformer_kim_ft2_bleedless_unwa.ckpt",
}


def _resolve_audio_separator_model(model_filename: str | None) -> str:
    raw = str(model_filename or DEFAULT_AUDIO_SEPARATOR_MODEL).strip()
    if not raw:
        return DEFAULT_AUDIO_SEPARATOR_MODEL
    return _AUDIO_SEPARATOR_MODEL_ALIASES.get(raw.lower(), raw)


def _normalize_vocal_sep_engine(value: Any) -> str:
    raw = str(value or "demucs").strip().lower()
    if raw in {"demucs", "htdemucs"}:
        return "demucs"
    if raw in {"audio-separator", "audio_separator", "mdx", "mdx-net"}:
        return "audio-separator"
    _fail("UNKNOWN_VOCAL_SEP_ENGINE", f"unknown vocal separation engine: {value!r}")


def _realign_tokens_to_text(words: list[dict[str, Any]], text: str) -> list[dict[str, Any]]:
    """Split merged/de-hyphenated aligner tokens back onto whitespace-delimited source tokens."""
    if not words or not text.strip():
        return words
    src_tokens = text.split()
    if len(src_tokens) <= 1:
        return words
    norm = lambda s: "".join(ch.lower() for ch in s if ch.isalnum())
    src_norms = [norm(t) for t in src_tokens]
    if any(not n for n in src_norms):
        return words
    word_norms = [norm(str(w.get("text", ""))) for w in words]
    if "".join(src_norms) != "".join(word_norms):
        return words
    # If token boundaries already match the source tokens, keep original timings directly.
    if src_norms == word_norms:
        return [{**w, "text": src_tokens[i]} for i, w in enumerate(words)]
    # Build character-level timeline from aligner words.
    char_times: list[tuple[int, int]] = []
    for w in words:
        wn = norm(str(w.get("text", "")))
        if not wn:
            continue
        st = int(w["start_ms"])
        et = max(st, int(w["end_ms"]))
        k = len(wn)
        for idx in range(k):
            cs = round(st + (et - st) * idx / k)
            ce = round(st + (et - st) * (idx + 1) / k)
            char_times.append((cs, max(cs, ce)))
    rebuilt: list[dict[str, Any]] = []
    cursor = 0
    for tok, tn in zip(src_tokens, src_norms, strict=True):
        k = len(tn)
        span = char_times[cursor : cursor + k]
        cursor += k
        start_ms = span[0][0]
        end_ms = max(start_ms, span[-1][1])
        rebuilt.append({"text": tok, "start_ms": start_ms, "end_ms": end_ms})
    return rebuilt


def _clamp_word_dicts(words: list[dict[str, Any]], start_bound: int, end_bound: int | None) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for w in words:
        st = max(start_bound, int(w["start_ms"]))
        et = max(st, int(w["end_ms"]))
        if end_bound is not None:
            st = min(end_bound, st)
            et = max(st, min(end_bound, et))
        out.append({**w, "start_ms": st, "end_ms": et})
    return out


def _align_items_to_dicts(aligned_result: Any, *, offset_ms: int = 0) -> list[dict[str, Any]]:
    words: list[dict[str, Any]] = []
    raw_items = getattr(aligned_result, "items", aligned_result) or []
    for it in raw_items:
        if isinstance(it, dict):
            text = str(it.get("text") or it.get("word") or "")
            start_ms = round(float(it.get("start_ms", float(it.get("start_time", 0)) * 1000))) + offset_ms
            end_ms = round(float(it.get("end_ms", float(it.get("end_time", 0)) * 1000))) + offset_ms
        else:
            text = str(getattr(it, "text", ""))
            st = float(getattr(it, "start_time", 0.0))
            et = float(getattr(it, "end_time", st))
            start_ms = round(st * 1000) + offset_ms
            end_ms = round(et * 1000) + offset_ms
        words.append({"text": text, "start_ms": max(0, start_ms), "end_ms": max(start_ms, end_ms)})
    return words


def _align_window_batch(align: Callable[[dict[str, Any]], dict[str, Any]], payload: dict[str, Any]) -> dict[str, Any]:
    windows = payload.get("windows")
    if windows is None:
        return align(payload)
    results = []
    for window in windows:
        results.extend(align(window)["results"])
    return {"results": results}


def _load_qwen_aligner(model_path_override: str | None) -> Callable[[dict[str, Any]], dict[str, Any]]:
    try:
        import numpy as np  # ty: ignore[import-not-found]
        import soundfile as sf  # ty: ignore[import-not-found]
        import torch  # ty: ignore[import-not-found]
        from qwen_asr import Qwen3ForcedAligner  # type: ignore
    except Exception as exc:
        _fail("DEPENDENCY_MISSING", f"qwen-asr unavailable: {exc}")
    repo_or_path = model_path_override or "Qwen/Qwen3-ForcedAligner-0.6B"
    model_path = _resolve_hf_model_path(repo_or_path, required=True)
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32
    cache_key = (model_path, device, str(dtype))
    cached = get_cached_model("align_qwen", cache_key)
    if cached is not None:
        aligner = cached
    else:
        load_kwargs: dict[str, Any] = (
            {"device_map": device, "dtype": dtype} if device.startswith("cuda") else {"device_map": "cpu"}
        )
        aligner = put_cached_model(
            "align_qwen", cache_key, Qwen3ForcedAligner.from_pretrained(model_path, **load_kwargs)
        )
    audio_cache: dict[str, tuple[Any, int]] = {}

    def _load_audio(path: str) -> tuple[Any, int]:
        if path not in audio_cache:
            data, sr = sf.read(path, dtype="float32")
            if getattr(data, "ndim", 1) > 1:
                data = np.mean(data, axis=1)
            audio_cache[path] = (data, int(sr))
        return audio_cache[path]

    def _slice_audio(path: str, start_ms: int, end_ms: int | None) -> tuple[Any, int]:
        data, sr = _load_audio(path)
        s_idx = max(0, min(len(data), int(start_ms / 1000.0 * sr)))
        e_idx = len(data) if end_ms is None else max(s_idx + 1, min(len(data), int(end_ms / 1000.0 * sr)))
        return (data[s_idx:e_idx], sr)

    def _align_joint_items(
        win_path: str, win_start: int, win_end: int | None, win_items: list[dict[str, Any]], lang: str
    ) -> list[dict[str, Any]]:
        seg_texts = [str(it.get("text", "")) for it in win_items]
        joined = " ".join(t for t in seg_texts if t.strip())
        if not joined:
            return [{"segment_id": it["segment_id"], "words": []} for it in win_items]
        clip = _slice_audio(win_path, win_start, win_end)
        aligned_list = aligner.align(audio=clip, text=joined, language=lang)
        all_words = _align_items_to_dicts(aligned_list[0], offset_ms=win_start) if aligned_list else []
        if win_end is not None:
            for w in all_words:
                w["start_ms"] = max(win_start, min(win_end, w["start_ms"]))
                w["end_ms"] = max(w["start_ms"], min(win_end, w["end_ms"]))

        def _count_key(s: str) -> int:
            return sum(1 for ch in s if ch.isalnum()) or len(s.strip())

        def _split_words_to_segments(words: list[dict[str, Any]], texts: list[str]) -> list[list[dict[str, Any]]]:
            """Map joint-window aligned words back to segments via SequenceMatcher to avoid count drift."""
            import difflib

            if len(texts) == 1 or not words:
                return [words] + [[] for _ in range(len(texts) - 1)]
            norm_ch = lambda s: "".join(ch.lower() for ch in s if ch.isalnum())
            seg_norms = [norm_ch(t) for t in texts]
            word_norms = [norm_ch(str(w.get("text", ""))) for w in words]
            full_seg = "".join(seg_norms)
            full_word = "".join(word_norms)
            # Build mapping from normalized word-char index -> word index.
            char_to_word: list[int] = []
            for wi, wn in enumerate(word_norms):
                char_to_word.extend([wi] * len(wn))
            if full_seg and full_word:
                seg_bounds: list[tuple[int, int]] = []
                pos = 0
                for sn in seg_norms:
                    seg_bounds.append((pos, pos + len(sn)))
                    pos += len(sn)
                matcher = difflib.SequenceMatcher(None, full_seg, full_word, autojunk=False)
                seg_to_word_idx: list[int | None] = [None] * len(full_seg)
                for tag, i1, i2, j1, j2 in matcher.get_opcodes():
                    if tag == "equal":
                        for k in range(i2 - i1):
                            if j1 + k < len(char_to_word):
                                seg_to_word_idx[i1 + k] = char_to_word[j1 + k]
                matched_any = any(x is not None for x in seg_to_word_idx)
                if matched_any:
                    buckets: list[list[dict[str, Any]]] = [[] for _ in texts]
                    prev_end_wi = 0
                    for si, (sb, se) in enumerate(seg_bounds):
                        hits = [wi for wi in seg_to_word_idx[sb:se] if wi is not None]
                        if hits:
                            w_lo = max(prev_end_wi, hits[0])
                            w_hi = max(hits[-1] + 1, w_lo)
                            buckets[si] = words[w_lo:w_hi]
                            prev_end_wi = w_hi
                        else:
                            buckets[si] = []
                    return buckets
            # Fallback to cumulative count splitting when no exact character anchors matched.
            out_buckets: list[list[dict[str, Any]]] = []
            cursor = 0
            total_words = len(words)
            for si, t in enumerate(texts):
                target = _count_key(t)
                if si == len(texts) - 1:
                    out_buckets.append(words[cursor:])
                    cursor = total_words
                else:
                    got = 0
                    start_cur = cursor
                    while cursor < total_words and got < target:
                        got += _count_key(words[cursor]["text"])
                        cursor += 1
                    out_buckets.append(words[start_cur:cursor])
            return out_buckets

        out: list[dict[str, Any]] = []
        split_buckets = _split_words_to_segments(all_words, seg_texts)
        for seg_idx, item in enumerate(win_items):
            seg_words = _realign_tokens_to_text(split_buckets[seg_idx], seg_texts[seg_idx])
            out.append({"segment_id": item["segment_id"], "words": seg_words})
        return out

    def align(payload: dict[str, Any]) -> dict[str, Any]:
        items = payload.get("items", [])
        results: list[dict[str, Any]] = []
        multi_windows = payload.get("multi_windows")
        if multi_windows and payload.get("audio_path"):
            win_path = str(payload["audio_path"])
            default_lang = _qwen_language_name(payload.get("language")) or "Japanese"
            for win in multi_windows:
                w_items = win.get("items") or []
                if not w_items:
                    continue
                w_start = int(win.get("start_ms", 0))
                w_end_raw = win.get("end_ms")
                w_end = int(w_end_raw) if w_end_raw is not None else None
                w_lang = _qwen_language_name(win.get("language") or w_items[0].get("language")) or default_lang
                results.extend(_align_joint_items(win_path, w_start, w_end, w_items, w_lang))
            return {"results": results, "aligner": "qwen3", "multi_windows": len(multi_windows)}

        if payload.get("joint_window") and items and payload.get("audio_path"):
            win_path = str(payload["audio_path"])
            win_start = int(payload.get("window_start_ms", 0))
            win_end_raw = payload.get("window_end_ms")
            win_end = int(win_end_raw) if win_end_raw is not None else None
            lang = _qwen_language_name(payload.get("language") or items[0].get("language")) or "Japanese"
            results = _align_joint_items(win_path, win_start, win_end, items, lang)
            return {"results": results, "aligner": "qwen3", "joint_window": True, "language": lang}

        for item in items:
            lang = _qwen_language_name(item.get("language") or payload.get("language")) or "Japanese"
            a_path = item.get("audio_path") or payload.get("audio_path")
            offset_ms = int(item.get("offset_ms", 0))
            end_ms_raw = item.get("end_ms")
            end_bound = int(end_ms_raw) if end_ms_raw is not None else None
            clip = _slice_audio(str(a_path), offset_ms, end_bound)
            item_text = str(item.get("text", ""))
            res = aligner.align(audio=clip, text=item_text, language=lang)
            words = _align_items_to_dicts(res[0], offset_ms=offset_ms) if res else []
            words = _realign_tokens_to_text(_clamp_word_dicts(words, offset_ms, end_bound), item_text)
            results.append({"segment_id": item["segment_id"], "words": words})
        return {"results": results, "aligner": "qwen3"}

    return align


def _task_align_qwen(payload: dict[str, Any]) -> dict[str, Any]:
    import time

    t_load = time.perf_counter()
    aligner = _load_qwen_aligner(payload.get("model_path"))
    model_cached = last_model_cache_hit("align_qwen")
    model_load_ms = round((time.perf_counter() - t_load) * 1000)
    t_inf = time.perf_counter()
    res = _align_window_batch(aligner, payload)
    inference_ms = round((time.perf_counter() - t_inf) * 1000)
    out = dict(res)
    out["worker_metrics"] = {
        "model_load_ms": model_load_ms,
        "model_cached": model_cached,
        "inference_ms": inference_ms,
    }
    return out


def _load_cohere_aligner(model_path_override: str | None) -> Callable[[dict[str, Any]], dict[str, Any]]:
    try:
        import numpy as np  # ty: ignore[import-not-found]
        import soundfile as sf  # ty: ignore[import-not-found]
        import torch  # ty: ignore[import-not-found]
        from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor  # ty: ignore[import-not-found]
    except Exception as exc:
        _fail("DEPENDENCY_MISSING", f"transformers>=5.27.0 / torch / soundfile unavailable: {exc}")

    from .common import _resolve_cohere_asr_repo

    repo_or_path = _resolve_cohere_asr_repo(model_path_override)
    model_path = _resolve_hf_model_path(repo_or_path, required=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    cache_key = (model_path, device, str(dtype))
    cached = get_cached_model("align_cohere", cache_key)
    if cached is not None:
        processor, model = cached
    else:
        processor = AutoProcessor.from_pretrained(model_path, local_files_only=True)
        model = AutoModelForSpeechSeq2Seq.from_pretrained(model_path, dtype=dtype, local_files_only=True)
        model = model.to(device).eval()
        put_cached_model("align_cohere", cache_key, (processor, model))

    audio_cache: dict[str, tuple[Any, int]] = {}

    def _load_audio(path: str) -> tuple[Any, int]:
        if path not in audio_cache:
            data, sr = sf.read(path, dtype="float32")
            if getattr(data, "ndim", 1) > 1:
                data = np.mean(data, axis=1)
            audio_cache[path] = (data, int(sr))
        return audio_cache[path]

    def _align_clip(
        audio_input: Any,
        text: str,
        *,
        language: str | None,
        offset_ms: int,
        end_bound: int | None,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]], str | None]:
        if not text.strip():
            return [], [], None
        inputs = processor.apply_transcription_request(audio_input, language=language).to(device, dtype=dtype)
        with torch.inference_mode():
            encoder_outputs = model.get_encoder()(
                input_features=inputs["input_features"],
                attention_mask=inputs.get("attention_mask"),
                output_hidden_states=True,
            )
            alignment_logits = model.get_alignment_logits(
                encoder_outputs,
                inputs["input_features"],
                inputs.get("attention_mask"),
            )
        aligned = processor.align_word_timestamps(
            transcriptions=[text],
            alignment_logits=alignment_logits,
            attention_mask=inputs["attention_mask"],
            language=language,
            audio_chunk_index=inputs.get("audio_chunk_index"),
        )
        entry = aligned[0] if isinstance(aligned, list) and aligned else (aligned if isinstance(aligned, dict) else {})
        raw_chunks = entry.get("chunks") or []
        words: list[dict[str, Any]] = []
        for item in raw_chunks:
            if not isinstance(item, dict):
                continue
            ts = item.get("timestamp")
            if not (isinstance(ts, (tuple, list)) and len(ts) == 2 and ts[0] is not None and ts[1] is not None):
                continue
            s_ms = max(0, round(float(ts[0]) * 1000)) + offset_ms
            e_ms = max(s_ms, round(float(ts[1]) * 1000) + offset_ms)
            words.append({"text": str(item.get("text") or ""), "start_ms": s_ms, "end_ms": e_ms})
        words = _clamp_word_dicts(words, offset_ms, end_bound)
        unaligned = list(entry.get("unaligned_words") or [])
        err = entry.get("alignment_error")
        return words, unaligned, (str(err) if err else None)

    def align(payload: dict[str, Any]) -> dict[str, Any]:
        items = payload.get("items", [])
        results: list[dict[str, Any]] = []
        unaligned_total: list[dict[str, Any]] = []
        errors: list[str] = []
        lang_raw = payload.get("language")
        lang = str(lang_raw).strip().lower().split("-")[0] if lang_raw else None
        if lang == "auto":
            lang = None

        if payload.get("joint_window") and items and payload.get("audio_path"):
            data, sr = _load_audio(str(payload["audio_path"]))
            win_start = max(0, int(payload.get("window_start_ms", 0)))
            win_end_raw = payload.get("window_end_ms")
            win_end = int(win_end_raw) if win_end_raw is not None else None
            s_idx = max(0, min(len(data), int(win_start / 1000.0 * sr)))
            e_idx = len(data) if win_end is None else max(s_idx + 1, min(len(data), int(win_end / 1000.0 * sr)))
            seg_texts = [str(it.get("text", "")) for it in items]
            joined = " ".join(t for t in seg_texts if t.strip())
            all_words, unaligned, err = _align_clip(
                data[s_idx:e_idx],
                joined,
                language=lang,
                offset_ms=win_start,
                end_bound=win_end,
            )
            if unaligned:
                unaligned_total.extend(unaligned)
            if err:
                errors.append(err)

            def _count_key(s: str) -> int:
                return sum(1 for ch in s if ch.isalnum()) or len(s.strip())

            cursor = 0
            total_words = len(all_words)
            seg_counts = [_count_key(t) for t in seg_texts]
            for seg_idx, item in enumerate(items):
                target = seg_counts[seg_idx]
                if seg_idx == len(items) - 1:
                    seg_words = all_words[cursor:]
                    cursor = total_words
                else:
                    got = 0
                    start_cur = cursor
                    while cursor < total_words and got < target:
                        got += _count_key(all_words[cursor]["text"])
                        cursor += 1
                    seg_words = all_words[start_cur:cursor]
                seg_words = _realign_tokens_to_text(seg_words, seg_texts[seg_idx])
                results.append({"segment_id": item["segment_id"], "words": seg_words})
            out: dict[str, Any] = {"results": results, "aligner": "cohere", "model": repo_or_path}
            if unaligned_total:
                out["unaligned_words"] = unaligned_total
            if errors:
                out["alignment_errors"] = errors
            return out

        for item in items:
            a_path = item.get("audio_path") or payload.get("audio_path")
            if not a_path:
                results.append({"segment_id": item["segment_id"], "words": []})
                continue
            data, sr = _load_audio(str(a_path))
            offset_ms = max(0, int(item.get("offset_ms", 0)))
            end_ms_raw = item.get("end_ms")
            end_bound = int(end_ms_raw) if end_ms_raw is not None else None
            s_idx = max(0, min(len(data), int(offset_ms / 1000.0 * sr)))
            e_idx = len(data) if end_bound is None else max(s_idx + 1, min(len(data), int(end_bound / 1000.0 * sr)))
            item_lang_raw = item.get("language") or lang
            item_lang = str(item_lang_raw).strip().lower().split("-")[0] if item_lang_raw else None
            if item_lang == "auto":
                item_lang = None
            item_text = str(item.get("text", ""))
            words, unaligned, err = _align_clip(
                data[s_idx:e_idx],
                item_text,
                language=item_lang,
                offset_ms=offset_ms,
                end_bound=end_bound,
            )
            words = _realign_tokens_to_text(words, item_text)
            row: dict[str, Any] = {"segment_id": item["segment_id"], "words": words}
            if unaligned:
                row["unaligned_words"] = unaligned
                unaligned_total.extend(unaligned)
            if err:
                row["error"] = err
                errors.append(err)
            results.append(row)
        out = {"results": results, "aligner": "cohere", "model": repo_or_path}
        if unaligned_total:
            out["unaligned_words"] = unaligned_total
        if errors:
            out["alignment_errors"] = errors
        return out

    return align


def _task_align_cohere(payload: dict[str, Any]) -> dict[str, Any]:
    import time

    t_load = time.perf_counter()
    aligner = _load_cohere_aligner(payload.get("model_path"))
    model_cached = last_model_cache_hit("align_cohere")
    model_load_ms = round((time.perf_counter() - t_load) * 1000)
    t_inf = time.perf_counter()
    res = _align_window_batch(aligner, payload)
    inference_ms = round((time.perf_counter() - t_inf) * 1000)
    out = dict(res)
    out["worker_metrics"] = {
        "model_load_ms": model_load_ms,
        "model_cached": model_cached,
        "inference_ms": inference_ms,
    }
    return out


def _separate_with_audio_separator(input_path: str, output_path: str, model_filename: str | None) -> dict[str, Any]:
    try:
        from audio_separator.separator import Separator  # ty: ignore[import-not-found]
    except Exception as exc:
        _fail("DEPENDENCY_MISSING", f"audio-separator unavailable: {exc}")
    import uuid

    chosen_model = _resolve_audio_separator_model(model_filename)
    out_file = Path(output_path)
    tmp_dir = out_file.parent / f"_audio_separator_tmp_{uuid.uuid4().hex[:8]}"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    cache_base = Path(os.environ.get("SUBHUE_MODEL_CACHE") or (Path.home() / ".cache" / "subhue" / "models"))
    model_dir = cache_base / "audio-separator"
    model_dir.mkdir(parents=True, exist_ok=True)
    try:
        separator = Separator(
            output_dir=str(tmp_dir),
            model_file_dir=str(model_dir),
            output_format="WAV",
            output_single_stem="Vocals",
        )
        separator.load_model(model_filename=chosen_model)
        produced = separator.separate(input_path)
        if not produced:
            _fail("VOCAL_SEP_FAILED", f"audio-separator produced no output for model {chosen_model}")
        chosen_path: Path | None = None
        for item in produced:
            cand = Path(item)
            if not cand.is_absolute():
                cand = tmp_dir / cand
            if cand.is_file():
                chosen_path = cand
                if "vocal" in cand.name.lower():
                    break
        if chosen_path is None:
            _fail("VOCAL_SEP_FAILED", f"audio-separator output file missing for model {chosen_model}")
        out_file.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(chosen_path), str(out_file))
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
    return {"output_path": output_path, "engine": "audio-separator", "model": chosen_model}


def _task_vocal_sep(payload: dict[str, Any]) -> dict[str, Any]:
    engine = _normalize_vocal_sep_engine(payload.get("engine"))
    if engine == "audio-separator":
        return _separate_with_audio_separator(
            str(payload["input_path"]),
            str(payload["output_path"]),
            payload.get("model_filename"),
        )
    try:
        import torch  # ty: ignore[import-not-found]
        import torchaudio  # noqa: F401  # ty: ignore[import-not-found]
        from demucs.apply import apply_model  # ty: ignore[import-not-found]
        from demucs.audio import AudioFile, save_audio  # ty: ignore[import-not-found]
        from demucs.pretrained import get_model  # ty: ignore[import-not-found]
    except Exception as exc:
        _fail("DEPENDENCY_MISSING", f"demucs unavailable: {exc}")
    model = get_model("htdemucs")
    model.eval()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    wav = AudioFile(payload["input_path"]).read(streams=0, samplerate=model.samplerate)
    ref = wav.mean(0)
    wav = (wav - ref.mean()) / (ref.std() + 1e-8)
    sources = apply_model(model, wav[None], device=device)[0]
    vocals = sources[model.sources.index("vocals")]
    save_audio(vocals.cpu(), payload["output_path"], samplerate=model.samplerate)
    return {"output_path": payload["output_path"], "engine": "demucs", "model": "htdemucs"}


def _load_ctc_aligner() -> Callable[[dict[str, Any]], dict[str, Any]]:
    try:
        import numpy as np  # ty: ignore[import-not-found]
        import soundfile as sf  # ty: ignore[import-not-found]
        import torch  # ty: ignore[import-not-found]
        import torchaudio  # ty: ignore[import-not-found]
    except Exception as exc:
        _fail("DEPENDENCY_MISSING", f"torchaudio/soundfile unavailable: {exc}")

    def spans_from_frame_labels(
        frame_labels: list[int], token_ids: list[int], blank: int = 0
    ) -> list[tuple[int, int] | None]:
        segments: list[tuple[int, int, int]] = []
        current: tuple[int, int, int] | None = None
        for idx, value in enumerate(frame_labels):
            if value == blank:
                if current is not None:
                    segments.append(current)
                    current = None
                continue
            if current is not None and current[0] == value:
                current = (value, current[1], idx + 1)
            else:
                if current is not None:
                    segments.append(current)
                current = (value, idx, idx + 1)
        if current is not None:
            segments.append(current)
        spans: list[tuple[int, int] | None] = []
        pointer = 0
        for token in token_ids:
            found: tuple[int, int] | None = None
            while pointer < len(segments):
                value, start, end = segments[pointer]
                pointer += 1
                if value == token:
                    found = (start, end)
                    break
            spans.append(found)
        return spans

    try:
        bundle = torchaudio.pipelines.MMS_FA
        device = "cuda" if torch.cuda.is_available() else "cpu"
        cache_key = ("mms_fa", device)
        cached = get_cached_model("align_ctc", cache_key)
        if cached is not None:
            model, dictionary = cached
        else:
            model = bundle.get_model(with_star=False)
            model.eval()
            dictionary = bundle.get_dict(star=None)
            model.to(device)
            put_cached_model("align_ctc", cache_key, (model, dictionary))
    except Exception as exc:
        _fail("DEPENDENCY_MISSING", f"MMS_FA forced aligner unavailable: {exc}")

    audio_cache: dict[str, Any] = {}

    def _load_wave(path: str) -> Any:
        if path not in audio_cache:
            data, sr = sf.read(path, dtype="float32")
            if getattr(data, "ndim", 1) > 1:
                data = np.mean(data, axis=1)
            wav = torch.from_numpy(np.ascontiguousarray(data)).unsqueeze(0)
            if sr != bundle.sample_rate:
                wav = torchaudio.functional.resample(wav, int(sr), bundle.sample_rate)
            audio_cache[path] = wav
        return audio_cache[path]

    def _tokenize(text: str) -> tuple[list[int], list[str]]:
        t_ids: list[int] = []
        t_chars: list[str] = []
        for ch in text.lower():
            if ch in dictionary and dictionary[ch] != 0:
                t_ids.append(int(dictionary[ch]))
                t_chars.append(ch)
        return t_ids, t_chars

    def align(payload: dict[str, Any]) -> dict[str, Any]:
        items = payload.get("items", [])
        results: list[dict[str, Any]] = []

        if payload.get("joint_window") and items and payload.get("audio_path"):
            try:
                waveform = _load_wave(str(payload["audio_path"]))
                total_samples = waveform.shape[-1]
                win_start_ms = max(0, int(payload.get("window_start_ms", 0)))
                win_end_raw = payload.get("window_end_ms")
                win_end_ms = (
                    int(win_end_raw) if win_end_raw is not None else round(total_samples / bundle.sample_rate * 1000.0)
                )
                s_sample = max(0, min(total_samples, int(win_start_ms / 1000.0 * bundle.sample_rate)))
                e_sample = max(s_sample + 1, min(total_samples, int(win_end_ms / 1000.0 * bundle.sample_rate)))
                clip = waveform[:, s_sample:e_sample]
                if clip.shape[-1] < 400:
                    return {
                        "results": [{"segment_id": it["segment_id"], "words": []} for it in items],
                        "aligner": "ctc",
                        "model": "mms-fa",
                    }
                all_ids: list[int] = []
                all_chars: list[str] = []
                seg_ranges: list[tuple[str, int, int]] = []
                for it in items:
                    seg_text = str(it.get("roman_text") or it.get("text") or "")
                    t_ids, t_chars = _tokenize(seg_text)
                    lo = len(all_ids)
                    all_ids.extend(t_ids)
                    all_chars.extend(t_chars)
                    seg_ranges.append((str(it["segment_id"]), lo, len(all_ids)))
                if not all_ids:
                    return {
                        "results": [{"segment_id": it["segment_id"], "words": []} for it in items],
                        "aligner": "ctc",
                        "model": "mms-fa",
                    }
                with torch.inference_mode():
                    emission, _ = model(clip.to(device))
                log_probs = torch.log_softmax(emission, dim=-1)
                targets = torch.tensor([all_ids], dtype=torch.int32, device=log_probs.device)
                aligned, _scores = torchaudio.functional.forced_align(log_probs, targets, blank=0)
                labels = [int(v) for v in aligned[0].tolist()]
                spans = spans_from_frame_labels(labels, all_ids, blank=0)
                frame_count = max(log_probs.shape[1], 1)
                clip_duration_ms = clip.shape[-1] / bundle.sample_rate * 1000.0
                frame_ms = clip_duration_ms / frame_count
                for seg_id, lo, hi in seg_ranges:
                    words: list[dict[str, Any]] = []
                    for k in range(lo, hi):
                        span = spans[k] if k < len(spans) else None
                        if span is None or span[1] <= span[0]:
                            continue
                        start_ms = max(win_start_ms, round(win_start_ms + span[0] * frame_ms))
                        end_ms = min(win_end_ms, round(win_start_ms + span[1] * frame_ms))
                        words.append({"text": all_chars[k], "start_ms": start_ms, "end_ms": max(start_ms, end_ms)})
                    results.append({"segment_id": seg_id, "words": words})
                return {
                    "results": results,
                    "aligner": "ctc",
                    "model": "mms-fa",
                    "joint_window": True,
                    "frame_ms": frame_ms,
                }
            except Exception as exc:
                _fail("WORKER_FAILED", f"MMS_FA joint alignment failed: {type(exc).__name__}: {exc}")

        for item in items:
            seg_id = item.get("segment_id")
            text = str(item.get("roman_text") or item.get("text") or "")
            audio_path = item.get("audio_path") or payload.get("audio_path")
            if not text or not audio_path:
                results.append({"segment_id": seg_id, "words": []})
                continue
            try:
                waveform = _load_wave(str(audio_path))
                offset_ms = int(item.get("offset_ms", 0))
                window_ms = int(item.get("window_ms") or 30_000)
                total_samples = waveform.shape[-1]
                start_sample = max(0, min(total_samples, int(offset_ms / 1000 * bundle.sample_rate)))
                end_sample = min(total_samples, start_sample + int(window_ms / 1000 * bundle.sample_rate))
                clip = waveform[:, start_sample:end_sample]
                if clip.shape[-1] < 400:
                    results.append({"segment_id": seg_id, "words": []})
                    continue
                token_ids, token_chars = _tokenize(text)
                if not token_ids:
                    results.append({"segment_id": seg_id, "words": []})
                    continue
                with torch.inference_mode():
                    emission, _ = model(clip.to(device))
                log_probs = torch.log_softmax(emission, dim=-1)
                targets = torch.tensor([token_ids], dtype=torch.int32, device=log_probs.device)
                if log_probs.shape[-1] <= max(token_ids):
                    results.append({"segment_id": seg_id, "words": []})
                    continue
                aligned, _scores = torchaudio.functional.forced_align(log_probs, targets, blank=0)
                labels = [int(v) for v in aligned[0].tolist()]
                spans = spans_from_frame_labels(labels, token_ids, blank=0)
                frame_count = max(log_probs.shape[1], 1)
                clip_duration_ms = clip.shape[-1] / bundle.sample_rate * 1000.0
                frame_ms = clip_duration_ms / frame_count
                words: list[dict[str, Any]] = []
                for k, span in enumerate(spans):
                    if span is None or span[1] <= span[0]:
                        continue
                    char = token_chars[k] if k < len(token_chars) else ""
                    if not char:
                        continue
                    start_ms = round(offset_ms + span[0] * frame_ms)
                    end_ms = round(offset_ms + span[1] * frame_ms)
                    words.append({"text": char, "start_ms": start_ms, "end_ms": max(start_ms, end_ms)})
                results.append({"segment_id": seg_id, "words": words})
            except Exception as exc:
                results.append({"segment_id": seg_id, "words": [], "error": str(exc)})
        return {"results": results, "aligner": "ctc", "model": "mms-fa"}

    return align


def _task_ctc_align(payload: dict[str, Any]) -> dict[str, Any]:
    import time

    t_load = time.perf_counter()
    aligner = _load_ctc_aligner()
    model_cached = last_model_cache_hit("align_ctc")
    model_load_ms = round((time.perf_counter() - t_load) * 1000)
    t_inf = time.perf_counter()
    res = _align_window_batch(aligner, payload)
    inference_ms = round((time.perf_counter() - t_inf) * 1000)
    out = dict(res)
    out["worker_metrics"] = {
        "model_load_ms": model_load_ms,
        "model_cached": model_cached,
        "inference_ms": inference_ms,
    }
    return out


def _task_silero_vad(payload: dict[str, Any]) -> dict[str, Any]:
    try:
        import onnxruntime as ort  # ty: ignore[import-not-found]
    except Exception as exc:
        _fail("DEPENDENCY_MISSING", f"onnxruntime unavailable: {exc}")

    wav_path = payload.get("audio_path")
    model_path = payload.get("model_path")
    if not wav_path or not model_path:
        _fail("WORKER_BAD_REQUEST", "silero_vad requires audio_path and model_path")
    with wave.open(str(wav_path), "rb") as wf:
        rate = wf.getframerate()
        channels = wf.getnchannels()
        width = wf.getsampwidth()
        frames = wf.readframes(wf.getnframes())
    if width != 2 or rate not in {8000, 16000}:
        return {"intervals": []}
    import numpy as np  # ty: ignore[import-not-found]

    total = len(frames) // 2
    samples = struct.unpack("<" + "h" * total, frames[: total * 2])
    if channels > 1:
        samples = samples[::channels]
    session = ort.InferenceSession(
        str(model_path), providers=_ort_providers(payload.get("onnx_provider") or "cpu", ort)
    )
    input_names = [i.name for i in session.get_inputs()]
    chunk_size = 512 if rate == 16000 else 256
    threshold = float(payload.get("threshold", 0.5))
    min_silence_ms = int(payload.get("min_silence_ms", 300))
    min_speech_ms = int(payload.get("min_speech_ms", 200))
    pcm = np.asarray(samples, dtype=np.float32) / 32768.0
    state = np.zeros((2, 1, 128), dtype=np.float32)
    sr_tensor = np.array(rate, dtype=np.int64)
    probs: list[float] = []
    for offset in range(0, len(pcm) - chunk_size + 1, chunk_size):
        chunk = pcm[offset : offset + chunk_size].reshape(1, chunk_size)
        feeds: dict[str, Any] = {input_names[0]: chunk}
        if "sr" in input_names:
            feeds["sr"] = sr_tensor
        if "state" in input_names:
            feeds["state"] = state
        outs = session.run(None, feeds)
        prob = float(np.asarray(outs[0]).reshape(-1)[0])
        if len(outs) > 1 and "state" in input_names:
            next_state = np.asarray(outs[1], dtype=np.float32)
            if next_state.shape == state.shape:
                state = next_state
        probs.append(prob)
    frame_ms = chunk_size / rate * 1000.0
    raw_intervals: list[list[int]] = []
    in_speech = False
    start_idx = 0
    for idx, prob in enumerate(probs):
        if prob >= threshold and not in_speech:
            start_idx = idx
            in_speech = True
        elif prob < threshold and in_speech:
            raw_intervals.append([start_idx, idx])
            in_speech = False
    if in_speech:
        raw_intervals.append([start_idx, len(probs)])
    merged: list[list[int]] = []
    min_silence_frames = max(1, round(min_silence_ms / frame_ms))
    for s, e in raw_intervals:
        if merged and s - merged[-1][1] < min_silence_frames:
            merged[-1][1] = e
        else:
            merged.append([s, e])
    min_speech_frames = max(1, round(min_speech_ms / frame_ms))
    intervals = [[round(s * frame_ms), round(e * frame_ms)] for s, e in merged if e - s >= min_speech_frames]
    return {"intervals": intervals}
