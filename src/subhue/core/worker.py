from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, NoReturn

_SRC_ROOT = Path(__file__).resolve().parents[2]
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))


def _fail(code: str, message: str) -> NoReturn:
    print(json.dumps({"error": {"code": code, "message": message}}, ensure_ascii=False))
    raise SystemExit(0)


_FASTER_WHISPER_REPOS = {
    "tiny": "Systran/faster-whisper-tiny",
    "tiny.en": "Systran/faster-whisper-tiny.en",
    "base": "Systran/faster-whisper-base",
    "base.en": "Systran/faster-whisper-base.en",
    "small": "Systran/faster-whisper-small",
    "small.en": "Systran/faster-whisper-small.en",
    "medium": "Systran/faster-whisper-medium",
    "medium.en": "Systran/faster-whisper-medium.en",
    "large-v2": "Systran/faster-whisper-large-v2",
    "large-v3": "Systran/faster-whisper-large-v3",
    "distil-large-v3": "Systran/faster-distil-whisper-large-v3",
}

_FUNASR_HF_REPOS = {
    "paraformer-zh": "funasr/paraformer-zh",
    "paraformer-en": "funasr/paraformer-en",
    "paraformer-zh-streaming": "funasr/paraformer-zh-streaming",
    "fsmn-vad": "funasr/fsmn-vad",
    "ct-punc": "funasr/ct-punc",
    "fa-zh": "funasr/fa-zh",
    "cam++": "funasr/campplus",
}

_QWEN_ASR_REPOS = {
    "qwen3-asr": "Qwen/Qwen3-ASR-0.6B",
    "qwen3-asr-0.6b": "Qwen/Qwen3-ASR-0.6B",
    "qwen3-asr-1.7b": "Qwen/Qwen3-ASR-1.7B",
    "0.6b": "Qwen/Qwen3-ASR-0.6B",
    "1.7b": "Qwen/Qwen3-ASR-1.7B",
    "qwen/qwen3-asr-0.6b": "Qwen/Qwen3-ASR-0.6B",
    "qwen/qwen3-asr-1.7b": "Qwen/Qwen3-ASR-1.7B",
}

_MODEL_PULL_NAMES = {
    "Qwen/Qwen3-ForcedAligner-0.6B": "qwen3-aligner",
    "Qwen/Qwen3-ASR-0.6B": "qwen3-asr-0.6b",
    "Qwen/Qwen3-ASR-1.7B": "qwen3-asr-1.7b",
    "Systran/faster-whisper-small": "faster-whisper-small",
    "Systran/faster-whisper-large-v3": "faster-whisper-large-v3",
    "funasr/paraformer-zh": "funasr-paraformer-zh",
    "funasr/fsmn-vad": "funasr-fsmn-vad",
    "onnx-community/silero-vad": "silero-vad",
}


def _snapshot_complete(snap: Path) -> bool:
    if not snap.is_dir() or not any(snap.iterdir()):
        return False
    for index_file in snap.glob("*.safetensors.index.json"):
        try:
            data = json.loads(index_file.read_text(encoding="utf-8"))
        except Exception:
            return False
        weight_map = data.get("weight_map") if isinstance(data, dict) else None
        if isinstance(weight_map, dict):
            shards = {str(name) for name in weight_map.values() if name}
            if any(not (snap / shard).is_file() for shard in shards):
                return False
    return True


def _resolve_hf_model_path(repo_or_path: str, *, required: bool = False) -> str:
    import os

    if Path(repo_or_path).exists():
        return repo_or_path
    for env_name in ("SUBHUE_MODEL_CACHE", "HF_HUB_CACHE", "HF_HOME"):
        base = os.environ.get(env_name)
        if not base:
            continue
        snaps = Path(base) / ("models--" + repo_or_path.replace("/", "--")) / "snapshots"
        if snaps.is_dir():
            candidates = sorted(
                (p for p in snaps.iterdir() if _snapshot_complete(p)),
                key=lambda p: p.stat().st_mtime,
                reverse=True,
            )
            if candidates:
                return str(candidates[0])
    if required:
        pull_name = _MODEL_PULL_NAMES.get(repo_or_path)
        hint = (
            f"run `subhue models pull {pull_name}`"
            if pull_name
            else "download the model into the cache or pass a local model path"
        )
        _fail("MODEL_NOT_CACHED", f"model {repo_or_path} is not cached; {hint}")
    return repo_or_path


def _resolve_faster_whisper_model(name: str) -> str:
    repo_id = _FASTER_WHISPER_REPOS.get(name, name)
    return _resolve_hf_model_path(repo_id, required=True)


def _resolve_qwen_asr_repo(value: Any) -> str:
    raw = "" if value is None else str(value).strip()
    if not raw:
        return "Qwen/Qwen3-ASR-0.6B"
    if Path(raw).exists():
        return raw
    return _QWEN_ASR_REPOS.get(raw.lower(), raw)


def _load_wav_mono16(path: str) -> Any:
    import wave

    import numpy as np  # ty: ignore[import-not-found]

    with wave.open(path, "rb") as wf:
        rate = wf.getframerate()
        channels = wf.getnchannels()
        width = wf.getsampwidth()
        frames = wf.readframes(wf.getnframes())
    if rate != 16000 or width != 2:
        raise RuntimeError(f"expected 16 kHz PCM16 WAV, got {rate} Hz / {width * 8}-bit")
    samples = np.frombuffer(frames, dtype="<i2").astype("float32") / 32768.0
    if channels > 1:
        samples = samples.reshape(-1, channels).mean(axis=1)
    return samples


def _task_transcribe_faster_whisper(payload: dict[str, Any]) -> dict[str, Any]:
    try:
        from faster_whisper import WhisperModel  # ty: ignore[import-not-found]
    except Exception as exc:
        _fail("DEPENDENCY_MISSING", f"faster-whisper unavailable: {exc}")
    model_name = str(payload.get("model") or "small")
    model = WhisperModel(_resolve_faster_whisper_model(model_name), device="auto", compute_type="auto")
    segments, info = model.transcribe(
        _load_wav_mono16(str(payload["audio_path"])),
        word_timestamps=True,
        language=payload.get("language"),
        vad_filter=True,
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


_QWEN_LANG_MAP = {
    "zh": "Chinese",
    "zh-cn": "Chinese",
    "zh-tw": "Chinese",
    "en": "English",
    "yue": "Cantonese",
    "ja": "Japanese",
    "ko": "Korean",
    "fr": "French",
    "de": "German",
    "es": "Spanish",
    "ru": "Russian",
    "ar": "Arabic",
    "pt": "Portuguese",
    "it": "Italian",
    "vi": "Vietnamese",
    "th": "Thai",
    "id": "Indonesian",
    "tr": "Turkish",
    "hi": "Hindi",
    "ms": "Malay",
    "nl": "Dutch",
}


def _qwen_language_name(code: str | None) -> str | None:
    if not code:
        return None
    low = str(code).strip().lower()
    if low in _QWEN_LANG_MAP:
        return _QWEN_LANG_MAP[low]
    base = low.split("-")[0]
    if base in _QWEN_LANG_MAP:
        return _QWEN_LANG_MAP[base]
    return str(code).strip().title()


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


def _task_align_qwen(payload: dict[str, Any]) -> dict[str, Any]:
    try:
        import numpy as np  # ty: ignore[import-not-found]
        import soundfile as sf  # ty: ignore[import-not-found]
        import torch  # ty: ignore[import-not-found]
        from qwen_asr import Qwen3ForcedAligner  # type: ignore
    except Exception as exc:
        _fail("DEPENDENCY_MISSING", f"qwen-asr unavailable: {exc}")
    repo_or_path = payload.get("model_path") or "Qwen/Qwen3-ForcedAligner-0.6B"
    model_path = _resolve_hf_model_path(repo_or_path, required=True)
    load_kwargs: dict[str, Any] = (
        {"device_map": "cuda:0", "dtype": torch.bfloat16} if torch.cuda.is_available() else {"device_map": "cpu"}
    )
    aligner = Qwen3ForcedAligner.from_pretrained(model_path, **load_kwargs)
    items = payload.get("items", [])
    results: list[dict[str, Any]] = []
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

        out: list[dict[str, Any]] = []
        cursor = 0
        total_words = len(all_words)
        seg_counts = [_count_key(t) for t in seg_texts]
        for seg_idx, item in enumerate(win_items):
            target = seg_counts[seg_idx]
            if seg_idx == len(win_items) - 1:
                seg_words = all_words[cursor:]
                cursor = total_words
            else:
                got = 0
                start_cur = cursor
                while cursor < total_words and got < target:
                    got += _count_key(all_words[cursor]["text"])
                    cursor += 1
                seg_words = all_words[start_cur:cursor]
            out.append({"segment_id": item["segment_id"], "words": seg_words})
        return out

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
        clip = _slice_audio(str(a_path), offset_ms, int(end_ms_raw) if end_ms_raw is not None else None)
        res = aligner.align(audio=clip, text=str(item.get("text", "")), language=lang)
        words = _align_items_to_dicts(res[0], offset_ms=offset_ms) if res else []
        results.append({"segment_id": item["segment_id"], "words": words})
    return {"results": results, "aligner": "qwen3"}


def _task_vocal_sep(payload: dict[str, Any]) -> dict[str, Any]:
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
    return {"output_path": payload["output_path"]}


def _resolve_funasr_model(name: str) -> str:
    return _resolve_hf_model_path(_FUNASR_HF_REPOS.get(name, name), required=True)


def _task_asr_funasr(payload: dict[str, Any]) -> dict[str, Any]:
    try:
        from funasr import AutoModel  # ty: ignore[import-not-found]
    except Exception as exc:
        _fail("DEPENDENCY_MISSING", f"funasr unavailable: {exc}")
    model_path = _resolve_funasr_model(str(payload.get("model") or "paraformer-zh"))
    vad_path = _resolve_funasr_model(str(payload.get("vad_model") or "fsmn-vad"))
    model = AutoModel(model=model_path, vad_model=vad_path, hub="hf", disable_update=True)
    res = model.generate(input=payload["audio_path"], pred_timestamp=True)
    return {"raw": res}


def _task_ctc_align(payload: dict[str, Any]) -> dict[str, Any]:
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
        model = bundle.get_model(with_star=False)
        model.eval()
        dictionary = bundle.get_dict(star=None)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model.to(device)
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
            return {"results": results, "aligner": "ctc", "model": "mms-fa", "joint_window": True, "frame_ms": frame_ms}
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


def _task_qwen_asr(payload: dict[str, Any]) -> dict[str, Any]:
    try:
        import soundfile as sf  # ty: ignore[import-not-found]
        import torch  # ty: ignore[import-not-found]
        from qwen_asr import Qwen3ASRModel  # type: ignore
    except Exception as exc:
        _fail("DEPENDENCY_MISSING", f"qwen-asr unavailable: {exc}")
    repo_or_path = _resolve_qwen_asr_repo(payload.get("model_path"))
    model_path = _resolve_hf_model_path(repo_or_path, required=True)
    load_kwargs: dict[str, Any] = (
        {"device_map": "cuda:0", "dtype": torch.bfloat16} if torch.cuda.is_available() else {"device_map": "cpu"}
    )
    model = Qwen3ASRModel.from_pretrained(model_path, **load_kwargs)
    lang_name = _qwen_language_name(payload.get("language"))
    audio_path = str(payload["audio_path"])
    duration_ms = 1000
    try:
        info = sf.info(audio_path)
        if info.frames > 0 and info.samplerate > 0:
            duration_ms = round(info.frames / info.samplerate * 1000)
    except Exception:
        pass
    result = model.transcribe(audio=audio_path, language=lang_name)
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
    return {"raw": {"segments": segments, "language": detected_lang}}


def _task_silero_vad(payload: dict[str, Any]) -> dict[str, Any]:
    try:
        import onnxruntime as ort  # ty: ignore[import-not-found]
    except Exception as exc:
        _fail("DEPENDENCY_MISSING", f"onnxruntime unavailable: {exc}")
    import struct
    import wave

    wav_path = payload.get("audio_path")
    model_path = payload.get("model_path")
    if not wav_path or not model_path:
        _fail("WORKER_BAD_REQUEST", "silero_vad requires audio_path and model_path")
    with wave.open(str(wav_path), "rb") as wf:
        rate = wf.getframerate()
        channels = wf.getnchannels()
        width = wf.getsampwidth()
        frames = wf.readframes(wf.getnframes())
    if width != 2 or rate <= 0:
        return {"intervals": []}
    total = len(frames) // 2
    samples = struct.unpack("<" + "h" * total, frames[: total * 2])
    if channels > 1:
        samples = samples[::channels]
    session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
    input_names = [i.name for i in session.get_inputs()]
    chunk_size = 512 if rate == 16000 else 256
    threshold = float(payload.get("threshold", 0.5))
    min_silence_ms = int(payload.get("min_silence_ms", 300))
    min_speech_ms = int(payload.get("min_speech_ms", 200))
    import array

    pcm = array.array("f", (s / 32768.0 for s in samples))
    state = [0.0] * (2 * 1 * 128)
    probs: list[float] = []
    for offset in range(0, len(pcm) - chunk_size + 1, chunk_size):
        chunk = list(pcm[offset : offset + chunk_size])
        feeds: dict[str, Any] = {input_names[0]: [chunk]}
        if "sr" in input_names:
            feeds["sr"] = rate
        if "state" in input_names:
            feeds["state"] = [[state[:128]], [state[128:]]]
        outs = session.run(None, feeds)
        prob = float(outs[0].reshape(-1)[0]) if hasattr(outs[0], "reshape") else float(outs[0][0])
        if len(outs) > 1 and "state" in input_names:
            flat = outs[1].reshape(-1).tolist() if hasattr(outs[1], "reshape") else list(state)
            if len(flat) == len(state):
                state = flat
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


def _rms_frames(data: Any, lo_idx: int, hi_idx: int, frame_len: int) -> list[float]:
    import math

    seg = data[lo_idx:hi_idx]
    n_frames = len(seg) // frame_len
    if n_frames <= 0:
        return []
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
        smooth = [
            sum(rms[max(0, i - half) : min(len(rms), i - half + win)]) / float(win)
            for i in range(len(rms))
        ]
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
    active_ratio = active_count / float(len(rms))
    active_sec = active_count * (frame_ms / 1000.0)
    return active_sec, active_ratio


def _count_meaningful_chars(text: str) -> int:
    return sum(1 for ch in text if ch.isalnum())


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
    load_kwargs: dict[str, Any] = (
        {"device_map": "cuda:0", "dtype": torch.bfloat16} if torch.cuda.is_available() else {"device_map": "cpu"}
    )
    model = Qwen3ASRModel.from_pretrained(model_path, **load_kwargs)
    lang_name = _qwen_language_name(payload.get("language"))
    audio_path = str(payload["audio_path"])
    chunk_ms = max(4_000, int(payload.get("chunk_ms") or 12_000))
    data, sr = sf.read(audio_path, dtype="float32")
    if getattr(data, "ndim", 1) > 1:
        data = np.mean(data, axis=1)
    dur_ms = int(len(data) / sr * 1000) if sr > 0 else 0
    if dur_ms <= 0:
        return {"chunks": [], "duration_ms": 0, "chunk_strategy": "energy_valley"}
    spans = _plan_energy_valley_spans(data, int(sr), chunk_ms)
    chunks: list[dict[str, Any]] = []
    retried_chunks: list[dict[str, Any]] = []
    collapsed_chunks: list[dict[str, Any]] = []
    warnings: list[str] = []

    def _run_span(s: int, e: int) -> str:
        s_idx = max(0, min(len(data), int(s / 1000.0 * sr)))
        e_idx = max(s_idx + 1, min(len(data), int(e / 1000.0 * sr)))
        res = model.transcribe(audio=(data[s_idx:e_idx], int(sr)), language=lang_name)
        first = res[0] if isinstance(res, list) and res else res
        return str(getattr(first, "text", "") if not isinstance(first, dict) else first.get("text", "")).strip()

    def _transcribe_adaptive(s: int, e: int, depth: int = 0) -> None:
        text = _run_span(s, e)
        collapsed, active_sec, n_chars = _is_collapsed_asr_chunk(data, int(sr), s, e, text)
        if collapsed and (e - s) >= 10_000 and depth < 2:
            mid = (s + e) // 2
            cut = _find_energy_valley_ms(data, int(sr), max(s + 4_000, mid - 3_000), min(e - 4_000, mid + 3_000), mid)
            if cut - s >= 4_000 and e - cut >= 4_000:
                retried_chunks.append(
                    {"start_ms": s, "end_ms": e, "split_ms": cut, "prev_chars": n_chars, "active_sec": round(active_sec, 1)}
                )
                _transcribe_adaptive(s, cut, depth + 1)
                _transcribe_adaptive(cut, e, depth + 1)
                return
        if collapsed:
            collapsed_chunks.append(
                {"start_ms": s, "end_ms": e, "chars": n_chars, "active_sec": round(active_sec, 1), "text": text}
            )
            warnings.append(
                f"qwen3-asr chunk {s}-{e}ms remained short ({n_chars} chars over {active_sec:.1f}s active audio)"
            )
        chunks.append({"start_ms": s, "end_ms": e, "text": text})

    for s, e in spans:
        _transcribe_adaptive(s, e, 0)
    return {
        "chunks": chunks,
        "duration_ms": dur_ms,
        "chunk_strategy": "energy_valley",
        "retried_chunks": retried_chunks,
        "collapsed_chunks": collapsed_chunks,
        "warnings": warnings,
    }


TASKS = {
    "transcribe_faster_whisper": _task_transcribe_faster_whisper,
    "align_qwen": _task_align_qwen,
    "vocal_sep": _task_vocal_sep,
    "asr_funasr": _task_asr_funasr,
    "align_ctc": _task_ctc_align,
    "transcribe_qwen_asr": _task_qwen_asr,
    "transcribe_qwen_asr_chunks": _task_qwen_asr_chunks,
    "silero_vad": _task_silero_vad,
}


def main() -> None:
    if len(sys.argv) < 2:
        _fail("WORKER_USAGE", "usage: worker.py EXTRA")
    extra = sys.argv[1]
    try:
        request = json.loads(sys.stdin.read() or "{}")
    except Exception as exc:
        _fail("WORKER_BAD_REQUEST", f"invalid JSON request: {exc}")
    task = request.get("task")
    fn = TASKS.get(task)
    if fn is None:
        _fail("WORKER_UNKNOWN_TASK", f"unknown task: {task} for env {extra}")
    try:
        result = fn(request.get("payload", {}))
    except SystemExit:
        raise
    except Exception as exc:
        _fail("WORKER_FAILED", f"{type(exc).__name__}: {exc}")
    print(json.dumps({"ok": True, **result}, ensure_ascii=False))


if __name__ == "__main__":
    main()
