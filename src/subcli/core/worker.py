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


def _task_transcribe_faster_whisper(payload: dict[str, Any]) -> dict[str, Any]:
    try:
        from faster_whisper import WhisperModel  # ty: ignore[import-not-found]
    except Exception as exc:
        _fail("DEPENDENCY_MISSING", f"faster-whisper unavailable: {exc}")
    model = WhisperModel(payload.get("model", "small"), device="auto", compute_type="auto")
    segments, info = model.transcribe(
        payload["audio_path"],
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


def _task_align_qwen(payload: dict[str, Any]) -> dict[str, Any]:
    try:
        import torch  # ty: ignore[import-not-found]
        from qwen_asr import Qwen3ForcedAligner  # type: ignore
    except Exception as exc:
        _fail("DEPENDENCY_MISSING", f"qwen-asr unavailable: {exc}")
    model_path = payload.get("model_path") or "Qwen/Qwen3-ForcedAligner-0.6B"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    aligner = Qwen3ForcedAligner.from_pretrained(model_path).to(device)
    results = []
    for item in payload.get("items", []):
        res = aligner.align(
            audio=item["audio_path"],
            text=item["text"],
            offset_ms=item.get("offset_ms", 0),
        )
        results.append({"segment_id": item["segment_id"], "words": res})
    return {"results": results}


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


def _task_asr_funasr(payload: dict[str, Any]) -> dict[str, Any]:
    try:
        from funasr import AutoModel  # ty: ignore[import-not-found]
    except Exception as exc:
        _fail("DEPENDENCY_MISSING", f"funasr unavailable: {exc}")
    model = AutoModel(model=payload.get("model", "paraformer-zh"), vad_model="fsmn-vad")
    res = model.generate(input=payload["audio_path"])
    return {"raw": res}


def _task_ctc_align(payload: dict[str, Any]) -> dict[str, Any]:
    try:
        import torch  # ty: ignore[import-not-found]
        import torchaudio  # ty: ignore[import-not-found]
    except Exception as exc:
        _fail("DEPENDENCY_MISSING", f"torchaudio unavailable: {exc}")
    from subcli.align.ctc_decode import spans_from_frame_labels

    try:
        bundle = torchaudio.pipelines.MMS_FA
        model = bundle.get_model(with_star=False)
        model.eval()
        tokenizer = bundle.get_tokenizer()
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model.to(device)
    except Exception as exc:
        _fail("DEPENDENCY_MISSING", f"MMS_FA forced aligner unavailable: {exc}")
    results: list[dict[str, Any]] = []
    for item in payload.get("items", []):
        seg_id = item.get("segment_id")
        text = str(item.get("text", ""))
        audio_path = item.get("audio_path") or payload.get("audio_path")
        if not text or not audio_path:
            results.append({"segment_id": seg_id, "words": []})
            continue
        try:
            waveform, sr = torchaudio.load(audio_path)
            if waveform.dim() > 1:
                waveform = waveform.mean(0, keepdim=True)
            if sr != bundle.sample_rate:
                waveform = torchaudio.functional.resample(waveform, sr, bundle.sample_rate)
            offset_ms = int(item.get("offset_ms", 0))
            window_ms = int(item.get("window_ms") or 30_000)
            total_samples = waveform.shape[-1]
            start_sample = max(0, min(total_samples, int(offset_ms / 1000 * bundle.sample_rate)))
            end_sample = min(total_samples, start_sample + int(window_ms / 1000 * bundle.sample_rate))
            clip = waveform[:, start_sample:end_sample]
            if clip.shape[-1] < 400:
                results.append({"segment_id": seg_id, "words": []})
                continue
            with torch.inference_mode():
                emission, _ = model(clip.to(device))
            log_probs = torch.log_softmax(emission, dim=-1)
            token_chars: list[str] = []
            token_ids: list[int] = []
            for ch in text:
                if ch.isspace():
                    continue
                try:
                    ids = list(tokenizer(ch))
                except Exception:
                    ids = []
                if ids:
                    token_ids.extend(ids)
                    token_chars.extend([ch] * len(ids))
            if not token_ids:
                results.append({"segment_id": seg_id, "words": []})
                continue
            targets = torch.tensor([token_ids], dtype=torch.int32, device=log_probs.device)
            if log_probs.shape[-1] <= max(token_ids):
                results.append({"segment_id": seg_id, "words": []})
                continue
            aligned, _scores = torchaudio.functional.forced_align(
                log_probs, targets, blank=0
            )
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
                words.append(
                    {"text": char, "start_ms": start_ms, "end_ms": max(start_ms, end_ms)}
                )
            results.append({"segment_id": seg_id, "words": words})
        except Exception as exc:
            results.append({"segment_id": seg_id, "words": [], "error": str(exc)})
    return {"results": results, "aligner": "ctc", "model": "mms-fa"}


def _task_qwen_asr(payload: dict[str, Any]) -> dict[str, Any]:
    try:
        from qwen_asr import Qwen3ASRModel  # type: ignore
    except Exception as exc:
        _fail("DEPENDENCY_MISSING", f"qwen-asr unavailable: {exc}")
    model = Qwen3ASRModel.from_pretrained(payload.get("model_path") or "Qwen/Qwen3-ASR-0.6B")
    result = model.transcribe(payload["audio_path"], language=payload.get("language"))
    if isinstance(result, (dict, list, str, int, float, bool)) or result is None:
        raw = result
    elif hasattr(result, "model_dump"):
        raw = result.model_dump()
    elif hasattr(result, "__dict__"):
        raw = dict(vars(result))
    else:
        raw = str(result)
    return {"raw": raw}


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
    intervals = [
        [round(s * frame_ms), round(e * frame_ms)]
        for s, e in merged
        if e - s >= min_speech_frames
    ]
    return {"intervals": intervals}


TASKS = {
    "transcribe_faster_whisper": _task_transcribe_faster_whisper,
    "align_qwen": _task_align_qwen,
    "vocal_sep": _task_vocal_sep,
    "asr_funasr": _task_asr_funasr,
    "align_ctc": _task_ctc_align,
    "transcribe_qwen_asr": _task_qwen_asr,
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
