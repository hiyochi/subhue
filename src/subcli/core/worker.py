from __future__ import annotations

import json
import sys
from typing import Any


def _fail(code: str, message: str) -> None:
    print(json.dumps({"error": {"code": code, "message": message}}, ensure_ascii=False))
    raise SystemExit(0)


def _task_transcribe_faster_whisper(payload: dict[str, Any]) -> dict[str, Any]:
    try:
        from faster_whisper import WhisperModel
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
                "start_ms": int(round(w.start * 1000)),
                "end_ms": int(round(w.end * 1000)),
                "confidence": float(w.probability) if w.probability is not None else None,
            }
            for w in (seg.words or [])
        ]
        out.append(
            {
                "start_ms": int(round(seg.start * 1000)),
                "end_ms": int(round(seg.end * 1000)),
                "text": seg.text.strip(),
                "language": info.language,
                "words": words,
            }
        )
    return {"segments": out, "language": info.language, "model": payload.get("model", "small")}


def _task_align_qwen(payload: dict[str, Any]) -> dict[str, Any]:
    try:
        import torch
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
        import torch
        import torchaudio  # noqa: F401
        from demucs.pretrained import get_model
        from demucs.apply import apply_model
        from demucs.audio import AudioFile, save_audio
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
        from funasr import AutoModel
    except Exception as exc:
        _fail("DEPENDENCY_MISSING", f"funasr unavailable: {exc}")
    model = AutoModel(model=payload.get("model", "paraformer-zh"), vad_model="fsmn-vad")
    res = model.generate(input=payload["audio_path"])
    return {"raw": res}


def _task_ctc_align(payload: dict[str, Any]) -> dict[str, Any]:
    try:
        import torch
        import torchaudio  # noqa: F401
    except Exception as exc:
        _fail("DEPENDENCY_MISSING", f"torchaudio unavailable: {exc}")
    _fail("DEPENDENCY_MISSING", "CTC aligner backend not installed")


def _task_qwen_asr(payload: dict[str, Any]) -> dict[str, Any]:
    try:
        from qwen_asr import Qwen3ASRModel  # type: ignore
    except Exception as exc:
        _fail("DEPENDENCY_MISSING", f"qwen-asr unavailable: {exc}")
    model = Qwen3ASRModel.from_pretrained(payload.get("model_path") or "Qwen/Qwen3-ASR-0.6B")
    result = model.transcribe(payload["audio_path"], language=payload.get("language"))
    return {"raw": result}


TASKS = {
    "transcribe_faster_whisper": _task_transcribe_faster_whisper,
    "align_qwen": _task_align_qwen,
    "vocal_sep": _task_vocal_sep,
    "asr_funasr": _task_asr_funasr,
    "align_ctc": _task_ctc_align,
    "transcribe_qwen_asr": _task_qwen_asr,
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
