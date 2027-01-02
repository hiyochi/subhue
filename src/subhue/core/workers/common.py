from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, NoReturn

_SERVE_MODE = False
_SERVE_MODEL_CACHE: dict[str, tuple[tuple[Any, ...], Any]] = {}
_LAST_MODEL_CACHE_HIT: dict[str, bool] = {}


class _TaskFailed(RuntimeError):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


def set_serve_mode(enabled: bool) -> None:
    global _SERVE_MODE
    _SERVE_MODE = bool(enabled)
    if not _SERVE_MODE:
        clear_model_cache()


def is_serve_mode() -> bool:
    return _SERVE_MODE


def _release_cuda_cache() -> None:
    import sys

    torch_mod = sys.modules.get("torch")
    if torch_mod is None:
        return
    try:
        if torch_mod.cuda.is_available():
            torch_mod.cuda.empty_cache()
    except Exception:
        pass


def get_cached_model(slot: str, key: tuple[Any, ...]) -> Any | None:
    if not _SERVE_MODE:
        _LAST_MODEL_CACHE_HIT[slot] = False
        return None
    entry = _SERVE_MODEL_CACHE.get(slot)
    if entry is not None and entry[0] == key:
        _LAST_MODEL_CACHE_HIT[slot] = True
        return entry[1]
    _LAST_MODEL_CACHE_HIT[slot] = False
    return None


def last_model_cache_hit(slot: str) -> bool:
    return bool(_LAST_MODEL_CACHE_HIT.get(slot, False))


def put_cached_model(slot: str, key: tuple[Any, ...], model: Any) -> Any:
    if not _SERVE_MODE:
        return model
    # Keep at most one model per slot to avoid holding multiple large checkpoints in VRAM.
    prev = _SERVE_MODEL_CACHE.get(slot)
    if prev is not None and prev[0] != key:
        _SERVE_MODEL_CACHE.pop(slot, None)
        del prev
        _release_cuda_cache()
    _SERVE_MODEL_CACHE[slot] = (key, model)
    return model


def clear_model_cache() -> None:
    _LAST_MODEL_CACHE_HIT.clear()
    if _SERVE_MODEL_CACHE:
        _SERVE_MODEL_CACHE.clear()
        _release_cuda_cache()


def _fail(code: str, message: str) -> NoReturn:
    if _SERVE_MODE:
        raise _TaskFailed(code, message)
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
    "large-v3-turbo": "mobiuslabsgmbh/faster-whisper-large-v3-turbo",
    "turbo": "mobiuslabsgmbh/faster-whisper-large-v3-turbo",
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

_COHERE_ASR_REPOS = {
    "cohere-asr": "CohereLabs/cohere-transcribe-2.0",
    "cohere-transcribe-2.0": "CohereLabs/cohere-transcribe-2.0",
    "cohere-2b": "CohereLabs/cohere-transcribe-2.0",
    "2b": "CohereLabs/cohere-transcribe-2.0",
    "coherelabs/cohere-transcribe-2.0": "CohereLabs/cohere-transcribe-2.0",
    "cohere-transcribe-2.0-nano": "CohereLabs/cohere-transcribe-2.0-nano",
    "cohere-nano": "CohereLabs/cohere-transcribe-2.0-nano",
    "nano": "CohereLabs/cohere-transcribe-2.0-nano",
    "coherelabs/cohere-transcribe-2.0-nano": "CohereLabs/cohere-transcribe-2.0-nano",
}

_MOSS_LOCAL_REPOS = {
    "moss-local": "OpenMOSS-Team/MOSS-Transcribe-Diarize",
    "moss-transcribe-diarize": "OpenMOSS-Team/MOSS-Transcribe-Diarize",
    "openmoss-team/moss-transcribe-diarize": "OpenMOSS-Team/MOSS-Transcribe-Diarize",
}

_FUNASR_NANO_REPOS = {
    "funasr-nano": "FunAudioLLM/Fun-ASR-Nano-2512-hf",
    "fun-asr-nano": "FunAudioLLM/Fun-ASR-Nano-2512-hf",
    "fun-asr-nano-2512": "FunAudioLLM/Fun-ASR-Nano-2512-hf",
    "fun-asr-nano-2512-hf": "FunAudioLLM/Fun-ASR-Nano-2512-hf",
    "funaudiollm/fun-asr-nano-2512-hf": "FunAudioLLM/Fun-ASR-Nano-2512-hf",
}

_KANARIA_REPOS = {
    "kanaria": "Parakeet-Inc/kanaria",
    "kanaria-v1.0": "Parakeet-Inc/kanaria",
    "parakeet-inc/kanaria": "Parakeet-Inc/kanaria",
}

_HAAS_JA_REPOS = {
    "haas-ja": "third-intelligence/Haas-ja-v1.5-ONNX",
    "haas-ja-v1.5": "third-intelligence/Haas-ja-v1.5-ONNX",
    "haas-ja-v1.5-int8": "third-intelligence/Haas-ja-v1.5-ONNX",
    "third-intelligence/haas-ja-v1.5-onnx": "third-intelligence/Haas-ja-v1.5-ONNX",
}

_MODEL_PULL_NAMES = {
    "Qwen/Qwen3-ForcedAligner-0.6B": "qwen3-aligner",
    "Qwen/Qwen3-ASR-0.6B": "qwen3-asr-0.6b",
    "Qwen/Qwen3-ASR-1.7B": "qwen3-asr-1.7b",
    "Systran/faster-whisper-small": "faster-whisper-small",
    "Systran/faster-whisper-large-v3": "faster-whisper-large-v3",
    "mobiuslabsgmbh/faster-whisper-large-v3-turbo": "faster-whisper-large-v3-turbo",
    "funasr/paraformer-zh": "funasr-paraformer-zh",
    "funasr/fsmn-vad": "funasr-fsmn-vad",
    "funasr/campplus": "funasr-campplus",
    "Wespeaker/wespeaker-voxceleb-resnet293-LM": "wespeaker-resnet293",
    "nvidia/Nemotron-3-Diarization": "nemotron-3-diarization",
    "OpenMOSS-Team/MOSS-Transcribe-Diarize": "moss-transcribe-diarize",
    "FunAudioLLM/Fun-ASR-Nano-2512-hf": "fun-asr-nano-2512",
    "Parakeet-Inc/kanaria": "kanaria",
    "third-intelligence/Haas-ja-v1.5-ONNX": "haas-ja-v1.5-int8",
    "CohereLabs/cohere-transcribe-2.0": "cohere-transcribe-2.0",
    "CohereLabs/cohere-transcribe-2.0-nano": "cohere-transcribe-2.0-nano",
    "onnx-community/silero-vad": "silero-vad",
    "Horizon-Labs/punctuation-restoration-small": "punct-multilingual-small",
    "Horizon-Labs/punctuation-restoration-base": "punct-multilingual-base",
}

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
    if Path(repo_or_path).exists():
        return repo_or_path
    for env_name in ("SUBHUE_MODEL_CACHE", "HF_HUB_CACHE", "HF_HOME"):
        base = os.environ.get(env_name)
        if not base:
            continue
        roots = [Path(base) / "hub", Path(base)] if env_name == "HF_HOME" else [Path(base)]
        for root in roots:
            snaps = root / ("models--" + repo_or_path.replace("/", "--")) / "snapshots"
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
    return _resolve_hf_model_path(_FASTER_WHISPER_REPOS.get(name, name), required=True)


def _resolve_funasr_model(name: str) -> str:
    return _resolve_hf_model_path(_FUNASR_HF_REPOS.get(name, name), required=True)


def _resolve_qwen_asr_repo(value: Any) -> str:
    raw = "" if value is None else str(value).strip()
    if not raw:
        return "Qwen/Qwen3-ASR-0.6B"
    if Path(raw).exists():
        return raw
    return _QWEN_ASR_REPOS.get(raw.lower(), raw)


def _resolve_cohere_asr_repo(value: Any) -> str:
    raw = "" if value is None else str(value).strip()
    if not raw:
        return "CohereLabs/cohere-transcribe-2.0"
    if Path(raw).exists():
        return raw
    return _COHERE_ASR_REPOS.get(raw.lower(), raw)


def _resolve_moss_local_repo(value: Any) -> str:
    raw = "" if value is None else str(value).strip()
    if not raw:
        return "OpenMOSS-Team/MOSS-Transcribe-Diarize"
    if Path(raw).exists():
        return raw
    return _MOSS_LOCAL_REPOS.get(raw.lower(), raw)


def _resolve_funasr_nano_repo(value: Any) -> str:
    raw = "" if value is None else str(value).strip()
    if not raw:
        return "FunAudioLLM/Fun-ASR-Nano-2512-hf"
    if Path(raw).exists():
        return raw
    return _FUNASR_NANO_REPOS.get(raw.lower(), raw)


def _resolve_kanaria_repo(value: Any) -> str:
    raw = "" if value is None else str(value).strip()
    if not raw:
        return "Parakeet-Inc/kanaria"
    if Path(raw).exists():
        return raw
    return _KANARIA_REPOS.get(raw.lower(), raw)


def _resolve_haas_ja_repo(value: Any) -> str:
    raw = "" if value is None else str(value).strip()
    if not raw:
        return "third-intelligence/Haas-ja-v1.5-ONNX"
    if Path(raw).exists():
        return raw
    return _HAAS_JA_REPOS.get(raw.lower(), raw)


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


def _resolve_torch_device(requested: Any, torch_mod: Any) -> str:
    raw = str(requested or "").strip().lower()
    if raw and raw != "auto":
        return raw
    try:
        return "cuda" if torch_mod.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


def _resolve_torch_dtype(requested: Any, device: str, torch_mod: Any) -> Any:
    raw = str(requested or "").strip().lower()
    if not raw or raw == "auto":
        return torch_mod.bfloat16 if device.startswith("cuda") else torch_mod.float32
    mapping = {
        "bf16": torch_mod.bfloat16,
        "bfloat16": torch_mod.bfloat16,
        "fp16": torch_mod.float16,
        "float16": torch_mod.float16,
        "fp32": torch_mod.float32,
        "float32": torch_mod.float32,
    }
    return mapping.get(raw, torch_mod.bfloat16 if device.startswith("cuda") else torch_mod.float32)


def _resolve_ct2_device_compute(payload: dict[str, Any]) -> tuple[str, str]:
    device = str(payload.get("device") or "auto").strip().lower() or "auto"
    compute_type = str(payload.get("compute_type") or "auto").strip().lower() or "auto"
    return device, compute_type


def _apply_attn_impl(kwargs: dict[str, Any], payload: dict[str, Any]) -> None:
    attn = str(payload.get("attn_implementation") or "").strip()
    if attn:
        kwargs["attn_implementation"] = attn


def _ort_providers(requested: Any, ort_mod: Any) -> list[str]:
    """Resolve ONNX Runtime execution providers; defaults to CPU for low-overhead small models."""
    raw = str(requested or "cpu").strip().lower()
    if raw in {"", "cpu"}:
        return ["CPUExecutionProvider"]
    available: list[str] = []
    try:
        available = list(ort_mod.get_available_providers())
    except Exception:
        return ["CPUExecutionProvider"]
    if raw in {"cuda", "gpu", "auto"} and "CUDAExecutionProvider" in available:
        return ["CUDAExecutionProvider", "CPUExecutionProvider"]
    return ["CPUExecutionProvider"]
