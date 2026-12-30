from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from typing import Any

from .runner import MODEL_REGISTRY, model_cache_dir
from .workers.common import _FASTER_WHISPER_REPOS, _FUNASR_HF_REPOS, _snapshot_complete

# Canonical model keys in MODEL_REGISTRY per local provider (ordered for cache probing).
PROVIDER_DEFAULT_MODEL_KEYS: dict[str, tuple[str, ...]] = {
    "qwen3-asr": ("qwen3-asr-0.6b", "qwen3-asr-1.7b"),
    "faster-whisper": ("faster-whisper-small", "faster-whisper-large-v3-turbo", "faster-whisper-large-v3"),
    "whisper": ("faster-whisper-small", "faster-whisper-large-v3-turbo", "faster-whisper-large-v3"),
    "funasr": ("funasr-paraformer-zh",),
    "funasr-nano": ("fun-asr-nano-2512",),
    "fun-asr-nano": ("fun-asr-nano-2512",),
    "kanaria": ("kanaria",),
    "haas-ja": ("haas-ja-v1.5-int8",),
    "haas-ja-v1.5": ("haas-ja-v1.5-int8",),
    "moss-local": ("moss-transcribe-diarize",),
    "moss-transcribe-diarize": ("moss-transcribe-diarize",),
    "cohere-asr": ("cohere-transcribe-2.0", "cohere-transcribe-2.0-nano"),
    "cohere": ("cohere-transcribe-2.0", "cohere-transcribe-2.0-nano"),
    "cohere-transcribe": ("cohere-transcribe-2.0", "cohere-transcribe-2.0-nano"),
}

PROVIDER_LANGUAGE_ALLOWLIST: dict[str, frozenset[str]] = {
    "kanaria": frozenset({"ja"}),
    "haas-ja": frozenset({"ja"}),
    "haas-ja-v1.5": frozenset({"ja"}),
    "cohere-asr": frozenset({"ar", "de", "el", "en", "es", "fr", "it", "ja", "ko", "nl", "pl", "pt", "vi", "zh"}),
    "cohere": frozenset({"ar", "de", "el", "en", "es", "fr", "it", "ja", "ko", "nl", "pl", "pt", "vi", "zh"}),
    "cohere-transcribe": frozenset({"ar", "de", "el", "en", "es", "fr", "it", "ja", "ko", "nl", "pl", "pt", "vi", "zh"}),
}

_PROVIDER_MODEL_PROFILE_KEYS: dict[str, str] = {
    "qwen3-asr": "qwen_asr_model",
    "cohere-asr": "cohere_asr_model",
    "funasr-nano": "funasr_nano_model",
    "moss-local": "moss_local_model",
    "kanaria": "kanaria_model",
}

_MIN_CUDA_VRAM_MIB_FOR_LARGE = 6000


def _base_lang(language: str | None) -> str | None:
    if not language:
        return None
    raw = str(language).strip().lower().replace("_", "-")
    if not raw or raw == "auto":
        return None
    return raw.split("-")[0]


def provider_supports_language(provider: str, language: str | None) -> bool:
    base = _base_lang(language)
    if not base:
        return True
    allowed = PROVIDER_LANGUAGE_ALLOWLIST.get(provider)
    return True if allowed is None else base in allowed


def is_model_cached(cfg: dict[str, Any], model_key: str) -> bool:
    spec = MODEL_REGISTRY.get(model_key)
    if not spec:
        return False
    cache = model_cache_dir(cfg)
    repo_dir = cache / ("models--" + spec["repo_id"].replace("/", "--"))
    snaps = repo_dir / "snapshots"
    return snaps.is_dir() and any(_snapshot_complete(p) for p in snaps.iterdir())


def local_provider_has_cached_model(cfg: dict[str, Any], provider: str, profile: dict[str, Any] | None = None) -> bool:
    """Return True if a local provider has at least one usable cached model on disk."""
    prof = profile or {}
    explicit_key = _PROVIDER_MODEL_PROFILE_KEYS.get(provider)
    explicit_val = prof.get(explicit_key) if explicit_key else None
    if explicit_val and Path(str(explicit_val)).exists():
        return True
    if provider == "haas-ja":
        models_cfg = cfg.get("models") if isinstance(cfg, dict) else {}
        custom = str((models_cfg or {}).get("haas_model_dir") or "").strip()
        if custom and Path(custom).expanduser().is_dir():
            return True
    keys = PROVIDER_DEFAULT_MODEL_KEYS.get(provider)
    if not keys:
        return True
    return any(is_model_cached(cfg, k) for k in keys)


def detect_cuda_vram_mib() -> int | None:
    """Best-effort query of GPU0 VRAM in MiB via nvidia-smi."""
    smi = shutil.which("nvidia-smi")
    if not smi:
        return None
    try:
        proc = subprocess.run(
            [smi, "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=5,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            first = proc.stdout.strip().splitlines()[0].strip()
            return int(float(first))
    except Exception:
        return None
    return None


def _has_capable_cuda(cfg: dict[str, Any]) -> bool:
    from .env_manager import detect_gpu

    models_cfg = cfg.get("models") if isinstance(cfg, dict) else {}
    req_dev = str((models_cfg or {}).get("device") or "").strip().lower()
    if req_dev == "cpu":
        return False
    gpu = detect_gpu()
    if gpu.get("kind") != "cuda":
        return False
    vram = detect_cuda_vram_mib()
    return vram is None or vram >= _MIN_CUDA_VRAM_MIB_FOR_LARGE


def is_valid_faster_whisper_model(value: str) -> bool:
    raw = str(value or "").strip()
    if not raw:
        return False
    low = raw.lower()
    return (
        low in _FASTER_WHISPER_REPOS
        or low.startswith(("systran/", "mobiuslabsgmbh/", "openai/"))
        or Path(raw).exists()
    )


def is_valid_funasr_model(value: str) -> bool:
    raw = str(value or "").strip()
    if not raw:
        return False
    low = raw.lower()
    return low in _FUNASR_HF_REPOS or low.startswith("funasr/") or Path(raw).exists()


def apply_explicit_model_override(profile: dict[str, Any], provider: str, explicit_model: str | None) -> None:
    """Ensure CLI --model always takes precedence over provider-specific defaults in profile/config."""
    if not explicit_model:
        return
    profile["model"] = explicit_model
    key = _PROVIDER_MODEL_PROFILE_KEYS.get(provider)
    if key:
        profile[key] = explicit_model


def resolve_local_model_selection(
    cfg: dict[str, Any],
    profile: dict[str, Any],
    provider: str,
    *,
    explicit_model: str | None = None,
) -> dict[str, str]:
    """Choose the default local model for a provider with a transparent selection reason."""
    if explicit_model:
        return {"provider": provider, "model": explicit_model, "reason": "explicit_flag"}

    spec_key = _PROVIDER_MODEL_PROFILE_KEYS.get(provider)
    if spec_key and profile.get(spec_key):
        return {"provider": provider, "model": str(profile[spec_key]), "reason": "profile_or_config_default"}

    # Respect profile-pinned `model` (e.g. fast_draft pinning faster-whisper `small`).
    if profile.get("model"):
        return {"provider": provider, "model": str(profile["model"]), "reason": "profile_default"}

    policy = str((cfg.get("defaults") or {}).get("local_model_selection") or "auto").strip().lower()
    if policy == "auto":
        if provider == "qwen3-asr":
            if _has_capable_cuda(cfg) and is_model_cached(cfg, "qwen3-asr-1.7b"):
                profile["qwen_asr_model"] = "qwen3-asr-1.7b"
                return {"provider": provider, "model": "qwen3-asr-1.7b", "reason": "cached+cuda"}
            return {"provider": provider, "model": "qwen3-asr-0.6b", "reason": "default_minimal"}

        if provider in {"faster-whisper", "whisper"}:
            if _has_capable_cuda(cfg):
                if is_model_cached(cfg, "faster-whisper-large-v3-turbo"):
                    profile["model"] = "large-v3-turbo"
                    return {"provider": provider, "model": "large-v3-turbo", "reason": "cached+cuda"}
                if is_model_cached(cfg, "faster-whisper-large-v3"):
                    profile["model"] = "large-v3"
                    return {"provider": provider, "model": "large-v3", "reason": "cached+cuda"}
            return {"provider": provider, "model": "small", "reason": "default_minimal"}

        if provider in {"cohere-asr", "cohere", "cohere-transcribe"}:
            if is_model_cached(cfg, "cohere-transcribe-2.0"):
                return {"provider": provider, "model": "cohere-transcribe-2.0", "reason": "cached_default"}
            if is_model_cached(cfg, "cohere-transcribe-2.0-nano"):
                profile["cohere_asr_model"] = "cohere-transcribe-2.0-nano"
                return {"provider": provider, "model": "cohere-transcribe-2.0-nano", "reason": "cached_fallback"}
            return {"provider": provider, "model": "cohere-transcribe-2.0", "reason": "provider_default"}

    static_defaults = {
        "qwen3-asr": "qwen3-asr-0.6b",
        "faster-whisper": "small",
        "whisper": "small",
        "cohere-asr": "cohere-transcribe-2.0",
        "funasr": "paraformer-zh",
        "funasr-nano": "fun-asr-nano-2512",
        "moss-local": "moss-transcribe-diarize",
        "kanaria": "kanaria",
        "haas-ja": "haas-ja-v1.5-int8",
    }
    if provider in static_defaults:
        reason = "default_minimal" if provider in {"qwen3-asr", "faster-whisper", "whisper"} else "provider_default"
        return {"provider": provider, "model": static_defaults[provider], "reason": reason}
    return {"provider": provider, "model": "", "reason": "provider_default"}
