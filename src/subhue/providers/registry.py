from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

ProviderTier = Literal["cloud", "local", "host"]
ProviderStability = Literal["stable", "beta", "experimental"]
ModelStatus = Literal["recommended", "active", "legacy", "deprecated"]
CostTier = Literal["low", "medium", "high"]
ModelFamily = Literal["multimodal", "asr_dedicated"]

DEPRECATED_GEMINI_PREFIXES: tuple[str, ...] = ("gemini-2.5-", "gemini-2.0-", "gemini-1.5-", "gemini-4-argon")

_COHERE_LANGUAGES: tuple[str, ...] = (
    "ar",
    "de",
    "el",
    "en",
    "es",
    "fr",
    "it",
    "ja",
    "ko",
    "nl",
    "pl",
    "pt",
    "vi",
    "zh",
)


@dataclass(frozen=True)
class ProviderSpec:
    name: str
    tier: ProviderTier
    aliases: tuple[str, ...] = ()
    env_var: str | None = None
    local_env: str | None = None
    multimodal: bool = False
    stability: ProviderStability = "stable"
    explicit_only: bool = False
    model_keys: tuple[str, ...] = ()
    profile_model_key: str | None = None
    languages: tuple[str, ...] | None = None
    has_word_timestamps: bool = False
    has_diarization: bool = False
    license: str | None = None
    best_for: str = ""
    recipient: str | None = None
    default_model: str | None = None


@dataclass(frozen=True)
class CloudModelSpec:
    id: str
    provider: str
    family: ModelFamily
    status: ModelStatus
    cost_tier: CostTier
    modalities: tuple[str, ...]
    word_timestamps: bool = False
    diarization: bool = False
    keyterms_limit: int = 0
    max_diarization_minutes: int | None = None
    best_for: str = ""
    replaced_by: str | None = None
    pricing_ref: dict[str, Any] | None = None


PROVIDER_SPECS: tuple[ProviderSpec, ...] = (
    ProviderSpec(
        name="gemini",
        tier="cloud",
        env_var="GEMINI_API_KEY",
        multimodal=True,
        stability="stable",
        model_keys=("gemini-helium", "gemini-3.5-flash-lite", "gemini-4-neon", "gemini-4-carbon"),
        profile_model_key="gemini_model",
        has_diarization=True,
        license="commercial_api",
        best_for="multimodal video+audio (concerts, anime, variety, commentary, screencasts)",
        recipient="Google Gemini API (cloud upload)",
        default_model="gemini-helium",
    ),
    ProviderSpec(
        name="gemini-transcribe",
        tier="cloud",
        aliases=("gemini_transcribe",),
        env_var="GEMINI_API_KEY",
        multimodal=False,
        stability="beta",
        model_keys=("gemini-transcribe-1", "gemini-3.5-transcribe"),
        profile_model_key="gemini_transcribe_model",
        has_word_timestamps=True,
        has_diarization=True,
        license="commercial_api",
        best_for="dedicated audio-only ASR with word timestamps, diarization (<=15m), and up to 1,000 keyterms",
        recipient="Google Gemini API (cloud upload)",
        default_model="gemini-transcribe-1",
    ),
    ProviderSpec(
        name="deepgram",
        tier="cloud",
        env_var="DEEPGRAM_API_KEY",
        stability="beta",
        has_word_timestamps=True,
        has_diarization=True,
        license="commercial_api",
        best_for="fast audio-only ASR with word timestamps and diarization",
        recipient="Deepgram API (cloud upload)",
    ),
    ProviderSpec(
        name="assemblyai",
        tier="cloud",
        env_var="ASSEMBLYAI_API_KEY",
        stability="beta",
        has_word_timestamps=True,
        has_diarization=True,
        license="commercial_api",
        best_for="audio-only ASR with word timestamps and diarization",
        recipient="AssemblyAI API (cloud upload)",
    ),
    ProviderSpec(
        name="moss",
        tier="cloud",
        env_var="MOSS_API_KEY",
        stability="experimental",
        explicit_only=True,
        has_diarization=True,
        license="commercial_api_experimental",
        best_for="live singing/stage audio with keyterms (experimental third-party endpoint)",
        recipient="MOSS API (cloud upload)",
    ),
    ProviderSpec(
        name="host_agent",
        tier="host",
        multimodal=True,
        stability="stable",
        has_diarization=True,
        license="host_session",
        best_for="no-API-key multimodal transcription via host agent (3-step protocol)",
        recipient="Host Agent (local session / model provider)",
    ),
    ProviderSpec(
        name="qwen3-asr",
        tier="local",
        local_env="align-qwen",
        stability="stable",
        model_keys=("qwen3-asr-0.6b", "qwen3-asr-1.7b"),
        profile_model_key="qwen_asr_model",
        license="Apache-2.0",
        best_for="general multilingual speech and singing (recommended local default)",
        default_model="qwen3-asr-0.6b",
    ),
    ProviderSpec(
        name="faster-whisper",
        tier="local",
        aliases=("whisper",),
        local_env="local-asr",
        stability="stable",
        model_keys=("faster-whisper-small", "faster-whisper-large-v3-turbo", "faster-whisper-large-v3"),
        has_word_timestamps=True,
        license="MIT",
        best_for="native word timestamps and fast drafts (CUDA turbo / small)",
        default_model="small",
    ),
    ProviderSpec(
        name="funasr",
        tier="local",
        local_env="local-asr",
        stability="beta",
        model_keys=("funasr-paraformer-zh",),
        has_diarization=True,
        license="MIT",
        best_for="Mandarin speech with native cam++ diarization",
        default_model="paraformer-zh",
    ),
    ProviderSpec(
        name="funasr-nano",
        tier="local",
        aliases=("fun-asr-nano",),
        local_env="local-asr",
        stability="beta",
        model_keys=("fun-asr-nano-2512",),
        profile_model_key="funasr_nano_model",
        license="Apache-2.0",
        best_for="lightweight zh/en/ja multilingual speech",
    ),
    ProviderSpec(
        name="kanaria",
        tier="local",
        local_env="local-asr",
        stability="experimental",
        model_keys=("kanaria",),
        profile_model_key="kanaria_model",
        languages=("ja",),
        has_word_timestamps=True,
        license="Apache-2.0",
        best_for="ultra-fast CPU Japanese INT8 ONNX (~275 MB)",
    ),
    ProviderSpec(
        name="haas-ja",
        tier="local",
        aliases=("haas-ja-v1.5",),
        local_env="local-asr",
        stability="experimental",
        model_keys=("haas-ja-v1.5-int8",),
        languages=("ja",),
        license="Apache-2.0",
        best_for="high-accuracy Japanese ONNX (733 MB)",
    ),
    ProviderSpec(
        name="moss-local",
        tier="local",
        aliases=("moss-transcribe-diarize",),
        local_env="local-asr",
        stability="experimental",
        model_keys=("moss-transcribe-diarize",),
        profile_model_key="moss_local_model",
        has_diarization=True,
        license="Apache-2.0",
        best_for="offline end-to-end Mandarin ASR + speaker diarization (0.9B)",
    ),
    ProviderSpec(
        name="cohere-asr",
        tier="local",
        aliases=("cohere", "cohere-transcribe"),
        local_env="local-asr",
        stability="beta",
        model_keys=("cohere-transcribe-2.0", "cohere-transcribe-2.0-nano"),
        profile_model_key="cohere_asr_model",
        languages=_COHERE_LANGUAGES,
        has_word_timestamps=True,
        license="Apache-2.0",
        best_for="14-language commercial speech ASR with 10ms alignment",
    ),
)

CLOUD_MODEL_SPECS: tuple[CloudModelSpec, ...] = (
    CloudModelSpec(
        id="gemini-helium",
        provider="gemini",
        family="multimodal",
        status="recommended",
        cost_tier="medium",
        modalities=("video", "audio", "image"),
        diarization=True,
        best_for="fast token-efficient default for multimodal video+audio and visual speaker anchoring",
        pricing_ref={
            "estimate_only": True,
            "as_of": "2026-12-31",
            "url": "https://ai.google.dev/gemini-api/docs/pricing",
            "note": "Check official Gemini API pricing page for current token/audio rates and tier limits.",
        },
    ),
    CloudModelSpec(
        id="gemini-3.5-flash-lite",
        provider="gemini",
        family="multimodal",
        status="active",
        cost_tier="low",
        modalities=("video", "audio", "image"),
        diarization=True,
        best_for="fastest, lowest-cost multimodal option for high-volume drafts",
        pricing_ref={
            "estimate_only": True,
            "as_of": "2026-12-31",
            "url": "https://ai.google.dev/gemini-api/docs/pricing",
            "note": "Check official Gemini API pricing page for current token/audio rates and tier limits.",
        },
    ),
    CloudModelSpec(
        id="gemini-4-neon",
        provider="gemini",
        family="multimodal",
        status="active",
        cost_tier="high",
        modalities=("video", "audio", "image"),
        diarization=True,
        best_for="higher-accuracy reasoning on complex visual scenes when cost is secondary",
        pricing_ref={
            "estimate_only": True,
            "as_of": "2026-12-31",
            "url": "https://ai.google.dev/gemini-api/docs/pricing",
            "note": "Check official Gemini API pricing page for current token/audio rates and tier limits.",
        },
    ),
    CloudModelSpec(
        id="gemini-4-carbon",
        provider="gemini",
        family="multimodal",
        status="active",
        cost_tier="high",
        modalities=("video", "audio", "image"),
        diarization=True,
        best_for="frontier reasoning model for difficult multimodal disambiguation (highest cost)",
        pricing_ref={
            "estimate_only": True,
            "as_of": "2026-12-31",
            "url": "https://ai.google.dev/gemini-api/docs/pricing",
            "note": "Check official Gemini API pricing page for current token/audio rates and tier limits.",
        },
    ),
    CloudModelSpec(
        id="gemini-transcribe-1",
        provider="gemini-transcribe",
        family="asr_dedicated",
        status="recommended",
        cost_tier="low",
        modalities=("audio",),
        word_timestamps=True,
        diarization=True,
        keyterms_limit=1000,
        max_diarization_minutes=15,
        best_for="default dedicated audio ASR (word timestamps, verbatim mode, <=1,000 keyterms, <=15m diarization)",
        pricing_ref={
            "estimate_only": True,
            "as_of": "2026-12-31",
            "url": "https://ai.google.dev/gemini-api/docs/pricing",
            "note": "37% cheaper than gemini-3.5-transcribe per Gemini docs; check pricing page for exact rates.",
        },
    ),
    CloudModelSpec(
        id="gemini-3.5-transcribe",
        provider="gemini-transcribe",
        family="asr_dedicated",
        status="legacy",
        cost_tier="medium",
        modalities=("audio",),
        word_timestamps=True,
        diarization=True,
        keyterms_limit=1000,
        max_diarization_minutes=15,
        best_for="previous-generation dedicated transcription model",
        replaced_by="gemini-transcribe-1",
        pricing_ref={
            "estimate_only": True,
            "as_of": "2026-12-31",
            "url": "https://ai.google.dev/gemini-api/docs/pricing",
            "note": "Prefer gemini-transcribe-1 for new workloads.",
        },
    ),
    CloudModelSpec(
        id="nova-3",
        provider="deepgram",
        family="asr_dedicated",
        status="recommended",
        cost_tier="low",
        modalities=("audio",),
        word_timestamps=True,
        diarization=True,
        keyterms_limit=20,
        best_for="fast audio-only ASR with native word timestamps, diarization, and keyterms",
        pricing_ref={
            "estimate_only": True,
            "as_of": "2026-12-31",
            "url": "https://deepgram.com/pricing",
            "note": "Check Deepgram pricing page for current per-minute rates.",
        },
    ),
    CloudModelSpec(
        id="universal",
        provider="assemblyai",
        family="asr_dedicated",
        status="recommended",
        cost_tier="medium",
        modalities=("audio",),
        word_timestamps=True,
        diarization=True,
        keyterms_limit=20,
        best_for="audio-only ASR with word timestamps, diarization, and word_boost",
        pricing_ref={
            "estimate_only": True,
            "as_of": "2026-12-31",
            "url": "https://www.assemblyai.com/pricing",
            "note": "Check AssemblyAI pricing page for current per-hour rates.",
        },
    ),
    CloudModelSpec(
        id="moss-transcribe-diarize-pro",
        provider="moss",
        family="asr_dedicated",
        status="recommended",
        cost_tier="low",
        modalities=("audio",),
        diarization=True,
        keyterms_limit=20,
        best_for="experimental live singing/stage audio ASR with diarization (explicit-only third-party API)",
        pricing_ref={
            "estimate_only": True,
            "as_of": "2026-12-31",
            "url": "https://api.mosi.cn",
            "note": "Third-party endpoint; confirm pricing and data-retention terms before uploading.",
        },
    ),
)

_ALIAS_TO_CANONICAL: dict[str, str] = {
    alias: spec.name for spec in PROVIDER_SPECS for alias in (spec.name, *spec.aliases)
}
_SPEC_BY_NAME: dict[str, ProviderSpec] = {
    alias: spec for spec in PROVIDER_SPECS for alias in (spec.name, *spec.aliases)
}


def canonical_provider_name(name: str) -> str:
    cleaned = str(name or "").strip()
    return _ALIAS_TO_CANONICAL.get(cleaned, cleaned)


def get_provider_spec(name: str) -> ProviderSpec | None:
    cleaned = str(name or "").strip()
    return _SPEC_BY_NAME.get(cleaned) or _SPEC_BY_NAME.get(canonical_provider_name(cleaned))


def all_provider_names(*, include_host: bool = True) -> tuple[str, ...]:
    return tuple(spec.name for spec in PROVIDER_SPECS if include_host or spec.tier != "host")


def cloud_provider_env_map() -> dict[str, str]:
    return {spec.name: spec.env_var for spec in PROVIDER_SPECS if spec.tier == "cloud" and spec.env_var}


def local_provider_env_map() -> dict[str, str]:
    out: dict[str, str] = {}
    for spec in PROVIDER_SPECS:
        if spec.tier == "local" and spec.local_env:
            for key in (spec.name, *spec.aliases):
                out[key] = spec.local_env
    return out


def multimodal_provider_names() -> set[str]:
    return {spec.name for spec in PROVIDER_SPECS if spec.multimodal}


def provider_model_keys_map() -> dict[str, tuple[str, ...]]:
    out: dict[str, tuple[str, ...]] = {}
    for spec in PROVIDER_SPECS:
        if spec.model_keys:
            for key in (spec.name, *spec.aliases):
                out[key] = spec.model_keys
    return out


def provider_language_allowlist_map() -> dict[str, frozenset[str]]:
    out: dict[str, frozenset[str]] = {}
    for spec in PROVIDER_SPECS:
        if spec.languages:
            allowed = frozenset(spec.languages)
            for key in (spec.name, *spec.aliases):
                out[key] = allowed
    return out


def provider_profile_model_key_map() -> dict[str, str]:
    out: dict[str, str] = {}
    for spec in PROVIDER_SPECS:
        if spec.profile_model_key:
            for key in (spec.name, *spec.aliases):
                out[key] = spec.profile_model_key
    return out


def provider_stability_map() -> dict[str, str]:
    out: dict[str, str] = {}
    for spec in PROVIDER_SPECS:
        for key in (spec.name, *spec.aliases):
            out[key] = spec.stability
    return out


def provider_recipients_map() -> dict[str, str]:
    out: dict[str, str] = {}
    for spec in PROVIDER_SPECS:
        if spec.recipient:
            for key in (spec.name, *spec.aliases):
                out[key] = spec.recipient
    return out


def provider_default_models_map() -> dict[str, str]:
    out: dict[str, str] = {}
    for spec in PROVIDER_SPECS:
        default_m = spec.default_model or (spec.model_keys[0] if spec.model_keys else None)
        if default_m:
            for key in (spec.name, *spec.aliases):
                out[key] = default_m
    return out


def cloud_models_for_provider(provider: str) -> tuple[CloudModelSpec, ...]:
    canonical = canonical_provider_name(provider)
    return tuple(spec for spec in CLOUD_MODEL_SPECS if spec.provider == canonical)


def is_deprecated_gemini_model(model: str) -> bool:
    norm = str(model or "").strip().lower()
    return any(norm.startswith(prefix) for prefix in DEPRECATED_GEMINI_PREFIXES)
