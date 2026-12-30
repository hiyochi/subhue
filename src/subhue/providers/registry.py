from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

ProviderTier = Literal["cloud", "local", "host"]
ProviderStability = Literal["stable", "beta", "experimental"]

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


PROVIDER_SPECS: tuple[ProviderSpec, ...] = (
    ProviderSpec(
        name="gemini",
        tier="cloud",
        env_var="GEMINI_API_KEY",
        multimodal=True,
        stability="stable",
        has_diarization=True,
        license="commercial_api",
        best_for="multimodal video+audio (concerts, anime, variety, commentary, screencasts)",
        recipient="Google Gemini API (cloud upload)",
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
