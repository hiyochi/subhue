from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

ProviderTier = Literal["cloud", "local", "host"]


@dataclass(frozen=True)
class ProviderSpec:
    name: str
    tier: ProviderTier
    aliases: tuple[str, ...] = ()
    env_var: str | None = None
    local_env: str | None = None
    multimodal: bool = False


PROVIDER_SPECS: tuple[ProviderSpec, ...] = (
    ProviderSpec(name="gemini", tier="cloud", env_var="GEMINI_API_KEY", multimodal=True),
    ProviderSpec(name="deepgram", tier="cloud", env_var="DEEPGRAM_API_KEY"),
    ProviderSpec(name="assemblyai", tier="cloud", env_var="ASSEMBLYAI_API_KEY"),
    ProviderSpec(name="moss", tier="cloud", env_var="MOSS_API_KEY"),
    ProviderSpec(name="host_agent", tier="host", multimodal=True),
    ProviderSpec(name="qwen3-asr", tier="local", local_env="align-qwen"),
    ProviderSpec(name="faster-whisper", tier="local", aliases=("whisper",), local_env="local-asr"),
    ProviderSpec(name="funasr", tier="local", local_env="local-asr"),
    ProviderSpec(name="funasr-nano", tier="local", aliases=("fun-asr-nano",), local_env="local-asr"),
    ProviderSpec(name="kanaria", tier="local", local_env="local-asr"),
    ProviderSpec(name="haas-ja", tier="local", aliases=("haas-ja-v1.5",), local_env="local-asr"),
    ProviderSpec(name="moss-local", tier="local", aliases=("moss-transcribe-diarize",), local_env="local-asr"),
    ProviderSpec(name="cohere-asr", tier="local", aliases=("cohere", "cohere-transcribe"), local_env="local-asr"),
)

_ALIAS_TO_CANONICAL: dict[str, str] = {
    alias: spec.name for spec in PROVIDER_SPECS for alias in (spec.name, *spec.aliases)
}


def canonical_provider_name(name: str) -> str:
    cleaned = str(name or "").strip()
    return _ALIAS_TO_CANONICAL.get(cleaned, cleaned)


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
