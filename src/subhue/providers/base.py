from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, ClassVar

from pydantic import BaseModel, ConfigDict, Field


class ProviderSegment(BaseModel):
    model_config = ConfigDict(extra="allow")
    start_ms: int = Field(ge=0)
    end_ms: int = Field(ge=0)
    text: str
    raw_text: str | None = None
    language: str | None = None
    kind: str = "speech"
    text_source: str = "asr"
    speaker_ids: list[str] = Field(default_factory=list)
    track: int = 0
    confidence: float | None = None
    words: list[dict[str, Any]] = Field(default_factory=list)


class ProviderOutput(BaseModel):
    model_config = ConfigDict(extra="allow")
    provider: str
    model: str = ""
    modality: str = "audio"
    primary_language: str | None = None
    segments: list[ProviderSegment] = Field(default_factory=list)
    speakers: dict[str, Any] = Field(default_factory=dict)
    chapters: list[dict[str, Any]] = Field(default_factory=list)
    capabilities: dict[str, bool] = Field(
        default_factory=lambda: {
            "has_word_timestamps": False,
            "has_diarization": False,
            "has_confidence": False,
        }
    )
    report: dict[str, Any] = Field(default_factory=dict)


@dataclass
class ProviderContext:
    cfg: dict[str, Any]
    profile: dict[str, Any]
    workspace_dir: Path
    media_path: Path
    media: dict[str, Any]
    profile_name: str
    project_dir: Path
    resume: bool = False
    extra: dict[str, Any] = field(default_factory=dict)


class Provider:
    name = "base"
    capabilities: ClassVar[dict[str, bool]] = {
        "has_word_timestamps": False,
        "has_diarization": False,
        "has_confidence": False,
    }

    def transcribe(self, ctx: ProviderContext) -> ProviderOutput:
        raise NotImplementedError
