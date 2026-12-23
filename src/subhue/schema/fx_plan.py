from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


class SafeZones(BaseModel):
    model_config = ConfigDict(extra="allow")
    top: int = Field(default=60, ge=0)
    bottom: int = Field(default=120, ge=0)
    left: int = Field(default=80, ge=0)
    right: int = Field(default=80, ge=0)


class OrigStyle(BaseModel):
    model_config = ConfigDict(extra="allow")
    alignment: int = 2
    margin_v: int = 140
    margin_h: int = 80
    font_size: int = 64
    spacing: float = 0.0
    outline_mode: Literal["outline", "fill"] = "outline"
    outline_color: str = "#101010"
    outline_width: float = 3.0
    shadow: float = 1.0
    max_lines: int = 2
    top_margin_v: int = 80


class TranslationStyle(BaseModel):
    model_config = ConfigDict(extra="allow")
    color_mode: Literal["mirror", "subtle_outline", "solid"] = "mirror"
    fallback_color: str = "#FFFFFF"
    font_size: int = 44
    spacing: float = 0.0
    outline_color: str = "#101010"
    outline_width: float = 2.0
    shadow: float = 1.0
    margin_v: int = 70
    gap: int = 12


class FxPlan(BaseModel):
    model_config = ConfigDict(extra="allow")
    version: str = "1.0.0"
    display_mode: Literal["bilingual", "translated_only", "original_only"] = "bilingual"
    render_mode: Literal["char", "clip"] = "char"
    clip_steps: int = Field(default=20, ge=2, le=64)
    font: str = "Noto Sans CJK SC"
    font_file: str | None = None
    translation_font: str | None = None
    bold: bool = True
    translation_bold: bool = False
    safe_zones: SafeZones = Field(default_factory=SafeZones)
    orig_style: OrigStyle = Field(default_factory=OrigStyle)
    translation_style: TranslationStyle = Field(default_factory=TranslationStyle)
    translation_language: str = "zh-CN"
    layers: dict[str, int] = Field(
        default_factory=lambda: {"fx": 0, "tr": 1, "orig": 2, "harmony": 3}
    )
    collision_avoidance: bool = True
    glow_fx: bool = True
    glow_blur: float = Field(default=6.0, ge=0.0)
    glow_outline_add: float = Field(default=8.0, ge=0.0)
    text_blur: float = Field(default=0.0, ge=0.0)
    fade_in_ms: int = Field(default=0, ge=0)
    fade_out_ms: int = Field(default=0, ge=0)
    karaoke: bool = False
    karaoke_pre_color: str = "#FFFFFF"
    mc_outline_color: str | None = None
    editable: bool = False
    default_fx_preset: str | None = None

    @field_validator("safe_zones", mode="before")
    @classmethod
    def _safe_zones(cls, v: Any) -> Any:
        return v if v is not None else {}

    def layer(self, name: str) -> int:
        return int(self.layers.get(name, 0))
