from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from .ir import validate_hex_color

SegmentRole = Literal["lyric", "chorus", "hook", "call", "mc", "comment"]
KaraokeStyle = Literal["kf", "swap", "pop"]
CharTransition = Literal["none", "fade", "wipe", "focus"]
VectorShape = Literal["star5", "sparkle4", "bezier_star4", "diamond", "note8", "snowflake"]
BilingualOrder = Literal["orig_top", "tr_top"]
SingingLayout = Literal["inherit", "split_orig_top", "split_tr_top"]
ColoredOutlineMode = Literal["fixed", "match", "tint"]


class TitleCard(BaseModel):
    model_config = ConfigDict(extra="allow")
    start_ms: int = Field(ge=0)
    end_ms: int = Field(gt=0)
    title: str
    subtitle: str = ""
    accent_color: str = "#FFAA33"
    star_color: str = "#FFF088"
    sub_color: str = "#FFEED0"
    outline_color: str = "#AA6618"
    text_outline_color: str = "#663618"

    @field_validator("accent_color", "star_color", "sub_color", "outline_color", "text_outline_color")
    @classmethod
    def _validate_color(cls, v: str) -> str:
        return validate_hex_color(v)

    @model_validator(mode="after")
    def _check_times(self) -> TitleCard:
        if self.end_ms <= self.start_ms:
            raise ValueError("title_card end_ms must be greater than start_ms")
        return self


class CallBadge(BaseModel):
    model_config = ConfigDict(extra="allow")
    start_ms: int = Field(ge=0)
    end_ms: int = Field(gt=0)
    text: str
    accent: bool = True

    @model_validator(mode="after")
    def _check_times(self) -> CallBadge:
        if self.end_ms <= self.start_ms:
            raise ValueError("call badge end_ms must be greater than start_ms")
        return self


class ChromaticGhost(BaseModel):
    model_config = ConfigDict(extra="allow")
    enabled: bool = True
    left_color: str = "#35E6FF"
    right_color: str = "#FF3D7F"
    dx: float = Field(default=4.5, ge=0.0, le=20.0)
    dy: float = Field(default=1.5, ge=0.0, le=20.0)
    alpha: float = Field(default=0.55, ge=0.0, le=1.0)
    blur: float = Field(default=1.4, ge=0.0, le=10.0)

    @field_validator("left_color", "right_color")
    @classmethod
    def _validate_color(cls, v: str) -> str:
        return validate_hex_color(v)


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
    color_mode: Literal["mirror", "subtle_outline", "solid"] = "solid"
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
    bilingual_order: BilingualOrder = "orig_top"
    singing_layout: SingingLayout = "inherit"
    punctuation: Literal["clean", "preserve_commas", "preserve_all"] | None = None
    strip_trailing_punct: bool = True
    replace_inner_cjk_punct: bool = True
    render_mode: Literal["char", "clip"] = "char"
    clip_steps: int = Field(default=20, ge=2, le=64)
    font: str = "Source Han Sans CN"
    font_file: str | None = None
    translation_font: str | None = None
    accent_font: str | None = None
    accent_bold: bool | None = None
    accent_color: str = "#FFF088"
    accent_outline_color: str = "#AA6618"
    bold: bool = True
    translation_bold: bool = False
    safe_zones: SafeZones = Field(default_factory=SafeZones)
    orig_style: OrigStyle = Field(default_factory=OrigStyle)
    translation_style: TranslationStyle = Field(default_factory=TranslationStyle)
    translation_language: str = "zh-CN"
    layers: dict[str, int] = Field(default_factory=lambda: {"fx": 0, "tr": 1, "orig": 2, "harmony": 3})
    collision_avoidance: bool = True
    glow_fx: bool = False
    glow_blur: float = Field(default=6.0, ge=0.0)
    glow_outline_add: float = Field(default=8.0, ge=0.0)
    chorus_glow_blur: float = Field(default=6.0, ge=0.0)
    chorus_outline_color: str | None = None
    hook_stars: bool = True
    hook_shape: VectorShape = "star5"
    hook_split_tone: bool = False
    chromatic_ghost: ChromaticGhost | None = None
    auto_latin_accent: bool = False
    accent_bar: bool = False
    accent_bar_color: str = "#FFE9A8"
    text_blur: float = Field(default=0.0, ge=0.0)
    fade_in_ms: int = Field(default=0, ge=0)
    fade_out_ms: int = Field(default=0, ge=0)
    suppress_continuous_fade: bool = True
    continuous_gap_ms: int = Field(default=80, ge=0, le=500)
    bilingual_gradient_align: bool = True
    focus_blur_max: float = Field(default=24.0, ge=0.0, le=60.0)
    karaoke: bool = False
    karaoke_style: KaraokeStyle = "kf"
    karaoke_pre_color: str = "#FFFFFF"
    char_transition: CharTransition = "none"
    char_stagger_ms: int = Field(default=30, ge=0, le=120)
    sparkle_fx: bool = False
    sparkle_shape: VectorShape = "sparkle4"
    sparkle_density: int = Field(default=3, ge=1, le=8)
    mc_outline_color: str | None = None
    lyric_color: str | None = None
    lyric_outline_color: str | None = None
    lyric_font: str | None = None
    lyric_translation_font: str | None = None
    lyric_font_size: int | None = Field(default=None, ge=12, le=200)
    lyric_spacing: float | None = Field(default=None, ge=0.0)
    lyric_translation_spacing: float | None = Field(default=None, ge=0.0)
    lyric_outline_width: float | None = Field(default=None, ge=0.0)
    lyric_shadow: float | None = Field(default=None, ge=0.0)
    top_track_scale: float = Field(default=1.0, ge=0.5, le=1.2)
    colored_outline_mode: ColoredOutlineMode = "fixed"
    title_card: TitleCard | None = None
    segment_roles: dict[str, SegmentRole] = Field(default_factory=dict)
    calls: list[CallBadge] = Field(default_factory=list)
    editable: bool = False
    default_fx_preset: str | None = None

    @field_validator("safe_zones", mode="before")
    @classmethod
    def _safe_zones(cls, v: Any) -> Any:
        return v if v is not None else {}

    @field_validator("accent_color", "accent_outline_color", "karaoke_pre_color", "accent_bar_color")
    @classmethod
    def _validate_fx_color(cls, v: str) -> str:
        return validate_hex_color(v)

    @field_validator("chorus_outline_color", "mc_outline_color", "lyric_color", "lyric_outline_color")
    @classmethod
    def _validate_opt_fx_color(cls, v: str | None) -> str | None:
        return validate_hex_color(v) if v is not None else None

    @model_validator(mode="after")
    def _apply_punctuation_preset(self) -> FxPlan:
        if self.punctuation == "preserve_commas":
            self.strip_trailing_punct = True
            self.replace_inner_cjk_punct = False
        elif self.punctuation == "preserve_all":
            self.strip_trailing_punct = False
            self.replace_inner_cjk_punct = False
        elif self.punctuation == "clean":
            self.strip_trailing_punct = True
            self.replace_inner_cjk_punct = True
        return self

    def layer(self, name: str) -> int:
        return int(self.layers.get(name, 0))
