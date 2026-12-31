from __future__ import annotations

import re as _re
from typing import Any, Literal

import regex as rex
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from .. import SCHEMA_VERSION

_HEX_COLOR_RE = _re.compile(r"^#[0-9A-Fa-f]{6}$")

KINDS = ("speech", "singing", "sound_event", "music")
TEXT_SOURCES = ("asr", "reference", "manual")
ALIGNMENT_STATUSES = ("aligned", "interpolated", "coarse", "stale")


def is_segment_alignment_dirty(seg: Segment) -> bool:
    """Single source of truth for whether a segment needs scoped re-alignment."""
    status = seg.ext.get("alignment_status")
    return status == "stale" or (bool(seg.ext.get("words_dirty")) and status != "aligned")


def split_graphemes(text: str) -> list[str]:
    return rex.findall(r"\X", text)


def grapheme_len(text: str) -> int:
    return len(split_graphemes(text))


def validate_hex_color(color: str) -> str:
    if not isinstance(color, str) or not _HEX_COLOR_RE.match(color):
        raise ValueError(f"invalid hex color: {color!r}")
    return color.upper()


class ColorSpan(BaseModel):
    model_config = ConfigDict(extra="allow")
    start_grapheme: int = Field(ge=0)
    end_grapheme: int = Field(ge=1)
    colors: list[str] = Field(min_length=1)

    @field_validator("colors")
    @classmethod
    def _check_colors(cls, v: list[str]) -> list[str]:
        return [validate_hex_color(c) for c in v]

    @model_validator(mode="after")
    def _check_range(self) -> ColorSpan:
        if self.end_grapheme <= self.start_grapheme:
            raise ValueError("end_grapheme must be greater than start_grapheme")
        return self


class Word(BaseModel):
    model_config = ConfigDict(extra="allow")
    text: str
    start_ms: int = Field(ge=0)
    end_ms: int = Field(ge=0)
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    speaker_id: str | None = None
    is_punctuation: bool = False

    @model_validator(mode="after")
    def _check_time(self) -> Word:
        if self.end_ms < self.start_ms:
            raise ValueError("word end_ms must be >= start_ms")
        return self


class SpeakerStyle(BaseModel):
    model_config = ConfigDict(extra="allow")
    color: str = "#FFFFFF"
    ass_style: str | None = None

    @field_validator("color")
    @classmethod
    def _check_color(cls, v: str) -> str:
        return validate_hex_color(v)


class Speaker(BaseModel):
    model_config = ConfigDict(extra="allow")
    name: str
    visual_cue: str | None = None
    style: SpeakerStyle = Field(default_factory=SpeakerStyle)


class Chapter(BaseModel):
    model_config = ConfigDict(extra="allow")
    id: str
    title: str = ""
    start_ms: int = Field(ge=0)
    end_ms: int = Field(ge=0)
    kind: str = "speech"

    @model_validator(mode="after")
    def _check_time(self) -> Chapter:
        if self.end_ms < self.start_ms:
            raise ValueError("chapter end_ms must be >= start_ms")
        return self


class SourceCapabilities(BaseModel):
    model_config = ConfigDict(extra="allow")
    has_word_timestamps: bool = False
    has_diarization: bool = False
    has_confidence: bool = False


class SourceInfo(BaseModel):
    model_config = ConfigDict(extra="allow")
    provider: str = "unknown"
    model: str = ""
    modality: str = "audio"
    primary_language: str | None = None
    created_at: str = ""
    capabilities: SourceCapabilities = Field(default_factory=SourceCapabilities)


class MediaInfo(BaseModel):
    model_config = ConfigDict(extra="allow")
    file_name: str
    fingerprint: str = ""
    has_video: bool = True
    duration_ms: int = Field(default=0, ge=0)
    coded_width: int | None = Field(default=None, ge=0)
    coded_height: int | None = Field(default=None, ge=0)
    rotation: int = 0
    sar: str = "1:1"
    display_width: int | None = Field(default=None, ge=0)
    display_height: int | None = Field(default=None, ge=0)
    aspect_profile: Literal["landscape", "portrait", "square"] = "landscape"
    fps: float | None = Field(default=None, ge=0)
    is_vfr: bool = False
    pix_fmt: str | None = None
    color_space: str | None = None
    color_transfer: str | None = None
    color_primaries: str | None = None
    is_hdr: bool = False
    audio_stream_index: int | None = None
    audio_codec: str | None = None
    audio_start_offset_ms: int = 0
    audio_channels: int | None = None
    sample_rate: int | None = None
    audio_bit_rate: int | None = Field(default=None, ge=0)
    video_codec: str | None = None
    video_bit_rate: int | None = Field(default=None, ge=0)
    video_path: str | None = None

    @model_validator(mode="after")
    def _check_audio(self) -> MediaInfo:
        if not self.has_video:
            if self.display_width is None:
                self.display_width = 1920
            if self.display_height is None:
                self.display_height = 1080
            if self.aspect_profile != "landscape":
                self.aspect_profile = "landscape"
        return self


class SegmentLayout(BaseModel):
    model_config = ConfigDict(extra="allow")
    orig_breaks: list[int] = Field(default_factory=list)
    tr_breaks: dict[str, list[int]] = Field(default_factory=dict)


class Segment(BaseModel):
    model_config = ConfigDict(extra="allow")
    id: str
    chapter_id: str | None = None
    start_ms: int = Field(ge=0)
    end_ms: int = Field(ge=0)
    text: str
    raw_text: str | None = None
    language: str | None = None
    kind: Literal["speech", "singing", "sound_event", "music"] = "speech"
    text_source: Literal["asr", "reference", "manual"] = "asr"
    speaker_ids: list[str] = Field(default_factory=list)
    track: int = Field(default=0, ge=0)
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    color_spans: list[ColorSpan] = Field(default_factory=list)
    words: list[Word] = Field(default_factory=list)
    translations: dict[str, str] = Field(default_factory=dict)
    translation_color_spans: dict[str, list[ColorSpan]] = Field(default_factory=dict)
    layout: SegmentLayout = Field(default_factory=SegmentLayout)
    fx: dict[str, Any] = Field(default_factory=dict)
    ext: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _check_time(self) -> Segment:
        if self.end_ms < self.start_ms:
            raise ValueError(f"segment {self.id}: end_ms must be >= start_ms")
        status = self.ext.get("alignment_status")
        if status is not None and status not in ALIGNMENT_STATUSES:
            raise ValueError(f"invalid alignment_status: {status}")
        return self

    def all_speaker_colors(self, speakers: dict[str, Speaker]) -> list[str]:
        colors: list[str] = []
        for sid in self.speaker_ids:
            sp = speakers.get(sid)
            if sp and sp.style.color and sp.style.color not in colors:
                colors.append(sp.style.color)
        return colors


class ReconcileProposalLine(BaseModel):
    model_config = ConfigDict(extra="allow")
    ref_line_id: str
    text: str
    kind: Literal["speech", "singing", "sound_event", "music"] = "singing"
    color_spans: list[ColorSpan] = Field(default_factory=list)
    translation: str | None = None
    translation_color_spans: list[ColorSpan] | None = None
    start_ms: int | None = None
    end_ms: int | None = None


class ReconcileProposal(BaseModel):
    model_config = ConfigDict(extra="allow")
    proposal_id: str
    mapping_type: Literal["1:1", "1:N", "N:1"]
    source_segment_ids: list[str]
    match_score: float = Field(ge=0.0, le=1.0)
    flags: list[str] = Field(default_factory=list)
    proposed_lines: list[ReconcileProposalLine]


class TranscriptIR(BaseModel):
    model_config = ConfigDict(extra="allow")
    schema_version: str = SCHEMA_VERSION
    revision: int = Field(default=0, ge=0)
    media: MediaInfo
    source: SourceInfo = Field(default_factory=SourceInfo)
    chapters: list[Chapter] = Field(default_factory=list)
    speakers: dict[str, Speaker] = Field(default_factory=dict)
    reconcile_proposals: list[ReconcileProposal] = Field(default_factory=list)
    segments: list[Segment] = Field(default_factory=list)

    @model_validator(mode="after")
    def _check_invariants(self) -> TranscriptIR:
        ids = [s.id for s in self.segments]
        id_set = set(ids)
        if len(ids) != len(id_set):
            raise ValueError("duplicate segment ids")
        limit = self.media.duration_ms + 500
        check_duration = self.media.duration_ms > 0
        for seg in self.segments:
            if check_duration and seg.end_ms > limit:
                raise ValueError(f"segment {seg.id}: end_ms {seg.end_ms} exceeds duration limit {limit}")
            for sid in seg.speaker_ids:
                if sid not in self.speakers:
                    raise ValueError(f"segment {seg.id}: unknown speaker {sid!r}")
            for lang, spans in seg.translation_color_spans.items():
                _check_spans_bounds(spans, seg.translations.get(lang, ""), seg.id, lang)
            _check_spans_bounds(seg.color_spans, seg.text, seg.id, "orig")
        for sp in self.reconcile_proposals:
            for sid in sp.source_segment_ids:
                if sid not in id_set:
                    raise ValueError(f"proposal {sp.proposal_id}: unknown segment {sid!r}")
        return self


def _check_spans_bounds(spans: list[ColorSpan], text: str, seg_id: str, field: str) -> None:
    length = grapheme_len(text)
    for span in spans:
        if span.end_grapheme > length:
            raise ValueError(
                f"segment {seg_id} {field}: color span {span.start_grapheme}-{span.end_grapheme} "
                f"exceeds grapheme length {length}"
            )


def migrate_ir(raw: dict[str, Any]) -> TranscriptIR:
    data = dict(raw)
    data.setdefault("schema_version", SCHEMA_VERSION)
    data.setdefault("revision", 0)
    media = dict(data.get("media") or {})
    media.setdefault("has_video", True)
    if media.get("has_video", True):
        if media.get("display_width") is None and media.get("coded_width") is not None:
            media["display_width"] = media["coded_width"]
        if media.get("display_height") is None and media.get("coded_height") is not None:
            media["display_height"] = media["coded_height"]
    data["media"] = media
    segments = []
    for seg in data.get("segments") or []:
        seg = dict(seg)
        layout = seg.get("layout")
        if not isinstance(layout, dict):
            seg["layout"] = {"orig_breaks": [], "tr_breaks": {}}
        else:
            layout = dict(layout)
            layout.setdefault("orig_breaks", [])
            layout.setdefault("tr_breaks", {})
            seg["layout"] = layout
        seg.setdefault("color_spans", [])
        seg.setdefault("words", [])
        seg.setdefault("translations", {})
        seg.setdefault("translation_color_spans", {})
        seg.setdefault("speaker_ids", [])
        seg.setdefault("fx", {})
        seg.setdefault("ext", {})
        seg.setdefault("track", 0)
        seg.setdefault("kind", "speech")
        seg.setdefault("text_source", "asr")
        segments.append(seg)
    data["segments"] = segments
    data.setdefault("chapters", [])
    data.setdefault("speakers", {})
    data.setdefault("reconcile_proposals", [])
    return TranscriptIR.model_validate(data)
