from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from ..align.color_markup import interleaved_hint, parse_reference
from ..core.workspace import Workspace, read_json
from ..media.ffmpeg import probe_media
from ..media.vocal_sep import normalize_vocal_sep_engine
from ..providers.base import ProviderOutput
from ..schema.ir import (
    Chapter,
    ColorSpan,
    MediaInfo,
    Segment,
    SourceCapabilities,
    SourceInfo,
    Speaker,
    SpeakerStyle,
    TranscriptIR,
    Word,
    grapheme_len,
)
from ..schema.response import SubhueError


def apply_default_qwen_asr_model(profile: dict[str, Any], cfg: dict[str, Any]) -> None:
    if "qwen_asr_model" not in profile:
        default_qwen = cfg.get("defaults", {}).get("qwen_asr_model")
        if default_qwen:
            profile["qwen_asr_model"] = default_qwen


def resolve_vocal_sep_engine(
    cfg: dict[str, Any],
    profile: dict[str, Any],
    requested: str | None = None,
) -> str:
    raw = requested or profile.get("vocal_sep_engine") or cfg.get("defaults", {}).get("vocal_sep_engine") or "demucs"
    return normalize_vocal_sep_engine(str(raw))


def build_ir_from_reference(
    ws: Workspace,
    media: dict[str, Any],
    ref_path: Path,
    language: str | None = None,
    ref_format: str = "inline",
) -> tuple[TranscriptIR, list[str]]:
    media_dict = dict(media)
    media_dict["fingerprint"] = ws.manifest.get("video", {}).get("fingerprint", media_dict.get("fingerprint", ""))
    media_info = MediaInfo.model_validate(media_dict)
    raw_text = ref_path.read_text(encoding="utf-8-sig", errors="replace")
    try:
        entries = parse_reference(raw_text, ref_format=ref_format)
    except ValueError as exc:
        raise SubhueError("REFERENCE_PARSE_ERROR", str(exc)) from exc
    if not entries:
        raise SubhueError("REFERENCE_EMPTY", f"no usable lines found in reference: {ref_path}")
    warnings: list[str] = []
    if ref_format == "inline":
        hint = interleaved_hint(raw_text)
        if hint:
            warnings.append(hint)
    duration_ms = max(media_info.duration_ms, len(entries) * 1000)
    weights = [max(grapheme_len(str(e["text"])), 1) for e in entries]
    total_weight = sum(weights) or 1
    cursor = 0
    segments: list[Segment] = []
    tr_lang = "zh-CN"
    for idx, (entry, weight) in enumerate(zip(entries, weights), start=1):
        text = str(entry["text"])
        if entry.get("start_ms") is not None:
            start = max(0, int(entry["start_ms"]))
            end = (
                int(entry["end_ms"])
                if entry.get("end_ms") is not None
                else start + max(1000, round(duration_ms * weight / total_weight))
            )
            end = min(max(end, start + 1), duration_ms + 500)
        else:
            start = cursor
            span = max(1, round(duration_ms * weight / total_weight))
            end = duration_ms if idx == len(entries) else min(duration_ms, start + span)
            end = max(end, start + 1)
            cursor = end
        spans = [ColorSpan.model_validate(s) for s in (entry.get("color_spans") or [])]
        translations: dict[str, str] = {}
        tr_spans: dict[str, list[ColorSpan]] = {}
        if entry.get("translation"):
            translations[tr_lang] = str(entry["translation"])
            raw_tr_spans = entry.get("translation_color_spans") or []
            if raw_tr_spans:
                tr_spans[tr_lang] = [
                    ColorSpan.model_validate(s.model_dump() if hasattr(s, "model_dump") else s) for s in raw_tr_spans
                ]
        raw_kind = entry.get("kind")
        seg_kind: Literal["speech", "singing", "sound_event", "music"] = (
            raw_kind if raw_kind in ("speech", "singing", "sound_event", "music") else "singing"
        )
        segments.append(
            Segment(
                id=f"seg_{idx:04d}",
                start_ms=start,
                end_ms=end,
                text=text,
                language=entry.get("language") or language,
                kind=seg_kind,
                text_source="reference",
                color_spans=spans,
                translations=translations,
                translation_color_spans=tr_spans,
                ext={"provider": "reference", "alignment_status": "coarse"},
            )
        )
    source = SourceInfo(
        provider="reference",
        model="skip_transcribe",
        modality="text",
        primary_language=language,
        created_at=datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        capabilities=SourceCapabilities(
            has_word_timestamps=False,
            has_diarization=False,
            has_confidence=False,
        ),
    )
    return TranscriptIR(media=media_info, source=source, segments=segments), warnings


def build_ir_from_output(
    ws: Workspace,
    media: dict[str, Any],
    output: ProviderOutput,
) -> TranscriptIR:
    media_dict = dict(media)
    media_dict["fingerprint"] = ws.manifest.get("video", {}).get("fingerprint", media_dict.get("fingerprint", ""))
    media_info = MediaInfo.model_validate(media_dict)
    duration_limit = media_info.duration_ms + 500
    palette_colors: dict[str, str] = {}
    palette_path = ws.project_dir / "palette.json"
    if palette_path.is_file():
        try:
            data = read_json(palette_path)
            entries = data.get("speakers") if isinstance(data, dict) else data
            for entry in entries or []:
                if isinstance(entry, dict) and entry.get("name") and entry.get("color"):
                    palette_colors[str(entry["name"]).lower()] = entry["color"]
        except Exception:
            pass
    speakers: dict[str, Speaker] = {}
    for sid, sp in output.speakers.items():
        if not isinstance(sp, dict):
            sp = {"name": str(sp)}
        name = str(sp.get("name") or sid)
        raw_style = sp.get("style")
        style_color = raw_style.get("color") if isinstance(raw_style, dict) else None
        color = palette_colors.get(name.lower()) or style_color or "#FFFFFF"
        speakers[sid] = Speaker(
            name=name,
            visual_cue=sp.get("visual_cue"),
            style=SpeakerStyle.model_validate({"color": color}),
        )
    segments: list[Segment] = []
    for index, ps in enumerate(output.segments, start=1):
        start = max(0, int(ps.start_ms))
        end = min(max(int(ps.end_ms), start), duration_limit)
        if end <= start:
            end = min(start + 1, duration_limit)
        speaker_ids = [sid for sid in ps.speaker_ids if sid]
        for sid in speaker_ids:
            if sid not in speakers:
                speakers[sid] = Speaker(name=sid, style=SpeakerStyle(color="#FFFFFF"))
        words: list[Word] = []
        for w in ps.words:
            try:
                w_start = max(0, int(w.get("start_ms", 0)))
                w_end = min(duration_limit, max(w_start, int(w.get("end_ms", w_start))))
                words.append(
                    Word(
                        text=str(w.get("text", "")),
                        start_ms=w_start,
                        end_ms=w_end,
                        confidence=w.get("confidence"),
                        speaker_id=w.get("speaker_id"),
                        is_punctuation=not str(w.get("text", "")).strip(),
                    )
                )
            except Exception:
                continue
        segments.append(
            Segment(
                id=f"seg_{index:04d}",
                start_ms=start,
                end_ms=end,
                text=ps.text,
                raw_text=ps.raw_text,
                language=ps.language or output.primary_language,
                kind=ps.kind if ps.kind in {"speech", "singing", "sound_event", "music"} else "speech",
                text_source=ps.text_source if ps.text_source in {"asr", "reference", "manual"} else "asr",
                speaker_ids=speaker_ids,
                track=max(0, int(ps.track or 0)),
                confidence=ps.confidence,
                words=words,
                ext={
                    "provider": output.provider,
                    "alignment_status": None,
                },
            )
        )
    chapters: list[Chapter] = []
    for idx, ch in enumerate(output.chapters or [], start=1):
        try:
            chapters.append(
                Chapter(
                    id=str(ch.get("id") or f"ch_{idx:02d}"),
                    title=str(ch.get("title") or ""),
                    start_ms=int(ch.get("start_ms", 0)),
                    end_ms=int(ch.get("end_ms", media_info.duration_ms)),
                    kind=str(ch.get("kind") or "speech"),
                )
            )
        except Exception:
            continue
    source = SourceInfo(
        provider=output.provider,
        model=output.model,
        modality=output.modality,
        primary_language=output.primary_language,
        created_at=datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        capabilities=SourceCapabilities(
            **{
                k: bool(v)
                for k, v in output.capabilities.items()
                if k in {"has_word_timestamps", "has_diarization", "has_confidence"}
            }
        ),
    )
    return TranscriptIR(
        media=media_info,
        source=source,
        chapters=chapters,
        speakers=speakers,
        segments=segments,
    )


def ensure_media(ws: Workspace, cfg: dict[str, Any]) -> dict[str, Any]:
    media = ws.media
    if not media:
        video_path = ws.manifest.get("video", {}).get("path")
        media = probe_media(video_path, cfg)
        media["fingerprint"] = ws.manifest.get("video", {}).get("fingerprint", "")
        media["video_path"] = video_path
        ws.set_media(media)
    return media


def resolve_center_channel(media: dict[str, Any], profile: dict[str, Any], requested: bool | None) -> bool:
    channels = int(media.get("audio_channels") or 0)
    if requested is True:
        if channels and channels < 3:
            raise SubhueError(
                "CENTER_CHANNEL_UNAVAILABLE",
                f"--center-channel requires 3+ audio channels, got {channels}",
                details={"audio_channels": channels},
            )
        return True
    if requested is False:
        return False
    if profile.get("center_channel") == "auto":
        return channels >= 6
    if profile.get("center_channel") is not None:
        return bool(profile.get("center_channel")) and channels >= 3
    return False
