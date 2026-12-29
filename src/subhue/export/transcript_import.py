from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from ..providers.base import ProviderOutput, ProviderSegment

MAX_TRANSCRIPT_JSON_BYTES = 50 * 1024 * 1024
_VALID_KINDS = {"speech", "singing", "sound_event", "music"}
_TS_RE = re.compile(r"^(?:(?P<h>\d+):)?(?P<m>\d{1,2}):(?P<s>\d{2})(?:[.,](?P<ms>\d{1,3}))?$")


def _parse_time_ms(value: Any, *, is_ms: bool) -> int:
    if isinstance(value, bool) or value is None:
        raise ValueError(f"invalid timestamp: {value!r}")
    if isinstance(value, (int, float)):
        num = float(value)
        if num < 0:
            raise ValueError(f"negative timestamp: {value!r}")
        return round(num if is_ms else num * 1000.0)
    raw = str(value).strip()
    if not raw:
        raise ValueError("empty timestamp")
    match = _TS_RE.match(raw)
    if match:
        hours = int(match.group("h") or 0)
        minutes = int(match.group("m"))
        seconds = int(match.group("s"))
        ms_raw = match.group("ms") or "0"
        ms = int(ms_raw.ljust(3, "0"))
        return ((hours * 60 + minutes) * 60 + seconds) * 1000 + ms
    try:
        num = float(raw)
    except ValueError as exc:
        raise ValueError(f"unrecognized timestamp format: {value!r}") from exc
    if num < 0:
        raise ValueError(f"negative timestamp: {value!r}")
    return round(num if is_ms else num * 1000.0)


def _extract_span_ms(obj: dict[str, Any]) -> tuple[int, int]:
    if "start_ms" in obj or "end_ms" in obj:
        start = _parse_time_ms(obj.get("start_ms", 0), is_ms=True)
        end = _parse_time_ms(obj.get("end_ms", start), is_ms=True)
    elif "start" in obj or "end" in obj:
        start = _parse_time_ms(obj.get("start", 0), is_ms=False)
        end = _parse_time_ms(obj.get("end", start / 1000.0), is_ms=False)
    else:
        raise ValueError("segment/word missing start_ms/end_ms or start/end")
    if end < start:
        raise ValueError(f"end ({end} ms) precedes start ({start} ms)")
    return start, end


def _normalize_speakers(raw: Any) -> dict[str, Any]:
    speakers: dict[str, Any] = {}
    if isinstance(raw, dict):
        for sid, info in raw.items():
            key = str(sid).strip()
            if not key:
                continue
            if isinstance(info, dict):
                name = str(info.get("name") or key)
                style = dict(info.get("style") or {}) if isinstance(info.get("style"), dict) else {}
                if not style.get("color") and info.get("color"):
                    style["color"] = str(info["color"])
                style.setdefault("color", "#FFFFFF")
                entry: dict[str, Any] = {"name": name, "style": style}
                if info.get("visual_cue"):
                    entry["visual_cue"] = str(info["visual_cue"])
                speakers[key] = entry
            else:
                speakers[key] = {"name": str(info or key), "style": {"color": "#FFFFFF"}}
    elif isinstance(raw, list):
        for item in raw:
            if not isinstance(item, dict):
                continue
            key = str(item.get("id") or item.get("speaker_id") or item.get("name") or "").strip()
            if not key:
                continue
            style = dict(item.get("style") or {}) if isinstance(item.get("style"), dict) else {}
            if not style.get("color") and item.get("color"):
                style["color"] = str(item["color"])
            style.setdefault("color", "#FFFFFF")
            entry = {"name": str(item.get("name") or key), "style": style}
            if item.get("visual_cue"):
                entry["visual_cue"] = str(item["visual_cue"])
            speakers[key] = entry
    return speakers


def _normalize_words(raw_words: Any) -> list[dict[str, Any]]:
    words: list[dict[str, Any]] = []
    if not isinstance(raw_words, list):
        return words
    for idx, item in enumerate(raw_words):
        if not isinstance(item, dict):
            raise TypeError(f"word[{idx}] must be an object")
        text = str(
            item.get("text") if "text" in item else item.get("word") if "word" in item else item.get("token", "")
        )
        if not text:
            continue
        start_ms, end_ms = _extract_span_ms(item)
        conf_raw = item.get("confidence") if "confidence" in item else item.get("probability")
        conf = float(conf_raw) if isinstance(conf_raw, (int, float)) and not isinstance(conf_raw, bool) else None
        spk_raw = item.get("speaker_id") or item.get("speaker")
        entry: dict[str, Any] = {
            "text": text,
            "start_ms": start_ms,
            "end_ms": end_ms,
            "confidence": conf,
        }
        if spk_raw is not None and str(spk_raw).strip():
            entry["speaker_id"] = str(spk_raw).strip()
        words.append(entry)
    return words


def _extract_speaker_ids(seg: dict[str, Any]) -> list[str]:
    if isinstance(seg.get("speaker_ids"), list):
        return [str(s).strip() for s in seg["speaker_ids"] if str(s).strip()]
    for key in ("speaker_id", "speaker", "spk"):
        val = seg.get(key)
        if val is not None and str(val).strip():
            return [str(val).strip()]
    return []


def parse_transcript_json(
    data: Any,
    *,
    provider_override: str | None = None,
    default_language: str | None = None,
    default_kind: str = "speech",
) -> ProviderOutput:
    """Parse structured JSON transcripts (IR/ProviderOutput/Whisper/MOSS/utterances) into ProviderOutput."""
    if default_kind not in _VALID_KINDS:
        raise ValueError(f"invalid kind {default_kind!r}; expected one of {sorted(_VALID_KINDS)}")

    meta: dict[str, Any] = {}
    raw_segments: Any = None
    if isinstance(data, list):
        raw_segments = data
    elif isinstance(data, dict):
        meta = data
        if isinstance(data.get("segments"), list):
            raw_segments = data["segments"]
        elif isinstance(data.get("utterances"), list):
            raw_segments = data["utterances"]
        elif isinstance(data.get("results"), dict) and isinstance(data["results"].get("utterances"), list):
            raw_segments = data["results"]["utterances"]
    else:
        raise TypeError("transcript JSON must be an object or array of segments")

    if not isinstance(raw_segments, list) or not raw_segments:
        raise ValueError("transcript JSON contains no usable segments")

    raw_source = meta.get("source")
    source_meta: dict[str, Any] = raw_source if isinstance(raw_source, dict) else {}
    primary_language = (
        default_language or meta.get("primary_language") or meta.get("language") or source_meta.get("primary_language")
    )
    if primary_language is not None:
        primary_language = str(primary_language).strip() or None

    provider = str(provider_override or meta.get("provider") or source_meta.get("provider") or "external_json").strip()
    model = str(meta.get("model") or source_meta.get("model") or "").strip()
    modality = str(meta.get("modality") or source_meta.get("modality") or "audio").strip()
    speakers = _normalize_speakers(meta.get("speakers"))
    chapters = list(meta.get("chapters") or []) if isinstance(meta.get("chapters"), list) else []

    segments: list[ProviderSegment] = []
    for idx, item in enumerate(raw_segments):
        if not isinstance(item, dict):
            raise TypeError(f"segment[{idx}] must be an object")
        text = str(item.get("text") or "").strip()
        if not text:
            continue
        start_ms, end_ms = _extract_span_ms(item)
        speaker_ids = _extract_speaker_ids(item)
        for sid in speaker_ids:
            speakers.setdefault(sid, {"name": sid, "style": {"color": "#FFFFFF"}})
        words = _normalize_words(item.get("words"))
        conf_raw = item.get("confidence")
        conf = float(conf_raw) if isinstance(conf_raw, (int, float)) and not isinstance(conf_raw, bool) else None
        raw_kind = str(item.get("kind") or default_kind).strip().lower()
        kind = raw_kind if raw_kind in _VALID_KINDS else default_kind
        track_raw = item.get("track", 0)
        track = int(track_raw) if isinstance(track_raw, int) and not isinstance(track_raw, bool) else 0
        lang = str(item.get("language") or primary_language or "").strip() or None
        raw_text_val = item.get("raw_text")
        segments.append(
            ProviderSegment(
                start_ms=start_ms,
                end_ms=end_ms,
                text=text,
                raw_text=str(raw_text_val) if raw_text_val is not None else None,
                language=lang,
                kind=kind,
                text_source=str(item.get("text_source") or "asr"),
                speaker_ids=speaker_ids,
                track=max(0, track),
                confidence=conf,
                words=words,
            )
        )

    if not segments:
        raise ValueError("transcript JSON contains no non-empty segments")

    segments.sort(key=lambda s: (s.start_ms, s.track, s.end_ms))
    has_word_timestamps = any(bool(s.words) for s in segments)
    has_diarization = bool(speakers) or any(bool(s.speaker_ids) for s in segments)
    has_confidence = any(
        s.confidence is not None or any(w.get("confidence") is not None for w in s.words) for s in segments
    )
    return ProviderOutput(
        provider=provider,
        model=model,
        modality=modality,
        primary_language=primary_language,
        segments=segments,
        speakers=speakers,
        chapters=chapters,
        capabilities={
            "has_word_timestamps": has_word_timestamps,
            "has_diarization": has_diarization,
            "has_confidence": has_confidence,
        },
        report={
            "segments": len(segments),
            "speakers": len(speakers),
            "words": sum(len(s.words) for s in segments),
            "has_word_timestamps": has_word_timestamps,
            "has_diarization": has_diarization,
        },
    )


def load_transcript_json_file(
    path: str | Path,
    *,
    provider_override: str | None = None,
    default_language: str | None = None,
    default_kind: str = "speech",
) -> ProviderOutput:
    file_path = Path(path).expanduser()
    if not file_path.is_file():
        raise FileNotFoundError(f"transcript JSON not found: {file_path}")
    if file_path.stat().st_size > MAX_TRANSCRIPT_JSON_BYTES:
        raise ValueError(f"transcript JSON exceeds {MAX_TRANSCRIPT_JSON_BYTES} bytes limit")
    data = json.loads(file_path.read_text(encoding="utf-8-sig"))
    return parse_transcript_json(
        data,
        provider_override=provider_override,
        default_language=default_language,
        default_kind=default_kind,
    )
