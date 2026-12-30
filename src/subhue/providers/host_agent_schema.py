from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from ..core.workspace import read_json
from ..schema.response import EXIT_USAGE, SubhueError

VALID_MODALITIES = {"video", "audio", "audio+keyframes"}
_REL_TIME_RE = re.compile(r"^\s*(?:(\d+):)?(\d{1,2}):(\d{2})(?:\.(\d{1,3}))?\s*$")
_SEC_TIME_RE = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*s?\s*$")

FLAT_DRAFT_SCHEMA: dict[str, Any] = {
    "description": (
        "Flat per-chunk transcript draft. Either a JSON array of segment objects or "
        '{"language": "...", "speakers": [...], "segments": [...]}.'
    ),
    "segment_fields": {
        "start": "chunk-relative MM:SS.mmm (or HH:MM:SS.mmm, seconds float, or int ms)",
        "end": "chunk-relative MM:SS.mmm (must be > start)",
        "spk": "speaker id from palette.json or local id like spk_0",
        "track": "integer track index (0 main, 1 harmony/overlap)",
        "text": "verbatim spoken/sung text (do not translate or reorder)",
    },
    "optional_fields": {
        "kind": "speech | singing | sound_event | music",
        "language": "BCP-47 tag (e.g. ja, zh-CN, en)",
    },
}


class HostAgentDraftSegment(BaseModel):
    model_config = ConfigDict(extra="ignore")
    start: str | int | float
    end: str | int | float
    spk: str = "spk_0"
    track: int = Field(default=0, ge=0)
    text: str
    kind: str = "speech"
    language: str | None = None


class HostAgentDraftSpeaker(BaseModel):
    model_config = ConfigDict(extra="ignore")
    id: str
    name: str | None = None
    visual_cue: str | None = None


class HostAgentDraft(BaseModel):
    model_config = ConfigDict(extra="ignore")
    language: str | None = None
    speakers: list[HostAgentDraftSpeaker] = Field(default_factory=list)
    segments: list[HostAgentDraftSegment] = Field(default_factory=list)


def host_agent_meta_dir(workspace_dir: Path) -> Path:
    path = workspace_dir / "chunks" / "meta" / "host_agent"
    path.mkdir(parents=True, exist_ok=True)
    return path


def host_agent_dir(workspace_dir: Path) -> Path:
    path = workspace_dir / "chunks" / "media" / "host_agent"
    path.mkdir(parents=True, exist_ok=True)
    return path


def plan_path(workspace_dir: Path) -> Path:
    new_path = workspace_dir / "chunks" / "meta" / "host_agent" / "plan.json"
    if new_path.is_file():
        return new_path
    legacy = workspace_dir / "chunks" / "host_agent" / "plan.json"
    if legacy.is_file():
        return legacy
    return new_path


def ingested_chunk_path(workspace_dir: Path, chunk_index: int, input_id: str | None = None) -> Path:
    suffix = f"_{input_id}" if input_id else ""
    name = f"chunk_{chunk_index:03d}{suffix}.ingested.json"
    new_path = workspace_dir / "chunks" / "meta" / "host_agent" / name
    if new_path.is_file():
        return new_path
    legacy = workspace_dir / "chunks" / "host_agent" / name
    if legacy.is_file():
        return legacy
    return new_path


def load_ingested_chunk(workspace_dir: Path, chunk: dict[str, Any]) -> dict[str, Any] | None:
    path = ingested_chunk_path(workspace_dir, int(chunk["index"]), chunk.get("input_id"))
    try:
        record = read_json(path)
    except (FileNotFoundError, UnicodeDecodeError, json.JSONDecodeError):
        return None
    if not isinstance(record, dict):
        return None
    if record.get("chunk_index") != chunk["index"] or not isinstance(record.get("payload"), dict):
        return None
    if any(record.get(name) != chunk.get(name) for name in ("input_id", "start_ms", "end_ms")):
        return None
    return record


def parse_draft_timestamp_ms(value: str | float) -> int:
    if isinstance(value, bool):
        raise TypeError(f"boolean is not a valid timestamp: {value!r}")
    if isinstance(value, int):
        if value < 0:
            raise ValueError(f"negative timestamp: {value}")
        return value
    if isinstance(value, float):
        if value < 0:
            raise ValueError(f"negative timestamp: {value}")
        return round(value * 1000)
    text = str(value).strip()
    m = _REL_TIME_RE.match(text)
    if m:
        hours = int(m.group(1) or 0)
        minutes = int(m.group(2))
        seconds = int(m.group(3))
        if minutes >= 60 or seconds >= 60:
            raise ValueError(f"invalid MM:SS timestamp: {value!r}")
        frac = int(m.group(4).ljust(3, "0")) if m.group(4) else 0
        return hours * 3_600_000 + minutes * 60_000 + seconds * 1000 + frac
    ms_match = _SEC_TIME_RE.match(text)
    if ms_match:
        return round(float(ms_match.group(1)) * 1000)
    raise ValueError(f"unrecognized timestamp format: {value!r} (expected MM:SS.mmm)")


def ms_to_mmss(ms: int) -> str:
    ms = max(0, ms)
    total_s, rem_ms = divmod(ms, 1000)
    minutes, seconds = divmod(total_s, 60)
    return f"{minutes:02d}:{seconds:02d}.{rem_ms:03d}"


def host_agent_progress(workspace_dir: Path) -> dict[str, Any] | None:
    p_path = plan_path(workspace_dir)
    if not p_path.is_file():
        return None
    try:
        plan = read_json(p_path)
    except Exception:
        return None
    chunks = plan.get("chunks") or []
    total = len(chunks)
    ingested: list[int] = []
    pending: list[int] = []
    for ch in chunks:
        idx = int(ch["index"])
        if load_ingested_chunk(workspace_dir, ch) is not None:
            ingested.append(idx)
        else:
            pending.append(idx)
    return {
        "modality": plan.get("modality"),
        "total_chunks": total,
        "ingested_chunks": ingested,
        "pending_chunks": pending,
        "complete": total > 0 and not pending,
    }


def compact_palette(palette: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            "id": str(e.get("id") or e.get("speaker_id") or f"spk_{idx}"),
            "name": e.get("name"),
            "color": e.get("color"),
            "visual_cue": e.get("visual_cue") or e.get("visual"),
        }
        for idx, e in enumerate(palette)
    ]


def load_draft_json(input_path: Path) -> Any:
    if not input_path.is_file():
        raise SubhueError(
            "DRAFT_NOT_FOUND",
            f"draft file not found: {input_path}",
            exit_code=EXIT_USAGE,
        )
    text = input_path.read_text(encoding="utf-8-sig")
    try:
        return json.loads(text)
    except json.JSONDecodeError as exc:
        raise SubhueError(
            "DRAFT_INVALID_JSON",
            f"invalid JSON at line {exc.lineno} column {exc.colno}: {exc.msg}",
            exit_code=EXIT_USAGE,
            details={"line": exc.lineno, "column": exc.colno, "path": str(input_path)},
        ) from exc
