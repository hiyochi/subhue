from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from ..core.workspace import read_json
from ..schema.response import EXIT_NETWORK, SubhueError

TIME_RE = re.compile(r"(?:(\d{1,2}):)?(\d{1,2}):(\d{2})(?:\.(\d{1,3}))?")
DEFAULT_GEMINI_MODEL = "gemini-helium"
COPYRIGHT_MARKERS = {"RECITATION", "SAFETY", "PROHIBITED_CONTENT"}


class GeminiPolicyBlock(Exception):
    def __init__(self, reason: str, details: Any = None) -> None:
        super().__init__(reason)
        self.reason = reason
        self.details = details


def parse_timestamp_ms(value: Any) -> int:
    if isinstance(value, (int, float)):
        return round(float(value))
    if not isinstance(value, str):
        return 0
    m = TIME_RE.search(value)
    if not m:
        try:
            return round(float(value) * 1000)
        except ValueError:
            return 0
    hours = int(m.group(1)) if m.group(1) else 0
    minutes = int(m.group(2))
    seconds = int(m.group(3))
    ms = (hours * 3600 + minutes * 60 + seconds) * 1000
    if m.group(4):
        ms += int(m.group(4).ljust(3, "0"))
    return ms


def load_palette(project_dir: Path) -> list[dict[str, Any]]:
    path = project_dir / "palette.json"
    if not path.is_file():
        return []
    data = read_json(path)
    if isinstance(data, dict):
        entries = data.get("speakers") or data.get("entries") or []
    else:
        entries = data
    return [entry for entry in entries if isinstance(entry, dict)]


def known_speakers_from_palette(palette: list[dict[str, Any]]) -> dict[str, Any]:
    known: dict[str, Any] = {}
    for idx, entry in enumerate(palette):
        raw_id = str(entry.get("id") or entry.get("speaker_id") or f"spk_{idx}")
        known[raw_id] = {
            "name": entry.get("name") or raw_id,
            "visual_cue": entry.get("visual_cue") or entry.get("visual"),
            "style": {"color": entry.get("color") or "#FFFFFF"},
        }
    return known


def build_system_prompt(palette: list[dict[str, Any]], known_speakers: dict[str, Any]) -> str:
    roles = []
    for sid, sp in known_speakers.items():
        roles.append(
            f"- {sid}: name={sp.get('name')}, visual_cue={sp.get('visual_cue')}, color={sp.get('style', {}).get('color')}"
        )
    for entry in palette:
        roles.append(
            f"- palette: name={entry.get('name')}, visual_cue={entry.get('visual_cue') or entry.get('visual')}, color={entry.get('color')}"
        )
    role_block = "\n".join(roles) if roles else "(no known roles yet)"
    return (
        "You are a precise audiovisual transcription engine. Transcribe all speech and singing "
        "verbatim with speaker attribution. Keep MC, interjections, ad-libs and lyrics. "
        "Use relative timestamps in the format MM:SS.mmm within the supplied clip starting at 00:00.000. "
        "Reuse known speaker ids exactly when visual appearance matches. For new speakers, use local ids "
        "like c{chunk}_spk_0 and provide a visual_cue description. Never translate or reorder text.\n"
        f"Known roles:\n{role_block}"
    )


def build_response_schema() -> dict[str, Any]:
    return {
        "type": "object",
        "properties": {
            "language": {"type": "string"},
            "speakers": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "id": {"type": "string"},
                        "name": {"type": "string"},
                        "visual_cue": {"type": "string"},
                    },
                    "required": ["id"],
                },
            },
            "segments": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "start": {"type": "string"},
                        "end": {"type": "string"},
                        "text": {"type": "string"},
                        "kind": {"type": "string"},
                        "speaker_ids": {"type": "array", "items": {"type": "string"}},
                        "track": {"type": "integer"},
                    },
                    "required": ["start", "end", "text"],
                },
            },
        },
        "required": ["segments"],
    }


def build_request_body(
    file_uri: str,
    mime_type: str,
    system_prompt: str,
    chunk_index: int,
    *,
    model: str = DEFAULT_GEMINI_MODEL,
) -> dict[str, Any]:
    return {
        "systemInstruction": {"parts": [{"text": system_prompt}]},
        "contents": [
            {
                "role": "user",
                "parts": [
                    {"file_data": {"mime_type": mime_type, "file_uri": file_uri}},
                    {
                        "text": (
                            f"Chunk index {chunk_index}. Transcribe the entire clip strictly following "
                            "the JSON schema. Use local speaker ids for any newly seen speaker."
                        )
                    },
                ],
            }
        ],
        "generationConfig": {
            "responseMimeType": "application/json",
            "responseSchema": build_response_schema(),
            "temperature": 0.1,
        },
    }


def extract_response_payload(response: dict[str, Any]) -> dict[str, Any]:
    candidates = response.get("candidates") or []
    if not candidates:
        prompt_feedback = response.get("promptFeedback", {})
        reason = prompt_feedback.get("blockReason")
        if reason:
            raise GeminiPolicyBlock(reason, prompt_feedback)
        raise SubhueError("GEMINI_EMPTY_RESPONSE", "Gemini returned no candidates", exit_code=EXIT_NETWORK)
    cand = candidates[0]
    finish = cand.get("finishReason", "STOP")
    if finish in COPYRIGHT_MARKERS:
        raise GeminiPolicyBlock(finish, cand.get("safetyRatings", {}))
    parts = (cand.get("content") or {}).get("parts") or []
    text = "".join(p.get("text", "") for p in parts if not p.get("thought"))
    if not text:
        if finish == "STOP":
            return {"segments": []}
        raise GeminiPolicyBlock(finish, cand.get("safetyRatings", {}))
    try:
        return json.loads(text)
    except json.JSONDecodeError as exc:
        raise SubhueError(
            "GEMINI_BAD_JSON",
            f"Gemini returned non-JSON content: {exc}",
            exit_code=EXIT_NETWORK,
        ) from exc
