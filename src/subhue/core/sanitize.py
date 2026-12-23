from __future__ import annotations

import re
from typing import Any

_PATTERNS = [
    (re.compile(r"(?i)(authorization\s*[:=]\s*(?:bearer|token)\s+)([A-Za-z0-9._\-+=\/]+)"), r"\1***"),
    (re.compile(r"(?i)([\"']?authorization[\"']?\s*[:=]\s*[\"']?)([A-Za-z0-9._\-+=\/]{12,})([\"']?)"), r"\1***\3"),
    (re.compile(r"(?i)(x-goog-api-key\s*[:=]\s*)([A-Za-z0-9._\-]+)"), r"\1***"),
    (re.compile(r"(?i)([\"']?\bapi[_-]?key[\"']?\s*[:=]\s*[\"']?)([A-Za-z0-9._\-]+)([\"']?)"), r"\1***\3"),
    (re.compile(r"(?i)([?&](?:key|api_key|token|access_token|sig|signature|auth)=)([^&\s\"']+)"), r"\1***"),
    (re.compile(r"\b(AIza[0-9A-Za-z_\-]{20,})"), "***"),
    (re.compile(r"\b(sk-[A-Za-z0-9_\-]{16,})"), "***"),
    (re.compile(r"\b(gsk_[A-Za-z0-9]{16,})"), "***"),
    (re.compile(r"(://)([^:@/\s]+):([^@/\s]+)(@)"), r"\1***:***\4"),
    (re.compile(r"(?i)(https?://[^\s?\"']+)(\?[^\s\"']*)"), r"\1?***"),
]

_SENSITIVE_KEYS = re.compile(r"(?i)(?:api[_-]?key|token|secret|password|authorization|credential)")


def redact_text(text: str) -> str:
    if not text:
        return text
    out = text
    for pattern, replacement in _PATTERNS:
        out = pattern.sub(replacement, out)
    return out


def redact_obj(obj: Any) -> Any:
    if isinstance(obj, str):
        return redact_text(obj)
    if isinstance(obj, dict):
        result = {}
        for key, value in obj.items():
            if isinstance(key, str) and _SENSITIVE_KEYS.search(key) and isinstance(value, str) and value:
                result[key] = "***"
            else:
                result[key] = redact_obj(value)
        return result
    if isinstance(obj, (list, tuple)):
        return [redact_obj(v) for v in obj]
    return obj
