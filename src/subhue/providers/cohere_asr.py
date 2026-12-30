from __future__ import annotations

import difflib
import re
from pathlib import Path
from typing import Any, ClassVar

from ..core.runner import run_worker
from ..schema.response import EXIT_USAGE, SubhueError
from .base import (
    Provider,
    ProviderContext,
    ProviderOutput,
    ProviderSegment,
    inject_runtime_options,
    prepare_analysis_audio,
    resolve_keyterms,
)
from .diarize import diarize_provider_output

DEFAULT_COHERE_ASR_MODEL = "CohereLabs/cohere-transcribe-2.0"

COHERE_ASR_MODELS: dict[str, str] = {
    "cohere-asr": "CohereLabs/cohere-transcribe-2.0",
    "cohere-transcribe-2.0": "CohereLabs/cohere-transcribe-2.0",
    "cohere-2b": "CohereLabs/cohere-transcribe-2.0",
    "2b": "CohereLabs/cohere-transcribe-2.0",
    "coherelabs/cohere-transcribe-2.0": "CohereLabs/cohere-transcribe-2.0",
    "cohere-transcribe-2.0-nano": "CohereLabs/cohere-transcribe-2.0-nano",
    "cohere-nano": "CohereLabs/cohere-transcribe-2.0-nano",
    "nano": "CohereLabs/cohere-transcribe-2.0-nano",
    "coherelabs/cohere-transcribe-2.0-nano": "CohereLabs/cohere-transcribe-2.0-nano",
}

COHERE_SUPPORTED_LANGUAGES = frozenset(
    {"ar", "de", "el", "en", "es", "fr", "it", "ja", "ko", "nl", "pl", "pt", "vi", "zh"}
)

_CJK_RE = re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7af]")
_HARD_PUNCT_RE = re.compile(r"[。！？!?][」』”’）\)\]]*$")
_SOFT_PUNCT_RE = re.compile(r"[、,;；:：]$")
_OPEN_QUOTE_CHARS = frozenset("「『（([{\"'“‘")
_PUNCT_ONLY_RE = re.compile(r"^[\s、。，．！？!?;；:：「」『』（）\(\)\[\]\"'“”‘’—…・~～]+$")


def resolve_cohere_asr_model(value: str | None) -> str | None:
    if not value:
        return None
    raw = str(value).strip()
    low = raw.lower()
    if low in COHERE_ASR_MODELS:
        return COHERE_ASR_MODELS[low]
    if Path(raw).exists():
        return raw
    if low.startswith("coherelabs/"):
        return raw
    return None


def select_cohere_asr_model(profile: dict[str, Any]) -> str:
    explicit = profile.get("cohere_asr_model")
    if explicit:
        resolved = resolve_cohere_asr_model(str(explicit))
        return resolved or str(explicit).strip()
    raw_model = profile.get("model")
    from_model = resolve_cohere_asr_model(str(raw_model) if isinstance(raw_model, str) else None)
    return from_model or DEFAULT_COHERE_ASR_MODEL


def normalize_cohere_language(code: str | None) -> str | None:
    if code is None:
        return None
    raw = str(code).strip().lower().replace("_", "-")
    if not raw or raw == "auto":
        return None
    if raw in COHERE_SUPPORTED_LANGUAGES:
        return raw
    base = raw.split("-")[0]
    if base in COHERE_SUPPORTED_LANGUAGES:
        return base
    raise SubhueError(
        "COHERE_UNSUPPORTED_LANGUAGE",
        f"cohere-asr does not support language {code!r}",
        exit_code=EXIT_USAGE,
        hint="omit --language for auto-detection or use one of the 14 supported languages (note: ru is unsupported)",
        details={"supported": sorted(COHERE_SUPPORTED_LANGUAGES)},
    )


def _is_cjk_char(ch: str) -> bool:
    return bool(_CJK_RE.match(ch))


def _join_word_tokens(words: list[dict[str, Any]], language: str | None = None) -> str:
    if not words:
        return ""
    cjk_lang = (language or "").split("-")[0].lower() in {"ja", "zh", "ko"}
    parts: list[str] = []
    for w in words:
        tok = str(w.get("text") or "")
        if not tok:
            continue
        if not parts:
            parts.append(tok.lstrip())
            continue
        prev = parts[-1]
        if (
            tok[0].isspace()
            or prev[-1].isspace()
            or cjk_lang
            or _is_cjk_char(prev[-1])
            or _is_cjk_char(tok[0])
            or tok[0] in ".,!?;:)]}%\"'"
        ):
            parts.append(tok)
        else:
            parts.append(" " + tok)
    return "".join(parts).strip()


def restore_words_from_full_text(
    words: list[dict[str, Any]],
    full_text: str,
    *,
    language: str | None = None,
) -> list[dict[str, Any]]:
    """Re-insert characters and punctuation present in full_text that align_word_timestamps omitted."""
    target = str(full_text or "").strip()
    if not words or not target:
        return words
    items: list[dict[str, Any]] = []
    for w in words:
        if not isinstance(w, dict):
            continue
        tok = str(w.get("text") or "")
        if not tok:
            continue
        s = max(0, int(w.get("start_ms") or 0))
        e = max(s, int(w.get("end_ms") or s))
        items.append({"text": tok, "start_ms": s, "end_ms": e, "confidence": w.get("confidence")})
    if not items:
        return words

    # Build joined string matching _join_word_tokens while recording each item's span.
    cjk_lang = (language or "").split("-")[0].lower() in {"ja", "zh", "ko"}
    joined_parts: list[str] = []
    spans: list[tuple[int, int]] = []
    cursor = 0
    for item in items:
        tok = item["text"]
        if not joined_parts:
            piece = tok.lstrip()
            start = cursor
            joined_parts.append(piece)
            cursor += len(piece)
            spans.append((start, cursor))
            continue
        prev = joined_parts[-1]
        if (
            tok[0].isspace()
            or prev[-1].isspace()
            or cjk_lang
            or _is_cjk_char(prev[-1])
            or _is_cjk_char(tok[0])
            or tok[0] in ".,!?;:)]}%\"'"
        ):
            piece = tok
            start = cursor
        else:
            piece = " " + tok
            start = cursor + 1
        joined_parts.append(piece)
        cursor += len(piece)
        spans.append((start, cursor))
    joined = "".join(joined_parts)
    if joined == target:
        return items

    matcher = difflib.SequenceMatcher(None, joined, target, autojunk=False)
    # Collect insertions anchored to item indices: (kind, idx, text)
    # kind: "append" (after idx), "prepend" (before idx), "between" (new word between idx-1 and idx)
    pending: list[tuple[str, int, str]] = []
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag != "insert":
            continue
        ins = target[j1:j2]
        if not ins.strip():
            continue
        # Find the item boundary at i1
        prev_idx: int | None = None
        next_idx: int | None = None
        for idx, (s, e) in enumerate(spans):
            if e <= i1:
                prev_idx = idx
            if s >= i1 and next_idx is None:
                next_idx = idx
            if s < i1 < e:
                # Inside an item token; append/splice after recording below
                prev_idx = idx
                next_idx = idx
                break
        if prev_idx is not None and next_idx is not None and prev_idx == next_idx:
            # Insertion inside a multi-char token
            s, _e = spans[prev_idx]
            offset = max(0, i1 - s)
            pending.append(("splice", prev_idx, f"{offset}:{ins}"))
            continue
        # Separate leading closing punct / trailing opening quotes cleanly when purely punctuation
        if _PUNCT_ONLY_RE.match(ins):
            stripped = ins.strip()
            open_tail = ""
            while stripped and stripped[-1] in _OPEN_QUOTE_CHARS:
                open_tail = stripped[-1] + open_tail
                stripped = stripped[:-1]
            if stripped:
                if prev_idx is not None:
                    pending.append(("append", prev_idx, stripped))
                elif next_idx is not None:
                    pending.append(("prepend", next_idx, stripped))
            if open_tail:
                if next_idx is not None:
                    pending.append(("prepend", next_idx, open_tail))
                elif prev_idx is not None:
                    pending.append(("append", prev_idx, open_tail))
        elif prev_idx is not None and next_idx is not None:
            pending.append(("between", next_idx, ins.strip()))
        elif next_idx is not None:
            pending.append(("prepend", next_idx, ins.strip()))
        elif prev_idx is not None:
            pending.append(("append", prev_idx, ins.strip()))

    if not pending:
        return items

    # Apply splices in reverse offset order per item first
    splices_by_idx: dict[int, list[tuple[int, str]]] = {}
    for kind, idx, text in pending:
        if kind == "splice":
            off_s, ins = text.split(":", 1)
            splices_by_idx.setdefault(idx, []).append((int(off_s), ins))
    for idx, ops in splices_by_idx.items():
        val = items[idx]["text"]
        for off, ins in sorted(ops, key=lambda x: x[0], reverse=True):
            val = val[:off] + ins + val[off:]
        items[idx]["text"] = val

    prepends: dict[int, str] = {}
    appends: dict[int, str] = {}
    betweens: dict[int, list[str]] = {}
    for kind, idx, text in pending:
        if kind == "prepend":
            prepends[idx] = prepends.get(idx, "") + text
        elif kind == "append":
            appends[idx] = appends.get(idx, "") + text
        elif kind == "between":
            betweens.setdefault(idx, []).append(text)

    rebuilt: list[dict[str, Any]] = []
    for idx, item in enumerate(items):
        if idx in betweens:
            prev_end = rebuilt[-1]["end_ms"] if rebuilt else item["start_ms"]
            gap_start = prev_end
            gap_end = max(gap_start, item["start_ms"])
            for raw_ins in betweens[idx]:
                if gap_end > gap_start:
                    rebuilt.append({"text": raw_ins, "start_ms": gap_start, "end_ms": gap_end, "confidence": None})
                    gap_start = gap_end
                elif rebuilt:
                    rebuilt[-1]["text"] += raw_ins
                else:
                    prepends[idx] = raw_ins + prepends.get(idx, "")
        tok = prepends.get(idx, "") + item["text"] + appends.get(idx, "")
        rebuilt.append({**item, "text": tok})
    return rebuilt


def group_cohere_words_into_segments(
    words: list[dict[str, Any]],
    *,
    fallback_text: str = "",
    duration_ms: int = 0,
    language: str | None = None,
    max_gap_ms: int = 650,
    max_dur_ms: int = 7000,
) -> list[ProviderSegment]:
    clean_words: list[dict[str, Any]] = []
    for w in words:
        if not isinstance(w, dict):
            continue
        tok = str(w.get("text") or "")
        if not tok.strip():
            continue
        s = max(0, int(w.get("start_ms") or 0))
        e = max(s, int(w.get("end_ms") or s))
        clean_words.append({"text": tok, "start_ms": s, "end_ms": e, "confidence": w.get("confidence")})

    if not clean_words:
        text = str(fallback_text or "").strip()
        if not text:
            return []
        return [
            ProviderSegment(
                start_ms=0,
                end_ms=max(0, int(duration_ms)),
                text=text,
                language=language,
                kind="speech",
                words=[],
            )
        ]

    cjk_lang = (language or "").split("-")[0].lower() in {"ja", "zh", "ko"}
    groups: list[list[dict[str, Any]]] = []
    cur: list[dict[str, Any]] = []

    def _flush(split_idx: int | None = None) -> None:
        if not cur:
            return
        if split_idx is None or split_idx <= 0 or split_idx >= len(cur):
            groups.append(cur.copy())
            cur.clear()
        else:
            groups.append(cur[:split_idx])
            del cur[:split_idx]

    def _best_backtrack_split() -> int | None:
        if len(cur) < 3:
            return None
        start_search = max(1, len(cur) // 2)
        best_idx: int | None = None
        best_gap = 0
        for i in range(start_search, len(cur)):
            g = cur[i]["start_ms"] - cur[i - 1]["end_ms"]
            if g >= best_gap and g >= 40:
                best_gap = g
                best_idx = i
        return best_idx

    for w in clean_words:
        if cur:
            gap = w["start_ms"] - cur[-1]["end_ms"]
            dur = w["end_ms"] - cur[0]["start_ms"]
            cur_text = _join_word_tokens(cur, language)
            has_cjk = cjk_lang or any(_is_cjk_char(ch) for ch in cur_text)
            max_chars = 28 if has_cjk else 64
            soft_chars = 16 if has_cjk else 36
            prev_tok = cur[-1]["text"].strip()
            if (
                gap >= max_gap_ms
                or _HARD_PUNCT_RE.search(prev_tok)
                or (_SOFT_PUNCT_RE.search(prev_tok) and (dur >= 3000 or len(cur_text) >= soft_chars))
            ):
                _flush()
            elif dur >= max_dur_ms or len(cur_text) >= max_chars:
                _flush(None if gap >= 40 else _best_backtrack_split())
        cur.append(w)
    _flush()

    segments: list[ProviderSegment] = []
    for grp in groups:
        text = _join_word_tokens(grp, language)
        if not text:
            continue
        start_ms = grp[0]["start_ms"]
        end_ms = max(start_ms, grp[-1]["end_ms"])
        segments.append(
            ProviderSegment(
                start_ms=start_ms,
                end_ms=end_ms,
                text=text,
                language=language,
                kind="speech",
                words=grp,
            )
        )
    return segments


class CohereAsrProvider(Provider):
    name = "cohere-asr"
    capabilities: ClassVar[dict[str, bool]] = {
        "has_word_timestamps": True,
        "has_diarization": False,
        "has_confidence": False,
    }

    def transcribe(self, ctx: ProviderContext) -> ProviderOutput:
        language = normalize_cohere_language(ctx.extra.get("language"))
        audio, _using_stems = prepare_analysis_audio(ctx)
        model = select_cohere_asr_model(ctx.profile)
        payload: dict[str, Any] = {
            "audio_path": str(audio),
            "language": language,
            "model_path": model,
        }
        inject_runtime_options(payload, ctx)
        result = run_worker(
            "local-asr",
            "transcribe_cohere_asr",
            payload,
            ctx.cfg,
            timeout=7200,
        )
        duration_ms = int(result.get("duration_ms") or ctx.media.get("duration_ms") or 0)
        raw_text = str(result.get("text") or "")
        words = restore_words_from_full_text(list(result.get("words") or []), raw_text, language=language)
        segments = group_cohere_words_into_segments(
            words,
            fallback_text=raw_text,
            duration_ms=duration_ms,
            language=language,
        )
        keyterms = resolve_keyterms(ctx)
        report: dict[str, Any] = {
            "word_count": len(words),
            "segments": len(segments),
            "keyterms_applied": 0,
        }
        if keyterms:
            report["keyterms_ignored_reason"] = "cohere-asr does not support hotwords/keyterms"
        if result.get("ts_error"):
            report["ts_error"] = result["ts_error"]
        output = ProviderOutput(
            provider="cohere-asr",
            model=model,
            modality="audio",
            primary_language=language,
            segments=segments,
            capabilities={
                **self.capabilities,
                "has_word_timestamps": bool(words),
            },
            report=report,
        )
        return diarize_provider_output(ctx, audio, output)
