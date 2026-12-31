from __future__ import annotations

import re
from pathlib import Path
from typing import Any, ClassVar

from ..core.runner import run_worker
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

DEFAULT_QWEN_ASR_MODEL = "Qwen/Qwen3-ASR-0.6B"
QWEN_ASR_MODELS = {
    "qwen3-asr": "Qwen/Qwen3-ASR-0.6B",
    "qwen3-asr-0.6b": "Qwen/Qwen3-ASR-0.6B",
    "qwen3-asr-1.7b": "Qwen/Qwen3-ASR-1.7B",
    "0.6b": "Qwen/Qwen3-ASR-0.6B",
    "1.7b": "Qwen/Qwen3-ASR-1.7B",
    "qwen/qwen3-asr-0.6b": "Qwen/Qwen3-ASR-0.6B",
    "qwen/qwen3-asr-1.7b": "Qwen/Qwen3-ASR-1.7B",
}


def resolve_qwen_asr_model(value: str | None) -> str | None:
    if not value:
        return None
    raw = str(value).strip()
    low = raw.lower()
    if low in QWEN_ASR_MODELS:
        return QWEN_ASR_MODELS[low]
    if Path(raw).exists():
        return raw
    if low.startswith("qwen/"):
        return raw
    return None


def _has_embedded_non_dominant_script(texts: list[str], primary_lang: str) -> bool:
    """Detect whether a transcript contains significant secondary-script lines (e.g. kana/CJK in English)."""
    if primary_lang == "en":
        return any(re.search(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff]", t) for t in texts if t)
    if primary_lang == "ja":
        latin_lines = sum(1 for t in texts if t and len(re.findall(r"[A-Za-z]", t)) >= 12)
        return latin_lines >= 2
    return False


def _build_missing_lang_warning(texts: list[str], suggested_language: str | None) -> str:
    if not suggested_language:
        return (
            "long-audio qwen3-asr ran without explicit --language; pass --language <code> to avoid cross-language drift"
        )
    if _has_embedded_non_dominant_script(texts, suggested_language):
        return (
            f"long-audio qwen3-asr ran without explicit --language; dominant script looks like "
            f"{suggested_language!r}, with mixed-script segments detected — omit `--language {suggested_language}` "
            "if you want embedded foreign clips transcribed in their original script, or pass it to reduce drift"
        )
    return (
        f"long-audio qwen3-asr ran without explicit --language; dominant script looks like "
        f"{suggested_language!r} (pass `--language {suggested_language}` to reduce cross-language drift)"
    )


def select_qwen_asr_model(profile: dict[str, Any]) -> str:
    explicit = profile.get("qwen_asr_model")
    if explicit:
        resolved = resolve_qwen_asr_model(str(explicit))
        return resolved or str(explicit).strip()
    raw_model = profile.get("model")
    from_model = resolve_qwen_asr_model(str(raw_model) if isinstance(raw_model, str) else None)
    return from_model or DEFAULT_QWEN_ASR_MODEL


def suggest_primary_language(texts: list[str]) -> str | None:
    """Suggest an ISO language code from script counts when one script dominates (>=80%)."""
    joined = " ".join(t for t in texts if t)
    if not joined.strip():
        return None
    kana = len(re.findall(r"[\u3040-\u30ff]", joined))
    han = len(re.findall(r"[\u3400-\u4dbf\u4e00-\u9fff]", joined))
    hangul = len(re.findall(r"[\uac00-\ud7af]", joined))
    latin = len(re.findall(r"[A-Za-z]", joined))
    total = kana + han + hangul + latin
    if total < 20:
        return None
    if latin / total >= 0.80:
        return "en"
    if hangul / total >= 0.80:
        return "ko"
    cjk = kana + han
    if cjk / total >= 0.80:
        if kana >= 2 and kana / cjk >= 0.03:
            return "ja"
        return "zh"
    return None


class QwenAsrProvider(Provider):
    name = "qwen3-asr"
    capabilities: ClassVar[dict[str, bool]] = {
        "has_word_timestamps": False,
        "has_diarization": False,
        "has_confidence": False,
    }

    def transcribe(self, ctx: ProviderContext) -> ProviderOutput:
        audio, _using_stems = prepare_analysis_audio(ctx)
        model = select_qwen_asr_model(ctx.profile)
        keyterms = resolve_keyterms(ctx)
        duration_ms = int(ctx.media.get("duration_ms") or 0)
        if duration_ms > 60_000:
            return self._transcribe_chunked(ctx, audio, duration_ms, model, keyterms)
        payload: dict[str, Any] = {
            "audio_path": str(audio),
            "language": ctx.extra.get("language"),
            "model_path": model,
        }
        if keyterms:
            payload["context"] = ", ".join(keyterms)
        inject_runtime_options(payload, ctx)
        result = run_worker(
            "align-qwen",
            "transcribe_qwen_asr",
            payload,
            ctx.cfg,
            timeout=7200,
        )
        raw = result.get("raw")
        segments: list[ProviderSegment] = []
        if isinstance(raw, dict):
            raw_segments = raw.get("segments") or []
        elif isinstance(raw, list):
            raw_segments = raw
        else:
            raw_segments = []

        def _to_ms(value: object, is_seconds_key: bool) -> int:
            if not isinstance(value, (int, float, str)):
                return 0
            num = float(value)
            if is_seconds_key:
                num *= 1000.0
            return max(0, round(num))

        for seg in raw_segments:
            if not isinstance(seg, dict):
                continue
            start_ms = (
                _to_ms(seg["start_ms"], False)
                if seg.get("start_ms") is not None
                else _to_ms(seg.get("start", seg.get("start_time", 0)), True)
            )
            end_ms = (
                _to_ms(seg["end_ms"], False)
                if seg.get("end_ms") is not None
                else _to_ms(seg.get("end", seg.get("end_time", 0)), True)
            )
            segments.append(
                ProviderSegment(
                    start_ms=start_ms,
                    end_ms=max(start_ms, end_ms),
                    text=str(seg.get("text", "")).strip(),
                    language=seg.get("language") or ctx.extra.get("language"),
                    kind=seg.get("kind", "speech"),
                    speaker_ids=list(seg.get("speaker_ids") or []),
                )
            )
        report: dict[str, Any] = {"raw_segments": len(raw_segments), "keyterms_applied": len(keyterms)}
        if result.get("decode_guards"):
            report["decode_guards"] = result["decode_guards"]
        if isinstance(result.get("worker_metrics"), dict):
            report["worker_metrics"] = result["worker_metrics"]
        if not ctx.extra.get("language"):
            report["warnings"] = [
                "qwen3-asr ran without explicit --language; pass --language <code> to avoid cross-language drift"
            ]
        output = ProviderOutput(
            provider="qwen3-asr",
            model=model,
            modality="audio",
            primary_language=ctx.extra.get("language") or (raw.get("language") if isinstance(raw, dict) else None),
            segments=[s for s in segments if s.text],
            capabilities=self.capabilities,
            report=report,
        )
        return diarize_provider_output(ctx, audio, output)

    def _transcribe_chunked(
        self,
        ctx: ProviderContext,
        audio: Path,
        duration_ms: int,
        model: str,
        keyterms: list[str] | None = None,
    ) -> ProviderOutput:
        chunk_ms = max(4_000, int(ctx.profile.get("asr_chunk_ms") or 15_000))
        payload: dict[str, Any] = {
            "audio_path": str(audio),
            "language": ctx.extra.get("language"),
            "model_path": model,
            "chunk_ms": chunk_ms,
        }
        if keyterms:
            payload["context"] = ", ".join(keyterms)
        inject_runtime_options(payload, ctx)
        result = run_worker(
            "align-qwen",
            "transcribe_qwen_asr_chunks",
            payload,
            ctx.cfg,
            timeout=7200,
        )
        chunks = result.get("chunks") or []
        segments = [
            ProviderSegment(
                start_ms=max(0, int(chunk.get("start_ms", 0))),
                end_ms=max(0, int(chunk.get("end_ms", 0))),
                text=str(chunk.get("text", "")).strip(),
                language=ctx.extra.get("language"),
            )
            for chunk in chunks
            if isinstance(chunk, dict)
        ]
        warnings = list(result.get("warnings") or [])
        suggested_language: str | None = None
        if not ctx.extra.get("language"):
            seg_texts = [s.text for s in segments if s.text]
            suggested_language = suggest_primary_language(seg_texts)
            warnings.append(_build_missing_lang_warning(seg_texts, suggested_language))
        report: dict[str, Any] = {
            "chunks": len(chunks),
            "chunk_ms": chunk_ms,
            "duration_ms": duration_ms,
            "chunked": True,
            "chunk_strategy": result.get("chunk_strategy") or "fixed",
            "keyterms_applied": len(keyterms or []),
        }
        if suggested_language:
            report["suggested_language"] = suggested_language
        if result.get("retried_chunks"):
            report["retried_chunks"] = result["retried_chunks"]
        if result.get("collapsed_chunks"):
            report["collapsed_chunks"] = result["collapsed_chunks"]
        if result.get("repeated_chunks"):
            report["repeated_chunks"] = result["repeated_chunks"]
        if result.get("decode_guards"):
            report["decode_guards"] = result["decode_guards"]
        if isinstance(result.get("worker_metrics"), dict):
            report["worker_metrics"] = result["worker_metrics"]
        if warnings:
            report["warnings"] = warnings
        output = ProviderOutput(
            provider="qwen3-asr",
            model=model,
            modality="audio",
            primary_language=ctx.extra.get("language"),
            segments=[s for s in segments if s.text],
            capabilities=self.capabilities,
            report=report,
        )
        return diarize_provider_output(ctx, audio, output)
