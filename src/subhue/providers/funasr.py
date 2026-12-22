from __future__ import annotations

import re
from typing import Any, ClassVar

from ..core.runner import run_worker
from .base import Provider, ProviderContext, ProviderOutput, ProviderSegment, prepare_analysis_audio

_CJK = r"\u3400-\u4dbf\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af"


def _normalize_funasr_text(text: str) -> str:
    text = re.sub(rf"(?<=[{_CJK}])\s+(?=[{_CJK}0-9])", "", text)
    text = re.sub(rf"(?<=[0-9])\s+(?=[{_CJK}])", "", text)
    return text.strip()


def _timestamp_pairs(raw: Any) -> list[tuple[int, int]]:
    if not isinstance(raw, list) or not raw:
        return []
    if all(isinstance(v, (int, float)) for v in raw[:2]):
        return [(round(float(raw[0])), round(float(raw[-1])))]
    pairs: list[tuple[int, int]] = []
    for entry in raw:
        if isinstance(entry, (list, tuple)) and len(entry) >= 2:
            pairs.append((round(float(entry[0])), round(float(entry[1]))))
    return pairs


class FunAsrProvider(Provider):
    name = "funasr"
    capabilities: ClassVar[dict[str, bool]] = {
        "has_word_timestamps": False,
        "has_diarization": False,
        "has_confidence": False,
    }

    def transcribe(self, ctx: ProviderContext) -> ProviderOutput:
        audio, _using_stems = prepare_analysis_audio(ctx)
        result = run_worker(
            "local-asr",
            "asr_funasr",
            {"audio_path": str(audio), "model": ctx.profile.get("model", "paraformer-zh")},
            ctx.cfg,
            timeout=7200,
        )
        segments: list[ProviderSegment] = []
        raw = result.get("raw") or []
        items = raw if isinstance(raw, list) else [raw]
        for item in items:
            if not isinstance(item, dict):
                continue
            raw_text = str(item.get("text", "")).strip()
            text = _normalize_funasr_text(raw_text)
            if not text:
                continue
            pairs = _timestamp_pairs(item.get("timestamp"))
            start = pairs[0][0] if pairs else 0
            end = max(pairs[-1][1], start) if pairs else 1000
            tokens = raw_text.split()
            words: list[dict[str, Any]] = []
            if pairs and len(tokens) == len(pairs):
                words = [
                    {
                        "text": token,
                        "start_ms": max(0, pair[0]),
                        "end_ms": max(0, max(pair[0], pair[1])),
                    }
                    for token, pair in zip(tokens, pairs)
                ]
            segments.append(
                ProviderSegment(
                    start_ms=max(0, start),
                    end_ms=max(0, end),
                    text=text,
                    words=words,
                )
            )
        return ProviderOutput(
            provider="funasr",
            model=ctx.profile.get("model", "paraformer-zh"),
            modality="audio",
            segments=segments,
            capabilities={**self.capabilities, "has_word_timestamps": any(s.words for s in segments)},
            report={"raw_segments": len(items)},
        )
