from __future__ import annotations

from typing import ClassVar

from ..core.runner import run_worker
from .base import Provider, ProviderContext, ProviderOutput, ProviderSegment, prepare_analysis_audio


class QwenAsrProvider(Provider):
    name = "qwen3-asr"
    capabilities: ClassVar[dict[str, bool]] = {
        "has_word_timestamps": False,
        "has_diarization": False,
        "has_confidence": False,
    }

    def transcribe(self, ctx: ProviderContext) -> ProviderOutput:
        audio, _using_stems = prepare_analysis_audio(ctx)
        result = run_worker(
            "align-qwen",
            "transcribe_qwen_asr",
            {
                "audio_path": str(audio),
                "language": ctx.extra.get("language"),
                "model_path": None,
            },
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
        return ProviderOutput(
            provider="qwen3-asr",
            model="Qwen/Qwen3-ASR-0.6B",
            modality="audio",
            primary_language=ctx.extra.get("language") or (raw.get("language") if isinstance(raw, dict) else None),
            segments=[s for s in segments if s.text],
            capabilities=self.capabilities,
            report={"raw_segments": len(raw_segments)},
        )
