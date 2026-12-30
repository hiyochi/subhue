from __future__ import annotations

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

DEFAULT_FUNASR_NANO_MODEL = "FunAudioLLM/Fun-ASR-Nano-2512-hf"


class FunAsrNanoProvider(Provider):
    """Local multilingual ASR (zh/en/ja + dialects) using FunAudioLLM/Fun-ASR-Nano-2512-hf."""

    name = "funasr-nano"
    capabilities: ClassVar[dict[str, bool]] = {
        "has_word_timestamps": False,
        "has_diarization": False,
        "has_confidence": False,
    }

    def transcribe(self, ctx: ProviderContext) -> ProviderOutput:
        audio, _using_stems = prepare_analysis_audio(ctx)
        model = str(ctx.profile.get("funasr_nano_model") or ctx.profile.get("model") or DEFAULT_FUNASR_NANO_MODEL)
        keyterms = resolve_keyterms(ctx)
        payload: dict[str, Any] = {
            "audio_path": str(audio),
            "model_path": model,
            "language": ctx.extra.get("language"),
        }
        if keyterms:
            payload["keywords"] = keyterms
        inject_runtime_options(payload, ctx)
        result = run_worker("local-asr", "transcribe_funasr_nano", payload, ctx.cfg, timeout=7200)
        segments: list[ProviderSegment] = []
        for item in result.get("segments") or []:
            if not isinstance(item, dict):
                continue
            text = str(item.get("text") or "").strip()
            if not text:
                continue
            s_ms = max(0, int(item.get("start_ms") or 0))
            e_ms = max(s_ms, int(item.get("end_ms") or s_ms))
            segments.append(
                ProviderSegment(
                    start_ms=s_ms,
                    end_ms=e_ms,
                    text=text,
                    language=ctx.extra.get("language"),
                    kind="speech",
                )
            )
        output = ProviderOutput(
            provider="funasr-nano",
            model=str(result.get("model") or model),
            modality="audio",
            primary_language=ctx.extra.get("language"),
            segments=segments,
            capabilities=self.capabilities,
            report={
                "segments": len(segments),
                "keyterms_applied": len(keyterms),
            },
        )
        return diarize_provider_output(ctx, audio, output)
