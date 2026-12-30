from __future__ import annotations

from typing import ClassVar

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


class WhisperProvider(Provider):
    name = "faster-whisper"
    capabilities: ClassVar[dict[str, bool]] = {
        "has_word_timestamps": True,
        "has_diarization": False,
        "has_confidence": True,
    }

    def transcribe(self, ctx: ProviderContext) -> ProviderOutput:
        audio, _using_stems = prepare_analysis_audio(ctx)
        model = str(ctx.profile.get("model") or "small")
        keyterms = resolve_keyterms(ctx)
        payload = {
            "audio_path": str(audio),
            "language": ctx.extra.get("language"),
            "model": model,
        }
        if keyterms:
            payload["hotwords"] = ", ".join(keyterms)
        inject_runtime_options(payload, ctx)
        result = run_worker(
            "local-asr",
            "transcribe_faster_whisper",
            payload,
            ctx.cfg,
            timeout=7200,
        )
        segments: list[ProviderSegment] = []
        for seg in result.get("segments", []):
            words = []
            for w in seg.get("words") or []:
                words.append(
                    {
                        "text": w.get("text", ""),
                        "start_ms": max(0, int(w.get("start_ms", 0))),
                        "end_ms": max(0, int(w.get("end_ms", 0))),
                        "confidence": w.get("confidence"),
                    }
                )
            segments.append(
                ProviderSegment(
                    start_ms=max(0, int(seg.get("start_ms", 0))),
                    end_ms=max(0, int(seg.get("end_ms", 0))),
                    text=str(seg.get("text", "")).strip(),
                    language=result.get("language"),
                    words=words,
                )
            )
        output = ProviderOutput(
            provider="faster-whisper",
            model=model,
            modality="audio",
            primary_language=result.get("language"),
            segments=[s for s in segments if s.text],
            capabilities=self.capabilities,
            report={"segments": len(segments), "keyterms_applied": len(keyterms)},
        )
        return diarize_provider_output(ctx, audio, output)
