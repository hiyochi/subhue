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

DEFAULT_KANARIA_MODEL = "Parakeet-Inc/kanaria"


class KanariaProvider(Provider):
    """Lightweight Japanese CPU RNN-T ONNX ASR using Parakeet-Inc/kanaria (Apache-2.0, ~275 MB INT8)."""

    name = "kanaria"
    capabilities: ClassVar[dict[str, bool]] = {
        "has_word_timestamps": True,
        "has_diarization": False,
        "has_confidence": False,
    }

    def transcribe(self, ctx: ProviderContext) -> ProviderOutput:
        audio, _using_stems = prepare_analysis_audio(ctx)
        model = str(ctx.profile.get("kanaria_model") or ctx.profile.get("model") or DEFAULT_KANARIA_MODEL)
        keyterms = resolve_keyterms(ctx)
        payload: dict[str, Any] = {
            "audio_path": str(audio),
            "model_path": model,
        }
        inject_runtime_options(payload, ctx)
        result = run_worker("local-asr", "transcribe_kanaria", payload, ctx.cfg, timeout=7200)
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
                    language="ja",
                    kind="speech",
                    words=list(item.get("words") or []),
                )
            )
        report: dict[str, Any] = {
            "segments": len(segments),
            "chunks": result.get("chunks", len(segments)),
            "keyterms_applied": 0,
        }
        if keyterms:
            report["keyterms_ignored_reason"] = "kanaria does not support hotwords/keyterms"
        output = ProviderOutput(
            provider="kanaria",
            model=str(result.get("model") or model),
            modality="audio",
            primary_language="ja",
            segments=segments,
            capabilities={**self.capabilities, "has_word_timestamps": any(s.words for s in segments)},
            report=report,
        )
        return diarize_provider_output(ctx, audio, output)
