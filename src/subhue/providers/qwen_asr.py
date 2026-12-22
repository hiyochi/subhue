from __future__ import annotations

from pathlib import Path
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
        duration_ms = int(ctx.media.get("duration_ms") or 0)
        if duration_ms > 60_000:
            return self._transcribe_chunked(ctx, audio, duration_ms)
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

    def _transcribe_chunked(self, ctx: ProviderContext, audio: Path, duration_ms: int) -> ProviderOutput:
        chunk_ms = max(4_000, int(ctx.profile.get("asr_chunk_ms") or 30_000))
        result = run_worker(
            "align-qwen",
            "transcribe_qwen_asr_chunks",
            {
                "audio_path": str(audio),
                "language": ctx.extra.get("language"),
                "model_path": None,
                "chunk_ms": chunk_ms,
            },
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
        return ProviderOutput(
            provider="qwen3-asr",
            model="Qwen/Qwen3-ASR-0.6B",
            modality="audio",
            primary_language=ctx.extra.get("language"),
            segments=[s for s in segments if s.text],
            capabilities=self.capabilities,
            report={"chunks": len(chunks), "chunk_ms": chunk_ms, "duration_ms": duration_ms, "chunked": True},
        )
