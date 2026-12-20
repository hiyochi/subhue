from __future__ import annotations

from typing import ClassVar

from ..core.runner import run_worker
from ..media.ffmpeg import extract_audio
from .base import Provider, ProviderContext, ProviderOutput, ProviderSegment


class WhisperProvider(Provider):
    name = "faster-whisper"
    capabilities: ClassVar[dict[str, bool]] = {
        "has_word_timestamps": True,
        "has_diarization": False,
        "has_confidence": True,
    }

    def transcribe(self, ctx: ProviderContext) -> ProviderOutput:
        use_center = bool(ctx.extra.get("center_channel"))
        wav_name = "analysis_16k_center.wav" if use_center else "analysis_16k.wav"
        audio = ctx.workspace_dir / "chunks" / wav_name
        if not audio.is_file():
            extract_audio(
                ctx.media_path,
                audio,
                ctx.cfg,
                sample_rate=16000,
                mono=True,
                audio_stream_index=ctx.media.get("audio_stream_index") or 0,
                offset_ms=ctx.media.get("audio_start_offset_ms") or 0,
                center=use_center,
                dynaudnorm=True,
            )
        model = str(ctx.profile.get("model") or "small")
        result = run_worker(
            "local-asr",
            "transcribe_faster_whisper",
            {
                "audio_path": str(audio),
                "language": ctx.extra.get("language"),
                "model": model,
            },
            ctx.cfg,
            timeout=7200,
        )
        segments: list[ProviderSegment] = []
        for seg in result.get("segments", []):
            offset = ctx.media.get("audio_start_offset_ms") or 0
            words = []
            for w in seg.get("words") or []:
                words.append(
                    {
                        "text": w.get("text", ""),
                        "start_ms": int(w.get("start_ms", 0)) - max(offset, 0) if offset > 0 else int(w.get("start_ms", 0)),
                        "end_ms": int(w.get("end_ms", 0)) - max(offset, 0) if offset > 0 else int(w.get("end_ms", 0)),
                        "confidence": w.get("confidence"),
                    }
                )
            segments.append(
                ProviderSegment(
                    start_ms=max(0, int(seg.get("start_ms", 0)) - max(offset, 0)),
                    end_ms=max(0, int(seg.get("end_ms", 0)) - max(offset, 0)),
                    text=str(seg.get("text", "")).strip(),
                    language=result.get("language"),
                    words=words,
                )
            )
        return ProviderOutput(
            provider="faster-whisper",
            model=model,
            modality="audio",
            primary_language=result.get("language"),
            segments=[s for s in segments if s.text],
            capabilities=self.capabilities,
            report={"segments": len(segments)},
        )
