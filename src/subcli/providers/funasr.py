from __future__ import annotations

from ..core.runner import run_worker
from ..media.ffmpeg import extract_audio
from .base import Provider, ProviderContext, ProviderOutput, ProviderSegment


class FunAsrProvider(Provider):
    name = "funasr"
    capabilities = {
        "has_word_timestamps": False,
        "has_diarization": False,
        "has_confidence": False,
    }

    def transcribe(self, ctx: ProviderContext) -> ProviderOutput:
        audio = ctx.workspace_dir / "chunks" / "analysis_16k.wav"
        if not audio.is_file():
            extract_audio(
                ctx.media_path,
                audio,
                ctx.cfg,
                sample_rate=16000,
                mono=True,
                audio_stream_index=ctx.media.get("audio_stream_index") or 0,
                offset_ms=ctx.media.get("audio_start_offset_ms") or 0,
                dynaudnorm=True,
            )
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
            text = str(item.get("text", "")).strip()
            if not text:
                continue
            ts = item.get("timestamp") or []
            start = int(ts[0]) if ts else 0
            end = int(ts[-1]) if ts else start + 1000
            segments.append(ProviderSegment(start_ms=start, end_ms=end, text=text))
        return ProviderOutput(
            provider="funasr",
            model=ctx.profile.get("model", "paraformer-zh"),
            modality="audio",
            segments=segments,
            capabilities=self.capabilities,
            report={"raw_segments": len(items)},
        )
