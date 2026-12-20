from __future__ import annotations

from typing import ClassVar

from ..core.runner import run_worker
from ..media.ffmpeg import extract_audio
from .base import Provider, ProviderContext, ProviderOutput, ProviderSegment


class FunAsrProvider(Provider):
    name = "funasr"
    capabilities: ClassVar[dict[str, bool]] = {
        "has_word_timestamps": False,
        "has_diarization": False,
        "has_confidence": False,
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
            start = 0
            end = 1000
            if isinstance(ts, list) and ts:
                first = ts[0]
                last = ts[-1]
                if isinstance(first, (list, tuple)) and first:
                    start = round(float(first[0]))
                else:
                    start = round(float(first))
                if isinstance(last, (list, tuple)) and last:
                    end = round(float(last[-1]))
                else:
                    end = round(float(last))
                end = max(end, start)
            segments.append(ProviderSegment(start_ms=max(0, start), end_ms=max(0, end), text=text))
        return ProviderOutput(
            provider="funasr",
            model=ctx.profile.get("model", "paraformer-zh"),
            modality="audio",
            segments=segments,
            capabilities=self.capabilities,
            report={"raw_segments": len(items)},
        )
