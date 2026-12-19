from __future__ import annotations

from ..core.runner import run_worker
from ..media.ffmpeg import extract_audio
from .base import Provider, ProviderContext, ProviderOutput, ProviderSegment


class QwenAsrProvider(Provider):
    name = "qwen3-asr"
    capabilities = {
        "has_word_timestamps": False,
        "has_diarization": False,
        "has_confidence": False,
    }

    def transcribe(self, ctx: ProviderContext) -> ProviderOutput:
        source_path = ctx.media_path
        stems = ctx.workspace_dir / "stems" / "vocals_stereo.wav"
        if ctx.profile.get("vocal_sep") and stems.is_file():
            source_path = stems
        audio = ctx.workspace_dir / "chunks" / "analysis_16k.wav"
        if not audio.is_file():
            extract_audio(
                source_path,
                audio,
                ctx.cfg,
                sample_rate=16000,
                mono=True,
                audio_stream_index=ctx.media.get("audio_stream_index") or 0,
                offset_ms=ctx.media.get("audio_start_offset_ms") or 0,
                dynaudnorm=True,
            )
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
        for seg in raw_segments:
            if not isinstance(seg, dict):
                continue
            segments.append(
                ProviderSegment(
                    start_ms=max(0, int(seg.get("start_ms", seg.get("start", 0)))),
                    end_ms=max(0, int(seg.get("end_ms", seg.get("end", 0)))),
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
