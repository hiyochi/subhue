from __future__ import annotations

from typing import ClassVar

from ..core.runner import run_worker
from ..media.ffmpeg import extract_audio
from .base import Provider, ProviderContext, ProviderOutput, ProviderSegment


class QwenAsrProvider(Provider):
    name = "qwen3-asr"
    capabilities: ClassVar[dict[str, bool]] = {
        "has_word_timestamps": False,
        "has_diarization": False,
        "has_confidence": False,
    }

    def transcribe(self, ctx: ProviderContext) -> ProviderOutput:
        source_path = ctx.media_path
        stems = ctx.workspace_dir / "stems" / "vocals_stereo.wav"
        use_center = bool(ctx.extra.get("center_channel"))
        using_stems = bool(ctx.profile.get("vocal_sep") and stems.is_file())
        if using_stems:
            source_path = stems
            use_center = False
        if using_stems:
            wav_name = "analysis_16k_vocals.wav"
        elif use_center:
            wav_name = "analysis_16k_center.wav"
        else:
            wav_name = "analysis_16k.wav"
        audio = ctx.workspace_dir / "chunks" / wav_name
        if not audio.is_file() or (using_stems and audio.stat().st_mtime < source_path.stat().st_mtime):
            extract_audio(
                source_path,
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
