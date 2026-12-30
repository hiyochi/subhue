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
from .diarize import assign_default_speaker_colors, should_auto_color

DEFAULT_MOSS_LOCAL_MODEL = "OpenMOSS-Team/MOSS-Transcribe-Diarize"


class MossLocalProvider(Provider):
    """Local offline end-to-end ASR + speaker diarization using OpenMOSS-Team/MOSS-Transcribe-Diarize."""

    name = "moss-local"
    capabilities: ClassVar[dict[str, bool]] = {
        "has_word_timestamps": False,
        "has_diarization": True,
        "has_confidence": False,
    }

    def transcribe(self, ctx: ProviderContext) -> ProviderOutput:
        audio, _using_stems = prepare_analysis_audio(ctx)
        model = str(ctx.profile.get("moss_local_model") or ctx.profile.get("model") or DEFAULT_MOSS_LOCAL_MODEL)
        keyterms = resolve_keyterms(ctx)
        payload: dict[str, Any] = {
            "audio_path": str(audio),
            "model_path": model,
        }
        if keyterms:
            payload["keywords"] = keyterms
        inject_runtime_options(payload, ctx)
        result = run_worker("local-asr", "transcribe_moss_local", payload, ctx.cfg, timeout=7200)
        segments: list[ProviderSegment] = []
        speakers: dict[str, Any] = {}
        for item in result.get("segments") or []:
            if not isinstance(item, dict):
                continue
            text = str(item.get("text") or "").strip()
            if not text:
                continue
            spk_id = str(item.get("speaker_id") or "spk_0")
            speakers.setdefault(spk_id, {"name": spk_id.replace("spk_", "Speaker "), "style": {"color": "#FFFFFF"}})
            s_ms = max(0, int(item.get("start_ms") or 0))
            e_ms = max(s_ms, int(item.get("end_ms") or s_ms))
            segments.append(
                ProviderSegment(
                    start_ms=s_ms,
                    end_ms=e_ms,
                    text=text,
                    language=ctx.extra.get("language"),
                    speaker_ids=[spk_id],
                    kind="speech",
                )
            )
        if should_auto_color(ctx) and speakers:
            assign_default_speaker_colors(speakers, preserve_existing=True)
        return ProviderOutput(
            provider="moss-local",
            model=str(result.get("model") or model),
            modality="audio",
            primary_language=ctx.extra.get("language"),
            segments=segments,
            speakers=speakers,
            capabilities={**self.capabilities, "has_diarization": bool(speakers)},
            report={
                "segments": len(segments),
                "speakers": len(speakers),
                "keyterms_applied": len(keyterms),
            },
        )
