from __future__ import annotations

from pathlib import Path
from typing import Any

from ..schema.ir import TranscriptIR
from ..schema.response import SubhueError
from .qwen3 import QWEN3_LANGUAGES


def resolve_aligner(ir: TranscriptIR, requested: str) -> str:
    if requested != "auto":
        return requested
    active = [s for s in ir.segments if s.text.strip()]
    singing_count = sum(1 for s in active if s.kind == "singing")
    speech_count = sum(1 for s in active if s.kind == "speech")
    if singing_count > 0 and singing_count >= speech_count:
        return "ctc"
    languages = {((s.language or ir.source.primary_language or "en").split("-")[0].lower()) for s in active}
    if languages and languages.issubset(QWEN3_LANGUAGES):
        return "qwen3"
    return "ctc"


def run_alignment(
    ir: TranscriptIR,
    cfg: dict[str, Any],
    *,
    aligner: str = "auto",
    audio_path: str | Path | None = None,
    speech_intervals: list[tuple[int, int]] | None = None,
    scoped: bool = False,
    section: str | None = None,
    degrade: bool = False,
    model: str | None = None,
    qwen_asr_model: str | None = None,
) -> dict[str, Any]:
    chosen = resolve_aligner(ir, aligner)
    try:
        if chosen == "qwen3":
            from .qwen3 import align_with_qwen

            return align_with_qwen(
                ir,
                cfg,
                audio_path=audio_path,
                speech_intervals=speech_intervals,
                scoped=scoped,
                section=section,
                asr_model=qwen_asr_model,
            )
        if chosen == "cohere":
            from .cohere import align_with_cohere

            return align_with_cohere(
                ir,
                cfg,
                audio_path=audio_path,
                speech_intervals=speech_intervals,
                section=section,
                model=model,
            )
        if chosen == "sofa":
            from .sofa import align_with_sofa

            return align_with_sofa(
                ir,
                cfg,
                audio_path=audio_path,
                section=section,
            )
        if chosen == "ctc":
            from .ctc import align_with_ctc

            return align_with_ctc(
                ir,
                cfg,
                audio_path=audio_path,
                speech_intervals=speech_intervals,
                section=section,
            )
        if chosen == "anchor":
            from .anchor import align_with_anchor

            return align_with_anchor(
                ir,
                cfg,
                audio_path=audio_path,
                speech_intervals=speech_intervals,
                section=section,
                model=model,
            )
        if chosen == "dtw":
            from .anchor import align_with_dtw

            return align_with_dtw(
                ir,
                cfg,
                audio_path=audio_path,
                speech_intervals=speech_intervals,
                section=section,
                model=model,
            )
    except SubhueError as exc:
        if degrade and exc.error_code == "DEPENDENCY_MISSING":
            from .qwen3 import degrade_align

            return degrade_align(ir, reason=f"{chosen}: {exc.message}", speech_intervals=speech_intervals)
        raise
    raise SubhueError("UNKNOWN_ALIGNER", f"unknown aligner: {chosen}")
