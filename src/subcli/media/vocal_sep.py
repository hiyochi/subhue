from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from ..core.cache import stem_vocals_path
from ..core.runner import run_worker
from .ffmpeg import extract_stereo_source


def separate_vocals(
    workspace_dir: Path,
    media_path: str | Path,
    cfg: dict[str, Any],
    *,
    offset_ms: int = 0,
    audio_stream_index: int | None = None,
    reuse: bool = True,
) -> dict[str, Any]:
    target = stem_vocals_path(workspace_dir)
    if reuse and target.is_file() and target.stat().st_size > 0:
        return {"path": str(target), "cached": True}
    input_wav = workspace_dir / "chunks" / "input_stereo.wav"
    input_wav.parent.mkdir(parents=True, exist_ok=True)
    extract_stereo_source(
        media_path,
        input_wav,
        cfg,
        offset_ms=offset_ms,
        audio_stream_index=audio_stream_index,
    )
    tmp_out = target.with_suffix(".part.wav")
    run_worker(
        "vocal-sep",
        "vocal_sep",
        {"input_path": str(input_wav), "output_path": str(tmp_out)},
        cfg,
        timeout=7200,
    )
    if not tmp_out.is_file():
        from ..schema.response import SubcliError

        raise SubcliError("VOCAL_SEP_FAILED", "vocal separation produced no output")
    os.replace(tmp_out, target)
    input_wav.unlink(missing_ok=True)
    return {"path": str(target), "cached": False}
