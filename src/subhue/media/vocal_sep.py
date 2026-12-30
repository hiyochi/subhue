from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from ..core.cache import stem_vocals_path
from ..core.runner import run_worker
from .ffmpeg import extract_stereo_source

VOCAL_SEP_ENGINES = {"demucs", "audio-separator"}

AUDIO_SEPARATOR_MODEL_ALIASES: dict[str, str] = {
    "mdx": "UVR-MDX-NET-Voc_FT.onnx",
    "mdx-net": "UVR-MDX-NET-Voc_FT.onnx",
    "bs-roformer": "model_bs_roformer_ep_317_sdr_12.9755.ckpt",
    "bs_roformer": "model_bs_roformer_ep_317_sdr_12.9755.ckpt",
    "mel-band-roformer": "vocals_mel_band_roformer.ckpt",
    "mel_band_roformer": "vocals_mel_band_roformer.ckpt",
    "melband-roformer": "vocals_mel_band_roformer.ckpt",
    "melband-roformer-bleedless": "mel_band_roformer_kim_ft2_bleedless_unwa.ckpt",
}


def resolve_audio_separator_model(value: str | None) -> str | None:
    if not value:
        return None
    raw = str(value).strip()
    if not raw:
        return None
    return AUDIO_SEPARATOR_MODEL_ALIASES.get(raw.lower(), raw)


def normalize_vocal_sep_engine(value: str | None) -> str:
    raw = str(value or "demucs").strip().lower()
    if raw in {"demucs", "htdemucs"}:
        return "demucs"
    if raw in {"audio-separator", "audio_separator", "mdx", "mdx-net"}:
        return "audio-separator"
    from ..schema.response import SubhueError

    raise SubhueError(
        "UNKNOWN_VOCAL_SEP_ENGINE",
        f"unknown vocal separation engine: {value!r}",
        details={"options": sorted(VOCAL_SEP_ENGINES)},
    )


def separate_vocals(
    workspace_dir: Path,
    media_path: str | Path,
    cfg: dict[str, Any],
    *,
    offset_ms: int = 0,
    audio_stream_index: int | None = None,
    reuse: bool = True,
    engine: str | None = None,
    model_filename: str | None = None,
) -> dict[str, Any]:
    chosen_engine = normalize_vocal_sep_engine(engine)
    resolved_model = (
        resolve_audio_separator_model(model_filename) if chosen_engine == "audio-separator" else model_filename
    )
    target = stem_vocals_path(workspace_dir)
    meta_path = target.with_suffix(".meta.json")
    expected_meta = {"engine": chosen_engine, "model": resolved_model or None}
    if reuse and target.is_file() and target.stat().st_size > 0:
        meta_matches = False
        if meta_path.is_file():
            try:
                saved_meta = json.loads(meta_path.read_text(encoding="utf-8"))
                meta_matches = (
                    saved_meta.get("engine") == expected_meta["engine"]
                    and saved_meta.get("model") == expected_meta["model"]
                )
            except Exception:
                meta_matches = False
        elif chosen_engine == "demucs" and not resolved_model:
            # Backward compatibility for stems produced before sidecar metadata existed.
            meta_matches = True
        if meta_matches:
            return {"path": str(target), "cached": True, "engine": chosen_engine}
    from ..core.cache import media_chunks_dir

    input_wav = media_chunks_dir(workspace_dir) / "input_stereo.wav"
    input_wav.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = target.with_suffix(".part.wav")
    try:
        extract_stereo_source(
            media_path,
            input_wav,
            cfg,
            offset_ms=offset_ms,
            audio_stream_index=audio_stream_index,
        )
        payload: dict[str, Any] = {
            "input_path": str(input_wav),
            "output_path": str(tmp_out),
            "engine": chosen_engine,
        }
        if resolved_model:
            payload["model_filename"] = resolved_model
        res = run_worker(
            "vocal-sep",
            "vocal_sep",
            payload,
            cfg,
            timeout=7200,
        )
        if not tmp_out.is_file():
            from ..schema.response import SubhueError

            raise SubhueError("VOCAL_SEP_FAILED", "vocal separation produced no output")
        os.replace(tmp_out, target)
        meta_path.write_text(
            json.dumps({"engine": res.get("engine") or chosen_engine, "model": resolved_model or None}),
            encoding="utf-8",
        )
        out: dict[str, Any] = {"path": str(target), "cached": False, "engine": res.get("engine") or chosen_engine}
        if res.get("model"):
            out["model"] = res["model"]
        return out
    finally:
        input_wav.unlink(missing_ok=True)
        if tmp_out.is_file():
            tmp_out.unlink(missing_ok=True)
