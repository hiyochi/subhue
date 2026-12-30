from __future__ import annotations

import os
import subprocess
from pathlib import Path
from typing import Any, ClassVar

from ..core.runner import env_python, model_cache_dir, worker_env_vars
from ..core.workers.common import _snapshot_complete
from ..schema.response import EXIT_DEPENDENCY, SubhueError
from .base import (
    Provider,
    ProviderContext,
    ProviderOutput,
    ProviderSegment,
    prepare_analysis_audio,
    resolve_keyterms,
)
from .diarize import diarize_provider_output

DEFAULT_HAAS_JA_REPO = "third-intelligence/Haas-ja-v1.5-ONNX"
DEFAULT_HAAS_JA_SUBDIR = "Haas-ja-v1.5-int8"


def _find_haas_model_dir(cfg: dict[str, Any]) -> Path | None:
    models_cfg = cfg.get("models") if isinstance(cfg, dict) else {}
    explicit = str((models_cfg or {}).get("haas_model_dir") or os.environ.get("SUBHUE_HAAS_MODEL_DIR") or "").strip()
    if explicit:
        p = Path(explicit).expanduser()
        return p if p.is_dir() else None
    cache = model_cache_dir(cfg)
    snaps = cache / "models--third-intelligence--Haas-ja-v1.5-ONNX" / "snapshots"
    if snaps.is_dir():
        for snap in sorted(snaps.iterdir(), key=lambda x: x.stat().st_mtime, reverse=True):
            sub = snap / DEFAULT_HAAS_JA_SUBDIR
            if sub.is_dir() and _snapshot_complete(sub):
                return sub
    return None


def _find_haas_runner_dir(cfg: dict[str, Any]) -> Path | None:
    models_cfg = cfg.get("models") if isinstance(cfg, dict) else {}
    explicit = str((models_cfg or {}).get("haas_asr_dir") or os.environ.get("SUBHUE_HAAS_ASR_DIR") or "").strip()
    if explicit:
        p = Path(explicit).expanduser()
        return p if (p / "ondevice" / "onnx" / "run.py").is_file() else None
    default_dir = Path.home() / ".local" / "share" / "subhue" / "repos" / "Haas-ASR"
    return default_dir if (default_dir / "ondevice" / "onnx" / "run.py").is_file() else None


class HaasJaProvider(Provider):
    """Japanese high-accuracy ONNX ASR via third-intelligence/Haas-ja-v1.5-ONNX (no PyTorch/NeMo)."""

    name = "haas-ja"
    capabilities: ClassVar[dict[str, bool]] = {
        "has_word_timestamps": False,
        "has_diarization": False,
        "has_confidence": False,
    }

    def transcribe(self, ctx: ProviderContext) -> ProviderOutput:
        audio, _using_stems = prepare_analysis_audio(ctx)
        model_dir = _find_haas_model_dir(ctx.cfg)
        if model_dir is None:
            raise SubhueError(
                "MODEL_NOT_CACHED",
                "Haas-ja-v1.5-ONNX model is not cached",
                exit_code=EXIT_DEPENDENCY,
                hint="run `subhue models pull haas-ja-v1.5-int8` or set SUBHUE_HAAS_MODEL_DIR",
            )
        runner_dir = _find_haas_runner_dir(ctx.cfg)
        if runner_dir is None:
            raise SubhueError(
                "DEPENDENCY_MISSING",
                "Haas-ASR ondevice/onnx runner checkout not found",
                exit_code=EXIT_DEPENDENCY,
                hint=(
                    "clone https://github.com/third-intelligence/Haas-ASR.git to "
                    "~/.local/share/subhue/repos/Haas-ASR or set SUBHUE_HAAS_ASR_DIR"
                ),
            )
        python = env_python(ctx.cfg, "local-asr")
        if not python.is_file():
            raise SubhueError(
                "DEPENDENCY_MISSING",
                "haas-ja requires local-asr env (onnxruntime, numpy, soundfile)",
                exit_code=EXIT_DEPENDENCY,
                hint="subhue env install local-asr --cuda auto",
            )
        mode = str(ctx.profile.get("haas_mode") or "verbatim").strip().lower()
        if mode not in {"verbatim", "intended"}:
            mode = "verbatim"
        # Single-pass up to 180s avoids Haas-ja chunk-boundary drops at 30s and runs faster.
        chunk_seconds = max(30, min(300, int(ctx.profile.get("haas_chunk_seconds") or 180)))
        keyterms = resolve_keyterms(ctx)
        cmd = [
            str(python),
            "-m",
            "ondevice.onnx.run",
            str(model_dir),
            str(audio),
            "--mode",
            mode,
            "--chunk-seconds",
            str(chunk_seconds),
        ]
        models_cfg = ctx.cfg.get("models") if isinstance(ctx.cfg, dict) else {}
        onnx_prov = (
            str(ctx.profile.get("onnx_provider") or (models_cfg or {}).get("onnx_provider") or "").strip().lower()
        )
        if onnx_prov in {"cpu", "cuda", "auto"}:
            cmd.extend(["--provider", onnx_prov])
        for term in keyterms:
            cmd.extend(["--word", term])
        env = worker_env_vars(ctx.cfg, "local-asr", python)
        proc = subprocess.run(
            cmd,
            cwd=str(runner_dir),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=env,
            timeout=3600,
        )
        if proc.returncode != 0:
            raise SubhueError(
                "HAAS_JA_FAILED",
                f"haas-ja ONNX runner exited with code {proc.returncode}",
                exit_code=EXIT_DEPENDENCY,
                details={"stderr": (proc.stderr or "")[-2000:]},
            )
        text = (proc.stdout or "").strip()
        duration_ms = int(ctx.media.get("duration_ms") or 0)
        segments = (
            [
                ProviderSegment(
                    start_ms=0,
                    end_ms=max(1, duration_ms),
                    text=text,
                    language="ja",
                    kind="speech",
                )
            ]
            if text
            else []
        )
        output = ProviderOutput(
            provider="haas-ja",
            model=model_dir.name,
            modality="audio",
            primary_language="ja",
            segments=segments,
            capabilities=self.capabilities,
            report={
                "segments": len(segments),
                "mode": mode,
                "keyterms_applied": len(keyterms),
            },
        )
        return diarize_provider_output(ctx, audio, output)
