from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import typer

from ..core.config import load_config, resolve_align_mode
from ..core.workspace import read_json
from ..providers.base import ProviderContext
from ..providers.host_agent import (
    assemble_host_agent,
    ingest_host_agent_chunk,
    ingest_local_fallback_chunk,
    plan_path,
    prepare_host_agent,
)
from ..schema.response import SubhueError
from .common import guarded, project_dir, workspace_required
from .ir_builders import (
    build_ir_from_output,
    ensure_media,
    resolve_center_channel,
    resolve_vocal_sep_engine,
)

ResolveProfileFn = Callable[..., tuple[str, dict[str, Any], list[dict[str, str]]]]


def _plan_profile_name(workspace_dir: Path, requested: str | None) -> str:
    if requested:
        return requested
    p_path = plan_path(workspace_dir)
    if p_path.is_file():
        try:
            saved = read_json(p_path).get("profile")
            if saved:
                return str(saved)
        except Exception:
            pass
    return "live_concert_agent"


def make_transcribe_subcommands(
    sub: typer.Typer,
    resolve_profile_cfg: ResolveProfileFn,
) -> None:
    def _impl_prepare(
        video: str | None,
        work_dir: str | None,
        provider: str = "host_agent",
        profile_arg: str = "live_concert_agent",
        modality: str | None = None,
        chunk_minutes: int | None = None,
        max_chunk_mb: float | None = None,
        fps: float | None = None,
        language: str | None = None,
        center_channel: bool | None = None,
        vocal_sep: bool | None = None,
        vocal_sep_engine: str | None = None,
        vocal_sep_model: str | None = None,
    ) -> dict[str, Any]:
        if provider != "host_agent":
            raise SubhueError(
                "UNSUPPORTED_PREPARE_PROVIDER",
                f"transcribe prepare currently supports host_agent, got {provider!r}",
            )
        ws = workspace_required(video, work_dir)
        cfg = load_config(project_dir())
        media = ensure_media(ws, cfg)
        profile_name, profile, _skipped = resolve_profile_cfg(cfg, profile_arg, provider, None)
        use_center = resolve_center_channel(media, profile, center_channel)
        sep_engine = resolve_vocal_sep_engine(cfg, profile, vocal_sep_engine)
        sep_model = vocal_sep_model or profile.get("vocal_sep_model") or cfg.get("defaults", {}).get("vocal_sep_model")
        ctx = ProviderContext(
            cfg=cfg,
            profile=profile,
            workspace_dir=ws.run_dir,
            media_path=Path(ws.manifest["video"]["path"]),
            media=media,
            profile_name=profile_name,
            project_dir=ws.project_dir,
            extra={"language": language, "center_channel": use_center},
        )
        res = prepare_host_agent(
            ctx,
            modality=modality,
            chunk_minutes=chunk_minutes,
            max_chunk_mb=max_chunk_mb,
            fps=fps,
            vocal_sep=vocal_sep,
            vocal_sep_engine=sep_engine,
            vocal_sep_model=str(sep_model) if sep_model else None,
        )
        return {"ok": True, "workspace": str(ws.run_dir), "profile": profile_name, **res}

    def _impl_ingest(
        video: str | None,
        work_dir: str | None,
        chunk: int,
        input_file: str | None = None,
        local_fallback: bool = False,
        fallback_provider: str | None = None,
        profile_arg: str | None = None,
        language: str | None = None,
    ) -> dict[str, Any]:
        ws = workspace_required(video, work_dir)
        cfg = load_config(project_dir())
        media = ensure_media(ws, cfg)
        chosen_profile = _plan_profile_name(ws.run_dir, profile_arg)
        profile_name, profile, _skipped = resolve_profile_cfg(cfg, chosen_profile, "host_agent", None)
        ctx = ProviderContext(
            cfg=cfg,
            profile=profile,
            workspace_dir=ws.run_dir,
            media_path=Path(ws.manifest["video"]["path"]),
            media=media,
            profile_name=profile_name,
            project_dir=ws.project_dir,
            extra={"language": language},
        )
        if local_fallback:
            res = ingest_local_fallback_chunk(ctx, chunk_index=chunk, fallback_provider=fallback_provider)
        else:
            if not input_file:
                raise SubhueError("INPUT_REQUIRED", "--input is required unless --local-fallback is set")
            res = ingest_host_agent_chunk(ctx, chunk_index=chunk, input_path=input_file)
        return {"ok": True, "workspace": str(ws.run_dir), **res}

    def _impl_assemble(
        video: str | None,
        work_dir: str | None,
        allow_partial: bool = False,
        profile_arg: str | None = None,
    ) -> dict[str, Any]:
        ws = workspace_required(video, work_dir)
        cfg = load_config(project_dir())
        media = ensure_media(ws, cfg)
        chosen_profile = _plan_profile_name(ws.run_dir, profile_arg)
        profile_name, profile, _skipped = resolve_profile_cfg(cfg, chosen_profile, "host_agent", None)
        p_path = plan_path(ws.run_dir)
        saved_plan = read_json(p_path) if p_path.is_file() else {}
        used_vocal_sep = (
            bool(saved_plan.get("vocal_sep")) if "vocal_sep" in saved_plan else bool(profile.get("vocal_sep"))
        )
        sep_engine = resolve_vocal_sep_engine(cfg, profile, None) if used_vocal_sep else None
        sep_model = (
            (profile.get("vocal_sep_model") or cfg.get("defaults", {}).get("vocal_sep_model"))
            if used_vocal_sep
            else None
        )
        ctx = ProviderContext(
            cfg=cfg,
            profile=profile,
            workspace_dir=ws.run_dir,
            media_path=Path(ws.manifest["video"]["path"]),
            media=media,
            profile_name=profile_name,
            project_dir=ws.project_dir,
        )
        output = assemble_host_agent(ctx, allow_partial=allow_partial)
        with ws.lock():
            ws.load_manifest()
            ir = build_ir_from_output(ws, media, output)
            ws.write_stage("01_raw", ir)
            ws.manifest["profile"] = profile_name
            ws.manifest["provider"] = output.provider
            ws.manifest["align_mode"] = resolve_align_mode(profile, output.provider)
            if used_vocal_sep and sep_engine:
                ws.manifest["vocal_sep_engine"] = sep_engine
                if sep_model:
                    ws.manifest["vocal_sep_model"] = str(sep_model)
                else:
                    ws.manifest.pop("vocal_sep_model", None)
            else:
                ws.manifest.pop("vocal_sep_engine", None)
                ws.manifest.pop("vocal_sep_model", None)
            ws.manifest["transcribe_report"] = output.report
            ws.save_manifest()
        align_hint = "subhue align --aligner ctc" if profile.get("aligner") == "ctc" else "subhue align"
        return {
            "ok": True,
            "workspace": str(ws.run_dir),
            "stage": "01_raw",
            "profile": profile_name,
            "provider": output.provider,
            "model": output.model,
            "vocal_sep_engine": sep_engine,
            "segments": len(ir.segments),
            "speakers": list(ir.speakers),
            "report": output.report,
            "next": f"if you need sentence splitting or reference reconcile, run `subhue resegment` / `subhue reconcile --ref <file> --propose` before `subhue refine-timing`, or `{align_hint}`",
        }

    @sub.command("prepare")
    def _prepare_cmd(
        video: str | None = typer.Option(None, "--for"),
        work_dir: str | None = typer.Option(None, "-w"),
        provider: str = typer.Option("host_agent", "--provider"),
        profile: str = typer.Option("live_concert_agent", "--profile"),
        modality: str | None = typer.Option(None, "--modality", help="video | audio | audio+keyframes"),
        chunk_minutes: int | None = typer.Option(None, "--chunk-minutes"),
        max_chunk_mb: float | None = typer.Option(None, "--max-chunk-mb"),
        fps: float | None = typer.Option(None, "--fps"),
        language: str | None = typer.Option(None, "--language"),
        center_channel: bool | None = typer.Option(None, "--center-channel/--no-center-channel"),
        vocal_sep: bool | None = typer.Option(
            None,
            "--vocal-sep/--no-vocal-sep",
            help="reuse cached vocals stem (default) or run vocal separation before encoding chunks",
        ),
        vocal_sep_engine: str | None = typer.Option(None, "--vocal-sep-engine", help="demucs | audio-separator"),
        vocal_sep_model: str | None = typer.Option(
            None, "--vocal-sep-model", help="model filename for audio-separator"
        ),
    ) -> None:
        return guarded(_impl_prepare)(
            video,
            work_dir,
            provider,
            profile,
            modality,
            chunk_minutes,
            max_chunk_mb,
            fps,
            language,
            center_channel,
            vocal_sep,
            vocal_sep_engine,
            vocal_sep_model,
        )

    @sub.command("ingest")
    def _ingest_cmd(
        video: str | None = typer.Option(None, "--for"),
        work_dir: str | None = typer.Option(None, "-w"),
        chunk: int = typer.Option(..., "--chunk"),
        input_file: str | None = typer.Option(None, "--input"),
        local_fallback: bool = typer.Option(False, "--local-fallback"),
        fallback_provider: str | None = typer.Option(None, "--fallback-provider", help="faster-whisper | qwen3-asr"),
        profile: str | None = typer.Option(None, "--profile"),
        language: str | None = typer.Option(None, "--language"),
    ) -> None:
        return guarded(_impl_ingest)(
            video, work_dir, chunk, input_file, local_fallback, fallback_provider, profile, language
        )

    @sub.command("assemble")
    def _assemble_cmd(
        video: str | None = typer.Option(None, "--for"),
        work_dir: str | None = typer.Option(None, "-w"),
        allow_partial: bool = typer.Option(False, "--allow-partial"),
        profile: str | None = typer.Option(None, "--profile"),
    ) -> None:
        return guarded(_impl_assemble)(video, work_dir, allow_partial, profile)
