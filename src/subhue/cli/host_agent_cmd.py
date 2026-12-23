from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import typer

from ..core.config import load_config, resolve_align_mode
from ..providers.base import ProviderContext
from ..providers.host_agent import (
    assemble_host_agent,
    ingest_host_agent_chunk,
    ingest_local_fallback_chunk,
    prepare_host_agent,
)
from ..schema.response import SubhueError
from .common import guarded, project_dir, workspace_required
from .ir_builders import build_ir_from_output, ensure_media, resolve_center_channel

ResolveProfileFn = Callable[..., tuple[str, dict[str, Any], list[dict[str, str]]]]


def make_transcribe_subcommands(
    sub: typer.Typer,
    resolve_profile_cfg: ResolveProfileFn,
) -> None:
    def _impl_prepare(
        video: str | None,
        work_dir: str | None,
        provider: str = "host_agent",
        modality: str | None = None,
        chunk_minutes: int | None = None,
        max_chunk_mb: float | None = None,
        fps: float = 1.0,
        language: str | None = None,
        center_channel: bool | None = None,
    ) -> dict[str, Any]:
        if provider != "host_agent":
            raise SubhueError(
                "UNSUPPORTED_PREPARE_PROVIDER",
                f"transcribe prepare currently supports host_agent, got {provider!r}",
            )
        ws = workspace_required(video, work_dir)
        cfg = load_config(project_dir())
        media = ensure_media(ws, cfg)
        profile_name, profile, _skipped = resolve_profile_cfg(cfg, "live_concert_agent", provider, None)
        use_center = resolve_center_channel(media, profile, center_channel)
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
        )
        return {"ok": True, "workspace": str(ws.run_dir), **res}

    def _impl_ingest(
        video: str | None,
        work_dir: str | None,
        chunk: int,
        input_file: str | None = None,
        local_fallback: bool = False,
        language: str | None = None,
    ) -> dict[str, Any]:
        ws = workspace_required(video, work_dir)
        cfg = load_config(project_dir())
        media = ensure_media(ws, cfg)
        profile_name, profile, _skipped = resolve_profile_cfg(cfg, "live_concert_agent", "host_agent", None)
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
            res = ingest_local_fallback_chunk(ctx, chunk_index=chunk)
        else:
            if not input_file:
                raise SubhueError("INPUT_REQUIRED", "--input is required unless --local-fallback is set")
            res = ingest_host_agent_chunk(ctx, chunk_index=chunk, input_path=input_file)
        return {"ok": True, "workspace": str(ws.run_dir), **res}

    def _impl_assemble(
        video: str | None,
        work_dir: str | None,
        allow_partial: bool = False,
    ) -> dict[str, Any]:
        ws = workspace_required(video, work_dir)
        cfg = load_config(project_dir())
        media = ensure_media(ws, cfg)
        profile_name, profile, _skipped = resolve_profile_cfg(cfg, "live_concert_agent", "host_agent", None)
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
            ws.manifest["transcribe_report"] = output.report
            ws.save_manifest()
        return {
            "ok": True,
            "workspace": str(ws.run_dir),
            "stage": "01_raw",
            "provider": output.provider,
            "model": output.model,
            "segments": len(ir.segments),
            "speakers": list(ir.speakers),
            "report": output.report,
            "next": "optionally run `subhue reconcile --ref <lyrics> --propose` or `subhue align`",
        }

    @sub.command("prepare")
    def _prepare_cmd(
        video: str | None = typer.Option(None, "--for"),
        work_dir: str | None = typer.Option(None, "-w"),
        provider: str = typer.Option("host_agent", "--provider"),
        modality: str | None = typer.Option(None, "--modality", help="video | audio | audio+keyframes"),
        chunk_minutes: int | None = typer.Option(None, "--chunk-minutes"),
        max_chunk_mb: float | None = typer.Option(None, "--max-chunk-mb"),
        fps: float = typer.Option(1.0, "--fps"),
        language: str | None = typer.Option(None, "--language"),
        center_channel: bool | None = typer.Option(None, "--center-channel/--no-center-channel"),
    ) -> None:
        return guarded(_impl_prepare)(
            video, work_dir, provider, modality, chunk_minutes, max_chunk_mb, fps, language, center_channel
        )

    @sub.command("ingest")
    def _ingest_cmd(
        video: str | None = typer.Option(None, "--for"),
        work_dir: str | None = typer.Option(None, "-w"),
        chunk: int = typer.Option(..., "--chunk"),
        input_file: str | None = typer.Option(None, "--input"),
        local_fallback: bool = typer.Option(False, "--local-fallback"),
        language: str | None = typer.Option(None, "--language"),
    ) -> None:
        return guarded(_impl_ingest)(video, work_dir, chunk, input_file, local_fallback, language)

    @sub.command("assemble")
    def _assemble_cmd(
        video: str | None = typer.Option(None, "--for"),
        work_dir: str | None = typer.Option(None, "-w"),
        allow_partial: bool = typer.Option(False, "--allow-partial"),
    ) -> None:
        return guarded(_impl_assemble)(video, work_dir, allow_partial)
