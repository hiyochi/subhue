from __future__ import annotations

import shutil
import sys
from pathlib import Path

import typer

from ..core.config import get_secret, load_config
from ..core.env_manager import (
    env_status,
    install_env,
    install_portable_ffmpeg,
    models_status,
    pull_model,
    remove_env,
)
from ..media.ffmpeg import check_capabilities
from ..schema.response import EXIT_DEPENDENCY, SubhueError
from .common import guarded, project_dir, start_background

env_app = typer.Typer(add_completion=False, no_args_is_help=True)
models_app = typer.Typer(add_completion=False, no_args_is_help=True)


def _impl_doctor() -> dict:
    cfg = load_config(project_dir())
    caps = check_capabilities(cfg)
    envs = env_status(cfg)
    models = models_status(cfg)
    project = project_dir()
    fonts_dir = Path(cfg["defaults"].get("fonts_dir") or "./fonts")
    if not fonts_dir.is_absolute():
        fonts_dir = project / fonts_dir
    unique_dirs = list(dict.fromkeys([str(fonts_dir), str(project / "fonts")]))
    font_files_set: set[str] = set()
    for base_str in unique_dirs:
        base = Path(base_str)
        if base.is_dir():
            for p in base.rglob("*"):
                if p.suffix.lower() in {".ttf", ".otf", ".ttc", ".otc"}:
                    font_files_set.add(str(p.resolve()))
    secrets = {
        "GEMINI_API_KEY": bool(get_secret("GEMINI_API_KEY", project)),
        "DEEPGRAM_API_KEY": bool(get_secret("DEEPGRAM_API_KEY", project)),
        "ASSEMBLYAI_API_KEY": bool(get_secret("ASSEMBLYAI_API_KEY", project)),
        "MOSS_API_KEY": bool(get_secret("MOSS_API_KEY", project)),
    }
    return {
        "ok": caps["ok"],
        "ffmpeg": caps,
        "gpu": envs["gpu"],
        "envs": envs,
        "models": models,
        "fonts": {"project_dirs": unique_dirs, "count": len(font_files_set)},
        "api_keys_present": secrets,
        "policies": cfg["policies"],
        "defaults": cfg["defaults"],
    }


def _cmd_doctor() -> None:
    return guarded(_impl_doctor)()


def _impl_env_status() -> dict:
    cfg = load_config(project_dir())
    return {"ok": True, **env_status(cfg)}


def _impl_env_install(extra: str, cuda: str = "auto", async_: bool = False) -> dict:
    if async_:
        return start_background(["env", "install", extra, "--cuda", cuda], description=f"env install {extra}")
    cfg = load_config(project_dir())
    if extra == "ffmpeg":
        result = install_portable_ffmpeg(cfg)
        return {"ok": True, **result}
    result = install_env(cfg, extra, cuda=cuda)
    return {"ok": True, **result}


def _impl_env_remove(extra: str) -> dict:
    cfg = load_config(project_dir())
    return {"ok": True, **remove_env(cfg, extra)}


def _impl_models_status() -> dict:
    cfg = load_config(project_dir())
    return {"ok": True, **models_status(cfg)}


def _impl_models_pull(name: str, async_: bool = False) -> dict:
    if async_:
        return start_background(["models", "pull", name], description=f"models pull {name}")
    cfg = load_config(project_dir())
    return {"ok": True, **pull_model(cfg, name)}


def detect_skill_targets(home: Path | None = None, project: Path | None = None) -> list[dict]:
    base_home = home or Path.home()
    base_proj = project or project_dir()
    specs = [
        ("agents", "global", base_home / ".agents", base_home / ".agents" / "skills"),
        ("claude", "global", base_home / ".claude", base_home / ".claude" / "skills"),
        ("codex", "global", base_home / ".codex", base_home / ".codex" / "skills"),
        ("cursor", "global", base_home / ".cursor", base_home / ".cursor" / "skills"),
        ("commandcode", "global", base_home / ".commandcode", base_home / ".commandcode" / "skills"),
        ("gemini", "global", base_home / ".gemini" / "config", base_home / ".gemini" / "config" / "skills"),
        ("agents_project", "project", base_proj / ".agents", base_proj / ".agents" / "skills"),
        ("claude_project", "project", base_proj / ".claude", base_proj / ".claude" / "skills"),
    ]
    candidates: list[dict] = []
    for cid, scope, root, skills_dir in specs:
        dest = skills_dir / "subhue"
        candidates.append(
            {
                "id": cid,
                "scope": scope,
                "dest": str(dest),
                "default": cid == "agents",
                "root_exists": root.is_dir(),
                "parent_exists": skills_dir.is_dir(),
                "already_installed": (dest / "SKILL.md").is_file(),
            }
        )
    return candidates


def _impl_install_skill(dest: str | None = None, detect: bool = False) -> dict:
    here = Path(__file__).resolve()
    candidates = [
        here.parents[3] / "skill",
        here.parents[2] / "skill",
        here.parent / "skill",
        Path(sys.prefix) / "share" / "subhue" / "skill",
        Path(sys.executable).resolve().parent.parent / "share" / "subhue" / "skill",
    ]
    source = next((p for p in candidates if p.is_dir()), None)
    if source is None:
        raise SubhueError(
            "SKILL_NOT_FOUND",
            "skill directory not found in this installation",
            exit_code=EXIT_DEPENDENCY,
        )
    if detect:
        targets = detect_skill_targets()
        detected = [t for t in targets if t["root_exists"] or t["parent_exists"] or t["already_installed"]]
        return {
            "ok": True,
            "detect_only": True,
            "source": str(source),
            "default_dest": str(Path.home() / ".agents" / "skills" / "subhue"),
            "detected": detected,
            "candidates": targets,
        }
    target = Path(dest).expanduser() if dest else Path.home() / ".agents" / "skills" / "subhue"
    target.mkdir(parents=True, exist_ok=True)
    shutil.copytree(source, target, dirs_exist_ok=True)
    files = [str(p.relative_to(target)) for p in target.rglob("*") if p.is_file()]
    return {"ok": True, "source": str(source), "dest": str(target), "files": files}


@env_app.command("status")
def env_status_cmd() -> None:
    return guarded(_impl_env_status)()


@env_app.command("install")
def env_install_cmd(
    extra: str = typer.Argument(..., help="align-qwen | align-ctc | local-asr | vocal-sep | ffmpeg"),
    cuda: str = typer.Option("auto", "--cuda", help="auto | cpu | cu124 | cu126 | cu130 | 12.4"),
    async_: bool = typer.Option(False, "--async", help="run in background"),
) -> None:
    return guarded(_impl_env_install)(extra, cuda, async_)


@env_app.command("remove")
def env_remove_cmd(extra: str = typer.Argument(...)) -> None:
    return guarded(_impl_env_remove)(extra)


@models_app.command("status")
def models_status_cmd() -> None:
    return guarded(_impl_models_status)()


@models_app.command("pull")
def models_pull_cmd(
    name: str = typer.Argument(...),
    async_: bool = typer.Option(False, "--async"),
) -> None:
    return guarded(_impl_models_pull)(name, async_)


def doctor_cmd() -> None:
    return guarded(_impl_doctor)()


def install_skill_cmd(
    dest: str | None = typer.Option(None, "--dest"),
    detect: bool = typer.Option(False, "--detect", help="list detected host skill directories without copying"),
) -> None:
    return guarded(_impl_install_skill)(dest, detect)


def register(app: typer.Typer) -> None:
    app.command("doctor")(doctor_cmd)
    app.command("install-skill")(install_skill_cmd)
    app.add_typer(env_app, name="env")
    app.add_typer(models_app, name="models")
