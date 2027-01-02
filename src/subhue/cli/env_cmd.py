from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import typer

from .. import __version__
from ..core.config import build_cloud_asr_recommendations, get_secret, load_config
from ..core.env_manager import (
    env_status,
    install_env,
    install_portable_ffmpeg,
    models_status,
    probe_runtime_cuda,
    pull_model,
    remove_env,
)
from ..media.ffmpeg import check_capabilities
from ..schema.response import EXIT_DEPENDENCY, EXIT_USAGE, SubhueError
from .common import guarded, project_dir, start_background

SKILL_MANIFEST_NAME = ".subhue-skill-manifest.json"
SKILL_MANIFEST_SCHEMA_VERSION = 1
_FRONTMATTER_RE = re.compile(r"\A---\s*\r?\n(.*?)\r?\n---(?:\r?\n|\Z)", re.DOTALL)
_NAME_FIELD_RE = re.compile(r"^name:\s*['\"]?subhue['\"]?\s*$", re.MULTILINE)

env_app = typer.Typer(add_completion=False, no_args_is_help=True)
models_app = typer.Typer(add_completion=False, no_args_is_help=True)


def _probe_worker_python(python_path: str | None) -> dict:
    if not python_path:
        return {"exec_ok": False, "reason": "not_installed"}
    creationflags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    try:
        proc = subprocess.run(
            [python_path, "-c", "import sys; print(sys.executable)"],
            capture_output=True,
            timeout=5,
            creationflags=creationflags,
        )
        ok = proc.returncode == 0
        out = {
            "exec_ok": ok,
            "returncode": proc.returncode,
        }
        if not ok:
            out["stderr"] = proc.stderr.decode("utf-8", errors="replace")[-400:].strip()
        return out
    except Exception as exc:
        return {"exec_ok": False, "error": f"{type(exc).__name__}: {exc}"}


def _impl_doctor(probe_cuda: bool = False, brief: bool = False) -> dict:
    from ..export.fonts import build_font_index, find_font, font_cmap, font_search_dirs

    cfg = load_config(project_dir())
    caps = check_capabilities(cfg)
    envs = env_status(cfg)
    for group_info in envs.get("groups", {}).values():
        if group_info.get("installed"):
            group_info["probe"] = _probe_worker_python(group_info.get("python"))
            if probe_cuda:
                group_info["cuda_probe"] = probe_runtime_cuda(group_info.get("python"))
    models = models_status(cfg)
    project = project_dir()
    fonts_dir = Path(cfg["defaults"].get("fonts_dir") or "./fonts")
    if not fonts_dir.is_absolute():
        fonts_dir = project / fonts_dir
    unique_dirs = list(dict.fromkeys([str(fonts_dir), str(project / "fonts")]))
    project_roots = [Path(d).resolve() for d in unique_dirs]
    font_files_set: set[str] = set()
    for base_str in unique_dirs:
        base = Path(base_str)
        if base.is_dir():
            for p in base.rglob("*"):
                if p.suffix.lower() in {".ttf", ".otf", ".ttc", ".otc"}:
                    font_files_set.add(str(p.resolve()))
    search_dirs = font_search_dirs(cfg, project)
    font_index = build_font_index(search_dirs)
    resolved_defaults: dict[str, dict | None] = {}
    for family in ("Source Han Sans CN", "Source Han Sans JP", "Noto Sans CJK SC"):
        found = find_font(family, search_dirs, index=font_index)
        if not found:
            resolved_defaults[family] = None
            continue
        font_path = Path(str(found["path"]))
        try:
            resolved_path = font_path.resolve()
        except OSError:
            resolved_path = font_path
        source = "project" if any(resolved_path.is_relative_to(r) for r in project_roots) else "system"
        try:
            has_music_note = 0x266A in font_cmap(font_path, int(found.get("font_number", 0)))
        except Exception:
            has_music_note = False
        resolved_defaults[family] = {
            "path": str(font_path),
            "source": source,
            "has_music_note": has_music_note,
        }
    music_note_ready = any(info and info.get("has_music_note") for info in resolved_defaults.values())
    secrets = {
        "GEMINI_API_KEY": bool(get_secret("GEMINI_API_KEY", project)),
        "DEEPGRAM_API_KEY": bool(get_secret("DEEPGRAM_API_KEY", project)),
        "ASSEMBLYAI_API_KEY": bool(get_secret("ASSEMBLYAI_API_KEY", project)),
        "MOSS_API_KEY": bool(get_secret("MOSS_API_KEY", project)),
    }
    skill_status = _skill_status()
    result = {
        "ok": caps["ok"],
        "version": __version__,
        "ffmpeg": caps,
        "gpu": envs["gpu"],
        "envs": envs,
        "models": models,
        "fonts": {
            "project_dirs": unique_dirs,
            "count": len(font_files_set),
            "search_dirs": [str(d) for d in search_dirs],
            "resolved_defaults": resolved_defaults,
            "music_note_ready": music_note_ready,
        },
        "skill": skill_status,
        "api_keys_present": secrets,
        "recommendations": build_cloud_asr_recommendations(cfg, project_dir=project),
        "policies": cfg["policies"],
        "defaults": cfg["defaults"],
    }
    if brief:
        installed_envs = [k for k, v in (envs.get("groups") or {}).items() if v.get("installed")]
        cached_models = [k for k, v in (models.get("models") or {}).items() if v.get("cached")]
        gpu = envs.get("gpu") or {}
        return {
            "ok": caps["ok"],
            "brief": True,
            "version": __version__,
            "ffmpeg_ok": caps["ok"],
            "ffmpeg_filters": caps.get("filters"),
            "gpu": gpu.get("name") or gpu.get("kind") or "cpu",
            "installed_envs": installed_envs,
            "cached_models": cached_models,
            "music_note_ready": music_note_ready,
            "skill_installed": skill_status["installed"],
            "skill_all_up_to_date": skill_status["all_up_to_date"],
            "skill_copies": len(skill_status["copies"]),
            "api_keys_set": [k for k, v in secrets.items() if v],
            "allow_cloud_upload": bool(cfg["policies"].get("allow_cloud_upload", True)),
        }
    return result


def _cmd_doctor() -> None:
    return guarded(_impl_doctor)()


def _impl_env_status(probe_cuda: bool = False) -> dict:
    cfg = load_config(project_dir())
    status = env_status(cfg)
    if probe_cuda:
        for group_info in status.get("groups", {}).values():
            if group_info.get("installed"):
                group_info["cuda_probe"] = probe_runtime_cuda(group_info.get("python"))
    return {"ok": True, **status}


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
        ("gemini_cli", "global", base_home / ".gemini", base_home / ".gemini" / "skills"),
        ("copilot", "global", base_home / ".copilot", base_home / ".copilot" / "skills"),
        ("opencode", "global", base_home / ".config" / "opencode", base_home / ".config" / "opencode" / "skills"),
        ("windsurf", "global", base_home / ".codeium" / "windsurf", base_home / ".codeium" / "windsurf" / "skills"),
        ("cline", "global", base_home / ".cline", base_home / ".cline" / "skills"),
        ("roo", "global", base_home / ".roo", base_home / ".roo" / "skills"),
        ("kilocode", "global", base_home / ".kilocode", base_home / ".kilocode" / "skills"),
        ("kiro", "global", base_home / ".kiro", base_home / ".kiro" / "skills"),
        ("continue", "global", base_home / ".continue", base_home / ".continue" / "skills"),
        ("factory", "global", base_home / ".factory", base_home / ".factory" / "skills"),
        ("openclaw", "global", base_home / ".openclaw", base_home / ".openclaw" / "skills"),
        ("workbuddy", "global", base_home / ".workbuddy", base_home / ".workbuddy" / "skills"),
        ("codebuddy", "global", base_home / ".codebuddy", base_home / ".codebuddy" / "skills"),
        ("qoder", "global", base_home / ".qoder", base_home / ".qoder" / "skills"),
        ("trae", "global", base_home / ".trae", base_home / ".trae" / "skills"),
        ("qwen", "global", base_home / ".qwen", base_home / ".qwen" / "skills"),
        ("agents_project", "project", base_proj / ".agents", base_proj / ".agents" / "skills"),
        ("claude_project", "project", base_proj / ".claude", base_proj / ".claude" / "skills"),
        ("github_project", "project", base_proj / ".github" / "skills", base_proj / ".github" / "skills"),
        ("opencode_project", "project", base_proj / ".opencode", base_proj / ".opencode" / "skills"),
        ("windsurf_project", "project", base_proj / ".windsurf", base_proj / ".windsurf" / "skills"),
        ("kiro_project", "project", base_proj / ".kiro", base_proj / ".kiro" / "skills"),
        ("factory_project", "project", base_proj / ".factory", base_proj / ".factory" / "skills"),
        ("workbuddy_project", "project", base_proj / ".workbuddy", base_proj / ".workbuddy" / "skills"),
        ("codebuddy_project", "project", base_proj / ".codebuddy", base_proj / ".codebuddy" / "skills"),
        ("qoder_project", "project", base_proj / ".qoder", base_proj / ".qoder" / "skills"),
        ("trae_project", "project", base_proj / ".trae", base_proj / ".trae" / "skills"),
        ("qwen_project", "project", base_proj / ".qwen", base_proj / ".qwen" / "skills"),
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


def _skill_registry_path(home: Path | None = None) -> Path:
    return (home or Path.home()) / ".local" / "share" / "subhue" / "installed_skills.json"


def _read_skill_registry(home: Path | None = None) -> list[str]:
    path = _skill_registry_path(home)
    if not path.is_file():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []
    if not isinstance(data, list):
        return []
    return [str(item) for item in data if isinstance(item, str) and item.strip()]


def _norm_path_key(path: Path) -> str:
    return os.path.normcase(str(path.resolve()))


def _record_installed_skill(dest: Path, home: Path | None = None) -> None:
    path = _skill_registry_path(home)
    entries = _read_skill_registry(home)
    dest_resolved = str(dest.resolve())
    seen: set[str] = set()
    updated: list[str] = []
    for raw in [*entries, dest_resolved]:
        key = _norm_path_key(Path(raw).expanduser())
        if key not in seen:
            seen.add(key)
            updated.append(str(Path(raw).expanduser().resolve()))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(updated, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _resolve_skill_source() -> Path:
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
    return source


def _is_subhue_skill_dir(target: Path) -> bool:
    skill_md = target / "SKILL.md"
    if not skill_md.is_file():
        return False
    try:
        head = skill_md.read_text(encoding="utf-8", errors="ignore")[:2048]
    except OSError:
        return False
    match = _FRONTMATTER_RE.match(head)
    if not match:
        return False
    return bool(_NAME_FIELD_RE.search(match.group(1)))


def _list_skill_files(root: Path) -> list[str]:
    files: list[str] = []
    for p in root.rglob("*"):
        if p.is_file() and p.name != SKILL_MANIFEST_NAME:
            files.append(p.relative_to(root).as_posix())
    return sorted(files)


def _read_skill_manifest(target: Path) -> dict | None:
    manifest_path = target / SKILL_MANIFEST_NAME
    if not manifest_path.is_file():
        return None
    try:
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(data, dict) or data.get("name") != "subhue":
        return None
    raw_files = data.get("files")
    if not isinstance(raw_files, list) or not all(isinstance(f, str) for f in raw_files):
        return None
    return data


def _write_skill_manifest(target: Path, version: str, files: list[str]) -> None:
    payload = {
        "schema_version": SKILL_MANIFEST_SCHEMA_VERSION,
        "name": "subhue",
        "version": version,
        "files": sorted(files),
    }
    (target / SKILL_MANIFEST_NAME).write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def _plan_skill_sync(source: Path, target: Path) -> dict:
    source_files = _list_skill_files(source)
    source_set = set(source_files)
    manifest = _read_skill_manifest(target)
    added: list[str] = []
    updated: list[str] = []
    unchanged_count = 0
    for rel in source_files:
        src_file = source / rel
        dst_file = target / rel
        if not dst_file.is_file():
            added.append(rel)
        elif src_file.read_bytes() != dst_file.read_bytes():
            updated.append(rel)
        else:
            unchanged_count += 1
    removed: list[str] = []
    if manifest is not None and target.is_dir():
        target_root = target.resolve()
        for rel in sorted(set(manifest["files"]) - source_set):
            candidate = target / rel
            try:
                resolved = candidate.resolve()
            except OSError:
                continue
            if resolved.is_relative_to(target_root) and resolved != target_root and candidate.is_file():
                removed.append(rel)
    return {
        "source_files": source_files,
        "previous_version": manifest.get("version") if manifest else None,
        "legacy_install": manifest is None and target.is_dir(),
        "added": added,
        "updated": updated,
        "removed": removed,
        "unchanged_count": unchanged_count,
    }


def _apply_skill_sync(source: Path, target: Path, plan: dict, version: str) -> None:
    target.mkdir(parents=True, exist_ok=True)
    for rel in plan["source_files"]:
        src_file = source / rel
        dst_file = target / rel
        dst_file.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src_file, dst_file)
    target_root = target.resolve()
    for rel in plan["removed"]:
        candidate = target / rel
        resolved = candidate.resolve()
        if not (resolved.is_relative_to(target_root) and resolved != target_root):
            continue
        if candidate.is_file():
            candidate.unlink()
        parent = candidate.parent
        while parent != target and parent.resolve().is_relative_to(target_root):
            try:
                parent.rmdir()
            except OSError:
                break
            parent = parent.parent
    _write_skill_manifest(target, version, plan["source_files"])
    _record_installed_skill(target)


def _discover_installed_skills() -> list[Path]:
    raw_candidates = [
        *[t["dest"] for t in detect_skill_targets() if t["already_installed"]],
        *_read_skill_registry(),
    ]
    seen: set[str] = set()
    discovered: list[Path] = []
    for raw in raw_candidates:
        path = Path(raw).expanduser()
        if not path.is_dir():
            continue
        key = _norm_path_key(path)
        if key in seen:
            continue
        seen.add(key)
        if _is_subhue_skill_dir(path):
            discovered.append(path)
    return discovered


def _skill_status() -> dict:
    installed_paths = _discover_installed_skills()
    try:
        source: Path | None = _resolve_skill_source()
    except SubhueError:
        source = None
    copies: list[dict] = []
    for path in installed_paths:
        manifest = _read_skill_manifest(path)
        ver = manifest.get("version") if manifest else None
        version_bumped = ver != __version__
        content_changed = False
        if source is not None:
            try:
                is_same_dir = path.resolve() == source.resolve()
            except OSError:
                is_same_dir = False
            if not is_same_dir:
                plan = _plan_skill_sync(source, path)
                content_changed = bool(plan["added"] or plan["updated"] or plan["removed"])
        copies.append(
            {
                "dest": str(path),
                "version": ver,
                "content_changed": content_changed,
                "version_bumped": version_bumped,
                "up_to_date": (not version_bumped) and (not content_changed),
                "legacy_install": manifest is None,
            }
        )
    return {
        "installed": bool(copies),
        "cli_version": __version__,
        "default_dest": str(Path.home() / ".agents" / "skills" / "subhue"),
        "copies": copies,
        "all_up_to_date": all(c["up_to_date"] for c in copies) if copies else False,
    }


def _parse_host_ids(host: str) -> list[str]:
    items: list[str] = []
    seen: set[str] = set()
    for raw in host.split(","):
        hid = raw.strip()
        if not hid:
            continue
        key = hid.lower()
        if key not in seen:
            seen.add(key)
            items.append(hid)
    if not items:
        raise SubhueError(
            "INVALID_OPTIONS",
            "--host must contain at least one host id",
            exit_code=EXIT_USAGE,
        )
    return items


def _resolve_host_dest(host: str) -> Path:
    targets = detect_skill_targets()
    wanted = host.strip().lower()
    for target in targets:
        if target["id"].lower() == wanted:
            return Path(target["dest"])
    available = [t["id"] for t in targets]
    raise SubhueError(
        "UNKNOWN_SKILL_HOST",
        f"unknown skill host: {host!r}",
        exit_code=EXIT_USAGE,
        hint=f"available hosts: {', '.join(available)}",
        details={"available_hosts": available},
    )


def _impl_install_skill(
    dest: str | None = None,
    detect: bool = False,
    update: bool = False,
    dry_run: bool = False,
    short: bool = False,
    host: str | None = None,
    all_candidates: bool = False,
) -> dict:
    if detect and update:
        raise SubhueError(
            "INVALID_OPTIONS",
            "--detect and --update cannot be used together",
            exit_code=EXIT_USAGE,
        )
    if dest and host:
        raise SubhueError(
            "INVALID_OPTIONS",
            "--dest and --host cannot be used together",
            exit_code=EXIT_USAGE,
        )
    if dry_run and not update:
        raise SubhueError(
            "INVALID_OPTIONS",
            "--dry-run is only supported with --update",
            exit_code=EXIT_USAGE,
        )
    if (short or all_candidates) and not detect:
        raise SubhueError(
            "INVALID_OPTIONS",
            "--short and --all are only supported with --detect",
            exit_code=EXIT_USAGE,
        )
    if short and all_candidates:
        raise SubhueError(
            "INVALID_OPTIONS",
            "--short and --all cannot be used together",
            exit_code=EXIT_USAGE,
        )
    resolved_dests: list[Path] = []
    if host:
        resolved_dests = [_resolve_host_dest(h) for h in _parse_host_ids(host)]
    elif dest:
        resolved_dests = [Path(dest).expanduser()]
    source = _resolve_skill_source()
    if detect:
        targets = detect_skill_targets()
        detected = [t for t in targets if t["root_exists"] or t["parent_exists"] or t["already_installed"]]
        uninstalled_hosts = [t["id"] for t in detected if not t["already_installed"]]
        payload: dict = {
            "ok": True,
            "detect_only": True,
            "source": str(source),
            "version": __version__,
            "default_dest": str(Path.home() / ".agents" / "skills" / "subhue"),
            "detected": detected,
            "uninstalled_hosts": uninstalled_hosts,
            "candidate_count": len(targets),
        }
        if uninstalled_hosts:
            payload["hint"] = (
                "hosts do not all share ~/.agents/skills; pass --host <id>[,<id>...] to install into each host you use"
            )
        if all_candidates:
            payload["candidates"] = targets
        return payload
    if update:
        if resolved_dests:
            install_targets: list[Path] = []
            for explicit in resolved_dests:
                if not explicit.is_dir() or not _is_subhue_skill_dir(explicit):
                    raise SubhueError(
                        "INVALID_SKILL_TARGET",
                        f"target directory is not an installed subhue skill: {explicit}",
                        exit_code=EXIT_USAGE,
                        hint="run `subhue install-skill --dest <DEST>` for a fresh install",
                    )
                install_targets.append(explicit)
        else:
            install_targets = _discover_installed_skills()
            if not install_targets:
                raise SubhueError(
                    "SKILL_NOT_INSTALLED",
                    "no previously installed subhue skill directory found",
                    exit_code=EXIT_DEPENDENCY,
                    hint="run `subhue install-skill` or pass --host <HOST> / --dest <DEST>",
                )
        results: list[dict] = []
        for target in install_targets:
            plan = _plan_skill_sync(source, target)
            content_changed = bool(plan["added"] or plan["updated"] or plan["removed"])
            version_bumped = plan["previous_version"] != __version__
            changed = content_changed or version_bumped
            if not dry_run:
                _apply_skill_sync(source, target, plan, __version__)
            results.append(
                {
                    "dest": str(target),
                    "previous_version": plan["previous_version"],
                    "version": __version__,
                    "legacy_install": plan["legacy_install"],
                    "content_changed": content_changed,
                    "version_bumped": version_bumped,
                    "changed": changed,
                    "added": plan["added"],
                    "updated": plan["updated"],
                    "removed": plan["removed"],
                    "unchanged_count": plan["unchanged_count"],
                }
            )
        return {
            "ok": True,
            "update": True,
            "dry_run": dry_run,
            "source": str(source),
            "version": __version__,
            "updated_count": sum(1 for r in results if r["changed"]),
            "content_updated_count": sum(1 for r in results if r["content_changed"]),
            "version_bumped_count": sum(1 for r in results if r["version_bumped"]),
            "targets": results,
        }
    if len(resolved_dests) > 1:
        multi_results: list[dict] = []
        for target in resolved_dests:
            plan = _plan_skill_sync(source, target)
            _apply_skill_sync(source, target, plan, __version__)
            files = _list_skill_files(target)
            multi_results.append({"dest": str(target), "files": files})
        return {
            "ok": True,
            "source": str(source),
            "version": __version__,
            "installed_count": len(multi_results),
            "targets": multi_results,
        }
    target = resolved_dests[0] if resolved_dests else Path.home() / ".agents" / "skills" / "subhue"
    plan = _plan_skill_sync(source, target)
    _apply_skill_sync(source, target, plan, __version__)
    files = _list_skill_files(target)
    return {
        "ok": True,
        "source": str(source),
        "dest": str(target),
        "version": __version__,
        "files": files,
    }


@env_app.command("status")
def env_status_cmd(
    probe_cuda: bool = typer.Option(
        False, "--probe-cuda", help="run real PyTorch/CT2/ORT CUDA probes inside installed venvs"
    ),
) -> None:
    return guarded(_impl_env_status)(probe_cuda)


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


def _impl_models_catalog(tier: str = "cloud", provider: str | None = None) -> dict:
    from datetime import date

    from ..providers.registry import (
        CLOUD_MODEL_SPECS,
        PROVIDER_SPECS,
        canonical_provider_name,
    )

    norm_tier = str(tier or "cloud").strip().lower()
    norm_provider = canonical_provider_name(provider) if provider else None
    today = date.today()
    items: list[dict] = []

    if norm_tier in {"cloud", "all"}:
        for m in CLOUD_MODEL_SPECS:
            if norm_provider and m.provider != norm_provider:
                continue
            pricing = dict(m.pricing_ref) if isinstance(m.pricing_ref, dict) else None
            if pricing and pricing.get("as_of"):
                try:
                    age_days = (today - date.fromisoformat(str(pricing["as_of"]))).days
                    pricing["pricing_stale"] = age_days > 180
                except ValueError:
                    pricing["pricing_stale"] = True
            items.append(
                {
                    "tier": "cloud",
                    "provider": m.provider,
                    "model": m.id,
                    "family": m.family,
                    "status": m.status,
                    "cost_tier": m.cost_tier,
                    "modalities": list(m.modalities),
                    "word_timestamps": m.word_timestamps,
                    "diarization": m.diarization,
                    "keyterms_limit": m.keyterms_limit,
                    "max_diarization_minutes": m.max_diarization_minutes,
                    "best_for": m.best_for,
                    **({"replaced_by": m.replaced_by} if m.replaced_by else {}),
                    **({"pricing_ref": pricing} if pricing else {}),
                }
            )
    if norm_tier in {"local", "all"}:
        for spec in PROVIDER_SPECS:
            if spec.tier != "local":
                continue
            if norm_provider and spec.name != norm_provider:
                continue
            for idx, m_key in enumerate(spec.model_keys):
                items.append(
                    {
                        "tier": "local",
                        "provider": spec.name,
                        "model": m_key,
                        "family": "asr_dedicated",
                        "status": "recommended" if idx == 0 else "active",
                        "cost_tier": "free_local",
                        "modalities": ["audio"],
                        "word_timestamps": spec.has_word_timestamps,
                        "diarization": spec.has_diarization,
                        "languages": list(spec.languages) if spec.languages else None,
                        "license": spec.license,
                        "best_for": spec.best_for,
                    }
                )
    return {
        "ok": True,
        "tier": norm_tier,
        "provider": norm_provider,
        "count": len(items),
        "models": items,
    }


@models_app.command("status")
def models_status_cmd() -> None:
    return guarded(_impl_models_status)()


@models_app.command("catalog")
def models_catalog_cmd(
    tier: str = typer.Option("cloud", "--tier", help="cloud | local | all"),
    provider: str | None = typer.Option(None, "--provider", help="filter by canonical provider name"),
) -> None:
    return guarded(_impl_models_catalog)(tier, provider)


@models_app.command("pull")
def models_pull_cmd(
    name: str = typer.Argument(...),
    async_: bool = typer.Option(False, "--async"),
) -> None:
    return guarded(_impl_models_pull)(name, async_)


def doctor_cmd(
    probe_cuda: bool = typer.Option(
        False, "--probe-cuda", help="run real PyTorch/CT2/ORT CUDA probes inside installed venvs"
    ),
    brief: bool = typer.Option(False, "--brief", help="emit a compact single-screen summary"),
) -> None:
    return guarded(_impl_doctor)(probe_cuda, brief)


def install_skill_cmd(
    dest: str | None = typer.Option(None, "--dest"),
    host: str | None = typer.Option(
        None, "--host", help="install to one or more comma-separated host ids (e.g. agents,claude,codebuddy)"
    ),
    detect: bool = typer.Option(False, "--detect", help="list detected host skill directories without copying"),
    short: bool = typer.Option(False, "--short", help="deprecated no-op; --detect is concise by default"),
    all_candidates: bool = typer.Option(False, "--all", help="with --detect, include the full candidates list"),
    update: bool = typer.Option(False, "--update", help="update previously installed subhue skill copies"),
    dry_run: bool = typer.Option(False, "--dry-run", help="preview changes without modifying files (with --update)"),
) -> None:
    return guarded(_impl_install_skill)(
        dest=dest,
        detect=detect,
        update=update,
        dry_run=dry_run,
        short=short,
        host=host,
        all_candidates=all_candidates,
    )


def update_skill_cmd(
    dest: str | None = typer.Option(None, "--dest", help="update only this installed skill directory"),
    host: str | None = typer.Option(None, "--host", help="update only this known host id"),
    dry_run: bool = typer.Option(False, "--dry-run", help="preview changes without modifying files"),
) -> None:
    return guarded(_impl_install_skill)(dest=dest, detect=False, update=True, dry_run=dry_run, short=False, host=host)


def register(app: typer.Typer) -> None:
    app.command("doctor")(doctor_cmd)
    app.command("install-skill")(install_skill_cmd)
    app.command("update-skill")(update_skill_cmd)
    app.add_typer(env_app, name="env")
    app.add_typer(models_app, name="models")
