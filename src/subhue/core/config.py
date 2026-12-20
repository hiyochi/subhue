from __future__ import annotations

import copy
import os
import tomllib
from pathlib import Path
from typing import Any

DEFAULTS: dict[str, Any] = {
    "policies": {
        "allow_cloud_upload": True,
        "auto_install_policy": "ask",
        "confirm_cloud_over_minutes": 10,
        "confirm_local_over_minutes": 30,
        "confirm_burn_over_minutes": 5,
        "max_retries_per_chunk": 3,
        "max_cloud_tokens_per_run": 2_000_000,
    },
    "defaults": {
        "profile": "auto",
        "aligner": "auto",
        "fonts_dir": "./fonts",
        "audio_only_canvas": "1920x1080",
    },
    "binaries": {"ffmpeg_path": "", "ffprobe_path": "", "ffmpeg_sha256": ""},
    "models": {
        "hf_endpoint": "https://hf-mirror.com",
        "cache_dir": "~/.cache/subhue/models",
        "env_root": "~/.local/share/subhue/envs",
    },
    "profiles": {
        "live_concert": {
            "provider": "gemini",
            "modality": "video",
            "fps": 1,
            "vocal_sep": True,
            "vocal_sep_stage": "pre_align",
            "align_mode": "anchor",
            "aligner": "qwen3",
        },
        "live_concert_agent": {
            "provider": "host_agent",
            "modality": "video",
            "chunk_minutes": 4,
            "max_chunk_mb": 12,
            "vocal_sep": True,
            "vocal_sep_stage": "pre_align",
            "align_mode": "anchor",
            "aligner": "qwen3",
        },
        "live_concert_local": {
            "provider": "qwen3-asr",
            "modality": "audio",
            "vocal_sep": True,
            "vocal_sep_stage": "pre_transcribe",
            "align_mode": "direct",
            "aligner": "qwen3",
        },
        "podcast": {
            "provider": "qwen3-asr",
            "modality": "audio",
            "vocal_sep": False,
            "align_mode": "direct",
            "aligner": "qwen3",
        },
        "fast_draft": {
            "provider": "faster-whisper",
            "model": "small",
            "vocal_sep": False,
            "aligner": "dtw",
        },
    },
    "burn": {
        "default_quality": "high",
        "default_hwaccel": "auto",
        "default_container": "mp4",
        "hdr_reference_white_nits": 203,
        "prefer_soft_mux_hint": True,
    },
}


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def _read_toml(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    with path.open("rb") as fh:
        return tomllib.load(fh)


def global_config_path() -> Path:
    if os.name == "nt":
        base = os.environ.get("APPDATA")
        root = Path(base) if base else Path.home() / "AppData" / "Roaming"
        return root / "subhue" / "config.toml"
    xdg = os.environ.get("XDG_CONFIG_HOME")
    root = Path(xdg) if xdg else Path.home() / ".config"
    return root / "subhue" / "config.toml"


def project_root(explicit: str | None = None) -> Path:
    if explicit:
        return Path(explicit).expanduser().resolve()
    return Path.cwd()


def load_config(
    project_dir: str | Path | None = None,
    overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    root = project_root(str(project_dir) if project_dir else None)
    cfg = copy.deepcopy(DEFAULTS)
    cfg = deep_merge(cfg, _read_toml(global_config_path()))
    cfg = deep_merge(cfg, _read_toml(root / "config.toml"))
    if overrides:
        cfg = deep_merge(cfg, overrides)
    return cfg


def parse_dotenv(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    if not path.is_file():
        return values
    for raw in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, val = line.partition("=")
        key = key.strip()
        val = val.strip()
        if len(val) >= 2 and val[0] == val[-1] and val[0] in "\"'":
            val = val[1:-1]
        values[key] = val
    return values


def get_secret(name: str, project_dir: str | Path | None = None) -> str | None:
    env_val = os.environ.get(name)
    if env_val:
        return env_val
    root = project_root(str(project_dir) if project_dir else None)
    return parse_dotenv(root / ".env").get(name)


def expand_path(value: str | Path) -> Path:
    return Path(str(value)).expanduser()


def resolve_profile(cfg: dict[str, Any], name: str) -> tuple[str, dict[str, Any]]:
    if name == "auto":
        name = cfg["defaults"]["profile"]
    profiles = cfg.get("profiles", {})
    if name == "auto":
        if not cfg["policies"].get("allow_cloud_upload", True):
            name = "live_concert_local"
        else:
            name = "live_concert"
    if name not in profiles:
        return name, {}
    return name, dict(profiles[name])
