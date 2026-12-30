from __future__ import annotations

import copy
import os
import tomllib
from pathlib import Path
from typing import Any

from ..providers.registry import (
    cloud_provider_env_map,
    local_provider_env_map,
    multimodal_provider_names,
)
from ..schema.response import EXIT_POLICY, EXIT_USAGE, SubhueError

CLOUD_PROVIDERS = cloud_provider_env_map()
LOCAL_PROVIDER_ENVS = local_provider_env_map()
MULTIMODAL_PROVIDERS = multimodal_provider_names()
SINGING_PROFILES = {"live_concert", "live_concert_local", "live_concert_agent", "studio_mv"}

DEFAULTS: dict[str, Any] = {
    "policies": {
        "interaction_mode": "interactive",
        "allow_cloud_upload": True,
        "allowed_cloud_providers": [],
        "cloud_provider_priority": [],
        "allow_cloud_failover": False,
        "allow_keyterms_upload": True,
        "allow_policy_local_fallback": True,
        "allow_noncommercial_models": True,
        "allow_incomplete_delivery": False,
        "allow_overwrite": False,
        "host_agent_supports_audio": True,
        "auto_install_policy": "ask",
        "confirm_cloud_over_minutes": 10,
        "confirm_local_over_minutes": 30,
        "confirm_burn_over_minutes": 5,
        "max_retries_per_chunk": 3,
        "max_cloud_tokens_per_run": 2_000_000,
    },
    "defaults": {
        "profile": "auto",
        "profile_fallback": "",
        "aligner": "auto",
        "local_model_selection": "auto",
        "display_mode": "",
        "translation_language": "",
        "style_preset": "",
        "fonts_dir": "./fonts",
        "audio_only_canvas": "1920x1080",
    },
    "fonts": {
        "dir": "",
        "mirror_prefix": "",
        "preferred_style": "rounded",
        "chains": {},
        "default_pack": "starter",
        "install_system": False,
    },
    "binaries": {"ffmpeg_path": "", "ffprobe_path": "", "ffmpeg_sha256": ""},
    "models": {
        "hf_endpoint": "",
        "cache_dir": "~/.cache/subhue/models",
        "env_root": "~/.local/share/subhue/envs",
        "device": "",
        "compute_type": "",
        "dtype": "",
        "attn_implementation": "",
        "batch_size": 0,
        "onnx_provider": "",
        "worker_keepalive": False,
    },
    "profiles": {
        "live_concert": {
            "provider_chain": ["gemini", "host_agent", "qwen3-asr"],
            "modality": "video",
            "fps": 1,
            "vocal_sep": True,
            "vocal_sep_stage": "auto",
            "align_mode": "auto",
            "aligner": "ctc",
            "lock_singing_boundaries": True,
            "burn_quality": "high",
        },
        "studio_mv": {
            "provider_chain": ["qwen3-asr", "faster-whisper"],
            "modality": "audio",
            "vocal_sep": True,
            "vocal_sep_stage": "pre_transcribe",
            "skip_transcribe_if_ref": True,
            "align_mode": "direct",
            "aligner": "ctc",
            "lock_singing_boundaries": True,
        },
        "variety_drama": {
            "provider_chain": ["gemini", "host_agent", "qwen3-asr", "cohere-asr"],
            "modality": "video",
            "fps": 0.5,
            "vocal_sep": False,
            "center_channel": "auto",
            "dynaudnorm": True,
            "safe_zone_detect": True,
            "align_mode": "auto",
            "aligner": "qwen3",
        },
        "anime": {
            "provider_chain": ["gemini", "host_agent", "qwen3-asr", "cohere-asr"],
            "modality": "video",
            "fps": 0.5,
            "vocal_sep": False,
            "center_channel": "auto",
            "dynaudnorm": True,
            "safe_zone_detect": True,
            "align_mode": "auto",
            "aligner": "auto",
            "default_preset": "anime",
        },
        "commentary": {
            "provider_chain": ["gemini", "host_agent", "qwen3-asr", "cohere-asr"],
            "modality": "video",
            "fps": 0.5,
            "vocal_sep": False,
            "align_mode": "auto",
            "aligner": "qwen3",
        },
        "speech": {
            "provider_chain": ["qwen3-asr", "faster-whisper", "cohere-asr"],
            "modality": "audio",
            "vocal_sep": False,
            "align_mode": "direct",
            "aligner": "qwen3",
        },
        "podcast": {
            "extends": "speech",
        },
        "screencast": {
            "provider_chain": ["gemini", "host_agent", "qwen3-asr"],
            "modality": "video",
            "fps": 0.3,
            "vocal_sep": False,
            "align_mode": "auto",
            "aligner": "qwen3",
            "font_style": "sans",
        },
        "short_clip": {
            "provider_chain": ["gemini", "host_agent", "qwen3-asr"],
            "modality": "video",
            "fps": 0.5,
            "vocal_sep": False,
            "align_mode": "auto",
            "aligner": "qwen3",
            "safe_zone_detect": True,
            "burn_quality": "web",
        },
        "fast_draft": {
            "provider_chain": ["faster-whisper"],
            "model": "small",
            "modality": "audio",
            "vocal_sep": False,
            "aligner": "dtw",
        },
        "live_concert_agent": {
            "extends": "live_concert",
            "provider_chain": ["host_agent"],
            "chunk_minutes": 4,
            "max_chunk_mb": 12,
        },
        "live_concert_local": {
            "extends": "live_concert",
            "provider_chain": ["qwen3-asr", "faster-whisper"],
            "modality": "audio",
            "vocal_sep_stage": "pre_transcribe",
        },
        "zh_meeting_local": {
            "provider_chain": ["moss-local", "funasr", "qwen3-asr"],
            "modality": "audio",
            "vocal_sep": False,
            "align_mode": "direct",
            "aligner": "qwen3",
        },
        "ja_speech_local": {
            "provider_chain": ["haas-ja", "kanaria", "qwen3-asr"],
            "modality": "audio",
            "vocal_sep": False,
            "align_mode": "direct",
            "aligner": "qwen3",
        },
    },
    "cli": {
        "format": "auto",
    },
    "workspace": {
        "root": "",
    },
    "retention": {
        "auto_clean_scratch": True,
        "media_ttl_days": 7,
        "stems_ttl_days": 30,
        "max_cache_gb": 20.0,
    },
    "burn": {
        "default_quality": "high",
        "default_hwaccel": "auto",
        "default_container": "mp4",
        "hdr_mode": "",
        "output_action": "mux",
        "hdr_reference_white_nits": 203,
    },
}


VALID_INTERACTION_MODES = {"interactive", "unattended"}
VALID_AUTO_INSTALL_POLICIES = {"never", "ask", "light_only"}
VALID_HDR_MODES = {"", "tonemap", "preserve", "fail"}
VALID_OUTPUT_ACTIONS = {"mux", "burn", "export_only"}


def is_unattended(cfg: dict[str, Any], *, cli_flag: bool = False) -> tuple[bool, str]:
    """Return (enabled, source) for unattended / non-interactive execution mode."""
    if cli_flag:
        return True, "cli"
    env_raw = os.environ.get("SUBHUE_NON_INTERACTIVE", "").strip().lower()
    if env_raw in {"1", "true", "yes", "on"}:
        return True, "env"
    mode = str((cfg.get("policies") or {}).get("interaction_mode") or "interactive").strip().lower()
    if mode == "unattended":
        return True, "config"
    return False, "default"


def allowed_cloud_providers(cfg: dict[str, Any]) -> set[str] | None:
    """Return canonical cloud provider allowlist, or None when unrestricted."""
    from ..providers.registry import canonical_provider_name

    raw = (cfg.get("policies") or {}).get("allowed_cloud_providers")
    if not isinstance(raw, (list, tuple, set)) or not raw:
        return None
    cleaned = {canonical_provider_name(str(item).strip()) for item in raw if str(item).strip()}
    return cleaned or None


def cloud_provider_priority(cfg: dict[str, Any]) -> list[str]:
    """Return canonical user-configured priority order within the cloud tier."""
    from ..providers.registry import canonical_provider_name

    raw = (cfg.get("policies") or {}).get("cloud_provider_priority")
    if not isinstance(raw, (list, tuple)):
        return []
    seen: set[str] = set()
    out: list[str] = []
    for item in raw:
        name = canonical_provider_name(str(item).strip())
        if name and name not in seen:
            seen.add(name)
            out.append(name)
    return out


def eligible_cloud_failover_providers(
    cfg: dict[str, Any],
    *,
    exclude: set[str] | None = None,
    exclude_env_vars: set[str] | None = None,
    project_dir: str | Path | None = None,
) -> list[str]:
    """Return other configured, allowed, non-explicit-only cloud providers in priority order."""
    from ..providers.registry import PROVIDER_SPECS, canonical_provider_name

    if not bool((cfg.get("policies") or {}).get("allow_cloud_upload", True)):
        return []
    allowed = allowed_cloud_providers(cfg)
    excluded = {canonical_provider_name(p) for p in (exclude or set())}
    excluded_envs = set(exclude_env_vars or set())
    candidates: list[str] = []
    for spec in PROVIDER_SPECS:
        if spec.tier != "cloud":
            continue
        if spec.name in excluded:
            continue
        if spec.env_var and spec.env_var in excluded_envs:
            continue
        if allowed is not None and spec.name not in allowed:
            continue
        if spec.explicit_only and not (allowed is not None and spec.name in allowed):
            continue
        if spec.env_var and not get_secret(spec.env_var, project_dir):
            continue
        candidates.append(spec.name)
    prio = cloud_provider_priority(cfg)
    if prio:
        prio_rank = {name: idx for idx, name in enumerate(prio)}
        candidates = sorted(
            candidates,
            key=lambda p: (0 if p in prio_rank else 1, prio_rank.get(p, 999)),
        )
    return candidates


def host_agent_audio_capability(cfg: dict[str, Any], *, cli_no_host_audio: bool = False) -> tuple[bool, str]:
    """Return (supports_audio, source) for host_agent audio/video input capability.

    `source` is one of: "cli", "env", "config", "assumed".
    """
    if cli_no_host_audio:
        return False, "cli"
    env_raw = os.environ.get("SUBHUE_HOST_AGENT_SUPPORTS_AUDIO", "").strip().lower()
    if env_raw in {"0", "false", "no", "off"}:
        return False, "env"
    if env_raw in {"1", "true", "yes", "on"}:
        return True, "env"
    val = bool((cfg.get("policies") or {}).get("host_agent_supports_audio", True))
    explicit = cfg.get("_explicit_policies")
    if (isinstance(explicit, (list, tuple, set)) and "host_agent_supports_audio" in explicit) or not val:
        return val, "config"
    return True, "assumed"


def host_agent_supports_audio(cfg: dict[str, Any], *, cli_no_host_audio: bool = False) -> bool:
    """Return whether the current host agent can accept audio/video inputs for transcription."""
    return host_agent_audio_capability(cfg, cli_no_host_audio=cli_no_host_audio)[0]


def effective_auto_install_policy(cfg: dict[str, Any], *, unattended: bool) -> str:
    """Normalize auto_install_policy; `ask` degrades to `never` in unattended mode."""
    raw = str((cfg.get("policies") or {}).get("auto_install_policy") or "ask").strip().lower()
    if raw not in VALID_AUTO_INSTALL_POLICIES:
        raw = "ask"
    if unattended and raw == "ask":
        return "never"
    return raw


def configured_hdr_mode(cfg: dict[str, Any]) -> str:
    raw = str((cfg.get("burn") or {}).get("hdr_mode") or "").strip().lower()
    if raw not in VALID_HDR_MODES:
        raise SubhueError(
            "BAD_HDR_MODE_CONFIG",
            f"invalid burn.hdr_mode in config: {raw!r}",
            exit_code=EXIT_USAGE,
            details={"options": ["", "tonemap", "preserve", "fail"]},
        )
    return raw


def configured_display_mode(cfg: dict[str, Any]) -> str | None:
    raw = str((cfg.get("defaults") or {}).get("display_mode") or "").strip()
    if not raw:
        return None
    if raw not in {"bilingual", "original_only", "translated_only"}:
        raise SubhueError(
            "BAD_DISPLAY_MODE",
            f"invalid defaults.display_mode in config: {raw!r}",
            exit_code=EXIT_USAGE,
            details={"options": ["bilingual", "original_only", "translated_only"]},
        )
    return raw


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
    layers: list[dict[str, Any]] = [
        _read_toml(global_config_path()),
        _read_toml(root / "config.toml"),
    ]
    if overrides:
        layers.append(overrides)
    explicit_policies: set[str] = set()
    for layer in layers:
        policies_layer = layer.get("policies")
        if isinstance(policies_layer, dict):
            explicit_policies.update(str(k) for k in policies_layer)
        cfg = deep_merge(cfg, layer)
    if explicit_policies:
        cfg["_explicit_policies"] = sorted(explicit_policies)
    return cfg


def parse_dotenv(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    if not path.is_file():
        return values
    for raw in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith("export "):
            line = line[len("export ") :].strip()
            if "=" not in line:
                continue
        key, _, val = line.partition("=")
        key = key.strip()
        val = val.strip()
        if len(val) >= 2 and val[0] == val[-1] and val[0] in "\"'":
            val = val[1:-1]
        elif "#" in val:
            # Strip unquoted inline comments (e.g. `KEY=abc # note`).
            val = val.split("#", 1)[0].rstrip()
        if key:
            values[key] = val
    return values


def get_secret(name: str, project_dir: str | Path | None = None) -> str | None:
    env_val = os.environ.get(name)
    if env_val:
        return env_val
    root = project_root(str(project_dir) if project_dir else None)
    local_val = parse_dotenv(root / ".env").get(name)
    if local_val:
        return local_val
    return parse_dotenv(global_config_path().with_name(".env")).get(name)


def expand_path(value: str | Path) -> Path:
    return Path(str(value)).expanduser()


def workspace_root(project_dir: str | Path, cfg: dict[str, Any] | None = None) -> Path:
    """Resolve the workspace root directory for runs, jobs, logs, and batch reports.

    Defaults to `<project_dir>/.subwork` when `[workspace].root` is unset.
    """
    proj = Path(project_dir).expanduser().resolve()
    resolved_cfg = cfg if cfg is not None else load_config(proj)
    raw = str((resolved_cfg.get("workspace") or {}).get("root") or "").strip()
    if not raw:
        return proj / ".subwork"
    candidate = expand_path(raw)
    if not candidate.is_absolute():
        return (proj / candidate).resolve()
    return candidate.resolve()


def runs_dir(project_dir: str | Path, cfg: dict[str, Any] | None = None) -> Path:
    return workspace_root(project_dir, cfg) / "runs"


def retention_policy(cfg: dict[str, Any]) -> dict[str, Any]:
    raw = cfg.get("retention") or {}
    try:
        media_ttl = max(0.0, float(raw.get("media_ttl_days", 7)))
    except (TypeError, ValueError):
        media_ttl = 7.0
    try:
        stems_ttl = max(0.0, float(raw.get("stems_ttl_days", 30)))
    except (TypeError, ValueError):
        stems_ttl = 30.0
    try:
        max_cache_gb = max(0.0, float(raw.get("max_cache_gb", 20.0)))
    except (TypeError, ValueError):
        max_cache_gb = 20.0
    return {
        "auto_clean_scratch": bool(raw.get("auto_clean_scratch", True)),
        "media_ttl_days": media_ttl,
        "stems_ttl_days": stems_ttl,
        "max_cache_gb": max_cache_gb,
    }


def resolve_profile_dict(
    profiles: dict[str, Any],
    name: str,
    _seen: tuple[str, ...] = (),
) -> dict[str, Any]:
    if name in _seen:
        cycle = " -> ".join([*_seen, name])
        raise SubhueError(
            "PROFILE_CYCLE",
            f"circular profile extends chain: {cycle}",
            exit_code=EXIT_USAGE,
        )
    if name not in profiles:
        if _seen:
            raise SubhueError(
                "PROFILE_NOT_FOUND",
                f"base profile {name!r} referenced by {_seen[-1]!r} not found",
                exit_code=EXIT_USAGE,
            )
        return {}
    raw = copy.deepcopy(profiles[name])
    parent_name = raw.pop("extends", None)
    if parent_name:
        base = resolve_profile_dict(profiles, str(parent_name), (*_seen, name))
        merged = deep_merge(base, raw)
        # An explicit `provider` on a child overrides an inherited `provider_chain`.
        if "provider" in raw and "provider_chain" not in raw:
            merged["provider_chain"] = [raw["provider"]]
        # An explicit `provider_chain` on a child overrides an inherited `provider`.
        elif "provider_chain" in raw and "provider" not in raw:
            merged.pop("provider", None)
    else:
        merged = raw
    chain = merged.get("provider_chain")
    if isinstance(chain, list) and chain:
        merged.setdefault("provider", str(chain[0]))
    elif merged.get("provider"):
        merged["provider_chain"] = [str(merged["provider"])]
    return merged


def resolve_profile(cfg: dict[str, Any], name: str) -> tuple[str, dict[str, Any]]:
    if name == "auto":
        name = cfg["defaults"]["profile"]
    profiles = cfg.get("profiles", {})
    if name == "auto":
        name = "live_concert_local" if not cfg["policies"].get("allow_cloud_upload", True) else "live_concert"
    if name not in profiles:
        return name, {}
    return name, resolve_profile_dict(profiles, name)


def _local_env_installed(cfg: dict[str, Any], provider: str) -> bool:
    extra = LOCAL_PROVIDER_ENVS.get(provider)
    if not extra:
        return False
    root = expand_path(cfg["models"]["env_root"]) / extra
    py = root / "Scripts" / "python.exe" if os.name == "nt" else root / "bin" / "python"
    return py.is_file()


def select_provider_from_chain(
    cfg: dict[str, Any],
    profile: dict[str, Any],
    *,
    project_dir: str | Path | None = None,
    offline: bool = False,
    explicit_provider: str | None = None,
    language: str | None = None,
    no_host_audio: bool = False,
    tier: str | None = None,
) -> tuple[str, list[dict[str, str]]]:
    from ..providers.registry import canonical_provider_name, get_provider_spec
    from .decision_matrix import normalize_tier, provider_tier_of, tier_providers

    target_tier = normalize_tier(tier)
    if explicit_provider:
        if target_tier is not None:
            exp_tier = provider_tier_of(explicit_provider)
            if exp_tier is not None and exp_tier != target_tier:
                raise SubhueError(
                    "PROVIDER_TIER_MISMATCH",
                    f"--provider {explicit_provider!r} belongs to tier {exp_tier!r}, not {target_tier!r}",
                    exit_code=EXIT_USAGE,
                    hint="remove --tier or pick a provider in the requested tier",
                )
        return explicit_provider, []
    chain_raw = profile.get("provider_chain")
    if isinstance(chain_raw, list) and chain_raw:
        orig_chain = [str(p) for p in chain_raw if p]
    elif profile.get("provider"):
        orig_chain = [str(profile["provider"])]
    else:
        orig_chain = ["gemini"]
    explicit_chain_set = {canonical_provider_name(p) for p in orig_chain}
    if target_tier is not None:
        # Always preserve profile order within the tier, then append remaining registered providers in that tier.
        preferred = [p for p in orig_chain if provider_tier_of(p) == target_tier]
        seen = {canonical_provider_name(p) for p in preferred}
        extras = [p for p in tier_providers(target_tier) if canonical_provider_name(p) not in seen]
        chain = [*preferred, *extras]
        if target_tier == "cloud":
            prio = cloud_provider_priority(cfg)
            if prio:
                prio_rank = {name: idx for idx, name in enumerate(prio)}
                chain = sorted(
                    chain,
                    key=lambda p: (
                        0 if canonical_provider_name(p) in prio_rank else 1,
                        prio_rank.get(canonical_provider_name(p), 999),
                    ),
                )
    else:
        chain = orig_chain
    allow_cloud = bool(cfg.get("policies", {}).get("allow_cloud_upload", True))
    allowed_cloud = allowed_cloud_providers(cfg)
    skipped: list[dict[str, str]] = []
    eligible_locals: list[str] = []
    installed_uncached_locals: list[str] = []
    lang_skipped_locals: list[str] = []

    from .local_select import local_provider_has_cached_model, provider_supports_language

    for candidate in chain:
        canonical = canonical_provider_name(candidate)
        spec = get_provider_spec(canonical)
        if candidate in CLOUD_PROVIDERS:
            if offline:
                skipped.append({"provider": candidate, "reason": "offline_mode"})
                continue
            if not allow_cloud:
                skipped.append({"provider": candidate, "reason": "cloud_upload_disabled"})
                continue
            if allowed_cloud is not None and canonical not in allowed_cloud:
                skipped.append({"provider": candidate, "reason": "not_in_allowed_cloud_providers"})
                continue
            is_allowed_explicit = canonical in explicit_chain_set or (
                allowed_cloud is not None and canonical in allowed_cloud
            )
            if spec and spec.explicit_only and not is_allowed_explicit:
                skipped.append({"provider": candidate, "reason": "explicit_only"})
                continue
            secret_name = CLOUD_PROVIDERS[candidate]
            if not get_secret(secret_name, project_dir):
                skipped.append({"provider": candidate, "reason": f"missing_{secret_name}"})
                continue
            return candidate, skipped
        if candidate == "host_agent":
            if offline:
                skipped.append({"provider": candidate, "reason": "offline_mode"})
                continue
            if not host_agent_supports_audio(cfg, cli_no_host_audio=no_host_audio):
                skipped.append({"provider": candidate, "reason": "host_agent_no_audio"})
                continue
            return candidate, skipped
        if candidate in LOCAL_PROVIDER_ENVS:
            if language and not provider_supports_language(candidate, language):
                lang_skipped_locals.append(candidate)
                skipped.append({"provider": candidate, "reason": "unsupported_language"})
                continue
            eligible_locals.append(candidate)
            if not _local_env_installed(cfg, candidate):
                skipped.append({"provider": candidate, "reason": "env_not_installed"})
                continue
            if local_provider_has_cached_model(cfg, candidate, profile):
                return candidate, skipped
            installed_uncached_locals.append(candidate)
            skipped.append({"provider": candidate, "reason": "model_not_cached"})
            continue
        return candidate, skipped
    if installed_uncached_locals:
        return installed_uncached_locals[0], skipped
    if eligible_locals:
        return eligible_locals[0], skipped
    if lang_skipped_locals:
        return lang_skipped_locals[0], skipped
    blocked_reasons = {s.get("reason") for s in skipped}
    if (
        offline
        or not allow_cloud
        or target_tier is not None
        or blocked_reasons & {"offline_mode", "cloud_upload_disabled", "host_agent_no_audio"}
    ):
        # Never fall back to a provider that was skipped due to offline, cloud policy, or missing audio modality.
        install_opts = tier_providers("local")
        has_no_host_audio = "host_agent_no_audio" in blocked_reasons
        explicit_only_skipped = [s["provider"] for s in skipped if s.get("reason") == "explicit_only"]
        msg = (
            "no eligible provider: host agent lacks audio modality and no cloud API key or local ASR is configured"
            if has_no_host_audio
            else "no eligible provider available under current offline/cloud policy"
        )
        if explicit_only_skipped:
            hint = (
                f"explicit-only provider(s) available: {', '.join(explicit_only_skipped)} "
                "(pass `--provider <name>` or add to `policies.allowed_cloud_providers`), "
                "or install local ASR / set another cloud API key"
            )
        elif has_no_host_audio:
            hint = (
                "install local ASR (`subhue env install align-qwen --cuda auto --async`), set a cloud API key "
                "(GEMINI_API_KEY / DEEPGRAM_API_KEY / ASSEMBLYAI_API_KEY / MOSS_API_KEY), "
                "or import existing text/transcript (`--skip-transcribe --ref` or `subhue import-transcript`)"
            )
        else:
            hint = "install a local ASR backend (e.g. `subhue env install align-qwen` or `local-asr`) or relax --offline / allow_cloud_upload"
        raise SubhueError(
            "NO_ELIGIBLE_PROVIDER",
            msg,
            exit_code=EXIT_POLICY,
            hint=hint,
            details={
                "skipped": skipped,
                "local_options": install_opts,
                "alternatives": ["install_local_asr", "provide_cloud_api_key", "import_transcript_or_ref"],
            },
        )
    return chain[-1], skipped


def resolve_vocal_sep_stage(profile: dict[str, Any], provider: str) -> str:
    stage = str(profile.get("vocal_sep_stage") or "pre_align")
    if stage != "auto":
        return stage
    if provider in LOCAL_PROVIDER_ENVS:
        return "pre_transcribe"
    return "pre_align"


def resolve_align_mode(profile: dict[str, Any], provider: str) -> str:
    mode = str(profile.get("align_mode") or "auto")
    if mode != "auto":
        return mode
    if provider in MULTIMODAL_PROVIDERS:
        return "anchor"
    return "direct"


def build_cloud_asr_recommendations(
    cfg: dict[str, Any],
    *,
    project_dir: str | Path | None = None,
    profile_name: str | None = None,
    chosen_provider: str | None = None,
    skipped_providers: list[dict[str, str]] | None = None,
    offline: bool = False,
) -> list[dict[str, Any]]:
    """Return restrained, privacy-respecting API key upgrade tips.

    Returns an empty list when `--offline` is active or `policies.allow_cloud_upload` is false.
    """
    if offline or not bool(cfg.get("policies", {}).get("allow_cloud_upload", True)):
        return []

    recs: list[dict[str, Any]] = []
    seen_providers: set[str] = set()
    allowed_cloud = allowed_cloud_providers(cfg)

    def _add_gemini_rec(reason: str) -> None:
        if "gemini" in seen_providers or (allowed_cloud is not None and "gemini" not in allowed_cloud):
            return
        seen_providers.add("gemini")
        msg = (
            "Set GEMINI_API_KEY (env or .env) to enable Gemini multimodal video+audio transcription "
            "instead of falling back."
            if reason == "skipped_missing_key"
            else (
                "Optional: set GEMINI_API_KEY (env or .env) for multimodal video+audio transcription "
                "on complex video profiles (live_concert, anime, variety_drama, commentary, screencast, short_clip)."
            )
        )
        recs.append(
            {
                "kind": "api_key",
                "provider": "gemini",
                "env_var": "GEMINI_API_KEY",
                "reason": reason,
                "message": msg,
                "benefit": "multimodal visual cues, speaker anchoring, and no local VRAM requirement",
            }
        )

    def _add_moss_rec(reason: str) -> None:
        if "moss" in seen_providers or (allowed_cloud is not None and "moss" not in allowed_cloud):
            return
        seen_providers.add("moss")
        recs.append(
            {
                "kind": "api_key",
                "provider": "moss",
                "env_var": "MOSS_API_KEY",
                "reason": reason,
                "message": (
                    'Optional: set MOSS_API_KEY and pass `--provider moss` (or add "moss" to '
                    "`policies.allowed_cloud_providers`) for live/singing transcription with speaker diarization "
                    "(follow with `align --aligner ctc`; third-party API api.mosi.cn)."
                ),
                "benefit": "strong live singing recall and built-in speaker diarization without local GPU",
            }
        )

    # Context 1: `plan` (profile or skipped_providers provided)
    if profile_name is not None or skipped_providers is not None:
        for item in skipped_providers or []:
            prov = str(item.get("provider") or "")
            reason = str(item.get("reason") or "")
            if prov not in CLOUD_PROVIDERS or not reason.startswith("missing_"):
                continue
            if prov == "gemini":
                _add_gemini_rec("skipped_missing_key")
            elif prov == "moss":
                _add_moss_rec("skipped_missing_key")
            else:
                env_var = CLOUD_PROVIDERS[prov]
                if prov not in seen_providers:
                    seen_providers.add(prov)
                    recs.append(
                        {
                            "kind": "api_key",
                            "provider": prov,
                            "env_var": env_var,
                            "reason": "skipped_missing_key",
                            "message": f"Set {env_var} (env or .env) to enable {prov} cloud ASR instead of falling back.",
                            "benefit": "cloud transcription with native word timestamps and diarization",
                        }
                    )
        if (
            profile_name in SINGING_PROFILES
            and chosen_provider not in CLOUD_PROVIDERS
            and not get_secret("MOSS_API_KEY", project_dir)
        ):
            _add_moss_rec("optional_accuracy_upgrade")
        return recs

    # Context 2: `doctor` (general environment check)
    if not get_secret("GEMINI_API_KEY", project_dir):
        _add_gemini_rec("optional_accuracy_upgrade")
    if not get_secret("MOSS_API_KEY", project_dir):
        _add_moss_rec("optional_accuracy_upgrade")
    return recs
