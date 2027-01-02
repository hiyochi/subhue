from __future__ import annotations

from pathlib import Path
from typing import Any

from ..providers.registry import (
    PROVIDER_SPECS,
    canonical_provider_name,
    cloud_models_for_provider,
    get_provider_spec,
)
from ..schema.response import EXIT_USAGE, SubhueError
from .local_select import (
    PROVIDER_DEFAULT_MODEL_KEYS,
    PROVIDER_LANGUAGE_ALLOWLIST,
    is_model_cached,
    local_provider_has_cached_model,
    provider_supports_language,
    resolve_local_model_selection,
)
from .runner import MODEL_REGISTRY

VALID_TIERS: tuple[str, ...] = ("cloud", "host_agent", "local")
VALID_DECIDED_BY: tuple[str, ...] = ("human", "agent", "policy", "default")

_TIER_PRIVACY: dict[str, str] = {
    "cloud": "uploads_media",
    "host_agent": "host_session",
    "local": "local_only",
}


def normalize_tier(value: str | None) -> str | None:
    if value is None:
        return None
    raw = str(value).strip().lower()
    if not raw or raw == "auto":
        return None
    aliases = {"host": "host_agent", "host-agent": "host_agent", "offline": "local"}
    normalized = aliases.get(raw, raw)
    if normalized not in VALID_TIERS:
        raise SubhueError(
            "BAD_TIER",
            f"invalid ASR tier: {value!r}",
            exit_code=EXIT_USAGE,
            hint=f"choose one of: {', '.join(VALID_TIERS)}",
            details={"options": list(VALID_TIERS)},
        )
    return normalized


def provider_tier_of(name: str) -> str | None:
    canonical = canonical_provider_name(name)
    for spec in PROVIDER_SPECS:
        if spec.name == canonical:
            return "host_agent" if spec.tier == "host" else spec.tier
    return None


def tier_providers(tier: str) -> list[str]:
    target = "host" if tier == "host_agent" else tier
    return [spec.name for spec in PROVIDER_SPECS if spec.tier == target]


def normalize_decided_by(value: str | None, *, fallback: str = "default") -> str:
    if not value:
        return fallback
    raw = str(value).strip().lower()
    if raw not in VALID_DECIDED_BY:
        raise SubhueError(
            "BAD_DECIDED_BY",
            f"invalid decided_by value: {value!r}",
            exit_code=EXIT_USAGE,
            hint=f"choose one of: {', '.join(VALID_DECIDED_BY)}",
            details={"options": list(VALID_DECIDED_BY)},
        )
    return raw


def _local_available_models(cfg: dict[str, Any], provider: str) -> list[dict[str, Any]]:
    keys = PROVIDER_DEFAULT_MODEL_KEYS.get(provider, ())
    models: list[dict[str, Any]] = []
    for key in keys:
        spec = MODEL_REGISTRY.get(key)
        if not spec:
            continue
        models.append({"model": key, "cached": is_model_cached(cfg, key)})
    return models


def _evaluate_candidate(
    cfg: dict[str, Any],
    profile: dict[str, Any],
    provider: str,
    *,
    project_dir: str | Path | None = None,
    offline: bool = False,
    language: str | None = None,
    no_host_audio: bool = False,
    chain_set: set[str] | None = None,
) -> dict[str, Any]:
    from .config import (
        CLOUD_PROVIDERS,
        LOCAL_PROVIDER_ENVS,
        _local_env_installed,
        allowed_cloud_providers,
        get_secret,
        host_agent_audio_capability,
    )

    spec = get_provider_spec(provider)
    tier = provider_tier_of(provider) or "local"
    allow_cloud = bool((cfg.get("policies") or {}).get("allow_cloud_upload", True))
    allowed_cloud = allowed_cloud_providers(cfg)
    in_chain = provider in (chain_set or set())
    explicit_only = bool(spec.explicit_only if spec else False)
    auto_selectable = not explicit_only or in_chain or (allowed_cloud is not None and provider in allowed_cloud)

    status = "ready"
    reason: str | None = None
    default_model: str | None = None
    available_models: list[dict[str, Any]] = []
    ha_source: str | None = None

    if tier == "cloud":
        default_model = spec.default_model if spec else None
        available_models = [
            {
                "model": m.id,
                "status": m.status,
                "cost_tier": m.cost_tier,
                "family": m.family,
                "modalities": list(m.modalities),
                "word_timestamps": m.word_timestamps,
                "diarization": m.diarization,
                "keyterms_limit": m.keyterms_limit,
                "best_for": m.best_for,
                **({"replaced_by": m.replaced_by} if m.replaced_by else {}),
            }
            for m in cloud_models_for_provider(provider)
        ]
        if offline:
            status, reason = "blocked", "offline_mode"
        elif not allow_cloud:
            status, reason = "blocked", "cloud_upload_disabled"
        elif allowed_cloud is not None and provider not in allowed_cloud:
            status, reason = "blocked", "not_in_allowed_cloud_providers"
        else:
            secret_name = CLOUD_PROVIDERS.get(provider)
            if secret_name and not get_secret(secret_name, project_dir):
                status, reason = "needs_setup", f"missing_{secret_name}"
            elif not auto_selectable:
                status, reason = "ready", "explicit_only"
    elif tier == "host_agent":
        ha_supported, ha_source = host_agent_audio_capability(cfg, cli_no_host_audio=no_host_audio)
        if offline:
            status, reason = "blocked", "offline_mode"
        elif not ha_supported:
            status, reason = "blocked", "host_agent_no_audio"
    else:
        available_models = _local_available_models(cfg, provider)
        sel = resolve_local_model_selection(cfg, dict(profile), provider)
        default_model = sel.get("model") or None
        if language and not provider_supports_language(provider, language):
            status, reason = "blocked", "unsupported_language"
        elif not _local_env_installed(cfg, provider):
            status, reason = "needs_setup", "env_not_installed"
        elif not local_provider_has_cached_model(cfg, provider, profile):
            status, reason = "needs_setup", "model_not_cached"

    lang_allow = PROVIDER_LANGUAGE_ALLOWLIST.get(provider)
    entry: dict[str, Any] = {
        "provider": provider,
        "tier": tier,
        "stability": spec.stability if spec else "experimental",
        "status": status,
        "reason": reason,
        "auto_selectable": auto_selectable,
        "in_profile_chain": in_chain,
        "default_model": default_model,
        "capabilities": {
            "multimodal": bool(spec.multimodal if spec else False),
            "has_word_timestamps": bool(spec.has_word_timestamps if spec else False),
            "has_diarization": bool(spec.has_diarization if spec else False),
        },
        "license": spec.license if spec else None,
        "best_for": spec.best_for if spec else "",
    }
    if tier == "local":
        entry["env"] = LOCAL_PROVIDER_ENVS.get(provider)
        entry["available_models"] = available_models
        if lang_allow is not None:
            entry["languages"] = sorted(lang_allow)
    elif tier == "cloud" and available_models:
        entry["available_models"] = available_models
    elif tier == "host_agent":
        entry["requires_protocol"] = "prepare/ingest/assemble"
        if ha_source is not None:
            entry["capability_source"] = ha_source
    return entry


def build_decision_matrix(
    cfg: dict[str, Any],
    profile: dict[str, Any],
    *,
    project_dir: str | Path | None = None,
    offline: bool = False,
    language: str | None = None,
    no_host_audio: bool = False,
    recommended_provider: str | None = None,
) -> dict[str, Any]:
    """Build two-layer ASR decision options: tier_options and candidate_options."""
    from .config import cloud_provider_priority

    chain_raw = profile.get("provider_chain")
    chain = [canonical_provider_name(str(p)) for p in chain_raw if p] if isinstance(chain_raw, list) else []
    chain_set = set(chain)
    chain_rank = {name: idx for idx, name in enumerate(chain)}
    spec_rank = {spec.name: idx for idx, spec in enumerate(PROVIDER_SPECS)}
    cloud_prio_rank = {name: idx for idx, name in enumerate(cloud_provider_priority(cfg))}

    candidates_by_tier: dict[str, list[dict[str, Any]]] = {t: [] for t in VALID_TIERS}
    for spec in PROVIDER_SPECS:
        entry = _evaluate_candidate(
            cfg,
            profile,
            spec.name,
            project_dir=project_dir,
            offline=offline,
            language=language,
            no_host_audio=no_host_audio,
            chain_set=chain_set,
        )
        candidates_by_tier[entry["tier"]].append(entry)

    status_rank = {"ready": 0, "needs_setup": 1, "blocked": 2}
    for tier in VALID_TIERS:
        candidates_by_tier[tier].sort(
            key=lambda c: (
                status_rank.get(c["status"], 9),
                0 if (tier == "cloud" and c["provider"] in cloud_prio_rank) else 1,
                cloud_prio_rank.get(c["provider"], 999) if tier == "cloud" else 999,
                0 if c["in_profile_chain"] else 1,
                chain_rank.get(c["provider"], 999),
                spec_rank.get(c["provider"], 999),
                c["provider"],
            )
        )

    tier_options: list[dict[str, Any]] = []
    for tier in VALID_TIERS:
        items = candidates_by_tier[tier]
        auto_ready = [c["provider"] for c in items if c["status"] == "ready" and c.get("auto_selectable", True)]
        ready = [c["provider"] for c in items if c["status"] == "ready"]
        setup = [c["provider"] for c in items if c["status"] == "needs_setup"]
        blocked = [c["provider"] for c in items if c["status"] == "blocked"]
        if auto_ready:
            tier_status = "ready"
            tier_reason = None
        elif ready:
            tier_status = "needs_setup"
            tier_reason = "explicit_only"
        elif setup:
            tier_status = "needs_setup"
            tier_reason = next((c["reason"] for c in items if c["status"] == "needs_setup"), None)
        else:
            tier_status = "blocked"
            tier_reason = next((c["reason"] for c in items if c["status"] == "blocked"), None)
        rec = (
            recommended_provider
            if recommended_provider and recommended_provider in auto_ready
            else (auto_ready[0] if auto_ready else (ready[0] if ready else (setup[0] if setup else None)))
        )
        tier_entry: dict[str, Any] = {
            "tier": tier,
            "status": tier_status,
            "reason": tier_reason,
            "privacy": _TIER_PRIVACY[tier],
            "ready_providers": ready,
            "auto_selectable_providers": auto_ready,
            "setup_providers": setup,
            "blocked_providers": blocked,
            "recommended_provider": rec,
        }
        if tier == "host_agent" and items and items[0].get("capability_source"):
            tier_entry["capability_source"] = items[0]["capability_source"]
        tier_options.append(tier_entry)

    return {
        "tier_options": tier_options,
        "candidate_options": candidates_by_tier,
    }


_ALIGNER_SPECS: tuple[dict[str, Any], ...] = (
    {
        "aligner": "ctc",
        "env": "align-ctc",
        "frame_ms": 20,
        "license": "CC-BY-NC-4.0",
        "commercial_ok": False,
        "best_for": "live singing, MV, and word/karaoke timestamps across scripts (via phonetic_tokens)",
    },
    {
        "aligner": "qwen3",
        "env": "align-qwen",
        "model_key": "qwen3-aligner",
        "frame_ms": None,
        "license": "Apache-2.0",
        "commercial_ok": True,
        "languages": ("ar", "de", "en", "es", "fr", "ja", "ko", "pt", "ru", "yue", "zh"),
        "best_for": "commercial speech forced alignment (11 languages) and reference anchor chunking",
    },
    {
        "aligner": "cohere",
        "env": "local-asr",
        "model_key": "cohere-transcribe-2.0",
        "frame_ms": 10,
        "license": "Apache-2.0",
        "commercial_ok": True,
        "languages": ("ar", "de", "el", "en", "es", "fr", "it", "ja", "ko", "nl", "pl", "pt", "vi", "zh"),
        "best_for": "commercial 10ms encoder forced alignment (14 languages)",
    },
    {
        "aligner": "sofa",
        "env": None,
        "frame_ms": None,
        "license": "MIT (code) / model-dependent (weights)",
        "commercial_ok": None,
        "license_note": "source code is MIT; verify the license of your chosen external SOFA model weights and dictionary",
        "best_for": "singing-oriented forced alignment (external SOFA repo/model/dictionary required; verify weight license)",
    },
    {
        "aligner": "dtw",
        "env": None,
        "frame_ms": None,
        "license": "MIT",
        "commercial_ok": True,
        "best_for": "Whisper cross-attention DTW (local-asr) with pure-Python anchor DTW fallback",
    },
    {
        "aligner": "anchor",
        "env": None,
        "frame_ms": None,
        "license": "MIT",
        "commercial_ok": True,
        "best_for": "align coarse multimodal segments (gemini/host_agent) via local Whisper anchors + DTW",
    },
)


def _env_is_installed(cfg: dict[str, Any], env_name: str) -> bool:
    import os

    from .config import expand_path

    root = expand_path(cfg["models"]["env_root"]) / env_name
    py = root / "Scripts" / "python.exe" if os.name == "nt" else root / "bin" / "python"
    return py.is_file()


def build_aligner_options(
    cfg: dict[str, Any],
    *,
    language: str | None = None,
    recommended_aligner: str | None = None,
) -> list[dict[str, Any]]:
    """Build decision options for forced alignment engines (readiness, license, precision, languages)."""
    import os

    allow_noncommercial = bool((cfg.get("policies") or {}).get("allow_noncommercial_models", True))
    base_lang = str(language or "").strip().lower().replace("_", "-").split("-")[0] or None
    if base_lang == "auto":
        base_lang = None

    options: list[dict[str, Any]] = []
    for spec in _ALIGNER_SPECS:
        name = spec["aligner"]
        status = "ready"
        reason: str | None = None
        langs = spec.get("languages")
        if spec["commercial_ok"] is False and not allow_noncommercial:
            status, reason = "blocked", "noncommercial_blocked"
        elif base_lang and langs and base_lang not in langs:
            status, reason = "blocked", "unsupported_language"
        elif name == "sofa":
            models_cfg = cfg.get("models") if isinstance(cfg, dict) else {}
            sofa_dir = str((models_cfg or {}).get("sofa_dir") or os.environ.get("SUBHUE_SOFA_DIR") or "").strip()
            sofa_model = str((models_cfg or {}).get("sofa_model") or os.environ.get("SUBHUE_SOFA_MODEL") or "").strip()
            if not sofa_dir or not sofa_model:
                status, reason = "needs_setup", "missing_sofa_config"
        elif spec.get("env"):
            if not _env_is_installed(cfg, str(spec["env"])):
                status, reason = "needs_setup", "env_not_installed"
            elif spec.get("model_key") and not is_model_cached(cfg, str(spec["model_key"])):
                status, reason = "needs_setup", "model_not_cached"

        entry: dict[str, Any] = {
            "aligner": name,
            "status": status,
            "reason": reason,
            "recommended": recommended_aligner == name,
            "env": spec.get("env"),
            "frame_ms": spec.get("frame_ms"),
            "license": spec["license"],
            "commercial_ok": spec["commercial_ok"],
            "best_for": spec["best_for"],
        }
        if spec.get("license_note"):
            entry["license_note"] = spec["license_note"]
        if langs:
            entry["languages"] = list(langs)
        options.append(entry)

    status_rank = {"ready": 0, "needs_setup": 1, "blocked": 2}
    options.sort(key=lambda o: (status_rank.get(o["status"], 9), 0 if o["recommended"] else 1, o["aligner"]))
    return options
