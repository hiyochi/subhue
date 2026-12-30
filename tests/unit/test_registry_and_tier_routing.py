from __future__ import annotations

import copy
from pathlib import Path

import pytest

from subhue.cli import plan_cmd
from subhue.core import config as config_mod
from subhue.core import local_select
from subhue.core.decision_matrix import build_decision_matrix
from subhue.providers.registry import (
    PROVIDER_SPECS,
    get_provider_spec,
    provider_default_models_map,
    provider_language_allowlist_map,
    provider_model_keys_map,
    provider_profile_model_key_map,
    provider_recipients_map,
    provider_stability_map,
)
from subhue.schema.response import EXIT_POLICY, SubhueError


def test_registry_is_single_source_of_truth() -> None:
    assert local_select.PROVIDER_DEFAULT_MODEL_KEYS == provider_model_keys_map()
    assert local_select.PROVIDER_LANGUAGE_ALLOWLIST == provider_language_allowlist_map()
    assert local_select._PROVIDER_MODEL_PROFILE_KEYS == provider_profile_model_key_map()
    assert local_select._PROVIDER_DEFAULT_MODELS == provider_default_models_map()
    assert plan_cmd.PROVIDER_TIERS == provider_stability_map()
    assert plan_cmd.PROVIDER_RECIPIENTS == provider_recipients_map()
    assert local_select._PROVIDER_DEFAULT_MODELS["faster-whisper"] == "small"
    assert local_select._PROVIDER_DEFAULT_MODELS["qwen3-asr"] == "qwen3-asr-0.6b"

    moss_spec = get_provider_spec("moss")
    assert moss_spec is not None
    assert moss_spec.explicit_only is True
    assert moss_spec.stability == "beta"
    moss_local_spec = get_provider_spec("moss-local")
    assert moss_local_spec is not None
    assert moss_local_spec.stability == "beta"
    assert all(s.stability in {"stable", "beta", "experimental"} for s in PROVIDER_SPECS)


def test_tier_cloud_unified_expansion_and_explicit_only_boundary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = copy.deepcopy(config_mod.DEFAULTS)
    secrets: dict[str, str] = {"MOSS_API_KEY": "moss-secret"}
    monkeypatch.setattr(config_mod, "get_secret", lambda name, _proj=None: secrets.get(name))

    # Both live_concert and speech refuse to auto-select explicit-only `moss` under --tier cloud.
    for prof_name in ("live_concert", "speech"):
        _name, prof = config_mod.resolve_profile(cfg, prof_name)
        with pytest.raises(SubhueError) as exc:
            config_mod.select_provider_from_chain(cfg, prof, project_dir=tmp_path, tier="cloud")
        assert exc.value.error_code == "NO_ELIGIBLE_PROVIDER"
        assert exc.value.exit_code == EXIT_POLICY
        assert {"provider": "moss", "reason": "explicit_only"} in exc.value.details["skipped"]
        assert exc.value.hint is not None
        assert "allowed_cloud_providers" in exc.value.hint

    # Adding DEEPGRAM_API_KEY works uniformly on BOTH live_concert and speech under --tier cloud.
    secrets["DEEPGRAM_API_KEY"] = "dg-secret"
    for prof_name in ("live_concert", "speech"):
        _name, prof = config_mod.resolve_profile(cfg, prof_name)
        chosen, skipped = config_mod.select_provider_from_chain(cfg, prof, project_dir=tmp_path, tier="cloud")
        assert chosen == "deepgram"
        assert {"provider": "gemini", "reason": "missing_GEMINI_API_KEY"} in skipped

    # Explicit --provider moss always works.
    _name, concert = config_mod.resolve_profile(cfg, "live_concert")
    chosen_exp, _ = config_mod.select_provider_from_chain(
        cfg, concert, project_dir=tmp_path, explicit_provider="moss", tier="cloud"
    )
    assert chosen_exp == "moss"

    # Putting moss in a profile's provider_chain explicitly allows it.
    custom_prof = {"provider_chain": ["gemini", "moss", "qwen3-asr"]}
    chosen_chain, _ = config_mod.select_provider_from_chain(cfg, custom_prof, project_dir=tmp_path, tier="cloud")
    assert chosen_chain == "moss"

    # Setting allowed_cloud_providers unlocks moss AND blocks unlisted providers (even with key).
    secrets["GEMINI_API_KEY"] = "gem-secret"
    cfg["policies"]["allowed_cloud_providers"] = ["moss"]
    chosen_allow, skipped_allow = config_mod.select_provider_from_chain(
        cfg, concert, project_dir=tmp_path, tier="cloud"
    )
    assert chosen_allow == "moss"
    assert {"provider": "gemini", "reason": "not_in_allowed_cloud_providers"} in skipped_allow


def test_decision_matrix_marks_explicit_only_cloud_key(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = copy.deepcopy(config_mod.DEFAULTS)
    secrets = {"MOSS_API_KEY": "moss-secret"}
    monkeypatch.setattr(config_mod, "get_secret", lambda name, _proj=None: secrets.get(name))

    _name, concert = config_mod.resolve_profile(cfg, "live_concert")
    matrix = build_decision_matrix(cfg, concert, project_dir=tmp_path, no_host_audio=True)
    tiers = {t["tier"]: t for t in matrix["tier_options"]}
    assert tiers["cloud"]["status"] == "needs_setup"
    assert tiers["cloud"]["reason"] == "explicit_only"
    assert tiers["cloud"]["ready_providers"] == ["moss"]
    assert tiers["cloud"]["auto_selectable_providers"] == []

    cloud_cands = {c["provider"]: c for c in matrix["candidate_options"]["cloud"]}
    assert cloud_cands["moss"]["status"] == "ready"
    assert cloud_cands["moss"]["reason"] == "explicit_only"
    assert cloud_cands["moss"]["auto_selectable"] is False

    # Allowlisting moss turns cloud tier fully ready and auto_selectable.
    cfg["policies"]["allowed_cloud_providers"] = ["moss"]
    matrix2 = build_decision_matrix(cfg, concert, project_dir=tmp_path, no_host_audio=True)
    tiers2 = {t["tier"]: t for t in matrix2["tier_options"]}
    assert tiers2["cloud"]["status"] == "ready"
    assert tiers2["cloud"]["auto_selectable_providers"] == ["moss"]
    cloud_cands2 = {c["provider"]: c for c in matrix2["candidate_options"]["cloud"]}
    assert cloud_cands2["gemini"]["status"] == "blocked"
    assert cloud_cands2["gemini"]["reason"] == "not_in_allowed_cloud_providers"


def test_cloud_recommendations_respect_allowlist(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = copy.deepcopy(config_mod.DEFAULTS)
    monkeypatch.setattr(config_mod, "get_secret", lambda *_a, **_kw: None)

    cfg["policies"]["allowed_cloud_providers"] = ["deepgram"]
    recs = config_mod.build_cloud_asr_recommendations(
        cfg,
        project_dir=tmp_path,
        profile_name="live_concert",
        skipped_providers=[{"provider": "gemini", "reason": "missing_GEMINI_API_KEY"}],
    )
    assert recs == []

    cfg["policies"]["allowed_cloud_providers"] = ["moss"]
    recs_moss = config_mod.build_cloud_asr_recommendations(
        cfg,
        project_dir=tmp_path,
        profile_name="live_concert",
    )
    assert [r["provider"] for r in recs_moss] == ["moss"]
