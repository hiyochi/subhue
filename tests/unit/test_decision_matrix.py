from __future__ import annotations

import copy
from pathlib import Path

import pytest

from subhue.cli import output, plan_cmd
from subhue.core import config as config_mod
from subhue.core.decision_matrix import (
    build_decision_matrix,
    normalize_decided_by,
    normalize_tier,
)
from subhue.schema.response import EXIT_POLICY, EXIT_USAGE, SubhueError


def _fake_envs(tmp_path: Path, *extras: str) -> Path:
    envs = tmp_path / "envs"
    for extra in extras:
        py = envs / extra / ("Scripts/python.exe" if config_mod.os.name == "nt" else "bin/python")
        py.parent.mkdir(parents=True, exist_ok=True)
        py.write_bytes(b"")
    return envs


def _touch_cached_model(cache_dir: Path, repo_id: str) -> None:
    snap = cache_dir / ("models--" + repo_id.replace("/", "--")) / "snapshots" / "abc123"
    snap.mkdir(parents=True, exist_ok=True)
    (snap / "config.json").write_text("{}", encoding="utf-8")


def test_normalize_tier_and_decided_by() -> None:
    assert normalize_tier(None) is None
    assert normalize_tier("auto") is None
    assert normalize_tier("cloud") == "cloud"
    assert normalize_tier("host") == "host_agent"
    assert normalize_tier("host-agent") == "host_agent"
    assert normalize_tier("offline") == "local"
    with pytest.raises(SubhueError) as exc:
        normalize_tier("mars")
    assert exc.value.error_code == "BAD_TIER"
    assert exc.value.exit_code == EXIT_USAGE

    assert normalize_decided_by(None, fallback="agent") == "agent"
    assert normalize_decided_by("human") == "human"
    with pytest.raises(SubhueError) as exc2:
        normalize_decided_by("oracle")
    assert exc2.value.error_code == "BAD_DECIDED_BY"


def test_select_provider_respects_tier_and_mismatch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("SUBHUE_HOST_AGENT_SUPPORTS_AUDIO", raising=False)
    cfg = copy.deepcopy(config_mod.DEFAULTS)
    cfg["models"]["env_root"] = str(_fake_envs(tmp_path, "align-qwen", "local-asr"))
    cache_dir = tmp_path / "cache"
    cfg["models"]["cache_dir"] = str(cache_dir)
    _touch_cached_model(cache_dir, "Qwen/Qwen3-ASR-0.6B")

    _name, concert = config_mod.resolve_profile(cfg, "live_concert")
    chosen_local, _ = config_mod.select_provider_from_chain(cfg, concert, project_dir=tmp_path, tier="local")
    assert chosen_local == "qwen3-asr"

    chosen_host, _ = config_mod.select_provider_from_chain(cfg, concert, project_dir=tmp_path, tier="host_agent")
    assert chosen_host == "host_agent"

    # Profile with no cloud provider still allows explicit --tier cloud (fails cleanly without key).
    monkeypatch.setattr(config_mod, "get_secret", lambda *_a, **_kw: None)
    _name, agent_only = config_mod.resolve_profile(cfg, "live_concert_agent")
    with pytest.raises(SubhueError) as exc_cloud:
        config_mod.select_provider_from_chain(cfg, agent_only, project_dir=tmp_path, tier="cloud")
    assert exc_cloud.value.error_code == "NO_ELIGIBLE_PROVIDER"
    assert exc_cloud.value.exit_code == EXIT_POLICY

    # Explicit provider + conflicting tier raises PROVIDER_TIER_MISMATCH.
    with pytest.raises(SubhueError) as exc_mismatch:
        config_mod.select_provider_from_chain(
            cfg, concert, project_dir=tmp_path, tier="local", explicit_provider="gemini"
        )
    assert exc_mismatch.value.error_code == "PROVIDER_TIER_MISMATCH"


def test_build_decision_matrix_states_and_language_filter(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("DEEPGRAM_API_KEY", raising=False)
    monkeypatch.delenv("ASSEMBLYAI_API_KEY", raising=False)
    monkeypatch.delenv("MOSS_API_KEY", raising=False)
    monkeypatch.setattr(config_mod, "global_config_path", lambda: tmp_path / "no-global.toml")
    cfg = copy.deepcopy(config_mod.DEFAULTS)
    cfg["models"]["env_root"] = str(_fake_envs(tmp_path, "align-qwen", "local-asr"))
    cache_dir = tmp_path / "cache"
    cfg["models"]["cache_dir"] = str(cache_dir)
    _touch_cached_model(cache_dir, "Qwen/Qwen3-ASR-0.6B")
    _touch_cached_model(cache_dir, "Parakeet-Inc/kanaria")

    _name, profile = config_mod.resolve_profile(cfg, "speech")
    matrix = build_decision_matrix(
        cfg,
        profile,
        project_dir=tmp_path,
        language="en",
        no_host_audio=True,
        recommended_provider="qwen3-asr",
    )
    tiers = {t["tier"]: t for t in matrix["tier_options"]}
    assert tiers["cloud"]["status"] == "needs_setup"
    assert tiers["host_agent"]["status"] == "blocked"
    assert tiers["host_agent"]["reason"] == "host_agent_no_audio"
    assert tiers["host_agent"]["capability_source"] == "cli"
    assert matrix["candidate_options"]["host_agent"][0]["capability_source"] == "cli"
    assert tiers["local"]["status"] == "ready"
    assert tiers["local"]["recommended_provider"] == "qwen3-asr"

    local_cands = {c["provider"]: c for c in matrix["candidate_options"]["local"]}
    assert local_cands["qwen3-asr"]["status"] == "ready"
    assert local_cands["kanaria"]["status"] == "blocked"
    assert local_cands["kanaria"]["reason"] == "unsupported_language"

    # Setting GEMINI_API_KEY turns cloud tier ready.
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    matrix2 = build_decision_matrix(cfg, profile, project_dir=tmp_path)
    tiers2 = {t["tier"]: t for t in matrix2["tier_options"]}
    assert tiers2["cloud"]["status"] == "ready"
    assert "gemini" in tiers2["cloud"]["ready_providers"]


def test_plan_and_human_output_include_decision_matrix(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("SUBHUE_HOST_AGENT_SUPPORTS_AUDIO", raising=False)
    cfg = copy.deepcopy(config_mod.DEFAULTS)
    cfg["models"]["env_root"] = str(_fake_envs(tmp_path, "align-qwen", "local-asr"))
    cache_dir = tmp_path / "cache"
    cfg["models"]["cache_dir"] = str(cache_dir)
    _touch_cached_model(cache_dir, "Qwen/Qwen3-ASR-0.6B")
    _touch_cached_model(cache_dir, "Systran/faster-whisper-small")

    monkeypatch.setattr(plan_cmd, "load_config", lambda *_a, **_kw: copy.deepcopy(cfg))
    monkeypatch.setattr(plan_cmd, "project_dir", lambda: tmp_path)

    res = plan_cmd._impl_plan(profile_arg="speech", offline=True)
    assert res["tier"] == "local"
    assert res["recommendation"]["provider"] == "qwen3-asr"
    assert len(res["tier_options"]) == 3
    assert "local" in res["candidate_options"]

    rendered = output._format_plan(res)
    assert "Tiers    cloud=blocked:offline_mode, host_agent=blocked:offline_mode, local=ready" in rendered
    assert "Options  " in rendered
    assert "qwen3-asr:" in rendered
    assert "faster-whisper:" in rendered
    assert "aligner_options" in res
    assert "Aligners " in rendered


def test_build_aligner_options_noncommercial_and_language(tmp_path: Path) -> None:
    from subhue.core.decision_matrix import build_aligner_options

    cfg = copy.deepcopy(config_mod.DEFAULTS)
    cfg["models"]["env_root"] = str(_fake_envs(tmp_path, "align-qwen", "align-ctc", "local-asr"))
    cache_dir = tmp_path / "cache"
    cfg["models"]["cache_dir"] = str(cache_dir)
    _touch_cached_model(cache_dir, "Qwen/Qwen3-ForcedAligner-0.6B")
    _touch_cached_model(cache_dir, "CohereLabs/cohere-transcribe-2.0")

    opts = {o["aligner"]: o for o in build_aligner_options(cfg, language="vi", recommended_aligner="cohere")}
    assert opts["cohere"]["status"] == "ready"
    assert opts["cohere"]["recommended"] is True
    assert opts["qwen3"]["status"] == "blocked"
    assert opts["qwen3"]["reason"] == "unsupported_language"
    assert opts["ctc"]["status"] == "ready"
    assert opts["ctc"]["commercial_ok"] is False

    cfg["policies"]["allow_noncommercial_models"] = False
    opts2 = {o["aligner"]: o for o in build_aligner_options(cfg)}
    assert opts2["ctc"]["status"] == "blocked"
    assert opts2["ctc"]["reason"] == "noncommercial_blocked"
    assert opts2["sofa"]["status"] == "needs_setup"
    assert opts2["sofa"]["reason"] == "missing_sofa_config"
    assert opts2["sofa"]["commercial_ok"] is None
    assert "model-dependent" in opts2["sofa"]["license"]
    assert opts2["sofa"]["license_note"]


def test_batch_manifest_forwards_tier_and_decision_fields(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import json

    from subhue.cli import batch_cmd

    video = tmp_path / "v.mp4"
    video.write_bytes(b"VID")
    manifest = tmp_path / "jobs.json"
    manifest.write_text(
        json.dumps(
            {
                "defaults": {
                    "tier": "local",
                    "no_host_audio": True,
                    "decided_by": "agent",
                    "decision_reason": "test",
                },
                "jobs": [{"video": str(video)}],
            }
        ),
        encoding="utf-8",
    )
    captured_plan: dict[str, object] = {}

    def fake_plan(**kwargs: object) -> dict[str, object]:
        captured_plan.update(kwargs)
        return {"provider": "qwen3-asr", "tier": "local", "display_mode": "original_only"}

    monkeypatch.setattr(batch_cmd.plan_cmd, "_impl_plan", fake_plan)
    monkeypatch.setattr(batch_cmd, "project_dir", lambda: tmp_path)
    res = batch_cmd._impl_batch(manifest=str(manifest), check_only=True)
    assert res["summary"]["ready"] == 1
    assert captured_plan["tier"] == "local"
    assert captured_plan["no_host_audio"] is True


def test_cloud_provider_ordering_consistency_and_custom_priority(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setenv("DEEPGRAM_API_KEY", "dg-test")
    monkeypatch.setenv("ASSEMBLYAI_API_KEY", "aa-test")
    monkeypatch.setenv("MOSS_API_KEY", "moss-test")
    monkeypatch.setattr(config_mod, "global_config_path", lambda: tmp_path / "no-global.toml")

    cfg = copy.deepcopy(config_mod.DEFAULTS)
    _name, speech = config_mod.resolve_profile(cfg, "speech")

    # Default ordering matches PROVIDER_SPECS registration order (deepgram before assemblyai), not alphabetical.
    chosen, _ = config_mod.select_provider_from_chain(cfg, speech, project_dir=tmp_path, tier="cloud")
    assert chosen == "deepgram"
    matrix = build_decision_matrix(cfg, speech, project_dir=tmp_path)
    cloud_tier = next(t for t in matrix["tier_options"] if t["tier"] == "cloud")
    assert cloud_tier["recommended_provider"] == "deepgram"
    ready_cloud = [
        c["provider"] for c in matrix["candidate_options"]["cloud"] if c["status"] == "ready" and c["auto_selectable"]
    ]
    assert ready_cloud == ["deepgram", "assemblyai"]
    moss_entry = next(c for c in matrix["candidate_options"]["cloud"] if c["provider"] == "moss")
    assert moss_entry["reason"] == "explicit_only"
    assert moss_entry["auto_selectable"] is False

    # Custom policies.cloud_provider_priority reorders both selection and decision matrix without bypassing explicit_only.
    cfg["policies"]["cloud_provider_priority"] = ["moss", "assemblyai", "deepgram"]
    chosen_prio, skipped_prio = config_mod.select_provider_from_chain(cfg, speech, project_dir=tmp_path, tier="cloud")
    assert chosen_prio == "assemblyai"
    assert {"provider": "moss", "reason": "explicit_only"} in skipped_prio
    matrix_prio = build_decision_matrix(cfg, speech, project_dir=tmp_path)
    cloud_tier_prio = next(t for t in matrix_prio["tier_options"] if t["tier"] == "cloud")
    assert cloud_tier_prio["recommended_provider"] == "assemblyai"
    ready_cloud_prio = [
        c["provider"]
        for c in matrix_prio["candidate_options"]["cloud"]
        if c["status"] == "ready" and c["auto_selectable"]
    ]
    assert ready_cloud_prio == ["assemblyai", "deepgram"]
