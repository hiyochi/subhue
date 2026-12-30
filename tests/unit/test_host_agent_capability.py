from __future__ import annotations

import copy
from pathlib import Path

import pytest

from subhue.cli import output, plan_cmd
from subhue.core import config as config_mod
from subhue.schema.response import EXIT_POLICY, SubhueError


def _make_fake_env(tmp_path: Path, extra: str) -> Path:
    envs = tmp_path / "envs"
    py = envs / extra / ("Scripts/python.exe" if config_mod.os.name == "nt" else "bin/python")
    py.parent.mkdir(parents=True, exist_ok=True)
    py.write_bytes(b"")
    return envs


def _touch_cached_model(cache_dir: Path, repo_id: str) -> None:
    snap = cache_dir / ("models--" + repo_id.replace("/", "--")) / "snapshots" / "abc123"
    snap.mkdir(parents=True, exist_ok=True)
    (snap / "config.json").write_text("{}", encoding="utf-8")


def test_host_agent_supports_audio_precedence(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = copy.deepcopy(config_mod.DEFAULTS)
    monkeypatch.delenv("SUBHUE_HOST_AGENT_SUPPORTS_AUDIO", raising=False)
    monkeypatch.setattr(config_mod, "global_config_path", lambda: tmp_path / "no-global.toml")
    assert config_mod.host_agent_supports_audio(cfg) is True
    assert config_mod.host_agent_audio_capability(cfg) == (True, "assumed")

    cfg["policies"]["host_agent_supports_audio"] = False
    assert config_mod.host_agent_supports_audio(cfg) is False
    assert config_mod.host_agent_audio_capability(cfg) == (False, "config")

    monkeypatch.setenv("SUBHUE_HOST_AGENT_SUPPORTS_AUDIO", "1")
    assert config_mod.host_agent_supports_audio(cfg) is True
    assert config_mod.host_agent_audio_capability(cfg) == (True, "env")

    assert config_mod.host_agent_supports_audio(cfg, cli_no_host_audio=True) is False
    assert config_mod.host_agent_audio_capability(cfg, cli_no_host_audio=True) == (False, "cli")

    # Explicit config.toml setting host_agent_supports_audio = true marks source as "config".
    monkeypatch.delenv("SUBHUE_HOST_AGENT_SUPPORTS_AUDIO", raising=False)
    (tmp_path / "config.toml").write_text("[policies]\nhost_agent_supports_audio = true\n", encoding="utf-8")
    loaded = config_mod.load_config(tmp_path)
    assert config_mod.host_agent_audio_capability(loaded) == (True, "config")


def test_plan_audio_assumed_note_and_human_output(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("SUBHUE_HOST_AGENT_SUPPORTS_AUDIO", raising=False)
    monkeypatch.setattr(config_mod, "global_config_path", lambda: tmp_path / "no-global.toml")
    monkeypatch.setattr(plan_cmd, "project_dir", lambda: tmp_path)

    # 1) Unconfigured host_agent when another provider is chosen still warns and formats cleanly.
    res_other = plan_cmd._impl_plan(profile_arg="speech")
    assert res_other["provider"] != "host_agent"
    assert any(n.get("kind") == "host_agent_audio_assumed" for n in res_other["authorization_notes"])
    tiers_other = {t["tier"]: t for t in res_other["tier_options"]}
    assert tiers_other["host_agent"]["capability_source"] == "assumed"
    rendered = output._format_plan(res_other)
    assert "host_agent=ready(assumed)" in rendered
    assert "Notes:" in rendered
    assert "[host_agent_audio_assumed]" in rendered

    # 2) Explicit config.toml suppresses host_agent_audio_assumed even without env var.
    (tmp_path / "config.toml").write_text("[policies]\nhost_agent_supports_audio = true\n", encoding="utf-8")
    res_cfg = plan_cmd._impl_plan(profile_arg="commentary", provider="host_agent")
    assert not any(n.get("kind") == "host_agent_audio_assumed" for n in res_cfg["authorization_notes"])
    tiers_cfg = {t["tier"]: t for t in res_cfg["tier_options"]}
    assert tiers_cfg["host_agent"]["capability_source"] == "config"
    assert "host_agent=ready(assumed)" not in output._format_plan(res_cfg)

    # 3) Offline mode suppresses host_agent_audio_assumed.
    (tmp_path / "config.toml").unlink()
    res_offline = plan_cmd._impl_plan(profile_arg="speech", offline=True)
    assert not any(n.get("kind") == "host_agent_audio_assumed" for n in res_offline["authorization_notes"])


def test_select_provider_skips_host_agent_without_audio(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("SUBHUE_HOST_AGENT_SUPPORTS_AUDIO", raising=False)
    cfg = copy.deepcopy(config_mod.DEFAULTS)
    cfg["models"]["env_root"] = str(_make_fake_env(tmp_path, "align-qwen"))
    cache_dir = tmp_path / "cache"
    cfg["models"]["cache_dir"] = str(cache_dir)
    _touch_cached_model(cache_dir, "Qwen/Qwen3-ASR-0.6B")

    _name, concert = config_mod.resolve_profile(cfg, "live_concert")
    chosen, skipped = config_mod.select_provider_from_chain(cfg, concert, project_dir=tmp_path, no_host_audio=True)
    assert chosen == "qwen3-asr"
    assert {"provider": "host_agent", "reason": "host_agent_no_audio"} in skipped


def test_select_provider_raises_with_alternatives_when_only_host_agent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("SUBHUE_HOST_AGENT_SUPPORTS_AUDIO", raising=False)
    cfg = copy.deepcopy(config_mod.DEFAULTS)
    _name, agent_profile = config_mod.resolve_profile(cfg, "live_concert_agent")
    with pytest.raises(SubhueError) as exc:
        config_mod.select_provider_from_chain(cfg, agent_profile, project_dir=tmp_path, no_host_audio=True)
    assert exc.value.error_code == "NO_ELIGIBLE_PROVIDER"
    assert exc.value.exit_code == EXIT_POLICY
    assert "alternatives" in exc.value.details
    assert "import_transcript_or_ref" in exc.value.details["alternatives"]


def test_plan_gates_missing_local_env_and_model_when_no_host_audio(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("SUBHUE_HOST_AGENT_SUPPORTS_AUDIO", raising=False)
    cfg = copy.deepcopy(config_mod.DEFAULTS)
    cfg["models"]["env_root"] = str(tmp_path / "missing-envs")
    cfg["models"]["cache_dir"] = str(tmp_path / "missing-cache")

    monkeypatch.setattr(plan_cmd, "load_config", lambda *_a, **_kw: copy.deepcopy(cfg))
    monkeypatch.setattr(plan_cmd, "project_dir", lambda: tmp_path)

    res = plan_cmd._impl_plan(profile_arg="live_concert", no_host_audio=True)
    assert res["provider"] == "qwen3-asr"
    assert any(s["reason"] == "host_agent_no_audio" for s in res["skipped_providers"])
    gates = {g["gate"]: g for g in res["gate_checks"]}
    assert gates["local_asr_ready"]["status"] == "confirm"
    assert "import-transcript" in gates["local_asr_ready"]["fix"]

    with pytest.raises(SubhueError) as exc:
        plan_cmd._impl_plan(profile_arg="live_concert", no_host_audio=True, check=True)
    assert exc.value.error_code == "UNATTENDED_GATE_BLOCKED"

    # With env installed but no model weights cached, report `local_model_cached`.
    cfg["models"]["env_root"] = str(_make_fake_env(tmp_path, "align-qwen"))
    res2 = plan_cmd._impl_plan(profile_arg="live_concert", no_host_audio=True)
    gates2 = {g["gate"]: g for g in res2["gate_checks"]}
    assert gates2["local_model_cached"]["status"] == "confirm"
    assert "models pull" in gates2["local_model_cached"]["fix"]
