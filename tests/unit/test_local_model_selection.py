from __future__ import annotations

import copy
from pathlib import Path

import pytest

from subhue.cli import output, pipeline_cmd
from subhue.core import config as config_mod
from subhue.core import local_select
from subhue.providers.qwen_asr import select_qwen_asr_model
from subhue.schema.response import SubhueError


def _fake_env_root(tmp_path: Path, *extras: str) -> Path:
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


def test_select_provider_prefers_installed_and_cached_local(tmp_path: Path) -> None:
    cfg = copy.deepcopy(config_mod.DEFAULTS)
    cfg["models"]["env_root"] = str(_fake_env_root(tmp_path, "align-qwen", "local-asr"))
    cache_dir = tmp_path / "cache"
    cfg["models"]["cache_dir"] = str(cache_dir)
    # Only faster-whisper model is cached; qwen3-asr env is installed without weights.
    _touch_cached_model(cache_dir, "Systran/faster-whisper-small")

    profile = {"provider_chain": ["qwen3-asr", "faster-whisper"]}
    chosen, skipped = config_mod.select_provider_from_chain(cfg, profile, project_dir=tmp_path, offline=True)
    assert chosen == "faster-whisper"
    assert {"provider": "qwen3-asr", "reason": "model_not_cached"} in skipped


def test_select_provider_falls_back_to_installed_when_none_cached(tmp_path: Path) -> None:
    cfg = copy.deepcopy(config_mod.DEFAULTS)
    cfg["models"]["env_root"] = str(_fake_env_root(tmp_path, "align-qwen", "local-asr"))
    cfg["models"]["cache_dir"] = str(tmp_path / "empty-cache")

    profile = {"provider_chain": ["qwen3-asr", "faster-whisper"]}
    chosen, skipped = config_mod.select_provider_from_chain(cfg, profile, project_dir=tmp_path, offline=True)
    assert chosen == "qwen3-asr"
    assert any(s["reason"] == "model_not_cached" for s in skipped)


def test_select_provider_language_filter_skips_incompatible(tmp_path: Path) -> None:
    cfg = copy.deepcopy(config_mod.DEFAULTS)
    cfg["models"]["env_root"] = str(_fake_env_root(tmp_path, "local-asr", "align-qwen"))
    cache_dir = tmp_path / "cache"
    cfg["models"]["cache_dir"] = str(cache_dir)
    _touch_cached_model(cache_dir, "third-intelligence/Haas-ja-v1.5-ONNX")
    _touch_cached_model(cache_dir, "Parakeet-Inc/kanaria")
    _touch_cached_model(cache_dir, "Qwen/Qwen3-ASR-0.6B")

    _name, profile = config_mod.resolve_profile(cfg, "ja_speech_local")
    chosen, skipped = config_mod.select_provider_from_chain(
        cfg, profile, project_dir=tmp_path, offline=True, language="en"
    )
    assert chosen == "qwen3-asr"
    assert {"provider": "haas-ja", "reason": "unsupported_language"} in skipped
    assert {"provider": "kanaria", "reason": "unsupported_language"} in skipped


def test_cli_model_overrides_defaults_qwen_asr_model(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = copy.deepcopy(config_mod.DEFAULTS)
    cfg["models"]["env_root"] = str(_fake_env_root(tmp_path, "align-qwen"))
    cfg["models"]["cache_dir"] = str(tmp_path / "cache")
    cfg["defaults"]["qwen_asr_model"] = "qwen3-asr-0.6b"
    monkeypatch.setattr(pipeline_cmd, "project_dir", lambda: tmp_path)

    _name, profile, _skipped = pipeline_cmd._resolve_profile_cfg(
        cfg, "podcast", "qwen3-asr", "qwen3-asr-1.7b", offline=True
    )
    assert select_qwen_asr_model(profile) == "Qwen/Qwen3-ASR-1.7B"
    assert profile["selected_model"] == "qwen3-asr-1.7b"
    assert profile["selection_reason"] == "explicit_flag"


def test_hardware_and_cache_aware_default_tiering(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = copy.deepcopy(config_mod.DEFAULTS)
    cache_dir = tmp_path / "cache"
    cfg["models"]["cache_dir"] = str(cache_dir)
    _touch_cached_model(cache_dir, "Qwen/Qwen3-ASR-1.7B")
    _touch_cached_model(cache_dir, "mobiuslabsgmbh/faster-whisper-large-v3-turbo")

    monkeypatch.setattr(local_select, "_has_capable_cuda", lambda _cfg: True)
    qwen_prof: dict[str, object] = {}
    qwen_sel = local_select.resolve_local_model_selection(cfg, qwen_prof, "qwen3-asr")
    assert qwen_sel == {"provider": "qwen3-asr", "model": "qwen3-asr-1.7b", "reason": "cached+cuda"}

    fw_prof: dict[str, object] = {}
    fw_sel = local_select.resolve_local_model_selection(cfg, fw_prof, "faster-whisper")
    assert fw_sel == {"provider": "faster-whisper", "model": "large-v3-turbo", "reason": "cached+cuda"}

    # `minimal` policy keeps lightweight defaults even with CUDA + cached large models.
    cfg_min = copy.deepcopy(cfg)
    cfg_min["defaults"]["local_model_selection"] = "minimal"
    assert local_select.resolve_local_model_selection(cfg_min, {}, "qwen3-asr")["model"] == "qwen3-asr-0.6b"
    assert local_select.resolve_local_model_selection(cfg_min, {}, "faster-whisper")["model"] == "small"

    # Without CUDA, `auto` falls back to lightweight defaults.
    monkeypatch.setattr(local_select, "_has_capable_cuda", lambda _cfg: False)
    assert local_select.resolve_local_model_selection(cfg, {}, "qwen3-asr")["model"] == "qwen3-asr-0.6b"
    assert local_select.resolve_local_model_selection(cfg, {}, "faster-whisper")["model"] == "small"


def test_builtin_local_profiles_and_model_validation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = copy.deepcopy(config_mod.DEFAULTS)
    monkeypatch.setattr(pipeline_cmd, "project_dir", lambda: tmp_path)

    zh_name, zh_prof = config_mod.resolve_profile(cfg, "zh_meeting_local")
    assert zh_name == "zh_meeting_local"
    assert zh_prof["provider_chain"] == ["moss-local", "funasr", "qwen3-asr"]

    ja_name, ja_prof = config_mod.resolve_profile(cfg, "ja_speech_local")
    assert ja_name == "ja_speech_local"
    assert ja_prof["provider_chain"] == ["haas-ja", "kanaria", "qwen3-asr"]

    with pytest.raises(SubhueError) as exc_fw:
        pipeline_cmd._resolve_profile_cfg(cfg, "speech", "faster-whisper", "not-a-model", offline=True)
    assert exc_fw.value.error_code == "UNKNOWN_MODEL"

    with pytest.raises(SubhueError) as exc_fa:
        pipeline_cmd._resolve_profile_cfg(cfg, "speech", "funasr", "bad-funasr-model", offline=True)
    assert exc_fa.value.error_code == "UNKNOWN_MODEL"


def test_plan_human_shows_selected_model_and_reason() -> None:
    text = output._format_plan(
        {
            "ready": True,
            "profile": "speech",
            "provider": "qwen3-asr",
            "selected_model": "qwen3-asr-1.7b",
            "selection_reason": "cached+cuda",
            "provider_tier": "local",
            "modality": "audio",
            "data_policy": {"will_upload_media": False, "recipient": "local (no media upload)"},
            "align_mode": "direct",
            "aligner": "qwen3",
            "skipped_providers": [{"provider": "gemini", "reason": "offline_mode"}],
        }
    )
    assert "Model    qwen3-asr-1.7b (cached+cuda)" in text
