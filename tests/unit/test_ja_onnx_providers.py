from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from subhue.cli.pipeline_cmd import _provider_for
from subhue.core import worker
from subhue.core.config import DEFAULTS, LOCAL_PROVIDER_ENVS
from subhue.core.runner import MODEL_REGISTRY
from subhue.providers.base import ProviderContext
from subhue.providers.haas_ja import HaasJaProvider, _find_haas_model_dir, _find_haas_runner_dir
from subhue.providers.kanaria import KanariaProvider
from subhue.schema.response import EXIT_DEPENDENCY, SubhueError


def test_kanaria_and_haas_registered():
    assert MODEL_REGISTRY["kanaria"]["repo_id"] == "Parakeet-Inc/kanaria"
    assert MODEL_REGISTRY["kanaria"]["env"] == "local-asr"
    assert "onnx/v1_0/encoder.q8.onnx" in MODEL_REGISTRY["kanaria"]["allow_patterns"]
    assert MODEL_REGISTRY["haas-ja-v1.5-int8"]["repo_id"] == "third-intelligence/Haas-ja-v1.5-ONNX"
    assert MODEL_REGISTRY["haas-ja-v1.5-int8"]["env"] == "local-asr"
    assert LOCAL_PROVIDER_ENVS["kanaria"] == "local-asr"
    assert LOCAL_PROVIDER_ENVS["haas-ja"] == "local-asr"
    assert "transcribe_kanaria" in worker.TASKS
    assert worker._MODEL_PULL_NAMES["Parakeet-Inc/kanaria"] == "kanaria"
    assert worker._MODEL_PULL_NAMES["third-intelligence/Haas-ja-v1.5-ONNX"] == "haas-ja-v1.5-int8"


def test_kanaria_provider_wiring(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    audio = tmp_path / "ja.wav"
    audio.write_bytes(b"RIFF")

    captured: dict[str, Any] = {}

    def fake_run_worker(extra: str, task: str, payload: dict[str, Any], cfg: dict[str, Any], timeout: int = 0):
        captured["extra"] = extra
        captured["task"] = task
        captured["payload"] = payload
        return {
            "segments": [
                {
                    "start_ms": 0,
                    "end_ms": 2000,
                    "text": "こんにちは",
                    "words": [{"text": "こんにちは", "start_ms": 120, "end_ms": 960}],
                }
            ],
            "chunks": 1,
            "model": "Parakeet-Inc/kanaria",
        }

    monkeypatch.setattr("subhue.providers.kanaria.prepare_analysis_audio", lambda ctx: (audio, False))
    monkeypatch.setattr("subhue.providers.kanaria.diarize_provider_output", lambda ctx, a, out: out)
    monkeypatch.setattr("subhue.providers.kanaria.run_worker", fake_run_worker)

    provider = _provider_for("kanaria", DEFAULTS)
    assert isinstance(provider, KanariaProvider)
    ctx = ProviderContext(
        cfg=DEFAULTS,
        profile={},
        workspace_dir=tmp_path,
        media_path=audio,
        media={"duration_ms": 2000},
        profile_name="podcast",
        project_dir=tmp_path,
        extra={"language": "ja", "keyterms": ["TestTerm"]},
    )
    out = provider.transcribe(ctx)
    assert captured["extra"] == "local-asr"
    assert captured["task"] == "transcribe_kanaria"
    assert out.provider == "kanaria"
    assert out.primary_language == "ja"
    assert out.capabilities["has_word_timestamps"] is True
    assert out.report["keyterms_ignored_reason"] == "kanaria does not support hotwords/keyterms"
    assert out.segments[0].text == "こんにちは"


def test_haas_ja_provider_missing_and_mocked(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    audio = tmp_path / "ja.wav"
    audio.write_bytes(b"RIFF")

    provider = _provider_for("haas-ja", DEFAULTS)
    assert isinstance(provider, HaasJaProvider)
    monkeypatch.setattr("subhue.providers.haas_ja.prepare_analysis_audio", lambda ctx: (audio, False))
    monkeypatch.setattr("subhue.providers.haas_ja.diarize_provider_output", lambda ctx, a, out: out)

    ctx = ProviderContext(
        cfg={**DEFAULTS, "models": {**DEFAULTS["models"], "haas_model_dir": str(tmp_path / "missing")}},
        profile={},
        workspace_dir=tmp_path,
        media_path=audio,
        media={"duration_ms": 5000},
        profile_name="podcast",
        project_dir=tmp_path,
        extra={"language": "ja"},
    )
    with pytest.raises(SubhueError) as exc:
        provider.transcribe(ctx)
    assert exc.value.error_code == "MODEL_NOT_CACHED"
    assert exc.value.exit_code == EXIT_DEPENDENCY

    model_dir = tmp_path / "Haas-ja-v1.5-int8"
    model_dir.mkdir()
    runner_dir = tmp_path / "Haas-ASR"
    (runner_dir / "ondevice" / "onnx").mkdir(parents=True)
    (runner_dir / "ondevice" / "onnx" / "run.py").write_text("", encoding="utf-8")
    fake_py = tmp_path / "python.exe"
    fake_py.write_text("", encoding="utf-8")

    cfg = {
        **DEFAULTS,
        "models": {
            **DEFAULTS["models"],
            "haas_model_dir": str(model_dir),
            "haas_asr_dir": str(runner_dir),
        },
    }
    assert _find_haas_model_dir(cfg) == model_dir
    assert _find_haas_runner_dir(cfg) == runner_dir

    captured_cmd: list[str] = []

    def fake_run(cmd, **kwargs):
        captured_cmd.extend(cmd)
        return type("Proc", (), {"returncode": 0, "stdout": "皆さんこんにちは。\n", "stderr": ""})()

    monkeypatch.setattr("subhue.providers.haas_ja.env_python", lambda c, g: fake_py)
    monkeypatch.setattr("subhue.providers.haas_ja.subprocess.run", fake_run)

    ctx2 = ProviderContext(
        cfg=cfg,
        profile={"haas_mode": "intended"},
        workspace_dir=tmp_path,
        media_path=audio,
        media={"duration_ms": 5000},
        profile_name="podcast",
        project_dir=tmp_path,
        extra={"language": "ja", "keyterms": ["Ave Mujica=アベムジカ"]},
    )
    out = provider.transcribe(ctx2)
    assert "--mode" in captured_cmd and "intended" in captured_cmd
    assert "--word" in captured_cmd and "Ave Mujica=アベムジカ" in captured_cmd
    assert out.provider == "haas-ja"
    assert out.segments[0].text == "皆さんこんにちは。"
    assert out.report["keyterms_applied"] == 1
