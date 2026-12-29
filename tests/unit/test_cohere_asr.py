from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from subhue.cli.pipeline_cmd import _provider_for, _resolve_profile_cfg
from subhue.core.config import DEFAULTS, LOCAL_PROVIDER_ENVS, resolve_profile_dict
from subhue.core.runner import ENV_GROUPS, MODEL_REGISTRY
from subhue.core.worker import TASKS
from subhue.core.workers.common import _resolve_cohere_asr_repo, _resolve_hf_model_path
from subhue.providers.base import ProviderContext
from subhue.providers.cohere_asr import (
    DEFAULT_COHERE_ASR_MODEL,
    CohereAsrProvider,
    group_cohere_words_into_segments,
    normalize_cohere_language,
    resolve_cohere_asr_model,
    restore_words_from_full_text,
    select_cohere_asr_model,
)
from subhue.schema.response import EXIT_USAGE, SubhueError


def test_cohere_model_aliases_and_registry(tmp_path: Path):
    assert DEFAULT_COHERE_ASR_MODEL == "CohereLabs/cohere-transcribe-2.0"
    assert resolve_cohere_asr_model("2b") == "CohereLabs/cohere-transcribe-2.0"
    assert resolve_cohere_asr_model("cohere-transcribe-2.0") == "CohereLabs/cohere-transcribe-2.0"
    assert resolve_cohere_asr_model("nano") == "CohereLabs/cohere-transcribe-2.0-nano"
    assert resolve_cohere_asr_model("cohere-nano") == "CohereLabs/cohere-transcribe-2.0-nano"
    assert resolve_cohere_asr_model("CohereLabs/custom-model") == "CohereLabs/custom-model"
    assert resolve_cohere_asr_model("unknown-model") is None
    assert resolve_cohere_asr_model(str(tmp_path)) == str(tmp_path)

    assert select_cohere_asr_model({}) == DEFAULT_COHERE_ASR_MODEL
    assert select_cohere_asr_model({"model": "nano"}) == "CohereLabs/cohere-transcribe-2.0-nano"
    assert select_cohere_asr_model({"cohere_asr_model": "cohere-2b", "model": "nano"}) == DEFAULT_COHERE_ASR_MODEL

    assert _resolve_cohere_asr_repo("nano") == "CohereLabs/cohere-transcribe-2.0-nano"
    assert _resolve_cohere_asr_repo("") == DEFAULT_COHERE_ASR_MODEL

    assert MODEL_REGISTRY["cohere-transcribe-2.0"]["env"] == "local-asr"
    assert MODEL_REGISTRY["cohere-transcribe-2.0-nano"]["env"] == "local-asr"
    assert any(p.startswith("transformers>=") for p in ENV_GROUPS["local-asr"]["packages"])
    assert "soundfile" in ENV_GROUPS["local-asr"]["packages"]
    assert LOCAL_PROVIDER_ENVS["cohere-asr"] == "local-asr"
    assert "transcribe_cohere_asr" in TASKS
    assert "cohere-asr" in DEFAULTS["profiles"]["speech"]["provider_chain"]
    assert "cohere-asr" in resolve_profile_dict(DEFAULTS["profiles"], "podcast")["provider_chain"]
    assert "cohere-asr" in DEFAULTS["profiles"]["variety_drama"]["provider_chain"]


def test_cohere_language_normalization():
    assert normalize_cohere_language(None) is None
    assert normalize_cohere_language("auto") is None
    assert normalize_cohere_language("  ") is None
    assert normalize_cohere_language("ja") == "ja"
    assert normalize_cohere_language("zh-CN") == "zh"
    assert normalize_cohere_language("en_US") == "en"
    with pytest.raises(SubhueError) as exc:
        normalize_cohere_language("ru")
    assert exc.value.error_code == "COHERE_UNSUPPORTED_LANGUAGE"
    assert exc.value.exit_code == EXIT_USAGE


def test_group_cohere_words_cjk_and_gap_split():
    words = [
        {"text": "皆", "start_ms": 100, "end_ms": 260, "confidence": None},
        {"text": "さん", "start_ms": 260, "end_ms": 500, "confidence": None},
        {"text": "こ", "start_ms": 500, "end_ms": 620, "confidence": None},
        {"text": "んにちは", "start_ms": 620, "end_ms": 1100, "confidence": None},
        {"text": "次", "start_ms": 2200, "end_ms": 2400, "confidence": None},
        {"text": "です。", "start_ms": 2400, "end_ms": 2800, "confidence": None},
        {"text": "終", "start_ms": 2850, "end_ms": 3000, "confidence": None},
        {"text": "わり", "start_ms": 3000, "end_ms": 3300, "confidence": None},
    ]
    segs = group_cohere_words_into_segments(words, language="ja")
    assert [s.text for s in segs] == ["皆さんこんにちは", "次です。", "終わり"]
    assert segs[0].start_ms == 100 and segs[0].end_ms == 1100
    assert segs[1].start_ms == 2200 and segs[1].end_ms == 2800
    assert segs[2].start_ms == 2850 and segs[2].end_ms == 3300
    assert len(segs[0].words) == 4


def test_group_cohere_words_latin_and_fallback():
    words = [
        {"text": "Hello", "start_ms": 100, "end_ms": 400, "confidence": None},
        {"text": "world!", "start_ms": 410, "end_ms": 800, "confidence": None},
        {"text": "Next", "start_ms": 850, "end_ms": 1100, "confidence": None},
        {"text": "line.", "start_ms": 1120, "end_ms": 1500, "confidence": None},
    ]
    segs = group_cohere_words_into_segments(words, language="en")
    assert [s.text for s in segs] == ["Hello world!", "Next line."]

    fallback = group_cohere_words_into_segments([], fallback_text="fallback only", duration_ms=5000, language="en")
    assert len(fallback) == 1
    assert fallback[0].text == "fallback only"
    assert fallback[0].end_ms == 5000


def test_group_cohere_words_backtracks_to_pause_gap():
    words = [
        {"text": "あいうえおかきくけこさしす", "start_ms": 0, "end_ms": 1000, "confidence": None},
        {"text": "せそたちつて", "start_ms": 1000, "end_ms": 1500, "confidence": None},
        # Clear 250ms breath gap inside the second half
        {"text": "なにぬねのはひふへほまみ", "start_ms": 1750, "end_ms": 2500, "confidence": None},
        {"text": "むめも", "start_ms": 2500, "end_ms": 2800, "confidence": None},
    ]
    segs = group_cohere_words_into_segments(words, language="ja")
    assert segs[0].text == "あいうえおかきくけこさしすせそたちつて"
    assert segs[1].text == "なにぬねのはひふへほまみむめも"


def test_restore_words_from_full_text_recovers_rare_kanji_and_punctuation():
    words = [
        {"text": "若葉", "start_ms": 3000, "end_ms": 3400, "confidence": None},
        {"text": "美", "start_ms": 3600, "end_ms": 3800, "confidence": None},
        {"text": "役の", "start_ms": 3800, "end_ms": 4200, "confidence": None},
        {"text": "渡", "start_ms": 4200, "end_ms": 4400, "confidence": None},
        {"text": "ゆずきです", "start_ms": 4500, "end_ms": 5200, "confidence": None},
        {"text": "今の", "start_ms": 5400, "end_ms": 5700, "confidence": None},
        {"text": "アベムジカ", "start_ms": 5700, "end_ms": 6200, "confidence": None},
        {"text": "は", "start_ms": 6200, "end_ms": 6400, "confidence": None},
    ]
    full_text = "若葉睦美役の渡瀬ゆずきです。今の「アベムジカ」は"
    restored = restore_words_from_full_text(words, full_text, language="ja")
    assert "".join(w["text"] for w in restored) == full_text
    # Inserted rare kanji interpolate across the gaps
    assert any(w["text"] == "睦" and w["start_ms"] == 3400 and w["end_ms"] == 3600 for w in restored)
    assert any(w["text"] == "瀬" and w["start_ms"] == 4400 and w["end_ms"] == 4500 for w in restored)
    # Restored sentence-ending punctuation splits segments naturally
    segs = group_cohere_words_into_segments(restored, language="ja")
    assert [s.text for s in segs] == ["若葉睦美役の渡瀬ゆずきです。", "今の「アベムジカ」は"]


def test_resolve_hf_model_path_checks_hf_home_hub(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    snap = tmp_path / "hub" / "models--CohereLabs--cohere-transcribe-2.0-nano" / "snapshots" / "abc123"
    snap.mkdir(parents=True)
    (snap / "config.json").write_text("{}", encoding="utf-8")
    monkeypatch.delenv("SUBHUE_MODEL_CACHE", raising=False)
    monkeypatch.delenv("HF_HUB_CACHE", raising=False)
    monkeypatch.setenv("HF_HOME", str(tmp_path))
    assert _resolve_hf_model_path("CohereLabs/cohere-transcribe-2.0-nano", required=True) == str(snap)


def test_cohere_provider_and_cli_wiring(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    audio = tmp_path / "sample.wav"
    audio.write_bytes(b"RIFF")

    captured: dict[str, Any] = {}

    def fake_run_worker(extra: str, task: str, payload: dict[str, Any], cfg: dict[str, Any], timeout: int = 0):
        captured["extra"] = extra
        captured["task"] = task
        captured["payload"] = payload
        return {
            "text": "こんにちは",
            "words": [
                {"text": "こん", "start_ms": 100, "end_ms": 400, "confidence": None},
                {"text": "にちは", "start_ms": 400, "end_ms": 900, "confidence": None},
            ],
            "duration_ms": 1000,
        }

    monkeypatch.setattr("subhue.providers.cohere_asr.run_worker", fake_run_worker)
    monkeypatch.setattr("subhue.providers.cohere_asr.prepare_analysis_audio", lambda ctx: (audio, False))
    monkeypatch.setattr("subhue.providers.cohere_asr.diarize_provider_output", lambda ctx, a, out: out)

    provider = _provider_for("cohere-asr", DEFAULTS)
    assert isinstance(provider, CohereAsrProvider)
    assert isinstance(_provider_for("cohere", DEFAULTS), CohereAsrProvider)

    ctx = ProviderContext(
        cfg=DEFAULTS,
        profile={"model": "nano"},
        workspace_dir=tmp_path,
        media_path=audio,
        media={"duration_ms": 1000},
        profile_name="podcast",
        project_dir=tmp_path,
        extra={"language": "ja"},
    )
    out = provider.transcribe(ctx)
    assert captured["extra"] == "local-asr"
    assert captured["task"] == "transcribe_cohere_asr"
    assert captured["payload"]["model_path"] == "CohereLabs/cohere-transcribe-2.0-nano"
    assert out.provider == "cohere-asr"
    assert out.capabilities["has_word_timestamps"] is True
    assert len(out.segments) == 1
    assert out.segments[0].text == "こんにちは"

    with pytest.raises(SubhueError) as exc:
        _resolve_profile_cfg(DEFAULTS, "podcast", "cohere-asr", "bad-model", offline=True)
    assert exc.value.error_code == "UNKNOWN_MODEL"
