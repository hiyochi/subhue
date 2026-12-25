from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import httpx

from subhue.core.config import DEFAULTS
from subhue.core.workers import asr as asr_worker
from subhue.providers.base import ProviderContext, resolve_keyterms
from subhue.providers.cloud_asr import CloudAsrProvider
from subhue.providers.cohere_asr import CohereAsrProvider
from subhue.providers.funasr import FunAsrProvider
from subhue.providers.qwen_asr import QwenAsrProvider
from subhue.providers.whisper import WhisperProvider


def _ctx(
    tmp_path: Path, *, keyterms: list[str] | None = None, profile: dict | None = None, duration_ms: int = 5000
) -> ProviderContext:
    media = tmp_path / "demo.mp4"
    media.write_bytes(b"mp4")
    audio = tmp_path / "chunks" / "analysis_16k.wav"
    audio.parent.mkdir(parents=True, exist_ok=True)
    audio.write_bytes(b"RIFF")
    cloud_audio = tmp_path / "chunks" / "cloud_16k.wav"
    cloud_audio.write_bytes(b"RIFF")
    extra = {"keyterms": keyterms} if keyterms is not None else {}
    return ProviderContext(
        media_path=media,
        workspace_dir=tmp_path,
        project_dir=tmp_path,
        cfg=DEFAULTS,
        profile=profile or {},
        profile_name="podcast",
        media={"duration_ms": duration_ms},
        extra=extra,
    )


def test_resolve_keyterms_dedupes_and_falls_back_to_profile(tmp_path: Path):
    ctx = _ctx(tmp_path, keyterms=[" MyGO!!!!! ", "", "mygo!!!!!", "Ave Mujica"])
    assert resolve_keyterms(ctx) == ["MyGO!!!!!", "Ave Mujica"]

    ctx_prof = _ctx(tmp_path, profile={"keyterms": ["Kessoku Band", "kessoku band"]})
    assert resolve_keyterms(ctx_prof) == ["Kessoku Band"]


def test_local_providers_forward_keyterms(tmp_path: Path, monkeypatch):
    calls: list[tuple[str, dict]] = []

    def fake_run_worker(_env, task, payload, _cfg, **_kw):
        calls.append((task, payload))
        if task == "transcribe_faster_whisper":
            return {"segments": [{"start_ms": 0, "end_ms": 1000, "text": "MyGO", "words": []}], "language": "ja"}
        if task == "asr_funasr":
            return {"raw": [{"text": "MyGO", "timestamp": [[0, 1000]]}]}
        if task == "transcribe_qwen_asr":
            return {"raw": {"segments": [{"start_ms": 0, "end_ms": 1000, "text": "MyGO"}], "language": "ja"}}
        if task == "transcribe_qwen_asr_chunks":
            return {"chunks": [{"start_ms": 0, "end_ms": 1000, "text": "MyGO"}], "duration_ms": 70000}
        if task == "transcribe_cohere_asr":
            return {"text": "MyGO", "words": [], "duration_ms": 5000}
        raise AssertionError(f"unexpected task {task}")

    import subhue.providers.cohere_asr as cohere_mod
    import subhue.providers.funasr as funasr_mod
    import subhue.providers.qwen_asr as qwen_mod
    import subhue.providers.whisper as whisper_mod

    for mod in (whisper_mod, funasr_mod, qwen_mod, cohere_mod):
        monkeypatch.setattr(mod, "run_worker", fake_run_worker)

    terms = ["MyGO!!!!!", "Ave Mujica"]

    fw_out = WhisperProvider().transcribe(_ctx(tmp_path, keyterms=terms))
    assert calls[-1][1]["hotwords"] == "MyGO!!!!!, Ave Mujica"
    assert fw_out.report["keyterms_applied"] == 2

    fun_out = FunAsrProvider().transcribe(_ctx(tmp_path, keyterms=terms))
    assert calls[-1][1]["hotword"] == "MyGO!!!!! Ave Mujica"
    assert fun_out.report["keyterms_applied"] == 2

    qwen_out = QwenAsrProvider().transcribe(_ctx(tmp_path, keyterms=terms, duration_ms=5000))
    assert calls[-1][1]["context"] == "MyGO!!!!!, Ave Mujica"
    assert qwen_out.report["keyterms_applied"] == 2

    qwen_chunked = QwenAsrProvider().transcribe(_ctx(tmp_path, keyterms=terms, duration_ms=70_000))
    assert calls[-1][0] == "transcribe_qwen_asr_chunks"
    assert calls[-1][1]["context"] == "MyGO!!!!!, Ave Mujica"
    assert qwen_chunked.report["keyterms_applied"] == 2

    cohere_out = CohereAsrProvider().transcribe(_ctx(tmp_path, keyterms=terms))
    assert cohere_out.report["keyterms_applied"] == 0
    assert "does not support" in cohere_out.report["keyterms_ignored_reason"]


def test_deepgram_and_assemblyai_forward_keyterms(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("DEEPGRAM_API_KEY", "dg-test")
    monkeypatch.setenv("ASSEMBLYAI_API_KEY", "aa-test")

    captured: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(request)
        if "deepgram.com" in str(request.url):
            return httpx.Response(
                200,
                json={
                    "results": {
                        "utterances": [],
                        "channels": [{"detected_language": "en", "alternatives": [{"transcript": "ok"}]}],
                    }
                },
            )
        if request.url.path == "/v2/upload":
            return httpx.Response(200, json={"upload_url": "https://cdn.example/a.wav"})
        if request.url.path == "/v2/transcript" and request.method == "POST":
            return httpx.Response(200, json={"id": "t1"})
        return httpx.Response(200, json={"status": "completed", "utterances": [], "language_code": "en"})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    terms = ["subhue", "Oklab"]

    dg2 = CloudAsrProvider("deepgram", client=client).transcribe(
        _ctx(tmp_path, keyterms=terms, profile={"model": "nova-2"})
    )
    assert captured[-1].url.params.get_list("keywords") == terms
    assert dg2.report["keyterms_applied"] == 2

    dg3 = CloudAsrProvider("deepgram", client=client).transcribe(
        _ctx(tmp_path, keyterms=terms, profile={"model": "nova-3"})
    )
    assert captured[-1].url.params.get_list("keyterm") == terms
    assert dg3.report["keyterms_applied"] == 2

    aa = CloudAsrProvider("assemblyai", client=client).transcribe(_ctx(tmp_path, keyterms=terms))
    create_req = next(r for r in captured if r.url.path == "/v2/transcript" and r.method == "POST")
    assert json.loads(create_req.content)["word_boost"] == terms
    assert aa.report["keyterms_applied"] == 2


def test_workers_forward_hotword_arguments(tmp_path: Path, monkeypatch):
    wav = tmp_path / "a.wav"
    wav.write_bytes(b"RIFF")

    fw_kwargs: dict = {}

    class FakeWhisperModel:
        def __init__(self, *_a, **_kw):
            pass

        def transcribe(self, _audio, **kwargs):
            fw_kwargs.update(kwargs)
            return [], SimpleNamespace(language="en")

    fw_mod = SimpleNamespace(WhisperModel=FakeWhisperModel)
    monkeypatch.setitem(sys.modules, "faster_whisper", fw_mod)
    monkeypatch.setattr(asr_worker, "_resolve_faster_whisper_model", lambda _m: "small")
    monkeypatch.setattr(asr_worker, "_load_wav_mono16", lambda _p: [0.0])
    asr_worker._task_transcribe_faster_whisper({"audio_path": str(wav), "hotwords": "subhue, Oklab"})
    assert fw_kwargs["hotwords"] == "subhue, Oklab"

    fun_kwargs: dict = {}

    class FakeAutoModel:
        def __init__(self, **_kw):
            pass

        def generate(self, **kwargs):
            fun_kwargs.update(kwargs)
            return []

    fun_mod = SimpleNamespace(AutoModel=FakeAutoModel)
    monkeypatch.setitem(sys.modules, "funasr", fun_mod)
    monkeypatch.setattr(asr_worker, "_resolve_funasr_model", lambda m: m)
    asr_worker._task_asr_funasr({"audio_path": str(wav), "hotword": "subhue Oklab"})
    assert fun_kwargs["hotword"] == "subhue Oklab"
