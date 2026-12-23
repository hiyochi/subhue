from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from subhue.core.config import CLOUD_PROVIDERS, load_config, select_provider_from_chain
from subhue.providers.base import ProviderContext
from subhue.providers.cloud_asr import MOSS_API_URL, MOSS_DEFAULT_MODEL, CloudAsrProvider
from subhue.schema.response import EXIT_NETWORK, EXIT_USAGE, SubhueError


def _make_ctx(tmp_path: Path, **profile_overrides) -> ProviderContext:
    ws = tmp_path / "run"
    chunks = ws / "chunks"
    chunks.mkdir(parents=True, exist_ok=True)
    wav = chunks / "cloud_16k.wav"
    wav.write_bytes(b"RIFF\x24\x00\x00\x00WAVEfmt ")
    cfg = load_config(tmp_path)
    profile = {"provider": "moss", **profile_overrides}
    return ProviderContext(
        cfg=cfg,
        profile=profile,
        workspace_dir=ws,
        media_path=tmp_path / "demo.mp4",
        media={"duration_ms": 5040, "audio_stream_index": 0, "audio_start_offset_ms": 0},
        profile_name="podcast",
        project_dir=tmp_path,
        extra={"language": "zh"},
    )


def test_moss_registered_as_cloud_provider(tmp_path, monkeypatch):
    assert CLOUD_PROVIDERS["moss"] == "MOSS_API_KEY"
    cfg = load_config(tmp_path)
    monkeypatch.delenv("MOSS_API_KEY", raising=False)
    chosen, skipped = select_provider_from_chain(
        cfg,
        {"provider_chain": ["moss", "qwen3-asr"]},
        project_dir=tmp_path,
    )
    assert chosen == "qwen3-asr"
    assert any(item["provider"] == "moss" for item in skipped)

    monkeypatch.setenv("MOSS_API_KEY", "test-moss-secret")
    chosen2, skipped2 = select_provider_from_chain(
        cfg,
        {"provider_chain": ["moss", "qwen3-asr"]},
        project_dir=tmp_path,
    )
    assert chosen2 == "moss"
    assert skipped2 == []


def test_moss_missing_key_and_upload_disabled(tmp_path, monkeypatch):
    ctx = _make_ctx(tmp_path)
    monkeypatch.delenv("MOSS_API_KEY", raising=False)
    with pytest.raises(SubhueError) as exc:
        CloudAsrProvider("moss").transcribe(ctx)
    assert exc.value.error_code == "API_KEY_MISSING"
    assert exc.value.exit_code == 10

    ctx.cfg["policies"]["allow_cloud_upload"] = False
    with pytest.raises(SubhueError) as exc2:
        CloudAsrProvider("moss").transcribe(ctx)
    assert exc2.value.error_code == "CLOUD_UPLOAD_DISABLED"
    assert exc2.value.exit_code == 25


def test_moss_diarized_transcribe_success(tmp_path, monkeypatch):
    monkeypatch.setenv("MOSS_API_KEY", "sk-moss-123")
    captured: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["auth"] = request.headers.get("authorization")
        captured["content_type"] = request.headers.get("content-type", "")
        captured["body"] = request.read().decode("utf-8", errors="replace")
        return httpx.Response(
            200,
            json={
                "task": "transcribe",
                "duration": 5.04,
                "text": "欢迎使用 MOSS API。你好。",
                "segments": [
                    {"id": "seg_001", "start": 0.16, "end": 3.00, "text": "欢迎使用 MOSS API。", "speaker": "S01"},
                    {"id": "seg_002", "start": 3.10, "end": 5.04, "text": "你好。", "speaker": "S02"},
                ],
                "usage": {
                    "input_audio_seconds": 5.04,
                    "prompt_tokens": 150,
                    "completion_tokens": 31,
                    "total_tokens": 181,
                },
            },
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    ctx = _make_ctx(tmp_path, keyterms=["MOSS", "subhue"], max_new_tokens=2048)
    out = CloudAsrProvider("moss", client=client).transcribe(ctx)

    assert captured["url"] == MOSS_API_URL
    assert captured["auth"] == "Bearer sk-moss-123"
    assert "multipart/form-data" in str(captured["content_type"])
    body = str(captured["body"])
    assert MOSS_DEFAULT_MODEL in body
    assert 'name="diarize"' in body and "true" in body
    assert json.dumps(["MOSS", "subhue"], ensure_ascii=False) in body
    assert "2048" in body

    assert out.provider == "moss"
    assert out.model == MOSS_DEFAULT_MODEL
    assert out.capabilities == {
        "has_word_timestamps": False,
        "has_diarization": True,
        "has_confidence": False,
    }
    assert len(out.segments) == 2
    assert out.segments[0].start_ms == 160
    assert out.segments[0].end_ms == 3000
    assert out.segments[0].speaker_ids == ["S01"]
    assert out.segments[1].speaker_ids == ["S02"]
    assert set(out.speakers) == {"S01", "S02"}
    assert out.speakers["S01"]["style"]["color"] == "#FFFFFF"
    assert out.speakers["S02"]["style"]["color"] == "#FFFFFF"
    assert out.report["usage"]["total_tokens"] == 181
    assert "warnings" not in out.report


def test_moss_flat_text_fallback_and_validation(tmp_path, monkeypatch):
    monkeypatch.setenv("MOSS_API_KEY", "sk-moss-123")

    ctx_bad_terms = _make_ctx(tmp_path, keyterms=[f"t{i}" for i in range(21)])
    with pytest.raises(SubhueError) as exc_terms:
        CloudAsrProvider("moss").transcribe(ctx_bad_terms)
    assert exc_terms.value.error_code == "INVALID_KEYTERMS"
    assert exc_terms.value.exit_code == EXIT_USAGE

    ctx_long_term = _make_ctx(tmp_path, keyterms=["a" * 31])
    with pytest.raises(SubhueError) as exc_long:
        CloudAsrProvider("moss").transcribe(ctx_long_term)
    assert exc_long.value.error_code == "INVALID_KEYTERMS"

    ctx_bad_tok = _make_ctx(tmp_path, max_new_tokens=50000)
    with pytest.raises(SubhueError) as exc_tok:
        CloudAsrProvider("moss").transcribe(ctx_bad_tok)
    assert exc_tok.value.error_code == "INVALID_MAX_NEW_TOKENS"

    client_flat = httpx.Client(
        transport=httpx.MockTransport(lambda req: httpx.Response(200, json={"text": "仅文本输出", "duration": 4.2}))
    )
    ctx_flat = _make_ctx(tmp_path)
    out = CloudAsrProvider("moss", client=client_flat).transcribe(ctx_flat)
    assert len(out.segments) == 1
    assert out.segments[0].text == "仅文本输出"
    assert out.segments[0].end_ms == 4200
    assert out.report["warnings"]


def test_moss_http_error_mapping(tmp_path, monkeypatch):
    monkeypatch.setenv("MOSS_API_KEY", "sk-moss-secret")

    client_429 = httpx.Client(transport=httpx.MockTransport(lambda req: httpx.Response(429, text="rate limited")))
    with pytest.raises(SubhueError) as exc_429:
        CloudAsrProvider("moss", client=client_429).transcribe(_make_ctx(tmp_path))
    assert exc_429.value.error_code == "MOSS_ERROR"
    assert exc_429.value.exit_code == EXIT_NETWORK

    client_400 = httpx.Client(transport=httpx.MockTransport(lambda req: httpx.Response(400, text="invalid_keyterms")))
    with pytest.raises(SubhueError) as exc_400:
        CloudAsrProvider("moss", client=client_400).transcribe(_make_ctx(tmp_path))
    assert exc_400.value.error_code == "MOSS_ERROR"
    assert exc_400.value.exit_code == EXIT_USAGE

    def fail_connect(req: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("TLS EOF", request=req)

    client_net = httpx.Client(transport=httpx.MockTransport(fail_connect))
    with pytest.raises(SubhueError) as exc_net:
        CloudAsrProvider("moss", client=client_net).transcribe(_make_ctx(tmp_path))
    assert exc_net.value.error_code == "MOSS_NETWORK_ERROR"
    assert exc_net.value.exit_code == EXIT_NETWORK
