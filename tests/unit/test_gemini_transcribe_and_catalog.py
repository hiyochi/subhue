from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, ClassVar

import httpx
import pytest

from subhue.cli import env_cmd, output, pipeline_cmd
from subhue.core import config as config_mod
from subhue.core.decision_matrix import build_decision_matrix
from subhue.core.workspace import Workspace
from subhue.providers.base import ProviderContext, ProviderOutput, ProviderSegment
from subhue.providers.cloud_asr import _raise_auth_if_needed
from subhue.providers.gemini import GeminiProvider, raise_gemini_http_error
from subhue.providers.gemini_transcribe import (
    DEFAULT_GEMINI_TRANSCRIBE_MODEL,
    GeminiTranscribeProvider,
    _group_words_into_segments,
    _join_tokens,
    build_transcribe_request_body,
    extract_transcription_parts,
)
from subhue.providers.registry import (
    get_provider_spec,
    is_deprecated_gemini_model,
)
from subhue.schema.response import EXIT_DEPENDENCY, EXIT_NETWORK, SubhueError


def test_gemini_and_catalog_metadata(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    gem = get_provider_spec("gemini")
    gt = get_provider_spec("gemini-transcribe")
    assert gem is not None and gem.default_model == "gemini-helium"
    assert gem.profile_model_key == "gemini_model"
    assert gt is not None and gt.default_model == "gemini-transcribe-1"
    assert gt.profile_model_key == "gemini_transcribe_model"
    assert gt.has_word_timestamps is True
    assert is_deprecated_gemini_model("gemini-2.5-flash") is True
    assert is_deprecated_gemini_model("gemini-2.0-pro") is True
    assert is_deprecated_gemini_model("gemini-4-argon") is True
    assert is_deprecated_gemini_model("gemini-helium") is False
    assert is_deprecated_gemini_model("gemini-transcribe-1") is False

    cat = env_cmd._impl_models_catalog(tier="cloud", provider="gemini-transcribe")
    assert cat["ok"] is True
    ids = [m["model"] for m in cat["models"]]
    assert ids == ["gemini-transcribe-1", "gemini-3.5-transcribe"]
    legacy = next(m for m in cat["models"] if m["model"] == "gemini-3.5-transcribe")
    assert legacy["status"] == "legacy"
    assert legacy["replaced_by"] == "gemini-transcribe-1"
    assert legacy["pricing_ref"]["estimate_only"] is True
    assert "as_of" in legacy["pricing_ref"]
    assert "pricing_stale" in legacy["pricing_ref"]

    cat_all = env_cmd._impl_models_catalog(tier="all")
    assert any(m["tier"] == "cloud" for m in cat_all["models"])
    assert any(m["tier"] == "local" for m in cat_all["models"])

    human_cat = output.format_payload(cat, fmt="human")
    assert "Models catalog (tier=cloud, provider=gemini-transcribe): 2 model(s)" in human_cat
    assert "gemini-transcribe/gemini-transcribe-1 [recommended, low]" in human_cat
    assert "-> gemini-transcribe-1" in human_cat
    assert "pricing as_of=" in human_cat

    monkeypatch.setattr(config_mod, "get_secret", lambda name, _p=None: "k" if name == "GEMINI_API_KEY" else None)
    cfg = copy.deepcopy(config_mod.DEFAULTS)
    _name, prof = config_mod.resolve_profile(cfg, "commentary")
    matrix = build_decision_matrix(cfg, prof, project_dir=tmp_path)
    cloud = {c["provider"]: c for c in matrix["candidate_options"]["cloud"]}
    assert cloud["gemini"]["default_model"] == "gemini-helium"
    assert any(m["model"] == "gemini-helium" for m in cloud["gemini"]["available_models"])
    assert cloud["gemini-transcribe"]["default_model"] == "gemini-transcribe-1"
    assert any(m["model"] == "gemini-transcribe-1" for m in cloud["gemini-transcribe"]["available_models"])


def test_deprecated_gemini_model_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = copy.deepcopy(config_mod.DEFAULTS)
    monkeypatch.setattr(config_mod, "get_secret", lambda name, _p=None: "k" if name == "GEMINI_API_KEY" else None)
    with pytest.raises(SubhueError) as exc:
        pipeline_cmd._resolve_profile_cfg(cfg, "commentary", "gemini", "gemini-2.5-flash")
    assert exc.value.error_code == "DEPRECATED_MODEL"


def test_raise_gemini_http_error_auth_vs_retryable() -> None:
    for status, body in (
        (401, "Unauthorized"),
        (403, "PERMISSION_DENIED"),
        (400, '{"error":{"message":"API key not valid","status":"API_KEY_INVALID"}}'),
    ):
        resp = httpx.Response(status, text=body)
        with pytest.raises(SubhueError) as exc:
            raise_gemini_http_error(resp, provider="gemini")
        assert exc.value.error_code == "API_KEY_INVALID"
        assert exc.value.exit_code == EXIT_DEPENDENCY

    resp_429 = httpx.Response(429, text="rate limited")
    with pytest.raises(SubhueError) as exc2:
        raise_gemini_http_error(resp_429, provider="gemini")
    assert exc2.value.error_code == "GEMINI_RETRYABLE"
    assert exc2.value.exit_code == EXIT_NETWORK

    # cloud_asr auth errors also normalize to API_KEY_INVALID (exit 10).
    for prov_name, env_var, status in (
        ("deepgram", "DEEPGRAM_API_KEY", 401),
        ("assemblyai", "ASSEMBLYAI_API_KEY", 401),
        ("moss", "MOSS_API_KEY", 403),
    ):
        with pytest.raises(SubhueError) as exc3:
            _raise_auth_if_needed(httpx.Response(status, text="denied"), provider=prov_name, env_var=env_var)
        assert exc3.value.error_code == "API_KEY_INVALID"
        assert exc3.value.exit_code == EXIT_DEPENDENCY
        assert exc3.value.details["env_var"] == env_var


def test_gemini_transcribe_cjk_token_joining() -> None:
    assert _join_tokens(["こんにちは", "世界", "！"]) == "こんにちは世界！"
    assert _join_tokens(["你好", "世界"]) == "你好世界"
    assert _join_tokens(["MyGO", "です"]) == "MyGOです"
    assert _join_tokens(["Hello", "world", "."]) == "Hello world."
    assert _join_tokens(["Hello", "world"]) == "Hello world"


def test_gemini_transcribe_helpers_and_provider_mock(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    body = build_transcribe_request_body(
        "https://generativelanguage.googleapis.com/v1beta/files/f1",
        "audio/m4a",
        language="ja",
        keyterms=["MyGO!!!!!", "  ", "Ave Mujica"],
    )
    cfg = body["generationConfig"]["audioTranscriptionConfig"]
    assert cfg["mode"] == "VERBATIM"
    assert cfg["wordTimestamp"] is True
    assert cfg["diarizationMode"] == "SPEAKER"
    assert cfg["languageCodes"] == ["ja"]
    assert cfg["customVocabulary"] == ["MyGO!!!!!", "Ave Mujica"]

    parsed = extract_transcription_parts(
        {
            "candidates": [
                {
                    "finishReason": "STOP",
                    "content": {
                        "parts": [
                            {
                                "audioTranscription": {
                                    "text": "Hello world.",
                                    "languageCode": "en-US",
                                    "speakerLabel": "spk:0",
                                    "words": [
                                        {"word": "Hello", "startOffset": "0s", "endOffset": "0.400s"},
                                        {"word": "world.", "startOffset": "0.450s", "endOffset": "0.900s"},
                                    ],
                                }
                            },
                            {
                                "audioTranscription": {
                                    "text": "Hi there!",
                                    "speakerLabel": "spk:1",
                                    "words": [
                                        {"word": "Hi", "startOffset": "1.100s", "endOffset": "1.300s"},
                                        {"word": "there!", "startOffset": "1.350s", "endOffset": "1.800s"},
                                    ],
                                }
                            },
                        ]
                    },
                }
            ]
        }
    )
    assert parsed["text"] == "Hello world. Hi there!"
    assert parsed["language"] == "en-US"
    segs, spks = _group_words_into_segments(
        parsed["words"],
        chunk_index=0,
        start_offset_ms=1000,
        end_limit_ms=5000,
        primary_language="en-US",
    )
    assert spks == ["c0_spk_0", "c0_spk_1"]
    assert [s.speaker_ids for s in segs] == [["c0_spk_0"], ["c0_spk_1"]]
    assert segs[0].words[0]["start_ms"] == 1000
    assert segs[1].words[-1]["end_ms"] == 2800

    # End-to-end provider call with mocked httpx client.
    chunk_file = tmp_path / "c0.m4a"
    chunk_file.write_bytes(b"FAKEAUDIO")
    deleted: list[str] = []
    calls: list[str] = []

    def handler(req: httpx.Request) -> httpx.Response:
        calls.append(f"{req.method} {req.url.path}")
        if req.method == "POST" and req.url.path.endswith("/upload/v1beta/files"):
            return httpx.Response(200, headers={"x-goog-upload-url": "https://upload.example/u1"}, json={})
        if req.method == "POST" and str(req.url) == "https://upload.example/u1":
            return httpx.Response(
                200,
                json={"file": {"name": "files/f1", "uri": "https://gen/files/f1", "state": "ACTIVE"}},
            )
        if req.method == "POST" and f"/models/{DEFAULT_GEMINI_TRANSCRIBE_MODEL}:generateContent" in req.url.path:
            return httpx.Response(
                200,
                json={
                    "usageMetadata": {"totalTokenCount": 42},
                    "candidates": [
                        {
                            "finishReason": "STOP",
                            "content": {
                                "parts": [
                                    {
                                        "audioTranscription": {
                                            "text": "Test line.",
                                            "languageCode": "en",
                                            "speakerLabel": "spk:0",
                                            "words": [
                                                {"word": "Test", "startOffset": "0s", "endOffset": "0.3s"},
                                                {"word": "line.", "startOffset": "0.35s", "endOffset": "0.7s"},
                                            ],
                                        }
                                    }
                                ]
                            },
                        }
                    ],
                },
            )
        if req.method == "DELETE":
            deleted.append(req.url.path)
            return httpx.Response(200, json={})
        raise AssertionError(f"unexpected request: {req.method} {req.url}")

    prov = GeminiTranscribeProvider(api_key="test-key", client=httpx.Client(transport=httpx.MockTransport(handler)))
    monkeypatch.setattr(
        prov,
        "_prepare_chunks",
        lambda _ctx: [{"index": 0, "path": str(chunk_file), "mime_type": "audio/m4a", "start_ms": 0, "end_ms": 2000}],
    )
    ctx = ProviderContext(
        cfg=copy.deepcopy(config_mod.DEFAULTS),
        profile={"modality": "video"},
        workspace_dir=tmp_path / "ws",
        media_path=chunk_file,
        media={"duration_ms": 2000, "has_video": True},
        profile_name="commentary",
        project_dir=tmp_path,
        extra={"language": "en", "keyterms": ["TestTerm"]},
    )
    ctx.workspace_dir.mkdir(parents=True, exist_ok=True)
    out = prov.transcribe(ctx)
    assert out.provider == "gemini-transcribe"
    assert out.model == DEFAULT_GEMINI_TRANSCRIBE_MODEL
    assert out.capabilities["has_word_timestamps"] is True
    assert out.capabilities["has_diarization"] is True
    assert out.report["keyterms_applied"] == 1
    assert out.segments[0].text == "Test line."
    assert out.segments[0].speaker_ids == ["c0_spk_0"]
    assert deleted == ["/v1beta/files/f1"]


def test_gemini_auth_error_does_not_retry(tmp_path: Path) -> None:
    chunk_file = tmp_path / "c0.m4a"
    chunk_file.write_bytes(b"FAKE")
    gen_calls = 0

    def handler(req: httpx.Request) -> httpx.Response:
        nonlocal gen_calls
        if req.method == "POST" and req.url.path.endswith("/upload/v1beta/files"):
            return httpx.Response(200, headers={"x-goog-upload-url": "https://upload.example/u1"}, json={})
        if req.method == "POST" and str(req.url) == "https://upload.example/u1":
            return httpx.Response(
                200,
                json={"file": {"name": "files/f1", "uri": "https://gen/files/f1", "state": "ACTIVE"}},
            )
        if req.method == "POST" and ":generateContent" in req.url.path:
            gen_calls += 1
            return httpx.Response(401, text="Unauthorized")
        if req.method == "DELETE":
            return httpx.Response(200, json={})
        raise AssertionError(f"unexpected request: {req.method} {req.url}")

    client = httpx.Client(transport=httpx.MockTransport(handler))
    prov = GeminiProvider(api_key="bad-key", client=client)
    ctx = ProviderContext(
        cfg=copy.deepcopy(config_mod.DEFAULTS),
        profile={"modality": "audio"},
        workspace_dir=tmp_path / "ws",
        media_path=chunk_file,
        media={"duration_ms": 2000, "has_video": False},
        profile_name="commentary",
        project_dir=tmp_path,
    )
    ctx.workspace_dir.mkdir(parents=True, exist_ok=True)
    with pytest.raises(SubhueError) as exc:
        prov._call_chunk(
            client,
            "bad-key",
            ctx,
            {"index": 0, "path": str(chunk_file), "mime_type": "audio/m4a", "start_ms": 0, "end_ms": 2000},
            "prompt",
            "gemini-helium",
            {"tokens": 0, "limit": 100000, "chunks_done": 0},
        )
    assert exc.value.error_code == "API_KEY_INVALID"
    assert exc.value.exit_code == EXIT_DEPENDENCY
    assert gen_calls == 1


def test_cloud_failover_skips_same_env_var_and_respects_flag(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = copy.deepcopy(config_mod.DEFAULTS)
    secrets = {
        "GEMINI_API_KEY": "bad-gem",
        "DEEPGRAM_API_KEY": "good-dg",
        "MOSS_API_KEY": "good-moss",
    }
    monkeypatch.setattr(config_mod, "get_secret", lambda name, _p=None: secrets.get(name))

    fallbacks = config_mod.eligible_cloud_failover_providers(
        cfg,
        exclude={"gemini"},
        exclude_env_vars={"GEMINI_API_KEY"},
        project_dir=tmp_path,
    )
    # Must skip gemini-transcribe (same env_var) and moss (explicit_only).
    assert fallbacks == ["deepgram"]

    # Wire up minimal workspace for _impl_transcribe.
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"VID")
    ws = Workspace.create(tmp_path, video)
    ws.set_media(
        {
            "file_name": "clip.mp4",
            "duration_ms": 3000,
            "width": 1920,
            "height": 1080,
            "display_width": 1920,
            "display_height": 1080,
            "aspect_profile": "landscape",
            "has_video": True,
            "has_audio": True,
            "fingerprint": "fp1",
        }
    )
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(pipeline_cmd, "project_dir", lambda: tmp_path)
    monkeypatch.setattr(pipeline_cmd, "_ensure_media", lambda _ws, _cfg: ws.media)

    class FailingGemini:
        capabilities: ClassVar[dict[str, bool]] = {"has_word_timestamps": False}

        def transcribe(self, _ctx: ProviderContext) -> ProviderOutput:
            raise SubhueError(
                "API_KEY_INVALID",
                "bad key",
                exit_code=EXIT_DEPENDENCY,
                details={"provider": "gemini"},
            )

    class WorkingDeepgram:
        capabilities: ClassVar[dict[str, bool]] = {"has_word_timestamps": True}

        def transcribe(self, _ctx: ProviderContext) -> ProviderOutput:
            return ProviderOutput(
                provider="deepgram",
                model="nova-3",
                modality="audio",
                primary_language="en",
                segments=[
                    ProviderSegment(
                        start_ms=0,
                        end_ms=1000,
                        text="Hello",
                        words=[{"text": "Hello", "start_ms": 0, "end_ms": 1000}],
                    )
                ],
                capabilities={"has_word_timestamps": True, "has_diarization": False, "has_confidence": False},
            )

    def fake_provider_for(name: str, _cfg: dict[str, Any]) -> Any:
        if name == "gemini":
            return FailingGemini()
        if name == "deepgram":
            return WorkingDeepgram()
        raise AssertionError(f"unexpected provider {name}")

    monkeypatch.setattr(pipeline_cmd, "_provider_for", fake_provider_for)

    # Default (allow_cloud_failover=False): fail fast with fallback_options.
    monkeypatch.setattr(pipeline_cmd, "load_config", lambda *_a, **_kw: copy.deepcopy(cfg))
    with pytest.raises(SubhueError) as exc:
        pipeline_cmd._impl_transcribe(str(video), None, profile_arg="commentary")
    assert exc.value.error_code == "API_KEY_INVALID"
    assert exc.value.exit_code == EXIT_DEPENDENCY
    assert exc.value.details["fallback_options"] == ["deepgram"]

    # Opt-in (allow_cloud_failover=True): switches cleanly to deepgram and records decision.
    cfg_fo = copy.deepcopy(cfg)
    cfg_fo["policies"]["allow_cloud_failover"] = True
    monkeypatch.setattr(pipeline_cmd, "load_config", lambda *_a, **_kw: copy.deepcopy(cfg_fo))
    res = pipeline_cmd._impl_transcribe(str(video), None, profile_arg="commentary")
    assert res["ok"] is True
    assert res["provider"] == "deepgram"
    assert any(d.get("kind") == "cloud_failover" and d.get("to") == "deepgram" for d in res["auto_decisions"])
