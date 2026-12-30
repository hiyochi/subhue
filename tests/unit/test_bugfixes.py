from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from subhue.cli import pipeline_cmd, workspace_cmd
from subhue.core.config import DEFAULTS
from subhue.core.env_manager import torch_index_for
from subhue.core.workspace import Workspace, write_json_atomic
from subhue.providers.base import ProviderContext, ProviderOutput, ProviderSegment
from subhue.providers.funasr import FunAsrProvider
from subhue.providers.gemini import GeminiProvider
from subhue.providers.qwen_asr import QwenAsrProvider
from subhue.providers.whisper import WhisperProvider
from subhue.schema.response import SubhueError


def _make_ctx(tmp_path: Path, video: Path) -> ProviderContext:
    project = tmp_path / "proj"
    project.mkdir(exist_ok=True)
    ws_dir = tmp_path / "ws"
    ws_dir.mkdir(exist_ok=True)
    return ProviderContext(
        cfg=copy.deepcopy(DEFAULTS),
        profile={"provider": "gemini", "modality": "audio", "fps": 1},
        workspace_dir=ws_dir,
        media_path=video,
        media={"duration_ms": 20_000, "has_video": False, "fingerprint": "abc12345"},
        profile_name="live_concert",
        project_dir=project,
    )


def test_transcribe_fill_blocked_chunks_calls_function(tmp_path, monkeypatch):
    project = tmp_path / "proj"
    project.mkdir()
    video = project / "sample.mp4"
    video.write_bytes(b"VIDEO" + b"0" * 64)
    ws = Workspace.create(project, video)
    ws.set_media(
        {
            "file_name": video.name,
            "coded_width": 1280,
            "coded_height": 720,
            "display_width": 1280,
            "display_height": 720,
            "duration_ms": 10_000,
            "has_video": True,
            "fingerprint": ws.manifest["video"]["fingerprint"],
        }
    )
    state_path = ws.run_dir / "chunks" / "gemini_state.json"
    write_json_atomic(state_path, {"chunks": [], "completed_chunks": [], "blocked_chunks": []})
    called: list[ProviderContext] = []

    def fake_fill(ctx: ProviderContext) -> ProviderOutput:
        called.append(ctx)
        return ProviderOutput(
            provider="gemini",
            model="gemini-2.5-pro",
            modality="video",
            segments=[ProviderSegment(start_ms=0, end_ms=1000, text="filled")],
            speakers={"spk_0": {"name": "A", "style": "invalid"}},
        )

    monkeypatch.chdir(project)
    monkeypatch.setattr(pipeline_cmd, "_fill_blocked_chunks", fake_fill)

    result = pipeline_cmd._impl_transcribe(
        str(video),
        None,
        fill_blocked_chunks=True,
    )
    assert result["ok"] is True
    assert len(called) == 1
    assert not state_path.exists()
    ir = ws.load_stage("01_raw")
    assert ir.speakers["spk_0"].style.color == "#FFFFFF"


def test_gemini_overlap_ms_is_positive(tmp_path, monkeypatch):
    video = tmp_path / "v.mp4"
    video.write_bytes(b"v")
    ctx = _make_ctx(tmp_path, video)
    monkeypatch.setattr("subhue.providers.gemini.extract_audio", lambda src, dst, cfg, **kw: dst.write_bytes(b"RIFF"))
    monkeypatch.setattr(
        "subhue.media.chunker.run_binary", lambda cfg, tool, args, **kw: Path(args[-1]).write_bytes(b"m4a")
    )
    monkeypatch.setattr("subhue.providers.gemini.detect_speech_intervals_auto", lambda *_a, **_kw: [(0, 20_000)])
    monkeypatch.setattr(
        "subhue.providers.gemini.chunk_ranges",
        lambda _dur, _sp: [
            {"index": 0, "start_ms": 0, "end_ms": 12_000},
            {"index": 1, "start_ms": 9_000, "end_ms": 20_000},
        ],
    )
    chunks = GeminiProvider(api_key="k")._prepare_chunks(ctx)
    assert chunks[0]["overlap_ms"] == 3_000
    assert chunks[1]["overlap_ms"] == 0


def test_gemini_upload_registers_resource_name_and_fails_on_failed_state(tmp_path):
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"clipdata")
    ctx = _make_ctx(tmp_path, video)

    def ok_handler(request: httpx.Request) -> httpx.Response:
        if request.headers.get("X-Goog-Upload-Command") == "start":
            return httpx.Response(200, headers={"x-goog-upload-url": "https://upload.example/res"})
        if request.url.host == "upload.example":
            return httpx.Response(
                200,
                json={"file": {"name": "files/abc123", "uri": "https://gen/files/abc123", "state": "ACTIVE"}},
            )
        return httpx.Response(404)

    client = httpx.Client(transport=httpx.MockTransport(ok_handler))
    info = GeminiProvider(api_key="k", client=client).upload_file(client, "k", video, "video/mp4", ctx)
    assert info["name"] == "files/abc123"
    saved = json.loads((ctx.workspace_dir / "remote_files.json").read_text(encoding="utf-8"))
    assert saved[0]["name"] == "files/abc123"

    def failed_handler(request: httpx.Request) -> httpx.Response:
        if request.headers.get("X-Goog-Upload-Command") == "start":
            return httpx.Response(200, headers={"x-goog-upload-url": "https://upload.example/fail"})
        return httpx.Response(
            200,
            json={"file": {"name": "files/bad", "uri": "https://gen/files/bad", "state": "FAILED"}},
        )

    client2 = httpx.Client(transport=httpx.MockTransport(failed_handler))
    try:
        GeminiProvider(api_key="k", client=client2).upload_file(client2, "k", video, "video/mp4", ctx)
        raise AssertionError("expected SubhueError")
    except SubhueError as exc:
        assert exc.error_code == "GEMINI_UPLOAD_FAILED"


def test_cleanup_preserves_remote_entries_on_missing_key_and_delete_failure(tmp_path, monkeypatch):
    project = tmp_path / "proj"
    project.mkdir()
    video = project / "v.mp4"
    video.write_bytes(b"VIDEO")
    ws = Workspace.create(project, video)
    remote_path = ws.run_dir / "remote_files.json"
    entries = [
        {"name": "files/ok1", "uri": "https://gen/files/ok1"},
        {"name": "files/fail2", "uri": "https://gen/files/fail2"},
    ]
    write_json_atomic(remote_path, entries)
    monkeypatch.chdir(project)
    monkeypatch.setattr(workspace_cmd, "get_secret", lambda _k, _p: None)

    res_no_key = workspace_cmd._impl_cleanup(str(video), None, include_remote=True)
    assert len(res_no_key["remote_removed"]) == 2
    assert json.loads(remote_path.read_text(encoding="utf-8")) == entries

    class FakeResp:
        def __init__(self, code: int) -> None:
            self.status_code = code

    def fake_delete(url: str, headers: dict[str, str] | None = None, timeout: float = 30.0) -> FakeResp:
        assert "key=" not in url
        assert headers and headers.get("x-goog-api-key") == "secret-key"
        return FakeResp(200 if "ok1" in url else 500)

    monkeypatch.setattr(workspace_cmd, "get_secret", lambda _k, _p: "secret-key")
    monkeypatch.setattr(httpx, "delete", fake_delete)
    res_partial = workspace_cmd._impl_cleanup(str(video), None, include_remote=True)
    assert res_partial["remote_removed"][0]["deleted"] is True
    assert res_partial["remote_removed"][1]["deleted"] is False
    remaining = json.loads(remote_path.read_text(encoding="utf-8"))
    assert remaining == [entries[1]]


def test_funasr_nested_timestamps_and_qwen_seconds_conversion(tmp_path, monkeypatch):
    video = tmp_path / "a.mp4"
    video.write_bytes(b"a")
    ctx = _make_ctx(tmp_path, video)
    (ctx.workspace_dir / "chunks").mkdir(parents=True, exist_ok=True)
    (ctx.workspace_dir / "chunks" / "analysis_16k.wav").write_bytes(b"RIFF")

    monkeypatch.setattr(
        "subhue.providers.funasr.run_worker",
        lambda *_a, **_kw: {
            "raw": [
                {"text": "你好", "timestamp": [[120, 350], [360, 780]]},
                {"text": "世界", "timestamp": [1000, 1500]},
            ]
        },
    )
    out_fun = FunAsrProvider().transcribe(ctx)
    assert [(s.start_ms, s.end_ms, s.text) for s in out_fun.segments] == [
        (120, 780, "你好"),
        (1000, 1500, "世界"),
    ]

    monkeypatch.setattr(
        "subhue.providers.qwen_asr.run_worker",
        lambda *_a, **_kw: {
            "raw": [
                {"text": "one", "start": 1.25, "end": 2.5},
                {"text": "two", "start_ms": 3000, "end_ms": 4200},
            ]
        },
    )
    out_qwen = QwenAsrProvider().transcribe(ctx)
    assert [(s.start_ms, s.end_ms, s.text) for s in out_qwen.segments] == [
        (1250, 2500, "one"),
        (3000, 4200, "two"),
    ]


def test_local_asr_providers_reuse_vocal_stems(tmp_path, monkeypatch):
    video = tmp_path / "a.mp4"
    video.write_bytes(b"a")
    ctx = _make_ctx(tmp_path, video)
    ctx.profile = {**ctx.profile, "vocal_sep": True}
    ctx.media = {**ctx.media, "audio_start_offset_ms": 500, "audio_stream_index": 0}
    stems = ctx.workspace_dir / "stems" / "vocals_stereo.wav"
    stems.parent.mkdir(parents=True, exist_ok=True)
    stems.write_bytes(b"RIFF")
    extracted: list[dict[str, Any]] = []

    def fake_extract(source, out, cfg, **kwargs):
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(b"RIFF")
        extracted.append({"source": str(source), **kwargs})
        return out

    monkeypatch.setattr("subhue.providers.base.extract_audio", fake_extract)
    payloads: list[dict[str, Any]] = []

    def fake_worker(extra, task, payload, cfg, *, timeout=3600.0):
        payloads.append(payload)
        if task == "asr_funasr":
            return {"raw": []}
        return {"segments": [{"start_ms": 600, "end_ms": 1200, "text": "hi"}], "language": "en"}

    monkeypatch.setattr("subhue.providers.whisper.run_worker", fake_worker)
    monkeypatch.setattr("subhue.providers.funasr.run_worker", fake_worker)

    out_whisper = WhisperProvider().transcribe(ctx)
    assert payloads[0]["audio_path"].endswith("analysis_16k_vocals.wav")
    assert extracted[0]["source"] == str(stems)
    assert extracted[0]["offset_ms"] == 0
    assert extracted[0]["center"] is False
    assert out_whisper.segments[0].start_ms == 600

    (ctx.workspace_dir / "chunks" / "media" / "analysis_16k_vocals.wav").unlink()
    extracted.clear()
    FunAsrProvider().transcribe(ctx)
    assert payloads[1]["audio_path"].endswith("analysis_16k_vocals.wav")
    assert extracted[0]["source"] == str(stems)

    # Without vocal_sep the providers keep using the mixed analysis track.
    ctx.profile = {**ctx.profile, "vocal_sep": False}
    extracted.clear()
    out_mixed = WhisperProvider().transcribe(ctx)
    assert payloads[2]["audio_path"].endswith("analysis_16k.wav")
    assert extracted[0]["source"] == str(video)
    assert extracted[0]["offset_ms"] == 500
    # Offset is aligned during extraction, so timestamps are kept as-is.
    assert out_mixed.segments[0].start_ms == 600


def test_funasr_spaced_text_normalization_and_char_words(tmp_path, monkeypatch):
    video = tmp_path / "a.mp4"
    video.write_bytes(b"a")
    ctx = _make_ctx(tmp_path, video)
    (ctx.workspace_dir / "chunks").mkdir(parents=True, exist_ok=True)
    (ctx.workspace_dir / "chunks" / "analysis_16k.wav").write_bytes(b"RIFF")
    monkeypatch.setattr(
        "subhue.providers.funasr.run_worker",
        lambda *_a, **_kw: {
            "raw": [
                {
                    "text": "今 天 天 气 很 好",
                    "timestamp": [[150, 210], [210, 750], [750, 809], [809, 1170], [1170, 1230], [1230, 1950]],
                }
            ]
        },
    )
    out = FunAsrProvider().transcribe(ctx)
    seg = out.segments[0]
    assert seg.text == "今天天气很好"
    assert (seg.start_ms, seg.end_ms) == (150, 1950)
    assert "".join(w["text"] for w in seg.words) == "今天天气很好"
    assert out.capabilities["has_word_timestamps"] is True


def test_qwen_asr_long_audio_uses_chunked_task(tmp_path, monkeypatch):
    video = tmp_path / "a.mp4"
    video.write_bytes(b"a")
    ctx = _make_ctx(tmp_path, video)
    ctx.media = {**ctx.media, "duration_ms": 120_000}
    (ctx.workspace_dir / "chunks").mkdir(parents=True, exist_ok=True)
    (ctx.workspace_dir / "chunks" / "analysis_16k.wav").write_bytes(b"RIFF")
    calls: list[dict[str, Any]] = []

    def fake_worker(extra, task, payload, cfg, *, timeout=3600.0):
        calls.append({"extra": extra, "task": task, "payload": payload})
        return {
            "chunks": [
                {"start_ms": 0, "end_ms": 30_000, "text": "一行目"},
                {"start_ms": 30_000, "end_ms": 60_000, "text": "二行目"},
            ]
        }

    monkeypatch.setattr("subhue.providers.qwen_asr.run_worker", fake_worker)
    out = QwenAsrProvider().transcribe(ctx)
    assert calls[0]["task"] == "transcribe_qwen_asr_chunks"
    assert calls[0]["payload"]["chunk_ms"] == 15_000
    assert calls[0]["payload"]["model_path"] == "Qwen/Qwen3-ASR-0.6B"
    assert [(s.start_ms, s.end_ms, s.text) for s in out.segments] == [
        (0, 30_000, "一行目"),
        (30_000, 60_000, "二行目"),
    ]
    assert out.report["chunked"] is True
    assert out.model == "Qwen/Qwen3-ASR-0.6B"


def test_qwen_asr_model_selection_and_worker_alias(tmp_path, monkeypatch):
    from subhue.core import worker
    from subhue.providers.qwen_asr import resolve_qwen_asr_model, select_qwen_asr_model

    assert select_qwen_asr_model({}) == "Qwen/Qwen3-ASR-0.6B"
    assert select_qwen_asr_model({"model": "small"}) == "Qwen/Qwen3-ASR-0.6B"
    assert select_qwen_asr_model({"model": "qwen3-asr-1.7b"}) == "Qwen/Qwen3-ASR-1.7B"
    assert select_qwen_asr_model({"qwen_asr_model": "1.7b"}) == "Qwen/Qwen3-ASR-1.7B"
    assert resolve_qwen_asr_model("qwen3-asr-0.6b") == "Qwen/Qwen3-ASR-0.6B"
    assert worker._resolve_qwen_asr_repo("qwen3-asr-1.7b") == "Qwen/Qwen3-ASR-1.7B"
    assert worker._resolve_qwen_asr_repo(None) == "Qwen/Qwen3-ASR-0.6B"
    from subhue.providers.qwen_asr import QWEN_ASR_MODELS

    assert QWEN_ASR_MODELS == worker._QWEN_ASR_REPOS

    cfg = copy.deepcopy(DEFAULTS)
    cfg["defaults"]["qwen_asr_model"] = "qwen3-asr-1.7b"
    _pname, profile, _skipped = pipeline_cmd._resolve_profile_cfg(cfg, "podcast", "qwen3-asr", None, offline=True)
    assert profile["qwen_asr_model"] == "qwen3-asr-1.7b"
    assert select_qwen_asr_model(profile) == "Qwen/Qwen3-ASR-1.7B"

    video = tmp_path / "a.mp4"
    video.write_bytes(b"a")
    ctx = _make_ctx(tmp_path, video)
    ctx.profile = {**ctx.profile, "model": "qwen3-asr-1.7b"}
    (ctx.workspace_dir / "chunks").mkdir(parents=True, exist_ok=True)
    (ctx.workspace_dir / "chunks" / "analysis_16k.wav").write_bytes(b"RIFF")
    payloads: list[dict[str, Any]] = []

    def fake_worker(extra, task, payload, cfg, *, timeout=3600.0):
        payloads.append(payload)
        return {"raw": {"segments": [{"text": "ok", "start": 0, "end": 1}]}}

    monkeypatch.setattr("subhue.providers.qwen_asr.run_worker", fake_worker)
    out = QwenAsrProvider().transcribe(ctx)
    assert payloads[0]["model_path"] == "Qwen/Qwen3-ASR-1.7B"
    assert out.model == "Qwen/Qwen3-ASR-1.7B"


def test_faster_whisper_model_resolves_cache_and_blocks_silent_download(tmp_path, monkeypatch, capsys):
    from subhue.core import worker

    cache = tmp_path / "cache"
    snap = cache / "models--Systran--faster-whisper-small" / "snapshots" / "rev1"
    snap.mkdir(parents=True)
    (snap / "model.bin").write_bytes(b"weights")
    empty_snap = cache / "models--Systran--faster-whisper-medium" / "snapshots" / "rev_empty"
    empty_snap.mkdir(parents=True)
    monkeypatch.setenv("SUBHUE_MODEL_CACHE", str(cache))
    monkeypatch.delenv("HF_HUB_CACHE", raising=False)
    monkeypatch.delenv("HF_HOME", raising=False)

    assert worker._resolve_faster_whisper_model("small") == str(snap)
    assert worker._resolve_faster_whisper_model(str(snap)) == str(snap)

    with pytest.raises(SystemExit):
        worker._resolve_faster_whisper_model("medium")
    assert "MODEL_NOT_CACHED" in capsys.readouterr().out

    with pytest.raises(SystemExit):
        worker._resolve_faster_whisper_model("large-v3")
    out = capsys.readouterr().out
    assert "MODEL_NOT_CACHED" in out
    assert "subhue models pull faster-whisper-large-v3" in out


def test_funasr_model_aliases_resolve_hf_cache(tmp_path, monkeypatch, capsys):
    from subhue.core import worker

    cache = tmp_path / "cache"
    asr_snap = cache / "models--funasr--paraformer-zh" / "snapshots" / "rev1"
    vad_snap = cache / "models--funasr--fsmn-vad" / "snapshots" / "rev1"
    asr_snap.mkdir(parents=True)
    vad_snap.mkdir(parents=True)
    (asr_snap / "model.pt").write_bytes(b"weights")
    (vad_snap / "model.pt").write_bytes(b"weights")
    monkeypatch.setenv("SUBHUE_MODEL_CACHE", str(cache))
    monkeypatch.delenv("HF_HUB_CACHE", raising=False)
    monkeypatch.delenv("HF_HOME", raising=False)

    assert worker._resolve_funasr_model("paraformer-zh") == str(asr_snap)
    assert worker._resolve_funasr_model("fsmn-vad") == str(vad_snap)
    with pytest.raises(SystemExit):
        worker._resolve_funasr_model("ct-punc")
    out = capsys.readouterr().out
    assert "MODEL_NOT_CACHED" in out


def test_models_status_requires_complete_snapshot(tmp_path):
    from subhue.core.env_manager import models_status

    cfg = copy.deepcopy(DEFAULTS)
    cache = tmp_path / "cache"
    cfg["models"]["cache_dir"] = str(cache)
    repo_dir = cache / "models--Systran--faster-whisper-small"
    (repo_dir / "blobs").mkdir(parents=True)
    status = models_status(cfg)
    assert status["models"]["faster-whisper-small"]["cached"] is False

    snap = repo_dir / "snapshots" / "rev1"
    snap.mkdir(parents=True)
    assert models_status(cfg)["models"]["faster-whisper-small"]["cached"] is False
    (snap / "model.bin").write_bytes(b"weights")
    assert models_status(cfg)["models"]["faster-whisper-small"]["cached"] is True

    # Sharded safetensors index with a missing shard must not report cached=True.
    sharded = cache / "models--Qwen--Qwen3-ASR-1.7B" / "snapshots" / "rev1"
    sharded.mkdir(parents=True)
    (sharded / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"a": "model-00001-of-00002.safetensors", "b": "model-00002-of-00002.safetensors"}}),
        encoding="utf-8",
    )
    (sharded / "model-00002-of-00002.safetensors").write_bytes(b"part2")
    assert models_status(cfg)["models"]["qwen3-asr-1.7b"]["cached"] is False
    (sharded / "model-00001-of-00002.safetensors").write_bytes(b"part1")
    assert models_status(cfg)["models"]["qwen3-asr-1.7b"]["cached"] is True


def test_torch_index_numeric_version_comparison():
    detected: dict[str, Any] = {"kind": "cuda", "cuda_version": "12.10"}
    assert torch_index_for("auto", detected) == "https://download.pytorch.org/whl/cu126"
    assert torch_index_for("12.4", detected) == "https://download.pytorch.org/whl/cu124"
    assert torch_index_for("12.1", detected) == "https://download.pytorch.org/whl/cu121"
    assert torch_index_for("13.0", detected) == "https://download.pytorch.org/whl/cu130"
    assert torch_index_for("cpu", detected) == "https://download.pytorch.org/whl/cpu"


def test_aligners_batch_tracks_and_windows(tmp_path, monkeypatch):
    from conftest import make_ir, make_media, make_segment

    from subhue.align.ctc import align_with_ctc
    from subhue.align.qwen3 import align_with_qwen

    calls: list[dict[str, Any]] = []

    def fake_worker(extra, task, payload, cfg, *, timeout=3600.0):
        calls.append({"extra": extra, "task": task, "payload": payload})
        return {
            "results": [
                {
                    "segment_id": item["segment_id"],
                    "words": [{"text": item["text"], "start_ms": item["offset_ms"], "end_ms": item["offset_ms"] + 500}],
                }
                for window in payload["windows"]
                for item in window["items"]
            ]
        }

    monkeypatch.setattr("subhue.align.qwen3.run_worker", fake_worker)
    monkeypatch.setattr("subhue.align.ctc.run_worker", fake_worker)
    ir = make_ir(
        media=make_media(duration_ms=300_000),
        segments=[
            make_segment("seg_0001", 0, 2000, "a", track=0),
            make_segment("seg_0002", 500, 2500, "b", track=1),
            make_segment("seg_0003", 260_000, 262_000, "c", track=0),
        ],
    )
    for align in (align_with_qwen, align_with_ctc):
        calls.clear()
        candidate = ir.model_copy(deep=True)
        report = align(candidate, copy.deepcopy(DEFAULTS), audio_path=tmp_path / "a.wav")
        assert report["aligned"] == 3
        assert report["tracks"] == 2
        assert report["windows"] == 3
        assert report["overlapping_tracks"] == 2
        assert len(calls) == 1
        assert [window["track"] for window in calls[0]["payload"]["windows"]] == [0, 0, 1]
        assert candidate.segments[0].ext["overlapping_tracks"] is True
        assert candidate.segments[1].ext["overlapping_tracks"] is True
        assert not candidate.segments[2].ext.get("overlapping_tracks")


def test_resolve_center_channel_validation():
    assert pipeline_cmd._resolve_center_channel({"audio_channels": 6}, {}, True) is True
    assert pipeline_cmd._resolve_center_channel({"audio_channels": 6}, {}, False) is False
    assert pipeline_cmd._resolve_center_channel({"audio_channels": 6}, {"center_channel": True}, None) is True
    assert pipeline_cmd._resolve_center_channel({"audio_channels": 2}, {"center_channel": True}, None) is False
    try:
        pipeline_cmd._resolve_center_channel({"audio_channels": 2}, {}, True)
        raise AssertionError("expected SubhueError")
    except SubhueError as exc:
        assert exc.error_code == "CENTER_CHANNEL_UNAVAILABLE"


def test_fill_blocked_chunks_applies_midpoint_filter(tmp_path, monkeypatch):
    from subhue.core.cache import put_cached
    from subhue.providers.gemini import fill_blocked_chunks

    video = tmp_path / "v.mp4"
    video.write_bytes(b"v")
    ctx = _make_ctx(tmp_path, video)
    ctx.media = {"duration_ms": 12_000, "has_video": False, "fingerprint": "fp99"}
    put_cached(
        ctx.workspace_dir,
        "gemini_chunk:fp99:0:gemini-2.5-pro",
        {
            "chunk_index": 0,
            "start_ms": 0,
            "end_ms": 5000,
            "overlap_ms": 1000,
            "payload": {
                "language": "en",
                "segments": [
                    {"start": "00:01.000", "end": "00:02.000", "text": "early-0"},
                    {"start": "00:04.600", "end": "00:04.950", "text": "late-dup-in-0"},
                ],
            },
        },
    )
    write_json_atomic(
        ctx.workspace_dir / "chunks" / "gemini_state.json",
        {
            "model": "gemini-2.5-pro",
            "completed_chunks": [0],
            "blocked_chunks": [{"chunk_index": 1, "reason": "RECITATION"}],
            "chunks": [
                {"index": 0, "start_ms": 0, "end_ms": 5000, "path": str(tmp_path / "c0.m4a")},
                {"index": 1, "start_ms": 4000, "end_ms": 9000, "path": str(tmp_path / "c1.m4a")},
            ],
        },
    )
    extracted_paths: list[str] = []

    def fake_extract(source, out, cfg, **kwargs):
        extracted_paths.append(str(source))
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(b"RIFF")
        return out

    monkeypatch.setattr("subhue.providers.base.extract_audio", fake_extract)
    worker_audio_paths: list[str] = []

    def fake_worker(_extra, _task, payload, _cfg, **_kw):
        worker_audio_paths.append(str(payload["audio_path"]))
        return {
            "language": "en",
            "segments": [
                {"start_ms": 100, "end_ms": 400, "text": "early-dup-in-1"},
                {"start_ms": 600, "end_ms": 1200, "text": "kept-in-1"},
            ],
        }

    monkeypatch.setattr("subhue.core.runner.run_worker", fake_worker)
    out = fill_blocked_chunks(ctx)
    assert [s.text for s in out.segments] == ["early-0", "kept-in-1"]
    assert extracted_paths == [str(tmp_path / "c1.m4a")]
    assert worker_audio_paths[0].endswith("gemini_fallback_001_16k.wav")


def test_reconcile_distant_chorus_span_and_unmatched():
    from conftest import make_ir, make_media, make_segment

    from subhue.align.reconcile import propose_matches
    from subhue.schema.ir import SourceInfo

    ref = "君の声が聞こえる\n"
    ir = make_ir(
        media=make_media(duration_ms=300_000),
        segments=[
            make_segment("seg_0001", 0, 1500, "君の声", kind="singing"),
            make_segment("seg_0002", 240_000, 241_500, "が聞こえる", kind="singing"),
        ],
        source=SourceInfo(provider="test", model="unit", primary_language="ja"),
    )
    result = propose_matches(ir, ref)
    assert len(result.proposals) == 1
    assert result.proposals[0]["mapping_type"] == "N:1"
    assert "wide_time_span" in result.proposals[0]["flags"]
    assert result.summary["matched_ref_lines"] == 1
    assert result.summary["unmatched_ref_lines"] == []

    # Verify ref line dropped due to claimed_segs conflict is counted as unmatched
    ref_conflict = "君の声が聞こえる\n君の声が聞こえる\n"
    ir_single = make_ir(
        segments=[make_segment("seg_0001", 0, 2000, "君の声が聞こえる", kind="singing")],
        source=SourceInfo(provider="test", model="unit", primary_language="ja"),
    )
    res_conflict = propose_matches(ir_single, ref_conflict)
    assert res_conflict.summary["matched_ref_lines"] == 1
    assert len(res_conflict.summary["unmatched_ref_lines"]) == 1


def test_transcribe_vocal_sep_override_propagates_to_provider(tmp_path, monkeypatch):
    from subhue.core.workspace import Workspace

    video = tmp_path / "v.mp4"
    video.write_bytes(b"video")
    monkeypatch.chdir(tmp_path)
    ws = Workspace.create(tmp_path, video)
    ws.set_media(
        {"file_name": "v.mp4", "duration_ms": 5000, "has_video": True, "audio_stream_index": 0, "audio_channels": 2}
    )

    monkeypatch.setattr(
        pipeline_cmd,
        "separate_vocals",
        lambda run_dir, *_a, **_kw: {"output_path": str(run_dir / "stems" / "vocals_stereo.wav")},
    )
    captured: dict[str, Any] = {}

    class DummyProvider:
        def transcribe(self, ctx: ProviderContext) -> ProviderOutput:
            captured["vocal_sep"] = ctx.profile.get("vocal_sep")
            return ProviderOutput(
                provider="qwen3-asr",
                model="Qwen/Qwen3-ASR-1.7B",
                modality="audio",
                segments=[ProviderSegment(start_ms=0, end_ms=1000, text="ok")],
            )

    monkeypatch.setattr(pipeline_cmd, "_provider_for", lambda *_a, **_kw: DummyProvider())
    res = pipeline_cmd._impl_transcribe(str(video), None, profile_arg="podcast", provider="qwen3-asr", vocal_sep=True)
    assert res["ok"] is True
    assert captured["vocal_sep"] is True
    ws.load_manifest()
    assert ws.manifest["qwen_asr_model"] == "Qwen/Qwen3-ASR-1.7B"


def test_align_uses_manifest_and_default_qwen_asr_model(tmp_path, monkeypatch):
    from conftest import make_ir, make_segment

    from subhue.core.workspace import Workspace

    video = tmp_path / "v.mp4"
    video.write_bytes(b"video")
    monkeypatch.chdir(tmp_path)
    ws = Workspace.create(tmp_path, video)
    ws.set_media({"duration_ms": 5000, "has_video": False, "audio_stream_index": 0, "audio_channels": 1})
    ws.write_stage("01_raw", make_ir(segments=[make_segment("seg_0001", 0, 1000, "hi")]))

    cfg = copy.deepcopy(DEFAULTS)
    cfg["defaults"]["qwen_asr_model"] = "qwen3-asr-1.7b"
    monkeypatch.setattr(pipeline_cmd, "load_config", lambda _p: cfg)
    captured: list[dict[str, Any]] = []

    def fake_align(ir, cfg_, **kwargs):
        captured.append(kwargs)
        return {"aligner": "qwen3", "aligned": 1, "interpolated": 0, "warnings": ["anchor warning"]}

    monkeypatch.setattr(pipeline_cmd, "run_alignment", fake_align)
    monkeypatch.setattr(
        pipeline_cmd,
        "_prepare_align_audio",
        lambda ws_, *_a, **_kw: {"wav": ws_.run_dir / "a.wav", "intervals": [], "center_channel": False},
    )

    res_default = pipeline_cmd._impl_align(str(video), None)
    assert captured[-1]["qwen_asr_model"] == "Qwen/Qwen3-ASR-1.7B"
    assert res_default["warnings"] == ["anchor warning"]

    ws.load_manifest()
    ws.manifest["qwen_asr_model"] = "Qwen/Qwen3-ASR-0.6B"
    ws.save_manifest()
    pipeline_cmd._impl_align(str(video), None)
    assert captured[-1]["qwen_asr_model"] == "Qwen/Qwen3-ASR-0.6B"


def test_align_with_qwen_surfaces_anchor_warning(monkeypatch):
    from conftest import make_ir, make_media, make_segment

    from subhue.align.qwen3 import align_with_qwen
    from subhue.schema.ir import SourceInfo

    ir = make_ir(
        media=make_media(duration_ms=30_000),
        segments=[
            make_segment("seg_0001", 0, 1000, "a"),
            make_segment("seg_0002", 1000, 2000, "b"),
            make_segment("seg_0003", 2000, 3000, "c"),
        ],
        source=SourceInfo(provider="reference", model="ref", primary_language="ja"),
    )

    def fake_worker(extra, task, payload, cfg, *, timeout=3600.0):
        if task == "transcribe_qwen_asr_chunks":
            raise SubhueError("MODEL_NOT_CACHED", "model Qwen/Qwen3-ASR-1.7B is not cached")
        return {
            "results": [
                {"segment_id": "seg_0001", "words": [{"text": "a", "start_ms": 0, "end_ms": 900}]},
                {"segment_id": "seg_0002", "words": [{"text": "b", "start_ms": 1000, "end_ms": 1900}]},
                {"segment_id": "seg_0003", "words": [{"text": "c", "start_ms": 2000, "end_ms": 2900}]},
            ]
        }

    monkeypatch.setattr("subhue.align.qwen3.run_worker", fake_worker)
    report = align_with_qwen(ir, copy.deepcopy(DEFAULTS), audio_path="a.wav", asr_model="Qwen/Qwen3-ASR-1.7B")
    assert report["aligned"] == 3
    assert any("MODEL_NOT_CACHED" in w or "Qwen3-ASR-1.7B" in w for w in report["warnings"])


def test_funasr_flat_timestamp_with_extra_field_and_ensure_wav_16k(tmp_path, monkeypatch):
    from subhue.providers.base import ensure_wav_16k
    from subhue.providers.funasr import _timestamp_pairs

    assert _timestamp_pairs([150, 210, "extra"]) == [(150, 210)]

    src_wav = tmp_path / "in.wav"
    src_wav.write_bytes(b"RIFF")
    out_wav = tmp_path / "out.wav"
    assert ensure_wav_16k(src_wav, out_wav, copy.deepcopy(DEFAULTS)) == src_wav

    src_m4a = tmp_path / "in.m4a"
    src_m4a.write_bytes(b"m4a")
    calls: list[Path] = []

    def fake_extract(source, out, cfg, **kwargs):
        calls.append(Path(source))
        out.write_bytes(b"RIFF")
        return out

    monkeypatch.setattr("subhue.providers.base.extract_audio", fake_extract)
    assert ensure_wav_16k(src_m4a, out_wav, copy.deepcopy(DEFAULTS)) == out_wav
    assert calls == [src_m4a]
    # Up-to-date output is reused without re-extracting.
    assert ensure_wav_16k(src_m4a, out_wav, copy.deepcopy(DEFAULTS)) == out_wav
    assert len(calls) == 1


def test_qwen_asr_energy_valley_spans_and_collapse_detection():
    from array import array

    from subhue.core import worker

    sr = 16000
    # 45s loud audio with a clear quiet valley around 29.0s.
    data = array("f", [0.2] * (sr * 45))
    for i in range(sr * 28, sr * 30):
        data[i] = 0.001
    spans = worker._plan_energy_valley_spans(data, sr, 30_000)
    assert len(spans) == 2
    assert 27_500 <= spans[0][1] <= 30_500
    assert spans[0][1] == spans[1][0]
    assert spans[1][1] == 45_000

    collapsed, active_sec, n_chars = worker._is_collapsed_asr_chunk(data, sr, 0, 27_000, "ラ")
    assert collapsed is True
    assert active_sec >= 25.0
    assert n_chars == 1

    not_collapsed, _, _ = worker._is_collapsed_asr_chunk(data, sr, 0, 27_000, "これは十分な長さの歌詞テキストです" * 2)
    assert not_collapsed is False

    # Quiet audio must not be flagged as collapsed even with empty text.
    quiet = array("f", [0.005] * (sr * 20))
    quiet_collapsed, _, _ = worker._is_collapsed_asr_chunk(quiet, sr, 0, 20_000, "")
    assert quiet_collapsed is False


def test_qwen_asr_chunked_report_surfaces_warnings_and_missing_language(tmp_path, monkeypatch):
    video = tmp_path / "a.mp4"
    video.write_bytes(b"a")
    ctx = _make_ctx(tmp_path, video)
    ctx.media = {**ctx.media, "duration_ms": 120_000}
    (ctx.workspace_dir / "chunks").mkdir(parents=True, exist_ok=True)
    (ctx.workspace_dir / "chunks" / "analysis_16k.wav").write_bytes(b"RIFF")

    monkeypatch.setattr(
        "subhue.providers.qwen_asr.run_worker",
        lambda *_a, **_kw: {
            "chunks": [{"start_ms": 0, "end_ms": 30_000, "text": "一行目"}],
            "chunk_strategy": "energy_valley",
            "retried_chunks": [
                {"start_ms": 0, "end_ms": 30_000, "split_ms": 15_000, "prev_chars": 1, "active_sec": 28.0}
            ],
            "collapsed_chunks": [],
            "warnings": ["worker note"],
        },
    )
    out = QwenAsrProvider().transcribe(ctx)
    assert out.report["chunk_strategy"] == "energy_valley"
    assert len(out.report["retried_chunks"]) == 1
    assert "worker note" in out.report["warnings"]
    assert any("--language" in w for w in out.report["warnings"])


def test_doctor_dedupes_font_project_dirs(tmp_path, monkeypatch):
    from subhue.cli import env_cmd

    monkeypatch.chdir(tmp_path)
    res = env_cmd._impl_doctor()
    dirs = res["fonts"]["project_dirs"]
    assert len(dirs) == len(set(dirs))


def test_resolve_profile_rejects_unknown_explicit_qwen_model():
    cfg = copy.deepcopy(DEFAULTS)
    with pytest.raises(SubhueError) as exc:
        pipeline_cmd._resolve_profile_cfg(cfg, "podcast", "qwen3-asr", "typo-model", offline=True)
    assert exc.value.error_code == "UNKNOWN_MODEL"


def test_install_env_uses_pinned_python_and_recreates_mismatch(tmp_path, monkeypatch):
    from subhue.core import env_manager

    cfg = copy.deepcopy(DEFAULTS)
    env_root = tmp_path / "envs"
    cfg["models"]["env_root"] = str(env_root)
    py_path = env_manager.env_python(cfg, "vocal-sep")
    py_path.parent.mkdir(parents=True, exist_ok=True)
    py_path.write_bytes(b"fake-python")

    cmds: list[list[str]] = []

    monkeypatch.setattr(env_manager.shutil, "which", lambda name: "uv" if name == "uv" else None)
    monkeypatch.setattr(env_manager, "_venv_python_version", lambda _p: "3.14")
    monkeypatch.setattr(env_manager, "detect_gpu", lambda: {"kind": "cpu", "cuda_version": None, "mps": False})
    monkeypatch.setattr(env_manager, "_run", lambda cmd, **_kw: cmds.append(list(cmd)))

    res = env_manager.install_env(cfg, "vocal-sep", cuda="cpu")
    assert res["installed"] is True
    assert not env_manager.env_dir(cfg, "vocal-sep").exists()
    assert cmds[0][:4] == ["uv", "venv", str(env_manager.env_dir(cfg, "vocal-sep")), "--python"]
    assert cmds[0][4] == "3.13"
    assert any(cmd[-1] == "audio-separator[cpu]" for cmd in cmds)

    cmds.clear()
    monkeypatch.setattr(env_manager, "detect_gpu", lambda: {"kind": "cuda", "cuda_version": "13.0", "mps": False})
    env_manager.install_env(cfg, "vocal-sep", cuda="auto")
    assert any(cmd[-1] == "audio-separator[gpu]" for cmd in cmds)


def test_vocal_sep_engine_normalization_and_forwarding(tmp_path, monkeypatch):
    from subhue.core import worker
    from subhue.media import vocal_sep

    assert vocal_sep.normalize_vocal_sep_engine(None) == "demucs"
    assert vocal_sep.normalize_vocal_sep_engine("mdx") == "audio-separator"
    assert vocal_sep.normalize_vocal_sep_engine("audio-separator") == "audio-separator"
    assert worker._normalize_vocal_sep_engine("mdx-net") == "audio-separator"

    with pytest.raises(SubhueError) as exc:
        vocal_sep.normalize_vocal_sep_engine("invalid-engine")
    assert exc.value.error_code == "UNKNOWN_VOCAL_SEP_ENGINE"

    captured: dict[str, Any] = {}

    def fake_extract(*_a, **_kw):
        return tmp_path / "in.wav"

    def fake_worker(extra, task, payload, cfg, *, timeout=3600.0):
        captured["extra"] = extra
        captured["task"] = task
        captured["payload"] = payload
        Path(payload["output_path"]).write_bytes(b"RIFF")
        return {"output_path": payload["output_path"], "engine": payload["engine"], "model": "custom.onnx"}

    monkeypatch.setattr(vocal_sep, "extract_stereo_source", fake_extract)
    monkeypatch.setattr(vocal_sep, "run_worker", fake_worker)
    res = vocal_sep.separate_vocals(
        tmp_path,
        tmp_path / "v.mp4",
        copy.deepcopy(DEFAULTS),
        reuse=False,
        engine="mdx",
        model_filename="custom.onnx",
    )
    assert captured["extra"] == "vocal-sep"
    assert captured["payload"]["engine"] == "audio-separator"
    assert captured["payload"]["model_filename"] == "custom.onnx"
    assert res["engine"] == "audio-separator"
    assert res["model"] == "custom.onnx"
