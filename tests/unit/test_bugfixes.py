from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import httpx

from subcli.cli import pipeline_cmd, workspace_cmd
from subcli.core.config import DEFAULTS
from subcli.core.env_manager import torch_index_for
from subcli.core.workspace import Workspace, write_json_atomic
from subcli.providers.base import ProviderContext, ProviderOutput, ProviderSegment
from subcli.providers.funasr import FunAsrProvider
from subcli.providers.gemini import GeminiProvider
from subcli.providers.qwen_asr import QwenAsrProvider
from subcli.schema.response import SubcliError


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
    assert ir.speakers["spk_0"].style.color == "#CCCCCC"


def test_gemini_overlap_ms_is_positive(tmp_path, monkeypatch):
    video = tmp_path / "v.mp4"
    video.write_bytes(b"v")
    ctx = _make_ctx(tmp_path, video)
    audio_dir = ctx.workspace_dir / "chunks"
    audio_dir.mkdir(parents=True, exist_ok=True)
    (audio_dir / "analysis_16k.wav").write_bytes(b"RIFF")
    for idx in (0, 1):
        (audio_dir / f"audio_chunk_{idx:03d}.m4a").write_bytes(b"m4a")

    monkeypatch.setattr("subcli.providers.gemini.detect_speech_intervals", lambda _p: [(0, 20_000)])
    monkeypatch.setattr(
        "subcli.providers.gemini.chunk_ranges",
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
        raise AssertionError("expected SubcliError")
    except SubcliError as exc:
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

    def fake_delete(url: str, timeout: float = 30.0) -> FakeResp:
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
        "subcli.providers.funasr.run_worker",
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
        "subcli.providers.qwen_asr.run_worker",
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


def test_torch_index_numeric_version_comparison():
    detected: dict[str, Any] = {"kind": "cuda", "cuda_version": "12.10"}
    assert torch_index_for("auto", detected) == "https://download.pytorch.org/whl/cu126"
    assert torch_index_for("12.4", detected) == "https://download.pytorch.org/whl/cu124"
    assert torch_index_for("12.1", detected) == "https://download.pytorch.org/whl/cu121"
    assert torch_index_for("13.0", detected) == "https://download.pytorch.org/whl/cu130"
    assert torch_index_for("cpu", detected) == "https://download.pytorch.org/whl/cpu"
