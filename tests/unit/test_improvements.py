from __future__ import annotations

import copy
import json
import math
import re
import subprocess
import sys
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event

import httpx
import pytest

from subhue.align.ctc_decode import forced_align_ctc, spans_from_frame_labels
from subhue.core.cache import get_cached
from subhue.core.config import DEFAULTS
from subhue.core.env_manager import (
    FFMPEG_DOWNLOADS,
    install_portable_ffmpeg,
    parse_checksum_text,
    sha256_file,
    verify_sha256_file,
)
from subhue.core.workspace import Workspace
from subhue.providers import gemini as gemini_mod
from subhue.providers.base import ProviderContext
from subhue.providers.gemini import GeminiProvider, fill_blocked_chunks
from subhue.schema.response import SubhueError


def _make_ctx(tmp_path: Path, policies: dict | None = None, palette: list | None = None) -> ProviderContext:
    project = tmp_path / "proj"
    project.mkdir(parents=True, exist_ok=True)
    if palette is not None:
        (project / "palette.json").write_text(json.dumps(palette), encoding="utf-8")
    workspace = tmp_path / "ws"
    (workspace / "chunks").mkdir(parents=True, exist_ok=True)
    cfg = copy.deepcopy(DEFAULTS)
    cfg["policies"].update(policies or {})
    media_path = tmp_path / "v.mp4"
    if not media_path.exists():
        media_path.write_bytes(b"video")
    return ProviderContext(
        cfg=cfg,
        profile={"provider": "gemini", "model": "gemini-test", "modality": "video"},
        workspace_dir=workspace,
        media_path=media_path,
        media={"fingerprint": "fp123", "language": "en"},
        profile_name="live_concert",
        project_dir=project,
    )


def _chunks(tmp_path: Path, count: int, ranges: list[tuple[int, int, int, int]] | None = None) -> list[dict]:
    ranges = ranges or [
        (0, 0, 5000, 1000),
        (1, 4000, 9000, 0),
    ]
    out = []
    for idx, start, end, overlap in ranges[:count]:
        out.append(
            {
                "index": idx,
                "start_ms": start,
                "end_ms": end,
                "overlap_ms": overlap,
                "path": str(tmp_path / f"c{idx}.mp4"),
                "mime_type": "video/mp4",
            }
        )
    return out


def _gemini_response(payload: dict | None, *, finish: str = "STOP", tokens: int = 100) -> httpx.Response:
    parts = [{"text": json.dumps(payload or {})}] if payload is not None else []
    return httpx.Response(
        200,
        json={
            "candidates": [{"finishReason": finish, "content": {"parts": parts}}],
            "usageMetadata": {"totalTokenCount": tokens},
        },
    )


def _provider(handler, ctx: ProviderContext) -> tuple[GeminiProvider, dict[str, list]]:
    provider = GeminiProvider(api_key="test-key", client=httpx.Client(transport=httpx.MockTransport(handler)))
    status = {"uploaded": [], "deleted": [], "bodies": []}

    def fake_upload(client, key, path, mime_type, ctx):
        status["uploaded"].append(Path(path).name)
        return {"uri": f"files/{Path(path).name}", "name": f"files/{Path(path).name}", "mime_type": mime_type}

    provider.upload_file = fake_upload  # type: ignore[method-assign]
    provider.delete_file = lambda client, key, name: status["deleted"].append(name)  # type: ignore[method-assign]
    return provider, status


def _chunk_index_from_request(request: httpx.Request) -> int:
    text = request.content.decode("utf-8", errors="replace")
    m = re.search(r"Chunk index (\d+)", text)
    assert m, "chunk index missing in request"
    return int(m.group(1))


def test_gemini_success_stitch_midpoint_and_speakers(tmp_path, monkeypatch):
    ctx = _make_ctx(
        tmp_path,
        palette=[{"id": "spk_0", "name": "Singer A", "color": "#FFEE22", "visual_cue": "left"}],
    )
    chunks = _chunks(tmp_path, 2)
    monkeypatch.setattr(GeminiProvider, "_prepare_chunks", lambda self, c: chunks)
    payloads = {
        0: {
            "language": "en",
            "speakers": [
                {"id": "spk_0", "name": "Singer A"},
                {"id": "guest", "name": "Guest", "visual_cue": "red"},
            ],
            "segments": [
                {"start": "00:00.500", "end": "00:02.000", "text": "A", "speaker_ids": ["spk_0"]},
                {"start": "00:04.600", "end": "00:04.900", "text": "late-overlap", "speaker_ids": ["guest"]},
            ],
        },
        1: {
            "language": "en",
            "segments": [
                {"start": "00:00.400", "end": "00:00.800", "text": "early-overlap", "speaker_ids": ["guest"]},
                {"start": "00:00.500", "end": "00:02.000", "text": "boundary-at-mid", "speaker_ids": ["guest"]},
                {"start": "00:01.200", "end": "00:03.000", "text": "C", "speaker_ids": ["spk_1"]},
            ],
        },
    }

    def handler(request: httpx.Request) -> httpx.Response:
        idx = _chunk_index_from_request(request)
        body = json.loads(request.content.decode("utf-8"))
        system_text = body["systemInstruction"]["parts"][0]["text"]
        assert "Singer A" in system_text and "#FFEE22" in system_text
        return _gemini_response(payloads[idx], tokens=50)

    provider, status = _provider(handler, ctx)
    output = provider.transcribe(ctx)
    texts = [seg.text for seg in output.segments]
    assert texts == ["A", "boundary-at-mid", "C"]
    starts = [seg.start_ms for seg in output.segments]
    assert starts == [500, 4500, 5200]
    assert "late-overlap" not in texts and "early-overlap" not in texts
    assert output.segments[0].speaker_ids == ["spk_0"]
    assert output.segments[1].speaker_ids == ["c1_guest"]
    assert output.segments[2].speaker_ids == ["c1_spk_1"]
    assert output.speakers["spk_0"]["style"]["color"] == "#FFEE22"
    local_ids = {entry["id"] for entry in output.report["local_speakers"]}
    assert {"c0_guest", "c1_guest", "c1_spk_1"}.issubset(local_ids)
    assert "spk_0" not in local_ids
    assert output.report["tokens_used"] == 100
    assert output.report["chunks"] == 2
    assert sorted(status["uploaded"]) == ["c0.mp4", "c1.mp4"]
    assert sorted(status["deleted"]) == ["files/c0.mp4", "files/c1.mp4"]


def test_gemini_policy_block_tracks_chunk_index_and_fills_locally(tmp_path, monkeypatch):
    ctx = _make_ctx(tmp_path)
    chunks = _chunks(
        tmp_path,
        3,
        [(0, 0, 5000, 1000), (1, 4000, 9000, 1000), (2, 8000, 12000, 0)],
    )
    monkeypatch.setattr(GeminiProvider, "_prepare_chunks", lambda self, c: chunks)

    def handler(request: httpx.Request) -> httpx.Response:
        idx = _chunk_index_from_request(request)
        if idx == 1:
            return _gemini_response(None, finish="RECITATION", tokens=10)
        return _gemini_response(
            {
                "language": "en",
                "segments": [
                    {"start": "00:01.000", "end": "00:02.000", "text": f"gemini-{idx}"},
                ],
            },
            tokens=10,
        )

    provider, status = _provider(handler, ctx)
    with pytest.raises(SubhueError) as exc:
        provider.transcribe(ctx)
    assert exc.value.error_code == "CHUNK_BLOCKED_BY_POLICY"
    assert exc.value.exit_code == 25
    state = json.loads((ctx.workspace_dir / "chunks" / "meta" / "gemini_state.json").read_text(encoding="utf-8"))
    assert state["completed_chunks"] == [0, 2]
    assert state["blocked_chunks"] == [{"chunk_index": 1, "reason": "RECITATION"}]
    for idx in (0, 2):
        assert get_cached(ctx.workspace_dir, state["chunks"][idx]["cache_key"]) is not None
    assert len(status["deleted"]) == 3

    def fake_extract(source, out, cfg, **kwargs):
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(b"RIFF")
        return out

    monkeypatch.setattr("subhue.providers.base.extract_audio", fake_extract)

    def fake_worker(extra, task, payload, cfg, *, timeout=3600.0):
        assert extra == "local-asr"
        assert task == "transcribe_faster_whisper"
        assert str(payload["audio_path"]).endswith(".wav")
        return {
            "segments": [
                {
                    "start_ms": 200,
                    "end_ms": 1200,
                    "text": "local-blocked",
                    "language": "en",
                    "words": [],
                }
            ],
            "language": "en",
        }

    monkeypatch.setattr("subhue.core.runner.run_worker", fake_worker)
    merged = fill_blocked_chunks(ctx)
    texts = [seg.text for seg in merged.segments]
    assert "local-blocked" in texts
    assert "gemini-0" in texts and "gemini-2" in texts
    assert merged.report["local_filled_chunks"] == [1]
    local_seg = next(seg for seg in merged.segments if seg.text == "local-blocked")
    assert local_seg.start_ms == 4200 and local_seg.end_ms == 5200


def test_gemini_cache_separates_proxy_settings_and_response_prompt(tmp_path, monkeypatch):
    ctx = _make_ctx(tmp_path)
    ctx.media.update(duration_ms=10_000, has_video=True, audio_stream_index=0)
    encoded = []

    def write_proxy(cfg, tool, args, **kwargs):
        encoded.append(args)
        Path(args[-1]).write_bytes(b"proxy")

    monkeypatch.setattr(gemini_mod, "extract_audio", lambda src, dst, cfg, **kw: dst.write_bytes(b"wav"))
    monkeypatch.setattr(gemini_mod, "detect_speech_intervals_auto", lambda *_: [(0, 10_000)])
    monkeypatch.setattr("subhue.media.chunker.run_binary", write_proxy)
    provider = GeminiProvider()
    (first,) = provider._prepare_chunks(ctx)
    assert provider._prepare_chunks(ctx) == [first]
    key = gemini_mod._chunk_cache_key(ctx, first, "model", "prompt")
    assert gemini_mod._chunk_cache_key(ctx, first, "other-model", "prompt") != key
    assert gemini_mod._chunk_cache_key(ctx, first, "model", "other-prompt") != key
    assert gemini_mod._chunk_cache_key(ctx, {**first, "overlap_ms": 7}, "model", "prompt") != key

    ctx.profile["fps"] = 2
    (faster,) = provider._prepare_chunks(ctx)
    assert faster["path"] != first["path"]
    assert gemini_mod._chunk_cache_key(ctx, faster, "model", "prompt") != key
    ctx.media["audio_stream_index"] = 1
    (alternate,) = provider._prepare_chunks(ctx)
    assert alternate["path"] != faster["path"]
    assert len(encoded) == 3
    assert all(Path(chunk["path"]).read_bytes() == b"proxy" for chunk in (first, faster, alternate))


def test_gemini_discards_partial_proxy_after_failed_encoding(tmp_path, monkeypatch):
    ctx = _make_ctx(tmp_path)
    ctx.media["duration_ms"] = 10_000
    monkeypatch.setattr(gemini_mod, "extract_audio", lambda src, dst, cfg, **kw: dst.write_bytes(b"wav"))
    monkeypatch.setattr(gemini_mod, "detect_speech_intervals_auto", lambda *_: [(0, 10_000)])
    attempts = []

    def write_proxy(cfg, tool, args, **kwargs):
        staged = Path(args[-1])
        attempts.append(staged)
        if len(attempts) == 1:
            staged.write_bytes(b"partial")
            raise RuntimeError("encoding failed")
        staged.write_bytes(b"complete")

    monkeypatch.setattr("subhue.media.chunker.run_binary", write_proxy)
    provider = GeminiProvider()
    with pytest.raises(RuntimeError, match="encoding failed"):
        provider._prepare_chunks(ctx)
    assert not attempts[0].parent.exists()
    assert not list((ctx.workspace_dir / "chunks").glob("*.m4a"))
    (chunk,) = provider._prepare_chunks(ctx)
    assert Path(chunk["path"]).read_bytes() == b"complete"
    assert provider._prepare_chunks(ctx) == [chunk]
    assert len(attempts) == 2


def test_gemini_budget_cap_and_retry(tmp_path, monkeypatch):
    ctx = _make_ctx(tmp_path, policies={"max_cloud_tokens_per_run": 50, "max_retries_per_chunk": 2})
    chunks = _chunks(tmp_path, 1, [(0, 0, 5000, 0)])
    monkeypatch.setattr(GeminiProvider, "_prepare_chunks", lambda self, c: chunks)
    provider, status = _provider(lambda req: _gemini_response({"segments": []}, tokens=100), ctx)
    with pytest.raises(SubhueError) as exc:
        provider.transcribe(ctx)
    assert exc.value.error_code == "CLOUD_BUDGET_EXCEEDED"
    assert exc.value.exit_code == 40
    assert status["deleted"] == ["files/c0.mp4"]

    ctx2 = _make_ctx(tmp_path / "retry", policies={"max_retries_per_chunk": 2})
    monkeypatch.setattr(
        GeminiProvider, "_prepare_chunks", lambda self, c: _chunks(tmp_path / "retry", 1, [(0, 0, 5000, 0)])
    )
    monkeypatch.setattr(gemini_mod.time, "sleep", lambda s: None)
    calls = {"n": 0}

    def retry_handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] == 1:
            return httpx.Response(429, json={"error": "rate limit"})
        return _gemini_response(
            {
                "language": "en",
                "segments": [{"start": "00:00.100", "end": "00:01.000", "text": "retried"}],
            },
            tokens=10,
        )

    provider2, status2 = _provider(retry_handler, ctx2)
    out = provider2.transcribe(ctx2)
    assert [seg.text for seg in out.segments] == ["retried"]
    assert calls["n"] == 2
    assert len(status2["uploaded"]) == 1
    assert status2["deleted"] == ["files/c0.mp4"]


def test_portable_ffmpeg_sha256_verification(tmp_path):
    key = "win32" if __import__("os").name == "nt" else ("darwin" if sys.platform == "darwin" else "linux")
    spec = FFMPEG_DOWNLOADS[key]
    archive = tmp_path / "ffmpeg.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr(f"ffmpeg-build/bin/{spec['binary']}", b"fake-ffmpeg")
        zf.writestr(f"ffmpeg-build/bin/{spec['probe']}", b"fake-ffprobe")
    digest = sha256_file(archive)
    assert parse_checksum_text(f"{digest}  ffmpeg.zip") == digest
    assert parse_checksum_text("no checksum here") is None
    with pytest.raises(SubhueError) as exc:
        verify_sha256_file(archive, "0" * 64)
    assert exc.value.error_code == "FFMPEG_CHECKSUM_MISMATCH"

    cfg = copy.deepcopy(DEFAULTS)
    cfg["models"]["env_root"] = str(tmp_path / "ok" / "envs")
    result = install_portable_ffmpeg(cfg, archive_path=archive, expected_sha256=digest)
    assert result["installed"] is True
    assert result["checksum_verified"] is True
    assert result["sha256"] == digest
    for binary in result["binaries"]:
        assert Path(binary).is_file()
    assert archive.is_file()

    cfg_bad = copy.deepcopy(DEFAULTS)
    cfg_bad["models"]["env_root"] = str(tmp_path / "bad" / "envs")
    with pytest.raises(SubhueError) as exc2:
        install_portable_ffmpeg(cfg_bad, archive_path=archive, expected_sha256="f" * 64)
    assert exc2.value.error_code == "FFMPEG_CHECKSUM_MISMATCH"
    bad_bins = Path(cfg_bad["models"]["env_root"]).parent / "bin"
    binary_name = spec["binary"]
    assert binary_name is not None
    assert not (bad_bins / binary_name).exists()

    sidecar = archive.with_name(archive.name + ".sha256")
    sidecar.write_text(f"{digest}  ffmpeg.zip\n", encoding="utf-8")
    cfg_side = copy.deepcopy(DEFAULTS)
    cfg_side["models"]["env_root"] = str(tmp_path / "side" / "envs")
    result2 = install_portable_ffmpeg(cfg_side, archive_path=archive)
    assert result2["checksum_verified"] is True


def _log_probs(probs: list[float]) -> list[float]:
    return [math.log(p) for p in probs]


def test_ctc_forced_alignment_and_frame_labels():
    frames = [
        _log_probs([0.90, 0.05, 0.05]),
        _log_probs([0.05, 0.90, 0.05]),
        _log_probs([0.90, 0.05, 0.05]),
        _log_probs([0.05, 0.05, 0.90]),
        _log_probs([0.90, 0.05, 0.05]),
        _log_probs([0.90, 0.05, 0.05]),
    ]
    assert forced_align_ctc([1, 2], frames, blank=0) == [(1, 2), (3, 4)]
    repeated_frames = [
        _log_probs([0.05, 0.90, 0.05]),
        _log_probs([0.90, 0.05, 0.05]),
        _log_probs([0.05, 0.90, 0.05]),
        _log_probs([0.90, 0.05, 0.05]),
    ]
    assert forced_align_ctc([1, 1], repeated_frames, blank=0) == [(0, 1), (2, 3)]
    assert forced_align_ctc([], frames) == []
    with pytest.raises(ValueError):
        forced_align_ctc([1, 2, 1], [[_log_probs([1.0, 0.0, 0.0])[0]] * 3], blank=0)

    assert spans_from_frame_labels([0, 1, 0, 2, 0], [1, 2], blank=0) == [(1, 2), (3, 4)]
    assert spans_from_frame_labels([1, 1, 0, 1, 1], [1, 1], blank=0) == [(0, 2), (3, 5)]
    assert spans_from_frame_labels([0, 1, 0], [1, 2], blank=0) == [(1, 2), None]


def test_workspace_cross_process_lock_conflict(tmp_path):
    video = tmp_path / "v.mp4"
    video.write_bytes(b"VIDEO" + b"x" * 100)
    ws = Workspace.create(tmp_path, video)
    lock_path = ws.run_dir / ".lock"
    script = (
        "import sys, time\n"
        "from filelock import FileLock\n"
        "lock = FileLock(sys.argv[1])\n"
        "lock.acquire()\n"
        "print('locked', flush=True)\n"
        "time.sleep(5)\n"
    )
    proc = subprocess.Popen(
        [sys.executable, "-c", script, str(lock_path)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        assert proc.stdout is not None
        line = proc.stdout.readline().strip()
        assert line == "locked"
        with pytest.raises(SubhueError) as exc, ws.lock(timeout=0.2):
            pass
        assert exc.value.error_code == "WORKSPACE_LOCKED"
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()


@pytest.mark.parametrize("shared_instance", [False, True])
def test_workspace_stale_refresh_keeps_lock_from_read_to_write(tmp_path, monkeypatch, shared_instance):
    from conftest import make_ir

    from subhue.core import workspace as workspace_mod

    video = tmp_path / "v.mp4"
    video.write_bytes(b"video")
    ws = Workspace.create(tmp_path, video)
    ws.write_stage("01_raw", make_ir())
    ws.stage_path("01_raw").unlink()
    writer = ws if shared_instance else Workspace(tmp_path, ws.run_dir)
    reached_save = Event()
    release_save = Event()
    original_write = workspace_mod.write_json_atomic

    def pause_refresh(path, data):
        reached_save.set()
        assert release_save.wait(5)
        original_write(path, data)

    def attempt_write():
        with writer.lock(timeout=0):
            writer.set_media({"duration_ms": 2000})

    monkeypatch.setattr(workspace_mod, "write_json_atomic", pause_refresh)
    with ThreadPoolExecutor(max_workers=1) as executor:
        refresh = executor.submit(ws.refresh_stale)
        try:
            assert reached_save.wait(5)
            with pytest.raises(SubhueError) as exc:
                attempt_write()
            assert exc.value.error_code == "WORKSPACE_LOCKED"
        finally:
            release_save.set()
        assert refresh.result(timeout=5)["01_raw"]["stale"] is True
    attempt_write()
    assert ws.load_manifest()["media"]["duration_ms"] == 2000
    assert ws.manifest["stages"]["01_raw"]["stale"] is True
