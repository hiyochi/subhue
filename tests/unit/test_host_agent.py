from __future__ import annotations

import copy
import json
import shutil
from pathlib import Path

import pytest
from PIL import Image
from typer.testing import CliRunner

from subhue.cli.main import app
from subhue.cli.workspace_cmd import _ws_brief
from subhue.core.config import DEFAULTS
from subhue.core.workspace import Workspace, write_json_atomic
from subhue.media import chunker
from subhue.media.ffmpeg import probe_media
from subhue.providers.base import ProviderContext
from subhue.providers.host_agent import (
    assemble_host_agent,
    host_agent_progress,
    ingest_host_agent_chunk,
    ingest_local_fallback_chunk,
    parse_draft_timestamp_ms,
    prepare_host_agent,
)
from subhue.schema.response import EXIT_USAGE, SubhueError

runner = CliRunner()


def _cfg(tmp_path: Path) -> dict:
    cfg = copy.deepcopy(DEFAULTS)
    cfg["models"]["env_root"] = str(tmp_path / "envs")
    cfg["models"]["cache_dir"] = str(tmp_path / "models")
    return cfg


def _make_ctx(project: Path, ws: Workspace, cfg: dict, video: Path, media: dict) -> ProviderContext:
    return ProviderContext(
        cfg=cfg,
        profile=dict(cfg["profiles"]["live_concert_agent"]),
        workspace_dir=ws.run_dir,
        media_path=video,
        media=media,
        profile_name="live_concert_agent",
        project_dir=project,
    )


def test_parse_draft_timestamp_ms_variants():
    assert parse_draft_timestamp_ms("00:01.250") == 1250
    assert parse_draft_timestamp_ms("01:02:03.5") == 3_723_500
    assert parse_draft_timestamp_ms(1.5) == 1500
    assert parse_draft_timestamp_ms(2000) == 2000
    assert parse_draft_timestamp_ms("12.34s") == 12340
    for bad in ("99:99.000", "abc", -1, True):
        with pytest.raises((ValueError, TypeError)):
            parse_draft_timestamp_ms(bad)


def test_live_concert_agent_profile_exists():
    from subhue.core.config import resolve_profile

    name, profile = resolve_profile(DEFAULTS, "live_concert_agent")
    assert name == "live_concert_agent"
    assert profile["provider"] == "host_agent"
    assert profile["provider_chain"] == ["host_agent"]
    assert profile["max_chunk_mb"] == 12
    assert profile["chunk_minutes"] == 4
    # Inherited from live_concert via extends
    assert profile["vocal_sep"] is True
    assert profile["aligner"] == "ctc"


def test_host_agent_prepare_ingest_assemble_and_resume(tmp_path, monkeypatch):
    project = tmp_path / "proj"
    project.mkdir()
    video = project / "live.mp4"
    video.write_bytes(b"VIDEO" + b"0" * 128)
    ws = Workspace.create(project, video)
    cfg = _cfg(tmp_path)
    media = {
        "file_name": video.name,
        "coded_width": 1280,
        "coded_height": 720,
        "display_width": 1280,
        "display_height": 720,
        "duration_ms": 10_000,
        "has_video": True,
        "audio_stream_index": 0,
        "audio_start_offset_ms": 0,
        "fingerprint": ws.manifest["video"]["fingerprint"],
    }
    ws.set_media(media)
    write_json_atomic(
        project / "palette.json",
        {"speakers": [{"id": "spk_a", "name": "Alice", "color": "#FFEE22", "visual_cue": "red"}]},
    )

    # Mock media helpers so this unit test runs fast without encoding
    def fake_extract(src, dst, *_a, **_kw):
        Path(dst).parent.mkdir(parents=True, exist_ok=True)
        Path(dst).write_bytes(b"RIFF")
        return Path(dst)

    def fake_encode(src, dst, *_a, **_kw):
        Path(dst).parent.mkdir(parents=True, exist_ok=True)
        Path(dst).write_bytes(b"CHUNK")
        return Path(dst)

    monkeypatch.setattr("subhue.providers.host_agent.extract_audio", fake_extract)
    monkeypatch.setattr("subhue.providers.host_agent.detect_speech_intervals_auto", lambda *_a, **_kw: [(0, 10_000)])
    monkeypatch.setattr(
        "subhue.providers.host_agent.chunk_ranges",
        lambda *_a, **_kw: [
            {"index": 0, "start_ms": 0, "end_ms": 6000},
            {"index": 1, "start_ms": 4000, "end_ms": 10_000},
        ],
    )
    monkeypatch.setattr("subhue.providers.host_agent.encode_proxy_chunk_capped", fake_encode)

    from subhue.core.config import resolve_profile

    _, resolved_profile = resolve_profile(cfg, "live_concert_agent")
    ctx = ProviderContext(
        cfg=cfg,
        profile=resolved_profile,
        workspace_dir=ws.run_dir,
        media_path=video,
        media=media,
        profile_name="live_concert_agent",
        project_dir=project,
    )
    prep = prepare_host_agent(ctx, modality="video", max_chunk_mb=10)
    assert prep["total_chunks"] == 2
    assert prep["palette"][0]["id"] == "spk_a"
    assert "segment_fields" in prep["draft_schema"]

    # Reject incomplete assemble
    with pytest.raises(SubhueError) as exc:
        assemble_host_agent(ctx)
    assert exc.value.error_code == "CHUNKS_INCOMPLETE"
    assert exc.value.exit_code == EXIT_USAGE

    # Ingest validation failures -> exit code 2
    bad_json = tmp_path / "bad.json"
    bad_json.write_text("{invalid", encoding="utf-8")
    with pytest.raises(SubhueError) as exc_json:
        ingest_host_agent_chunk(ctx, chunk_index=0, input_path=bad_json)
    assert exc_json.value.error_code == "DRAFT_INVALID_JSON"
    assert exc_json.value.exit_code == EXIT_USAGE
    assert exc_json.value.details["line"] == 1

    bad_ts = tmp_path / "bad_ts.json"
    bad_ts.write_text(json.dumps([{"start": "00:05.000", "end": "00:02.000", "text": "oops"}]), encoding="utf-8")
    with pytest.raises(SubhueError) as exc_ts:
        ingest_host_agent_chunk(ctx, chunk_index=0, input_path=bad_ts)
    assert exc_ts.value.error_code == "DRAFT_TIMESTAMP_INVALID"
    assert exc_ts.value.exit_code == EXIT_USAGE

    # Valid flat-array draft for chunk 0 (known speaker + overlapping duplicate)
    d0 = tmp_path / "d0.json"
    d0.write_text(
        json.dumps(
            [
                {"start": "00:01.000", "end": "00:02.500", "spk": "spk_a", "track": 0, "text": "hello world"},
                {"start": "00:04.500", "end": "00:05.500", "spk": "spk_a", "track": 0, "text": "overlap line"},
            ]
        ),
        encoding="utf-8",
    )
    ing0 = ingest_host_agent_chunk(ctx, chunk_index=0, input_path=d0)
    assert ing0["segments_ingested"] == 2
    assert ing0["progress"]["ingested_chunks"] == [0]
    assert ing0["progress"]["pending_chunks"] == [1]

    # Resume prepare skips chunk 0
    prep2 = prepare_host_agent(ctx, modality="video", max_chunk_mb=10)
    assert prep2["skipped_ingested"] == [0]

    # Valid object draft for chunk 1 with new local speaker
    d1 = tmp_path / "d1.json"
    d1.write_text(
        json.dumps(
            {
                "language": "en",
                "speakers": [{"id": "guest", "name": "Guest", "visual_cue": "blue jacket"}],
                "segments": [
                    {"start": "00:00.500", "end": "00:01.500", "spk": "guest", "track": 0, "text": "overlap line"},
                    {"start": "00:02.000", "end": "00:03.500", "spk": "guest", "track": 1, "text": "second part"},
                ],
            }
        ),
        encoding="utf-8",
    )
    ing1 = ingest_host_agent_chunk(ctx, chunk_index=1, input_path=d1)
    assert ing1["progress"]["complete"] is True

    out = assemble_host_agent(ctx)
    assert out.provider == "host_agent"
    assert out.capabilities["has_word_timestamps"] is False
    assert "c1_guest" in out.speakers
    texts = [s.text for s in out.segments]
    assert texts.count("overlap line") == 1
    assert "hello world" in texts and "second part" in texts

    # Verify resume-brief includes host_agent progress
    brief = _ws_brief(ws)
    assert brief["host_agent"]["complete"] is True
    assert brief["host_agent"]["ingested_chunks"] == [0, 1]


def test_host_agent_resume_binds_drafts_to_chunk_ranges_and_audio_track(tmp_path, monkeypatch):
    video = tmp_path / "live.mp4"
    video.write_bytes(b"video")
    ws = Workspace.create(tmp_path, video)
    media = {"duration_ms": 600_000, "fingerprint": "fp", "audio_stream_index": 0}
    ctx = _make_ctx(tmp_path, ws, _cfg(tmp_path), video, media)
    monkeypatch.setattr(
        "subhue.providers.host_agent.extract_audio", lambda src, dst, cfg, **kw: dst.write_bytes(b"wav")
    )
    monkeypatch.setattr(
        "subhue.providers.host_agent.encode_audio_chunk_capped", lambda src, dst, cfg, **kw: dst.write_bytes(b"aac")
    )
    monkeypatch.setattr("subhue.providers.host_agent.detect_speech_intervals_auto", lambda *_: [(0, 600_000)])
    draft = tmp_path / "draft.json"
    write_json_atomic(draft, [{"start": 5000, "end": 6000, "text": "old draft"}])

    old = prepare_host_agent(ctx, modality="audio", chunk_minutes=4)
    for chunk in old["chunks"]:
        ingest_host_agent_chunk(ctx, chunk_index=chunk["index"], input_path=draft)
    previous = assemble_host_agent(ctx)
    assert previous.segments[1].start_ms == 238_000
    records = list((ws.run_dir / "chunks" / "meta" / "host_agent").glob("*.ingested.json"))
    assert len(records) == old["total_chunks"]

    changed = prepare_host_agent(ctx, modality="audio", chunk_minutes=2)
    assert changed["chunks"][1]["start_ms"] == 113_000
    assert changed["chunks"][1]["audio_path"] != old["chunks"][1]["audio_path"]
    assert changed["skipped_ingested"] == []
    changed_progress = host_agent_progress(ws.run_dir)
    assert changed_progress is not None
    assert changed_progress["ingested_chunks"] == []
    with pytest.raises(SubhueError, match="missing"):
        assemble_host_agent(ctx)
    assert all(record.is_file() for record in records)

    restored = prepare_host_agent(ctx, modality="audio", chunk_minutes=4)
    assert restored["skipped_ingested"] == list(range(old["total_chunks"]))
    assert assemble_host_agent(ctx).segments == previous.segments

    media["audio_stream_index"] = 1
    alternate = prepare_host_agent(ctx, modality="audio", chunk_minutes=4)
    assert alternate["chunks"][0]["audio_path"] != old["chunks"][0]["audio_path"]
    assert alternate["skipped_ingested"] == []

    media["audio_stream_index"] = 0
    records[0].write_text("{", encoding="utf-8")
    repaired = prepare_host_agent(ctx, modality="audio", chunk_minutes=4)
    progress = host_agent_progress(ws.run_dir)
    assert progress is not None
    assert len(repaired["skipped_ingested"]) == old["total_chunks"] - 1
    assert len(progress["pending_chunks"]) == 1
    ingest_host_agent_chunk(ctx, chunk_index=progress["pending_chunks"][0], input_path=draft)
    assert assemble_host_agent(ctx).segments == previous.segments


def test_host_agent_local_fallback_ingest(tmp_path, monkeypatch):
    project = tmp_path / "proj"
    project.mkdir()
    video = project / "v.mp4"
    video.write_bytes(b"v" * 64)
    ws = Workspace.create(project, video)
    cfg = _cfg(tmp_path)
    media = {"duration_ms": 5000, "has_video": False, "fingerprint": ws.manifest["video"]["fingerprint"]}
    ws.set_media(media)
    chunk_audio = ws.run_dir / "chunks" / "host_agent" / "chunk_000.m4a"
    chunk_audio.parent.mkdir(parents=True, exist_ok=True)
    chunk_audio.write_bytes(b"m4a")
    write_json_atomic(
        ws.run_dir / "chunks" / "host_agent" / "plan.json",
        {
            "provider": "host_agent",
            "modality": "audio",
            "language": "en",
            "chunks": [{"index": 0, "start_ms": 0, "end_ms": 5000, "audio_path": str(chunk_audio)}],
        },
    )
    extracted_sources: list[str] = []

    def fake_extract(source, out, cfg, **kwargs):
        extracted_sources.append(str(source))
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(b"RIFF")
        return out

    monkeypatch.setattr("subhue.providers.base.extract_audio", fake_extract)
    worker_paths: list[str] = []

    def fake_worker(_extra, _task, payload, _cfg, **_kw):
        worker_paths.append(str(payload["audio_path"]))
        return {
            "language": "en",
            "segments": [{"start_ms": 200, "end_ms": 1500, "text": "fallback line"}],
        }

    monkeypatch.setattr("subhue.core.runner.run_worker", fake_worker)
    from subhue.core.config import resolve_profile

    _, resolved_profile = resolve_profile(cfg, "live_concert_agent")
    ctx = ProviderContext(
        cfg=cfg,
        profile=resolved_profile,
        workspace_dir=ws.run_dir,
        media_path=video,
        media=media,
        profile_name="live_concert_agent",
        project_dir=project,
    )
    res = ingest_local_fallback_chunk(ctx, chunk_index=0)
    assert extracted_sources == [str(chunk_audio)]
    assert worker_paths[0].endswith("chunk_000_fallback_16k.wav")
    assert res["source"] == "local_fallback"
    prog = host_agent_progress(ws.run_dir)
    assert prog is not None and prog["complete"] is True
    out = assemble_host_agent(ctx)
    assert out.report["local_filled_chunks"] == [0]
    assert [s.text for s in out.segments] == ["fallback line"]


def test_host_agent_cli_audio_keyframes_real_ffmpeg(tmp_path, monkeypatch, sample_video):
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        pytest.skip("ffmpeg not installed")
    project = tmp_path / "proj"
    project.mkdir()
    monkeypatch.chdir(project)

    original_run_binary = chunker.run_binary
    sheet_commands = []

    def capture_ffmpeg(cfg, name, args, **kwargs):
        if args[-1].endswith(".png"):
            sheet_commands.append(args)
        return original_run_binary(cfg, name, args, **kwargs)

    monkeypatch.setattr(chunker, "run_binary", capture_ffmpeg)
    p_res = runner.invoke(app, ["probe", str(sample_video)])
    assert p_res.exit_code == 0, p_res.output

    # Backward-compat help works for transcribe and subcommands
    h_res = runner.invoke(app, ["transcribe", "--help"])
    assert h_res.exit_code == 0
    assert "prepare" in h_res.output and "ingest" in h_res.output and "assemble" in h_res.output

    prep = runner.invoke(
        app,
        [
            "transcribe",
            "prepare",
            "--for",
            str(sample_video),
            "--provider",
            "host_agent",
            "--modality",
            "audio+keyframes",
            "--max-chunk-mb",
            "2",
        ],
    )
    assert prep.exit_code == 0, prep.output
    prep_json = json.loads(prep.stdout)
    assert prep_json["ok"] is True
    assert prep_json["modality"] == "audio+keyframes"
    chunk0 = prep_json["chunks"][0]
    assert Path(chunk0["audio_path"]).is_file()
    assert len(sheet_commands) == 1
    assert sheet_commands[0].count("-ss") == 8
    with Image.open(chunk0["keyframes_path"]) as sheet:
        assert sheet.size == (1280, 360)
    assert Path(chunk0["audio_path"]).stat().st_size <= 2 * 1024 * 1024
    # Verify real media duration sanity
    assert probe_media(sample_video, _cfg(tmp_path))["duration_ms"] > 0

    draft = project / "draft_0.json"
    draft.write_text(
        json.dumps([{"start": "00:00.200", "end": "00:01.800", "spk": "spk_0", "track": 0, "text": "host line"}]),
        encoding="utf-8",
    )
    ing = runner.invoke(
        app,
        ["transcribe", "ingest", "--for", str(sample_video), "--chunk", "0", "--input", str(draft)],
    )
    assert ing.exit_code == 0, ing.output

    asm = runner.invoke(app, ["transcribe", "assemble", "--for", str(sample_video)])
    assert asm.exit_code == 0, asm.output
    asm_json = json.loads(asm.stdout)
    assert asm_json["ok"] is True
    assert asm_json["provider"] == "host_agent"
    assert asm_json["segments"] == 1


def test_host_agent_profile_fps_invalidation_and_fallback_options(tmp_path, monkeypatch):
    project = tmp_path / "proj"
    project.mkdir()
    video = project / "v.mp4"
    video.write_bytes(b"v" * 64)
    ws = Workspace.create(project, video)
    cfg = _cfg(tmp_path)
    media = {
        "duration_ms": 6000,
        "has_video": True,
        "audio_stream_index": 0,
        "audio_start_offset_ms": 0,
        "fingerprint": ws.manifest["video"]["fingerprint"],
    }
    ws.set_media(media)

    seen_fps: list[float] = []

    def fake_extract(_src, dst, *_a, **_kw):
        Path(dst).parent.mkdir(parents=True, exist_ok=True)
        Path(dst).write_bytes(b"RIFF")
        return Path(dst)

    def fake_encode(_src, dst, *_a, **kw):
        seen_fps.append(float(kw["fps"]))
        Path(dst).parent.mkdir(parents=True, exist_ok=True)
        Path(dst).write_bytes(b"CHUNK")
        return Path(dst)

    monkeypatch.setattr("subhue.providers.host_agent.extract_audio", fake_extract)
    monkeypatch.setattr("subhue.providers.host_agent.detect_speech_intervals_auto", lambda *_a, **_kw: [(0, 6000)])
    monkeypatch.setattr(
        "subhue.providers.host_agent.chunk_ranges",
        lambda *_a, **_kw: [{"index": 0, "start_ms": 0, "end_ms": 6000}],
    )
    monkeypatch.setattr("subhue.providers.host_agent.encode_proxy_chunk_capped", fake_encode)

    # Inherits profile fps=0.5 when fps=None
    ctx = ProviderContext(
        cfg=cfg,
        profile={**cfg["profiles"]["screencast"], "fps": 0.5, "model": "medium", "qwen_asr_model": "1.7b"},
        workspace_dir=ws.run_dir,
        media_path=video,
        media=media,
        profile_name="screencast",
        project_dir=project,
        extra={"language": "ja"},
    )
    prep1 = prepare_host_agent(ctx, modality="video")
    assert seen_fps == [0.5]
    saved = json.loads(Path(prep1["plan_path"]).read_text(encoding="utf-8"))
    assert saved["profile"] == "screencast"
    assert saved["fps"] == 0.5

    # Repeating with same settings reuses existing chunk file
    prepare_host_agent(ctx, modality="video")
    assert seen_fps == [0.5]

    # Changing fps invalidates and re-encodes pending chunk
    prepare_host_agent(ctx, modality="video", fps=2.0)
    assert seen_fps == [0.5, 2.0]

    # local_fallback respects profile model for faster-whisper and supports qwen3-asr
    monkeypatch.setattr("subhue.providers.base.extract_audio", fake_extract)
    calls: list[tuple[str, str, dict]] = []

    def fake_worker(extra, task, payload, _cfg, **_kw):
        calls.append((extra, task, payload))
        if task == "transcribe_qwen_asr":
            return {
                "raw": {"language": "Japanese", "segments": [{"start_ms": 100, "end_ms": 900, "text": "こんにちは"}]}
            }
        return {"language": "ja", "segments": [{"start_ms": 100, "end_ms": 900, "text": "fw"}]}

    monkeypatch.setattr("subhue.core.runner.run_worker", fake_worker)
    r_fw = ingest_local_fallback_chunk(ctx, chunk_index=0)
    assert r_fw["fallback_provider"] == "faster-whisper"
    assert calls[0][2]["model"] == "medium"

    r_qwen = ingest_local_fallback_chunk(ctx, chunk_index=0, fallback_provider="qwen3-asr")
    assert r_qwen["fallback_provider"] == "qwen3-asr"
    assert calls[1][0] == "align-qwen"
    assert calls[1][1] == "transcribe_qwen_asr"
    assert calls[1][2]["model_path"] == "Qwen/Qwen3-ASR-1.7B"
    assert calls[1][2]["language"] == "ja"

    with pytest.raises(SubhueError) as exc:
        ingest_local_fallback_chunk(ctx, chunk_index=0, fallback_provider="unknown")
    assert exc.value.error_code == "UNKNOWN_FALLBACK_PROVIDER"


def test_host_agent_cli_profile_inheritance_and_manifest_vocal_sep(tmp_path, monkeypatch, sample_video):
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        pytest.skip("ffmpeg not installed")
    project = tmp_path / "proj"
    project.mkdir()
    monkeypatch.chdir(project)
    assert runner.invoke(app, ["probe", str(sample_video)]).exit_code == 0

    prep = runner.invoke(
        app,
        [
            "transcribe",
            "prepare",
            "--for",
            str(sample_video),
            "--profile",
            "screencast",
            "--modality",
            "audio",
            "--max-chunk-mb",
            "2",
        ],
    )
    assert prep.exit_code == 0, prep.output
    assert json.loads(prep.stdout)["profile"] == "screencast"

    draft = project / "draft_0.json"
    draft.write_text(
        json.dumps([{"start": "00:00.200", "end": "00:01.200", "spk": "spk_0", "track": 0, "text": "slide note"}]),
        encoding="utf-8",
    )
    assert (
        runner.invoke(
            app,
            ["transcribe", "ingest", "--for", str(sample_video), "--chunk", "0", "--input", str(draft)],
        ).exit_code
        == 0
    )
    asm = runner.invoke(app, ["transcribe", "assemble", "--for", str(sample_video)])
    assert asm.exit_code == 0, asm.output
    asm_json = json.loads(asm.stdout)
    assert asm_json["profile"] == "screencast"
    assert asm_json["vocal_sep_engine"] == "demucs"


def test_chunker_proxy_scale_uses_force_divisible_by_2(tmp_path, monkeypatch):
    from subhue.media.chunker import encode_proxy_chunk_capped, make_proxy_video

    cmds: list[list[str]] = []

    def fake_run(_cfg, _bin, args, **_kw):
        cmds.append(list(args))
        out = Path(args[-1])
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(b"MP4")

    monkeypatch.setattr("subhue.media.chunker.run_binary", fake_run)
    cfg = _cfg(tmp_path)
    make_proxy_video(tmp_path / "in.mp4", tmp_path / "p1.mp4", cfg)
    encode_proxy_chunk_capped(tmp_path / "in.mp4", tmp_path / "p2.mp4", cfg, start_ms=0, end_ms=5000)
    for cmd in cmds:
        vf = cmd[cmd.index("-vf") + 1]
        assert "force_divisible_by=2" in vf

    # Separate audio_src maps video from input 0 and audio from input 1
    cmds.clear()
    encode_proxy_chunk_capped(
        tmp_path / "in.mp4",
        tmp_path / "p3.mp4",
        cfg,
        start_ms=1000,
        end_ms=5000,
        audio_src=tmp_path / "vocals.wav",
    )
    assert cmds[0].count("-i") == 2
    assert "1:a:0" in cmds[0]


def test_host_agent_prepare_reuses_cached_vocal_stem_and_hints(tmp_path, monkeypatch):
    project = tmp_path / "proj"
    project.mkdir()
    video = project / "live.mp4"
    video.write_bytes(b"v" * 64)
    ws = Workspace.create(project, video)
    cfg = _cfg(tmp_path)
    media = {
        "duration_ms": 6000,
        "has_video": True,
        "audio_stream_index": 0,
        "audio_start_offset_ms": 500,
        "fingerprint": ws.manifest["video"]["fingerprint"],
    }
    ws.set_media(media)

    seen_extract_sources: list[str] = []
    seen_audio_srcs: list[str | None] = []

    def fake_extract(src, dst, *_a, **_kw):
        seen_extract_sources.append(str(src))
        Path(dst).parent.mkdir(parents=True, exist_ok=True)
        Path(dst).write_bytes(b"RIFF")
        return Path(dst)

    def fake_encode_audio(src, dst, *_a, **kw):
        seen_audio_srcs.append(str(src))
        assert kw.get("offset_ms") in {0, 500}
        Path(dst).parent.mkdir(parents=True, exist_ok=True)
        Path(dst).write_bytes(b"M4A")
        return Path(dst)

    def fake_encode_video(src, dst, *_a, **kw):
        seen_audio_srcs.append(str(kw["audio_src"]) if kw.get("audio_src") is not None else None)
        Path(dst).parent.mkdir(parents=True, exist_ok=True)
        Path(dst).write_bytes(b"MP4")
        return Path(dst)

    monkeypatch.setattr("subhue.providers.host_agent.extract_audio", fake_extract)
    monkeypatch.setattr("subhue.providers.host_agent.detect_speech_intervals_auto", lambda *_a, **_kw: [(0, 6000)])
    monkeypatch.setattr("subhue.providers.host_agent.encode_audio_chunk_capped", fake_encode_audio)
    monkeypatch.setattr("subhue.providers.host_agent.encode_proxy_chunk_capped", fake_encode_video)

    from subhue.core.config import resolve_profile

    _, resolved_profile = resolve_profile(cfg, "live_concert_agent")
    ctx = ProviderContext(
        cfg=cfg,
        profile=resolved_profile,
        workspace_dir=ws.run_dir,
        media_path=video,
        media=media,
        profile_name="live_concert_agent",
        project_dir=project,
    )

    # Without cached stem -> uses raw mix and emits vocal_sep_hint
    prep_raw = prepare_host_agent(ctx, modality="audio")
    assert prep_raw["vocal_sep"] is False
    assert "vocal_sep_hint" in prep_raw
    assert seen_extract_sources[-1] == str(video)
    assert seen_audio_srcs[-1] == str(video)

    # With cached stem -> automatically reuses vocals_stereo.wav for both audio and video modalities
    stem_file = ws.run_dir / "stems" / "vocals_stereo.wav"
    stem_file.parent.mkdir(parents=True, exist_ok=True)
    stem_file.write_bytes(b"WAVSTEM")

    prep_audio = prepare_host_agent(ctx, modality="audio")
    assert prep_audio["vocal_sep"] is True
    assert prep_audio["stems"]["reused"] is True
    assert seen_audio_srcs[-1] == str(stem_file)
    assert prep_audio["chunks"][0]["audio_path"] != prep_raw["chunks"][0]["audio_path"]

    prep_video = prepare_host_agent(ctx, modality="video")
    assert prep_video["vocal_sep"] is True
    assert seen_audio_srcs[-1] == str(stem_file)

    # Explicit vocal_sep=False forces raw media even when stem exists
    prep_no_sep = prepare_host_agent(ctx, modality="video", vocal_sep=False)
    assert prep_no_sep["vocal_sep"] is False
    assert seen_audio_srcs[-1] is None
