from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from subhue.core import config as config_mod
from subhue.core.cache import get_cached, put_cached, stem_vocals_path
from subhue.core.jobs import (
    cancel_job,
    job_path,
    list_jobs,
    pid_alive,
    refresh_job,
    start_async,
    wait_job,
)
from subhue.core.sanitize import redact_obj, redact_text
from subhue.core.workspace import write_json_atomic
from subhue.media.ffmpeg import parse_probe
from subhue.schema.ir import MediaInfo


def test_redaction():
    text = "Authorization: Bearer abcdef123456 and key AIzaSyA1234567890abcdefghijklmnopqrstuv"
    red = redact_text(text)
    assert "abcdef123456" not in red
    assert "AIzaSyA" not in red
    assert redact_text("https://user:secret@example.com/path?token=xyz&sig=123") == (
        "https://***:***@example.com/path?***"
    )
    obj = redact_obj({"api_key": "secretvalue", "nested": {"token": "abc", "ok": "hello"}})
    assert obj["api_key"] == "***"
    assert obj["nested"]["token"] == "***"
    assert obj["nested"]["ok"] == "hello"


def test_config_layers(tmp_path, monkeypatch):
    global_cfg = tmp_path / "global.toml"
    global_cfg.write_text(
        '[policies]\nallow_cloud_upload = true\nmax_retries_per_chunk = 5\n[defaults]\nprofile = "auto"\nfonts_dir = "./custom_fonts"\n',
        encoding="utf-8",
    )
    monkeypatch.setattr(config_mod, "global_config_path", lambda: global_cfg)
    project = tmp_path / "proj"
    project.mkdir()
    (project / "config.toml").write_text(
        '[policies]\nallow_cloud_upload = false\n[defaults]\naligner = "ctc"\n',
        encoding="utf-8",
    )
    (project / ".env").write_text("GEMINI_API_KEY=from-dotenv\n", encoding="utf-8")
    cfg = config_mod.load_config(project)
    assert cfg["policies"]["allow_cloud_upload"] is False
    assert cfg["policies"]["max_retries_per_chunk"] == 5
    assert cfg["defaults"]["profile"] == "auto"
    assert cfg["defaults"]["fonts_dir"] == "./custom_fonts"
    assert cfg["defaults"]["aligner"] == "ctc"
    name, profile = config_mod.resolve_profile(cfg, "auto")
    assert name == "live_concert_local"
    assert profile["provider"] == "qwen3-asr"
    assert config_mod.get_secret("GEMINI_API_KEY", project) == "from-dotenv"
    cfg2 = config_mod.load_config(project, {"defaults": {"aligner": "qwen3"}})
    assert cfg2["defaults"]["aligner"] == "qwen3"


def test_parse_probe_rotation_sar_vfr_hdr_offset_and_audio_only():
    raw_rot = {
        "format": {"duration": "12.5"},
        "streams": [
            {
                "codec_type": "video",
                "width": 1920,
                "height": 1080,
                "avg_frame_rate": "30000/1001",
                "r_frame_rate": "30000/1001",
                "sample_aspect_ratio": "1:1",
                "start_time": "0.0",
                "side_data_list": [{"rotation": -90}],
                "codec_name": "h264",
            },
            {
                "codec_type": "audio",
                "index": 0,
                "codec_name": "aac",
                "channels": 2,
                "sample_rate": "48000",
                "start_time": "0.5",
            },
        ],
    }
    info = parse_probe(raw_rot, Path("v.mp4"))
    assert info["rotation"] == -90
    assert info["display_width"] == 1080
    assert info["display_height"] == 1920
    assert info["aspect_profile"] == "portrait"
    assert info["audio_start_offset_ms"] == 500
    assert info["is_vfr"] is False
    assert info["fps"] == pytest.approx(29.97, abs=0.01)

    raw_sar = {
        "format": {"duration": "10"},
        "streams": [
            {
                "codec_type": "video",
                "width": 1440,
                "height": 1080,
                "avg_frame_rate": "30/1",
                "r_frame_rate": "60/1",
                "sample_aspect_ratio": "4:3",
                "color_transfer": "smpte2084",
                "color_primaries": "bt2020",
                "pix_fmt": "yuv420p10le",
            }
        ],
    }
    info2 = parse_probe(raw_sar, Path("hdr.mp4"))
    assert info2["display_width"] == 1920
    assert info2["display_height"] == 1080
    assert info2["aspect_profile"] == "landscape"
    assert info2["is_vfr"] is True
    assert info2["is_hdr"] is True

    raw_audio = {
        "format": {"duration": "5"},
        "streams": [
            {"codec_type": "video", "width": 500, "height": 500, "disposition": {"attached_pic": 1}},
            {"codec_type": "audio", "index": 1, "codec_name": "mp3", "channels": 1, "sample_rate": "44100"},
        ],
    }
    info3 = parse_probe(raw_audio, Path("a.mp3"), audio_only_canvas="1080x1920")
    assert info3["has_video"] is False
    assert info3["display_width"] == 1080
    assert info3["display_height"] == 1920
    assert info3["aspect_profile"] == "portrait"
    assert info3["audio_stream_index"] == 0


def test_media_info_audio_only_defaults():
    m = MediaInfo.model_validate({"file_name": "a.wav", "has_video": False, "duration_ms": 1000})
    assert m.display_width == 1920
    assert m.display_height == 1080


def test_cache_helpers(tmp_path):
    put_cached(tmp_path, "key1", {"data": 123})
    assert get_cached(tmp_path, "key1") == {"data": 123}
    assert get_cached(tmp_path, "missing") is None
    assert stem_vocals_path(tmp_path).name == "vocals_stereo.wav"
    assert stem_vocals_path(tmp_path).parent.name == "stems"


def test_jobs_lifecycle(tmp_path):
    assert pid_alive(0) is False
    assert pid_alive(999_999_999) is False
    dead_job = {
        "job_id": "job_dead0001",
        "pid": 999_999_999,
        "pgid": 999_999_999,
        "status": "running",
        "started_at": "2026-01-01T00:00:00Z",
        "workspace": None,
    }
    write_json_atomic(job_path(tmp_path, "job_dead0001"), dead_job)
    refreshed = refresh_job(tmp_path, "job_dead0001")
    assert refreshed["status"] == "crashed"
    # async real CLI command
    job = start_async(tmp_path, ["doctor"], description="doctor smoke")
    assert job["status"] == "running"
    done = wait_job(tmp_path, job["job_id"], timeout=30)
    assert done["status"] == "succeeded", done
    assert done["exit_code"] == 0
    assert list_jobs(tmp_path)
    # cancel a sleeping process tracked as a job (isolated session on POSIX)
    proc = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(30)"],
        start_new_session=True,
    )
    sleep_job = {
        "job_id": "job_sleep001",
        "pid": proc.pid,
        "pgid": proc.pid,
        "status": "running",
        "started_at": "2026-01-01T00:00:00Z",
        "workspace": str(tmp_path / "ws"),
    }
    (tmp_path / "ws").mkdir()
    part = tmp_path / "ws" / "x.mp4.part"
    part.write_text("partial", encoding="utf-8")
    write_json_atomic(job_path(tmp_path, "job_sleep001"), sleep_job)
    result = cancel_job(tmp_path, "job_sleep001")
    assert result["status"] == "cancelled"
    assert any(p.endswith("x.mp4.part") for p in result["cleaned_part_files"])
    proc.wait(timeout=10)
    assert proc.poll() is not None
