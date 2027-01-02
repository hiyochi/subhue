from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest


@pytest.fixture(autouse=True)
def _isolate_model_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Prevent unit tests from accidentally invoking real cached ONNX models on the host."""
    if os.environ.get("SUBHUE_TEST_USE_REAL_MODEL_CACHE") == "1":
        return
    isolated = tmp_path / ".isolated_model_cache"
    monkeypatch.setenv("SUBHUE_MODEL_CACHE", str(isolated))
    monkeypatch.delenv("SUBHUE_SBD_MODEL", raising=False)
    monkeypatch.delenv("HF_HUB_CACHE", raising=False)
    monkeypatch.delenv("HF_HOME", raising=False)


from subhue.schema.ir import (
    Chapter,
    MediaInfo,
    Segment,
    SourceInfo,
    Speaker,
    SpeakerStyle,
    TranscriptIR,
)


def make_media(**overrides):
    data = {
        "file_name": "clip.mp4",
        "fingerprint": "a3f9c1bc",
        "has_video": True,
        "duration_ms": 60_000,
        "coded_width": 1920,
        "coded_height": 1080,
        "rotation": 0,
        "sar": "1:1",
        "display_width": 1920,
        "display_height": 1080,
        "aspect_profile": "landscape",
        "fps": 30.0,
        "is_vfr": False,
        "pix_fmt": "yuv420p",
        "audio_stream_index": 0,
        "audio_codec": "aac",
        "audio_start_offset_ms": 0,
        "audio_channels": 2,
        "sample_rate": 48000,
    }
    data.update(overrides)
    return MediaInfo.model_validate(data)


def make_segment(seg_id: str, start: int, end: int, text: str, **overrides) -> Segment:
    data = {
        "id": seg_id,
        "start_ms": start,
        "end_ms": end,
        "text": text,
        "language": "ja",
        "kind": "speech",
        "text_source": "asr",
        "speaker_ids": ["spk_0"],
        "words": [],
        "ext": {},
    }
    data.update(overrides)
    return Segment.model_validate(data)


def make_ir(segments=None, **overrides) -> TranscriptIR:
    data = {
        "media": make_media(),
        "source": SourceInfo(provider="test", model="unit"),
        "speakers": {
            "spk_0": Speaker(name="Singer A", style=SpeakerStyle(color="#FFEE22")),
            "spk_1": Speaker(name="Singer B", style=SpeakerStyle(color="#FFEE55")),
        },
        "segments": segments
        or [
            make_segment("seg_0001", 1000, 3000, "こんにちは世界"),
            make_segment("seg_0002", 3500, 5500, "ありがとうございます"),
        ],
        "chapters": [
            Chapter(id="ch_01", title="Opening", start_ms=0, end_ms=30_000, kind="mc"),
            Chapter(id="ch_02", title="Song 1", start_ms=30_000, end_ms=60_000, kind="song"),
        ],
    }
    data.update(overrides)
    return TranscriptIR.model_validate(data)


@pytest.fixture
def ir_factory():
    return make_ir


def _find_font_candidate() -> tuple[Path, str] | None:
    candidates = [
        r"C:\Windows\Fonts\arial.ttf",
        r"C:\Windows\Fonts\segoeui.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/System/Library/Fonts/Supplemental/Arial.ttf",
    ]
    for path_str in candidates:
        path = Path(path_str)
        if path.is_file():
            from subhue.export.fonts import _read_font_names

            entries = _read_font_names(path)
            if entries and entries[0]["families"]:
                return path, entries[0]["families"][0]
    return None


@pytest.fixture(scope="session")
def system_font() -> tuple[Path, str]:
    found = _find_font_candidate()
    if not found:
        pytest.skip("no usable system font found")
    return found


@pytest.fixture(scope="session")
def sample_video(tmp_path_factory) -> Path:
    if not shutil.which("ffmpeg"):
        pytest.skip("ffmpeg not installed")
    out_dir = tmp_path_factory.mktemp("media")
    out = out_dir / "sample.mp4"
    proc = subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc=size=640x360:rate=30",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:sample_rate=48000",
            "-t",
            "4",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            "96k",
            "-ac",
            "2",
            str(out),
        ],
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        pytest.skip(f"ffmpeg failed to generate sample: {proc.stderr[-200:]}")
    return out


@pytest.fixture(scope="session")
def sample_audio(tmp_path_factory) -> Path:
    if not shutil.which("ffmpeg"):
        pytest.skip("ffmpeg not installed")
    out_dir = tmp_path_factory.mktemp("audio")
    out = out_dir / "sample.m4a"
    proc = subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=330:sample_rate=44100",
            "-t",
            "3",
            "-c:a",
            "aac",
            "-b:a",
            "96k",
            str(out),
        ],
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        pytest.skip(f"ffmpeg failed to generate audio: {proc.stderr[-200:]}")
    return out
