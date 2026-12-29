from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import pytest
from typer.testing import CliRunner

from subhue.cli.main import app
from subhue.core.workspace import Workspace
from subhue.export.transcript_import import load_transcript_json_file, parse_transcript_json

runner = CliRunner()


def test_parse_transcript_json_whisper_style_with_words_and_speakers() -> None:
    payload = {
        "provider": "elevenlabs-scribe",
        "language": "ja",
        "speakers": [{"id": "spk_0", "name": "Host", "color": "#FFD166"}],
        "segments": [
            {
                "start": 0.5,
                "end": 2.2,
                "speaker": "spk_0",
                "text": "こんにちは世界",
                "confidence": 0.94,
                "words": [
                    {"word": "こんにちは", "start": 0.5, "end": 1.3, "probability": 0.95},
                    {"word": "世界", "start": 1.35, "end": 2.2, "probability": 0.92},
                ],
            }
        ],
    }
    out = parse_transcript_json(payload)
    assert out.provider == "elevenlabs-scribe"
    assert out.primary_language == "ja"
    assert out.capabilities == {
        "has_word_timestamps": True,
        "has_diarization": True,
        "has_confidence": True,
    }
    assert out.speakers["spk_0"]["style"]["color"] == "#FFD166"
    assert out.segments[0].start_ms == 500
    assert out.segments[0].end_ms == 2200
    assert out.segments[0].speaker_ids == ["spk_0"]
    assert len(out.segments[0].words) == 2
    assert out.segments[0].words[0]["text"] == "こんにちは"
    assert out.segments[0].words[0]["start_ms"] == 500


def test_parse_transcript_json_bare_list_and_timestamp_strings() -> None:
    payload = [
        {"start": "00:01.250", "end": "00:03.500", "text": "Second line", "spk": "spk_b"},
        {"start_ms": 0, "end_ms": 900, "text": "First line", "spk": "spk_a"},
    ]
    out = parse_transcript_json(payload, provider_override="cloud_transcript", default_language="en")
    assert out.provider == "cloud_transcript"
    assert out.primary_language == "en"
    assert [s.text for s in out.segments] == ["First line", "Second line"]
    assert out.segments[1].start_ms == 1250
    assert out.capabilities["has_word_timestamps"] is False
    assert out.capabilities["has_diarization"] is True


def test_parse_transcript_json_utterances_and_validation_errors() -> None:
    out = parse_transcript_json({"results": {"utterances": [{"start": 1.0, "end": 2.0, "text": "Hello"}]}})
    assert len(out.segments) == 1
    assert out.segments[0].start_ms == 1000

    with pytest.raises(ValueError, match="no usable segments"):
        parse_transcript_json({"segments": []})
    with pytest.raises(ValueError, match="precedes start"):
        parse_transcript_json([{"start": 5.0, "end": 2.0, "text": "bad"}])


def test_import_transcript_cli_writes_01_raw(tmp_path: Path) -> None:
    video = tmp_path / "sample.mp4"
    video.write_bytes(b"fake-video")
    ws = Workspace.create(tmp_path, video)

    transcript_path = tmp_path / "transcript.json"
    transcript_path.write_text(
        json.dumps(
            {
                "provider": "external_cloud",
                "language": "en",
                "segments": [
                    {
                        "start_ms": 100,
                        "end_ms": 1500,
                        "text": "Hello world",
                        "speaker_ids": ["spk_0"],
                        "words": [
                            {"text": "Hello", "start_ms": 100, "end_ms": 700, "confidence": 0.9},
                            {"text": "world", "start_ms": 750, "end_ms": 1500, "confidence": 0.88},
                        ],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    fake_media = {
        "file_name": "sample.mp4",
        "path": str(video),
        "duration_ms": 5000,
        "width": 1280,
        "height": 720,
        "fps": 24.0,
        "has_video": True,
        "has_audio": True,
    }
    with patch("subhue.cli.ir_builders.probe_media", return_value=fake_media):
        dry = runner.invoke(
            app,
            ["--json", "import-transcript", "-w", str(ws.run_dir), "--file", str(transcript_path), "--dry-run"],
        )
        assert dry.exit_code == 0, dry.stdout
        dry_data = json.loads(dry.stdout)
        assert dry_data["dry_run"] is True
        assert dry_data["stage"] == "01_raw"
        assert not ws.has_stage("01_raw")

        res = runner.invoke(
            app,
            ["--json", "import-transcript", "-w", str(ws.run_dir), "--file", str(transcript_path)],
        )
        assert res.exit_code == 0, res.stdout
        data = json.loads(res.stdout)
        assert data["ok"] is True
        assert data["stage"] == "01_raw"
        assert data["capabilities"]["has_word_timestamps"] is True

        # Re-importing without --overwrite must fail cleanly
        dup = runner.invoke(
            app,
            ["--json", "import-transcript", "-w", str(ws.run_dir), "--file", str(transcript_path)],
        )
        assert dup.exit_code != 0
        dup_data = json.loads(dup.stdout)
        assert dup_data["error"]["code"] == "WORKSPACE_ALREADY_INITIALIZED"

    ir = ws.load_stage("01_raw")
    assert len(ir.segments) == 1
    assert ir.source.provider == "external_cloud"
    assert len(ir.segments[0].words) == 2

    loaded = load_transcript_json_file(transcript_path)
    assert len(loaded.segments) == 1
