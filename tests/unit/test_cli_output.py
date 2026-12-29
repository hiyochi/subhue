from __future__ import annotations

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from subhue.cli import output
from subhue.cli.main import _extract_global_format, app

runner = CliRunner()


@pytest.fixture(autouse=True)
def _reset_output_format(monkeypatch):
    monkeypatch.delenv("SUBHUE_FORMAT", raising=False)
    monkeypatch.setenv("NO_COLOR", "1")
    output.set_output_format("json")
    yield
    output.set_output_format("json")


def test_extract_global_format_ignores_subcommand_format_and_passthrough():
    fmt, rest, err = _extract_global_format(["export", "--for", "a.mp4", "--format", "ass", "--human"])
    assert err is None
    assert fmt == "human"
    assert rest == ["export", "--for", "a.mp4", "--format", "ass"]

    fmt2, rest2, err2 = _extract_global_format(["--output-format=pretty", "doctor"])
    assert err2 is None
    assert fmt2 == "pretty"
    assert rest2 == ["doctor"]

    fmt3, rest3, err3 = _extract_global_format(["doctor", "--", "--human"])
    assert err3 is None
    assert fmt3 is None
    assert rest3 == ["doctor", "--", "--human"]

    fmt4, rest4, err4 = _extract_global_format(["doctor", "-H"])
    assert err4 is None
    assert fmt4 == "human"
    assert rest4 == ["doctor"]

    fmt5, rest5, err5 = _extract_global_format(["doctor", "--", "-H"])
    assert err5 is None
    assert fmt5 is None
    assert rest5 == ["doctor", "--", "-H"]

    _, _, bad_err = _extract_global_format(["--output-format", "xml", "doctor"])
    assert bad_err is not None


def test_cli_version_formats():
    j = runner.invoke(app, ["--version"])
    assert j.exit_code == 0
    assert "\n" not in j.stdout.strip()
    assert json.loads(j.stdout)["ok"] is True

    p = runner.invoke(app, ["--version", "--pretty"])
    assert p.exit_code == 0
    assert "\n" in p.stdout.strip()
    assert json.loads(p.stdout)["ok"] is True

    h = runner.invoke(app, ["--human", "--version"])
    assert h.exit_code == 0
    assert h.stdout.strip().startswith("subhue ")
    assert "(schema " in h.stdout

    hs = runner.invoke(app, ["--version", "-H"])
    assert hs.exit_code == 0
    assert hs.stdout == h.stdout


def test_env_and_config_format_precedence(tmp_path: Path, monkeypatch):
    monkeypatch.delenv("CI", raising=False)

    class FakeTty:
        def __init__(self, tty: bool):
            self._tty = tty

        def isatty(self) -> bool:
            return self._tty

    # auto resolves to human on TTY, json on pipe/CI.
    monkeypatch.setattr(output.sys, "stdout", FakeTty(True))
    assert output.resolve_output_format(None, tmp_path) == "human"
    assert output.resolve_output_format("auto", tmp_path) == "human"
    monkeypatch.setenv("CI", "true")
    assert output.resolve_output_format(None, tmp_path) == "json"
    monkeypatch.delenv("CI", raising=False)
    monkeypatch.setattr(output.sys, "stdout", FakeTty(False))
    assert output.resolve_output_format(None, tmp_path) == "json"

    (tmp_path / "config.toml").write_text('[cli]\nformat = "pretty"\n', encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    assert output.resolve_output_format(None, tmp_path) == "pretty"

    monkeypatch.setenv("SUBHUE_FORMAT", "human")
    assert output.resolve_output_format(None, tmp_path) == "human"
    assert output.resolve_output_format("json", tmp_path) == "json"


def test_cli_usage_error_human_and_json():
    j = runner.invoke(app, ["--bogus-flag"])
    assert j.exit_code == 2
    assert json.loads(j.stdout)["error"]["code"] == "CLI_USAGE_ERROR"

    h = runner.invoke(app, ["--bogus-flag", "--human"])
    assert h.exit_code == 2
    assert "ERROR [CLI_USAGE_ERROR]" in h.stdout
    assert "hint:" in h.stdout


def test_human_formatters_for_core_commands():
    doctor_text = output.format_payload(
        {
            "ok": True,
            "version": "0.1.8",
            "ffmpeg": {"ok": True, "filters": {"libass": True, "zscale": False}},
            "gpu": {"name": "RTX 3060 Ti", "cuda_version": "13.0"},
            "envs": {"groups": {"align-qwen": {"installed": True, "size_mb": "2.4 GB", "probe": {"exec_ok": True}}}},
            "models": {"models": {"qwen3-aligner": {"cached": True}, "silero-vad": {"cached": False}}},
            "fonts": {
                "count": 0,
                "music_note_ready": True,
                "resolved_defaults": {"Source Han Sans CN": {"path": "/fonts/shs.otf", "source": "system"}},
            },
            "skill": {
                "installed": True,
                "all_up_to_date": True,
                "copies": [{"dest": "/home/.workbuddy/skills/subhue", "version": "0.1.8"}],
            },
            "api_keys_present": {"GEMINI_API_KEY": False, "MOSS_API_KEY": True},
            "recommendations": [
                {"env_var": "GEMINI_API_KEY", "message": "Optional: set GEMINI_API_KEY for multimodal video."}
            ],
        },
        "human",
    )
    assert "subhue 0.1.8" in doctor_text
    assert "FFmpeg" in doctor_text
    assert "libass=ok" in doctor_text
    assert "RTX 3060 Ti" in doctor_text
    assert "1/2 cached" in doctor_text
    assert "Source Han Sans CN" in doctor_text
    assert "SYNC" in doctor_text
    assert "Tips:" in doctor_text
    assert "GEMINI_API_KEY" in doctor_text

    plan_text = output.format_payload(
        {
            "ok": True,
            "ready": True,
            "profile": "live_concert",
            "provider": "host_agent",
            "provider_tier": "stable",
            "modality": "video",
            "align_mode": "anchor",
            "aligner": "ctc",
            "vocal_sep": True,
            "vocal_sep_stage": "pre_align",
            "data_policy": {"will_upload_media": True, "recipient": "Host Agent (local session / model provider)"},
            "skipped_providers": [{"provider": "gemini", "reason": "missing_GEMINI_API_KEY"}],
            "licenses": [{"component": "MMS_FA", "license": "CC BY-NC 4.0"}],
            "gate_checks": [],
            "blockers": [],
            "host_agent_estimate": {
                "modality": "video",
                "chunk_minutes": 4,
                "fps": 1.0,
                "estimated_chunks": 3,
                "estimated_video_frames": 600,
                "estimated_keyframe_sheets": 3,
            },
            "recommendations": [{"env_var": "GEMINI_API_KEY", "message": "Set GEMINI_API_KEY to enable Gemini."}],
        },
        "human",
    )
    assert "Plan [READY]:" in plan_text
    assert "profile=live_concert" in plan_text
    assert "gemini (missing_GEMINI_API_KEY)" in plan_text
    assert "MMS_FA: CC BY-NC 4.0" in plan_text
    assert "est_video_frames≈600" in plan_text
    assert "review-clips" in plan_text
    assert "Set GEMINI_API_KEY to enable Gemini." in plan_text

    env_text = output.format_payload(
        {
            "ok": True,
            "env_root": "/envs",
            "groups": {"align-ctc": {"installed": False, "size_mb": "2.0 GB", "python": None}},
            "managed_ffmpeg": {"ffmpeg": True, "ffprobe": True, "dir": "/bin"},
        },
        "human",
    )
    assert "Managed envs: /envs" in env_text
    assert "align-ctc" in env_text
    assert "[MISS]" in env_text

    models_text = output.format_payload(
        {
            "ok": True,
            "cache_dir": "/models",
            "models": {"qwen3-aligner": {"cached": True, "env": "align-qwen", "repo_id": "Qwen/Aligner"}},
        },
        "human",
    )
    assert "[CACHED]" in models_text
    assert "qwen3-aligner" in models_text

    lint_text = output.format_payload(
        {
            "ok": False,
            "stage": "07_formatted",
            "revision": 3,
            "counts": {"error": 1, "warning": 1, "info": 0},
            "issues": [
                {"severity": "error", "code": "EMPTY_TEXT", "seg_id": "seg_0001", "message": "empty"},
                {"severity": "warning", "code": "HIGH_CPS", "seg_id": "seg_0002", "message": "too fast"},
            ],
        },
        "human",
    )
    assert "Lint [FAIL]" in lint_text
    assert "EMPTY_TEXT" in lint_text
    assert "HIGH_CPS" in lint_text

    status_text = output.format_payload(
        {
            "ok": True,
            "jobs": [
                {
                    "job_id": "job_1234",
                    "status": "crashed",
                    "description": "asr",
                    "log_path": "/x.log",
                    "log_tail": "boom",
                }
            ],
            "workspaces": [
                {"workspace": "/ws", "video": "demo.mp4", "latest_stage": "04_aligned", "stale": ["05_timed"]}
            ],
        },
        "human",
    )
    assert "job_1234" in status_text
    assert "[CRASHED]" in status_text
    assert "demo.mp4" in status_text

    brief_text = output.format_payload(
        {
            "ok": True,
            "workspace": "/ws",
            "video": {"name": "demo.mp4"},
            "revision": 2,
            "frozen": True,
            "latest_stage": "05_timed",
            "segments": 10,
            "stages": {"01_raw": {"exists": True, "stale": False}, "05_timed": {"exists": True, "stale": True}},
            "next": ["run `subhue unfreeze`"],
        },
        "human",
    )
    assert "[FROZEN]" in brief_text
    assert "05_timed(stale)" in brief_text
    assert "subhue unfreeze" in brief_text

    detect_text = output.format_payload(
        {
            "ok": True,
            "detect_only": True,
            "version": "0.1.8",
            "default_dest": "/home/.agents/skills/subhue",
            "candidate_count": 34,
            "detected": [
                {"id": "workbuddy", "scope": "global", "dest": "/home/.workbuddy/skills/subhue", "parent_exists": True}
            ],
        },
        "human",
    )
    assert "workbuddy" in detect_text
    assert "1 of 34" in detect_text

    update_text = output.format_payload(
        {
            "ok": True,
            "update": True,
            "dry_run": False,
            "version": "0.1.8",
            "updated_count": 1,
            "content_updated_count": 0,
            "version_bumped_count": 1,
            "targets": [
                {
                    "dest": "/home/.workbuddy/skills/subhue",
                    "previous_version": "0.1.7",
                    "version": "0.1.8",
                    "changed": True,
                    "added": [],
                    "updated": [],
                    "removed": [],
                }
            ],
        },
        "human",
    )
    assert "version_bumped=1" in update_text
    assert "0.1.7 -> 0.1.8" in update_text

    # Unspecialized payloads fall back cleanly to indented JSON.
    fallback = output.format_payload({"ok": True, "custom_key": "value"}, "human")
    assert "\n" in fallback
    assert json.loads(fallback)["custom_key"] == "value"
