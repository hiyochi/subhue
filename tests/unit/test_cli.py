from __future__ import annotations

import json
import shutil
from pathlib import Path

from conftest import make_ir, make_segment
from typer.testing import CliRunner

from subhue.cli.main import app
from subhue.core.workspace import Workspace

runner = CliRunner()


def _json(result):
    assert result.exit_code == 0, result.output
    return json.loads(result.stdout)


def test_cli_doctor_env_status(sample_video):
    res = runner.invoke(app, ["doctor"])
    data = _json(res)
    assert data["ok"] is True
    assert data["ffmpeg"]["filters"]["libass"] is True
    res2 = runner.invoke(app, ["env", "status"])
    assert _json(res2)["gpu"]["kind"] in {"cpu", "cuda", "mps"}
    res3 = runner.invoke(app, ["models", "status"])
    assert "qwen3-aligner" in _json(res3)["models"]


def test_cli_probe_view_patch_export_lint_roundtrip(tmp_path, monkeypatch, sample_video, system_font):
    project = tmp_path / "proj"
    project.mkdir()
    font_path, font_family = system_font
    (project / "fonts").mkdir()
    shutil.copy2(font_path, project / "fonts" / font_path.name)
    monkeypatch.chdir(project)

    res = runner.invoke(app, ["probe", str(sample_video)])
    probe = _json(res)
    assert probe["ok"] is True
    assert probe["media"]["has_video"] is True
    assert probe["media"]["duration_ms"] > 3000
    ws = Workspace.find(project, video_path=sample_video)
    ws.load_manifest()
    media = ws.media
    assert media is not None
    media["fingerprint"] = ws.manifest["video"]["fingerprint"]

    # seed a 01_raw snapshot directly
    ir = make_ir(
        segments=[
            make_segment("seg_0001", 500, 2000, "Hello world", language="en", speaker_ids=["spk_0"]),
            make_segment("seg_0002", 2200, 3600, "Second line", language="en", speaker_ids=["spk_0"]),
        ],
    )
    ir.media = type(ir.media).model_validate(media)
    ws.write_stage("01_raw", ir)

    view = _json(runner.invoke(app, ["view", "--for", str(sample_video)]))
    assert view["stage"] == "01_raw"
    assert len(view["segments"]) == 2
    assert view["revision"] == 0

    patch_file = tmp_path / "patch.json"
    patch_file.write_text(
        json.dumps(
            {
                "base_revision": 0,
                "mode": "proofread",
                "operations": [
                    {"op": "set_text", "seg_id": "seg_0001", "text": "Hello there"},
                    {"op": "set_translation", "seg_id": "seg_0001", "lang": "zh-CN", "text": "你好"},
                ],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    dry = _json(runner.invoke(app, ["patch", "--for", str(sample_video), "--file", str(patch_file), "--dry-run"]))
    assert dry["dry_run"] is True
    patched = _json(runner.invoke(app, ["patch", "--for", str(sample_video), "--file", str(patch_file)]))
    assert patched["revision"] == 1
    assert patched["target_stage"] == "03_resolved"
    conflict = runner.invoke(app, ["patch", "--for", str(sample_video), "--file", str(patch_file)])
    assert conflict.exit_code == 2
    assert json.loads(conflict.stdout)["error"]["code"] == "REVISION_CONFLICT"

    # export + fx plan
    fx_path = tmp_path / "fx.json"
    fx_path.write_text(
        json.dumps({"font": font_family, "display_mode": "bilingual", "render_mode": "char"}),
        encoding="utf-8",
    )
    exported = _json(
        runner.invoke(app, ["export", "--for", str(sample_video), "--fx-plan", str(fx_path), "--format", "all"])
    )
    assert set(exported["files"]) == {"ass", "srt", "vtt"}
    assert Path(exported["files"]["ass"]).is_file()
    assert Path(exported["files"]["srt"]).is_file()
    assert Path(exported["files"]["vtt"]).is_file()

    # import-sub roundtrip
    imported = _json(
        runner.invoke(
            app,
            ["import-sub", "--for", str(sample_video), "--file", exported["files"]["ass"]],
        )
    )
    assert imported["ok"] is True
    assert imported["report"]["deleted_segments"] == []

    lint = _json(runner.invoke(app, ["lint", "--for", str(sample_video), "--font", font_family]))
    assert lint["ok"] is True, lint["issues"]

    rb = _json(runner.invoke(app, ["rollback", "--for", str(sample_video), "--to-rev", "1"]))
    assert rb["revision"] == 1
    brief = _json(runner.invoke(app, ["resume-brief", "--for", str(sample_video)]))
    assert brief["video"]["name"] == sample_video.name
    status = _json(runner.invoke(app, ["status"]))
    assert status["ok"] is True and status["workspaces"]


def test_cli_multi_video_isolation_and_error_exit_codes(tmp_path, monkeypatch):
    project = tmp_path / "proj"
    project.mkdir()
    monkeypatch.chdir(project)
    v1 = project / "a.mp4"
    v2 = project / "b.mp4"
    v1.write_bytes(b"VIDEO" + b"1" * 200)
    v2.write_bytes(b"VIDEO" + b"2" * 200)

    # fake ffprobe by writing config with explicit ffprobe path to a script? skip probe binary; use missing workspace error paths
    not_found = runner.invoke(app, ["view", "--for", str(v1)])
    assert not_found.exit_code == 2
    assert json.loads(not_found.stdout)["error"]["code"] == "WORKSPACE_NOT_FOUND"
    missing_media = runner.invoke(app, ["probe", str(project / "nope.mp4")])
    assert missing_media.exit_code == 2
    assert json.loads(missing_media.stdout)["error"]["code"] == "MEDIA_NOT_FOUND"

    ws1 = Workspace.create(project, v1)
    ws2 = Workspace.create(project, v2)
    assert ws1.run_dir != ws2.run_dir
    ws1.write_stage("01_raw", make_ir())
    assert not ws2.has_stage("01_raw")
    res1 = _json(runner.invoke(app, ["view", "--for", str(v1)]))
    assert res1["stage"] == "01_raw"
    res2 = runner.invoke(app, ["view", "--for", str(v2)])
    assert res2.exit_code == 2
    assert json.loads(res2.stdout)["error"]["code"] == "STAGE_MISSING"


def test_cli_install_skill(tmp_path, monkeypatch):
    fake_home = tmp_path / "home"
    fake_home.mkdir()
    monkeypatch.setattr(Path, "home", classmethod(lambda _cls: fake_home))
    dest = tmp_path / "skill_dest"
    res = runner.invoke(app, ["install-skill", "--dest", str(dest)])
    data = _json(res)
    assert data["ok"] is True
    assert (dest / "SKILL.md").is_file()
    assert (dest / "references" / "fx-and-burn.md").is_file()
