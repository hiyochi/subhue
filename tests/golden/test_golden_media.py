from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest
from conftest import make_ir, make_segment
from typer.testing import CliRunner

from subcli.cli.main import app
from subcli.core import jobs
from subcli.core.config import DEFAULTS
from subcli.core.workspace import Workspace
from subcli.media.ffmpeg import probe_media
from subcli.postprocess.layout import format_layout
from subcli.schema.ir import MediaInfo

runner = CliRunner()


def _cfg(tmp_path: Path) -> dict:
    cfg = {**DEFAULTS, "models": {**DEFAULTS["models"], "env_root": str(tmp_path / "envs")}, "binaries": {**DEFAULTS["binaries"]}}
    return cfg


def test_real_rotation_and_sar_probe(tmp_path):
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        pytest.skip("ffmpeg not installed")
    base = tmp_path / "base.mp4"
    subprocess.run(
        [
            "ffmpeg", "-y", "-v", "error",
            "-f", "lavfi", "-i", "testsrc=size=320x180:rate=10",
            "-t", "1", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(base),
        ],
        check=True,
    )
    rotated = tmp_path / "rotated.mp4"
    subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-display_rotation", "90", "-i", str(base), "-c", "copy", str(rotated)],
        check=True,
    )
    cfg = _cfg(tmp_path)
    info = probe_media(rotated, cfg)
    assert info["rotation"] == 90
    assert info["coded_width"] == 320 and info["coded_height"] == 180
    assert info["display_width"] == 180 and info["display_height"] == 320
    assert info["aspect_profile"] == "portrait"

    sar_file = tmp_path / "sar.mp4"
    subprocess.run(
        [
            "ffmpeg", "-y", "-v", "error",
            "-f", "lavfi", "-i", "testsrc=size=320x180:rate=10",
            "-t", "1", "-vf", "setsar=4/3", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(sar_file),
        ],
        check=True,
    )
    sar_info = probe_media(sar_file, cfg)
    assert sar_info["sar"] == "4:3"
    assert sar_info["display_width"] == 427
    assert sar_info["display_height"] == 180
    assert sar_info["aspect_profile"] == "landscape"


def test_async_burn_job_cli(tmp_path, monkeypatch, sample_video, system_font):
    project = tmp_path / "proj"
    project.mkdir()
    font_path, family = system_font
    (project / "fonts").mkdir()
    shutil.copy2(font_path, project / "fonts" / font_path.name)
    monkeypatch.chdir(project)
    res = runner.invoke(app, ["probe", str(sample_video)])
    assert res.exit_code == 0, res.output
    ws = Workspace.find(project, video_path=sample_video)
    ws.load_manifest()
    media = ws.media
    assert media is not None
    media["fingerprint"] = ws.manifest["video"]["fingerprint"]
    from subcli.export.fonts import missing_glyphs_for_text

    tr_text = "Hello world" if missing_glyphs_for_text(font_path, 0, "你好世界") else "你好世界"
    ir = make_ir(
        segments=[
            make_segment(
                "seg_0001",
                300,
                2500,
                "Hello world",
                language="en",
                translations={"zh-CN": tr_text},
            )
        ]
    )
    ir.media = MediaInfo.model_validate(media)
    format_layout(ir)
    ws.write_stage("07_formatted", ir)
    scene = project / "fx_scene.json"
    scene.write_text(
        json.dumps(
            {
                "font": family,
                "render_mode": "clip",
                "clip_steps": 12,
                "glow_fx": False,
                "safe_zones": {"top": 20, "bottom": 30, "left": 20, "right": 20},
                "orig_style": {"font_size": 36, "margin_v": 80, "margin_h": 30, "max_lines": 2},
                "translation_style": {"font_size": 22, "margin_v": 30, "gap": 6},
            }
        ),
        encoding="utf-8",
    )
    out = project / "async_burn.mp4"
    started = runner.invoke(
        app,
        [
            "burn", "--for", str(sample_video), "--fx-plan", str(scene),
            "--range", "00:00-00:02", "--quality", "web", "--hwaccel", "cpu",
            "--out", str(out), "--async",
        ],
    )
    assert started.exit_code == 0, started.output
    payload = json.loads(started.stdout)
    assert payload["async"] is True
    job_id = payload["job"]["job_id"]
    finished = jobs.wait_job(project, job_id, timeout=180)
    log_path = finished.get("log_path")
    tail = Path(log_path).read_text(encoding="utf-8", errors="replace")[-2000:] if log_path and Path(log_path).is_file() else ""
    assert finished["status"] == "succeeded", {**finished, "log": tail}
    assert out.is_file() and out.stat().st_size > 1000
    probed = probe_media(out, _cfg(tmp_path))
    assert 1800 <= probed["duration_ms"] <= 2600
