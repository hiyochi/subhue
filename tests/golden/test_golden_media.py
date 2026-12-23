from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest
from conftest import make_ir, make_segment
from typer.testing import CliRunner

from subhue.cli.main import app
from subhue.core import jobs
from subhue.core.config import DEFAULTS
from subhue.core.workspace import Workspace
from subhue.media.ffmpeg import probe_media
from subhue.postprocess.layout import format_layout
from subhue.schema.ir import MediaInfo

runner = CliRunner()


def _cfg(tmp_path: Path) -> dict:
    cfg = {
        **DEFAULTS,
        "models": {**DEFAULTS["models"], "env_root": str(tmp_path / "envs")},
        "binaries": {**DEFAULTS["binaries"]},
    }
    return cfg


def test_real_rotation_and_sar_probe(tmp_path):
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        pytest.skip("ffmpeg not installed")
    base = tmp_path / "base.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc=size=320x180:rate=10",
            "-t",
            "1",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(base),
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
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc=size=320x180:rate=10",
            "-t",
            "1",
            "-vf",
            "setsar=4/3",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(sar_file),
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
    from subhue.export.fonts import missing_glyphs_for_text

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
            "burn",
            "--for",
            str(sample_video),
            "--fx-plan",
            str(scene),
            "--range",
            "00:00-00:02",
            "--quality",
            "web",
            "--hwaccel",
            "cpu",
            "--out",
            str(out),
            "--async",
        ],
    )
    assert started.exit_code == 0, started.output
    payload = json.loads(started.stdout)
    assert payload["async"] is True
    job_id = payload["job"]["job_id"]
    finished = jobs.wait_job(project, job_id, timeout=180)
    log_path = finished.get("log_path")
    tail = (
        Path(log_path).read_text(encoding="utf-8", errors="replace")[-2000:]
        if log_path and Path(log_path).is_file()
        else ""
    )
    assert finished["status"] == "succeeded", {**finished, "log": tail}
    assert out.is_file() and out.stat().st_size > 1000
    probed = probe_media(out, _cfg(tmp_path))
    assert 1800 <= probed["duration_ms"] <= 2600


def test_real_hdr10_preserve_burn_overlay(tmp_path, system_font):
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        pytest.skip("ffmpeg not installed")
    from PIL import Image

    from subhue.media.burner import burn
    from subhue.media.ffmpeg import check_capabilities

    cfg = _cfg(tmp_path)
    caps = check_capabilities(cfg)
    if not caps["filters"].get("zscale") or not caps["encoders"].get("libx265"):
        pytest.skip("ffmpeg lacks zscale or libx265")
    font_path, family = system_font
    src = tmp_path / "hdr_src.mkv"
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=c=red:s=320x180:r=10:d=1",
            "-c:v",
            "libx265",
            "-pix_fmt",
            "yuv420p10le",
            "-x265-params",
            "colorprim=bt2020:transfer=smpte2084:colormatrix=bt2020nc",
            str(src),
        ],
        check=True,
    )
    ass_text = (
        "[Script Info]\nScriptType: v4.00+\nPlayResX: 320\nPlayResY: 180\n\n"
        "[V4+ Styles]\n"
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, "
        "Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, "
        "Alignment, MarginL, MarginR, MarginV, Encoding\n"
        f"Style: Default,{family},28,&H00FFFFFF,&H000000FF,&H00000000,&H00000000,0,0,0,0,100,100,0,0,1,2,0,2,10,10,10,1\n\n"
        "[Events]\n"
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
        "Dialogue: 0,0:00:00.00,0:00:01.00,Default,,0,0,0,,HDR TEST\n"
    )
    out = tmp_path / "hdr_out.mkv"
    media = probe_media(src, cfg)
    burn(
        src_video=src,
        out_file=out,
        workspace_dir=tmp_path / "ws",
        ass_text=ass_text,
        font_files=[font_path],
        cfg=cfg,
        media=media,
        capabilities=caps,
        quality="high",
        hwaccel="cpu",
        container="mkv",
        hdr_mode="preserve",
    )
    probed = probe_media(out, cfg)
    assert probed["pix_fmt"] == "yuv420p10le"
    assert probed["color_primaries"] == "bt2020"
    assert probed["color_transfer"] == "smpte2084"
    assert probed["color_space"] == "bt2020nc"
    frame = tmp_path / "hdr_frame.png"
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(out), "-frames:v", "1", str(frame)], check=True)
    with Image.open(frame) as img:
        pixels = [
            (int(p[0]), int(p[1]), int(p[2]))
            for p in img.convert("RGB").get_flattened_data()
            if isinstance(p, tuple) and len(p) >= 3
        ]
    bg_red = sum(1 for r, g, b in pixels if r > 150 and g < 40 and b < 40)
    bright_text = sum(1 for r, g, b in pixels if r > 100 and g > 100 and b > 100)
    max_g = max(g for _, g, _ in pixels)
    assert bg_red > 40_000
    assert bright_text > 100
    # 203-nit PQ white maps well below peak SDR 255 (typically ~148/255)
    assert 110 <= max_g <= 190


def test_real_surround_center_channel_and_shot_detect(tmp_path):
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        pytest.skip("ffmpeg not installed")
    from subhue.media.chunker import read_wav_mono16
    from subhue.media.ffmpeg import detect_shots, extract_audio

    cfg = _cfg(tmp_path)
    surround = tmp_path / "surround_51.mkv"
    # Silence on L/R/LFE/SL/SR; 440Hz tone only on center channel (c2)
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "anullsrc=r=48000:cl=mono:d=1",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:sample_rate=48000:duration=1",
            "-filter_complex",
            (
                "[0:a]asplit=5[s0][s1][s2][s3][s4];"
                "[s0][s1][1:a][s2][s3][s4]join=inputs=6:channel_layout=5.1:"
                "map=0.0-FL|1.0-FR|2.0-FC|3.0-LFE|4.0-BL|5.0-BR[aout]"
            ),
            "-map",
            "[aout]",
            "-c:a",
            "flac",
            str(surround),
        ],
        check=True,
    )
    info = probe_media(surround, cfg)
    assert info["audio_channels"] == 6
    center_wav = tmp_path / "center.wav"
    extract_audio(surround, center_wav, cfg, sample_rate=16000, mono=True, center=True)
    samples, rate = read_wav_mono16(center_wav)
    assert rate == 16000
    assert len(samples) > 10_000
    assert max(abs(s) for s in samples) > 1000

    cuts_vid = tmp_path / "cuts.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=c=black:s=160x90:r=10:d=1",
            "-f",
            "lavfi",
            "-i",
            "color=c=white:s=160x90:r=10:d=1",
            "-filter_complex",
            "[0:v][1:v]concat=n=2:v=1:a=0[v]",
            "-map",
            "[v]",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(cuts_vid),
        ],
        check=True,
    )
    shots = detect_shots(cuts_vid, cfg)
    assert any(800 <= t <= 1200 for t in shots)
