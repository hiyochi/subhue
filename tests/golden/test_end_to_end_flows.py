from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest
from PIL import Image, ImageDraw
from typer.testing import CliRunner

from subhue.cli.main import app
from subhue.core.config import DEFAULTS
from subhue.core.workspace import Workspace
from subhue.media.safe_zone import detect_safe_zones, detect_safe_zones_from_images

runner = CliRunner()


def _make_video_with_banner(out: Path, *, width: int = 320, height: int = 180, duration_s: int = 3) -> None:
    # Draw moving interior color blocks plus a persistent high-contrast bottom bar.
    vf = (
        f"drawbox=x=0:y={int(height * 0.80)}:w={width}:h={int(height * 0.20)}:color=white@1:t=fill,"
        f"drawbox=x=20:y={int(height * 0.85)}:w=40:h=10:color=black@1:t=fill,"
        f"drawbox=x=80:y={int(height * 0.85)}:w=60:h=10:color=black@1:t=fill,"
        f"drawbox=x=160:y={int(height * 0.85)}:w=50:h=10:color=black@1:t=fill,"
        f"drawbox=x=230:y={int(height * 0.85)}:w=50:h=10:color=black@1:t=fill"
    )
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            f"color=c=0x1e293b:s={width}x{height}:d={duration_s}:r=10",
            "-f",
            "lavfi",
            "-i",
            f"sine=frequency=440:duration={duration_s}",
            "-vf",
            vf,
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            str(out),
        ],
        check=True,
    )


def test_safe_zone_detect_unit_synthetic_images():
    # Clean landscape frames -> no overlay detected
    clean_frames = [Image.new("RGB", (320, 180), (30, 40, 50)) for _ in range(3)]
    clean = detect_safe_zones_from_images(clean_frames, 1920, 1080)
    assert clean["detected"] is False
    assert clean["aspect_profile"] == "landscape"
    assert clean["bottom_band_ratio"] == 0.0

    # Persistent bottom banner with high-contrast text-like stripes across all frames
    banner_frames: list[Image.Image] = []
    for i in range(4):
        im = Image.new("RGB", (320, 180), (30 + i * 10, 40, 50))
        dr = ImageDraw.Draw(im)
        # Transient mid-frame box that moves across frames should be ignored
        dr.rectangle([20 + i * 60, 60, 60 + i * 60, 100], fill=(220, 220, 220))
        # Persistent bottom bar + stripes (18% height)
        dr.rectangle([0, 148, 319, 179], fill=(245, 245, 245))
        for x in range(16, 300, 16):
            dr.rectangle([x, 156, x + 6, 170], fill=(10, 10, 10))
        banner_frames.append(im)
    res = detect_safe_zones_from_images(banner_frames, 1920, 1080)
    assert res["detected"] is True
    assert "persistent_bottom_overlay" in res["reasons"]
    assert res["bottom_band_ratio"] >= 0.14
    assert res["recommended_safe_zones"]["bottom"] >= int(1080 * 0.15)

    # Portrait video always recommends larger bottom/right UI chrome margins
    portrait = detect_safe_zones_from_images([Image.new("RGB", (180, 320), (20, 20, 20))], 1080, 1920)
    assert portrait["aspect_profile"] == "portrait"
    assert "portrait_ui_chrome" in portrait["reasons"]
    assert portrait["recommended_safe_zones"]["bottom"] >= 160
    assert portrait["recommended_safe_zones"]["right"] >= 96


def test_real_safe_zone_detect_on_banner_video(tmp_path):
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        pytest.skip("ffmpeg not installed")
    vid = tmp_path / "banner.mp4"
    _make_video_with_banner(vid)
    cfg = {**DEFAULTS, "binaries": {**DEFAULTS["binaries"]}}
    media = {"display_width": 1280, "display_height": 720, "duration_ms": 3000}
    res = detect_safe_zones(vid, media, cfg, tmp_path / "work", samples=3)
    assert res["detected"] is True
    assert "persistent_bottom_overlay" in res["reasons"]
    assert res["bottom_band_ratio"] >= 0.15
    assert res["recommended_safe_zones"]["bottom"] >= 120


def test_e2e_host_agent_and_studio_mv_flows(tmp_path, monkeypatch, system_font):
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        pytest.skip("ffmpeg not installed")
    font_path, family = system_font
    project = tmp_path / "proj"
    project.mkdir()
    (project / "fonts").mkdir()
    shutil.copy2(font_path, project / "fonts" / font_path.name)
    vid = project / "clip.mp4"
    _make_video_with_banner(vid, width=320, height=180, duration_s=4)
    fx_path = project / "fx.json"
    fx_path.write_text(
        json.dumps(
            {
                "font": family,
                "render_mode": "char",
                "glow_fx": False,
                "safe_zones": {"top": 12, "bottom": 12, "left": 12, "right": 12},
                "orig_style": {"font_size": 24, "margin_v": 20, "margin_h": 16, "max_lines": 2},
                "translation_style": {"font_size": 16, "margin_v": 10, "gap": 4},
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.chdir(project)

    # Flow A: host_agent prepare -> ingest -> assemble -> refine-timing -> format-layout -> export -> preview-frame
    assert runner.invoke(app, ["probe", str(vid)]).exit_code == 0
    prep_res = runner.invoke(app, ["transcribe", "prepare", "--for", str(vid), "--modality", "audio"])
    assert prep_res.exit_code == 0, prep_res.output
    prep_json = json.loads(prep_res.output)
    assert prep_json["chunks"]
    draft_path = project / "draft_00.json"
    draft_path.write_text(
        json.dumps(
            {
                "chunk_index": 0,
                "speakers": [{"id": "S1", "name": "Singer"}],
                "segments": [
                    {
                        "start": "00:00.200",
                        "end": "00:01.800",
                        "text": "Hello stage",
                        "speaker_ids": ["S1"],
                        "kind": "singing",
                    },
                    {
                        "start": "00:02.000",
                        "end": "00:03.600",
                        "text": "Second line",
                        "speaker_ids": ["S1"],
                        "kind": "singing",
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    ing_res = runner.invoke(
        app,
        ["transcribe", "ingest", "--for", str(vid), "--chunk", "0", "--input", str(draft_path)],
    )
    assert ing_res.exit_code == 0, ing_res.output
    asm_res = runner.invoke(app, ["transcribe", "assemble", "--for", str(vid)])
    assert asm_res.exit_code == 0, asm_res.output
    assert runner.invoke(app, ["refine-timing", "--for", str(vid)]).exit_code == 0
    assert runner.invoke(app, ["format-layout", "--for", str(vid)]).exit_code == 0
    out_ass = project / "host_agent.ass"
    exp_res = runner.invoke(
        app,
        ["export", "--for", str(vid), "--fx-plan", str(fx_path), "--out", str(out_ass)],
    )
    assert exp_res.exit_code == 0, exp_res.output
    assert out_ass.is_file() and "Hello" in out_ass.read_text(encoding="utf-8")

    # Preview frame with explicit --detect-safe-zones + contact sheet
    prev_res = runner.invoke(
        app,
        [
            "preview-frame",
            "--for",
            str(vid),
            "--fx-plan",
            str(fx_path),
            "--contact-sheet",
            "2x2",
            "--detect-safe-zones",
        ],
    )
    assert prev_res.exit_code == 0, prev_res.output
    prev_json = json.loads(prev_res.output)
    assert Path(prev_json["contact_sheet"]).is_file()
    assert prev_json["safe_zone_recommendation"]["detected"] is True

    # Flow B: studio_mv --skip-transcribe --ref (multi-color markup) -> align --degrade -> export
    vid2 = project / "mv.mp4"
    _make_video_with_banner(vid2, width=320, height=180, duration_s=4)
    ref_file = project / "lyrics.txt"
    ref_file.write_text(
        "[color=#FF4466]Star[/color][color=#44DDFF]light[/color] || Starlight\n"
        "[color=#FFEE22]Echoes[/color] || Echoes\n",
        encoding="utf-8",
    )
    assert runner.invoke(app, ["probe", str(vid2)]).exit_code == 0
    tr_res = runner.invoke(
        app,
        [
            "transcribe",
            "--for",
            str(vid2),
            "--profile",
            "studio_mv",
            "--skip-transcribe",
            "--overwrite",
            "--ref",
            str(ref_file),
        ],
    )
    assert tr_res.exit_code == 0, tr_res.output
    tr_json = json.loads(tr_res.output)
    assert tr_json["skipped_transcribe"] is True
    assert tr_json["provider"] == "reference"
    assert not tr_json.get("warnings")
    al_res = runner.invoke(app, ["align", "--for", str(vid2), "--no-vocal-sep", "--degrade"])
    assert al_res.exit_code == 0, al_res.output
    assert runner.invoke(app, ["refine-timing", "--for", str(vid2)]).exit_code == 0
    assert runner.invoke(app, ["format-layout", "--for", str(vid2)]).exit_code == 0
    mv_ass = project / "mv.ass"
    mv_exp = runner.invoke(
        app,
        ["export", "--for", str(vid2), "--fx-plan", str(fx_path), "--out", str(mv_ass)],
    )
    assert mv_exp.exit_code == 0, mv_exp.output
    ass_text = mv_ass.read_text(encoding="utf-8")
    # ASS uses BGR byte order with {\c&HBBGGRR&} override tags for color_spans.
    assert "\\c&H6644FF&" in ass_text
    assert "\\c&HFFDD44&" in ass_text
    assert "\\c&H22EEFF&" in ass_text
    ws2 = Workspace.find(project, video_path=vid2)
    assert ws2.load_manifest()["profile"] == "studio_mv"
