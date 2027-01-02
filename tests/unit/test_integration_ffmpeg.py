from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest
from conftest import make_ir, make_segment

from subhue.cli.import_cmd import _impl_import_sub
from subhue.cli.io_cmd import (
    _impl_burn,
    _impl_export,
    _impl_preview_frame,
)
from subhue.core.workspace import Workspace
from subhue.media.ffmpeg import check_capabilities, probe_media
from subhue.postprocess.layout import format_layout
from subhue.schema.ir import MediaInfo


def _setup_project(tmp_path, monkeypatch, video_path, system_font):
    project = tmp_path / "proj"
    project.mkdir()
    font_path, font_family = system_font
    (project / "fonts").mkdir()
    shutil.copy2(font_path, project / "fonts" / font_path.name)
    monkeypatch.chdir(project)
    ws = Workspace.create(project, video_path)
    cfg_font = font_family
    return project, ws, cfg_font


def test_ffmpeg_capabilities_and_probe(sample_video, sample_audio, tmp_path):
    from subhue.core.config import DEFAULTS

    cfg = {**DEFAULTS, "models": {**DEFAULTS["models"], "env_root": str(tmp_path / "envs")}}
    caps = check_capabilities(cfg)
    assert caps["ffmpeg"]["available"] and caps["ffprobe"]["available"]
    assert caps["filters"]["libass"] is True
    assert caps["filters"]["zscale"] is True
    info = probe_media(sample_video, cfg)
    assert info["has_video"] is True
    assert info["display_width"] == 640 and info["display_height"] == 360
    assert info["aspect_profile"] == "landscape"
    assert info["duration_ms"] >= 3900
    assert info["audio_codec"] == "aac"
    audio_info = probe_media(sample_audio, cfg)
    assert audio_info["has_video"] is False


def test_export_preview_burn_mux_import_flow(tmp_path, monkeypatch, sample_video, sample_audio, system_font):
    project, ws, family = _setup_project(tmp_path, monkeypatch, sample_video, system_font)
    media = probe_media(
        sample_video,
        __import__("subhue.core.config", fromlist=["DEFAULTS"]).DEFAULTS
        | {
            "models": {
                **__import__("subhue.core.config", fromlist=["DEFAULTS"]).DEFAULTS["models"],
                "env_root": str(tmp_path / "envs"),
            },
            "binaries": {"ffmpeg_path": "", "ffprobe_path": ""},
        },
    )
    media["fingerprint"] = ws.manifest["video"]["fingerprint"]
    media["video_path"] = str(sample_video)
    ws.set_media(media)

    from subhue.export.fonts import missing_glyphs_for_text
    from subhue.schema.ir import grapheme_len

    font_path = next((project / "fonts").iterdir())
    cjk_ok = not missing_glyphs_for_text(font_path, 0, "你好世界")
    tr1 = "你好世界" if cjk_ok else "Hello world"
    tr2 = "第二行" if cjk_ok else "Second line"
    ir = make_ir(
        segments=[
            make_segment(
                "seg_0001",
                500,
                2000,
                "Hello world",
                language="en",
                kind="singing",
                speaker_ids=["spk_0", "spk_1"],
                color_spans=[{"start_grapheme": 0, "end_grapheme": 5, "colors": ["#FFEE22", "#FFEE55"]}],
                translations={"zh-CN": tr1},
                translation_color_spans={
                    "zh-CN": [
                        {"start_grapheme": 0, "end_grapheme": grapheme_len(tr1), "colors": ["#FFEE22", "#FFEE55"]}
                    ]
                },
                words=[
                    {"text": "Hello", "start_ms": 500, "end_ms": 1200},
                    {"text": "world", "start_ms": 1200, "end_ms": 2000},
                ],
            ),
            make_segment(
                "seg_0002",
                2200,
                3600,
                "Second line",
                language="en",
                kind="speech",
                speaker_ids=["spk_1"],
                translations={"zh-CN": tr2},
                track=0,
            ),
        ],
    )
    ir.media = MediaInfo.model_validate(media)
    format_layout(ir)
    ws.write_stage("07_formatted", ir)

    fx_path = project / "fx.json"
    fx_path.write_text(
        json.dumps(
            {
                "font": family,
                "render_mode": "char",
                "display_mode": "bilingual",
                "glow_fx": True,
                "safe_zones": {"top": 20, "bottom": 40, "left": 20, "right": 20},
                "orig_style": {"font_size": 36, "margin_v": 90, "margin_h": 30, "max_lines": 2},
                "translation_style": {"font_size": 24, "margin_v": 36, "gap": 6},
            }
        ),
        encoding="utf-8",
    )

    exported = _impl_export(str(sample_video), None, "all", str(fx_path), False, None)
    assert Path(exported["files"]["ass"]).is_file()
    ass_text = Path(exported["files"]["ass"]).read_text(encoding="utf-8")
    assert "#orig" in ass_text and "#tr:zh-CN" in ass_text and "#fx" in ass_text
    assert exported["degraded"] is False

    preview = _impl_preview_frame(
        str(sample_video),
        None,
        str(fx_path),
        "00:01",
        None,
        "360",
        "2x2",
        None,
    )
    assert preview["ok"] is True
    assert len(preview["frames"]) == 4
    first = preview["frames"][0]
    assert first["telemetry"]["subtitle_present"] is True
    assert first["telemetry"]["overflow_lines"] is False
    assert Path(preview["contact_sheet"]).is_file()
    assert preview["telemetry_ok"] is True
    assert preview["frames"][0]["telemetry"]["margins"]["bottom"] >= 0

    out_video = project / "out.mp4"
    burn_res = _impl_burn(
        str(sample_video),
        None,
        str(fx_path),
        "web",
        "cpu",
        "00:00-00:02",
        False,
        False,
        False,
        None,
        None,
        "mp4",
        False,
        str(out_video),
        False,
    )
    assert burn_res["ok"] is True
    assert out_video.is_file() and out_video.stat().st_size > 1000
    assert burn_res["encoder"] == "libx264"
    probed = probe_media(
        out_video,
        __import__("subhue.core.config", fromlist=["DEFAULTS"]).DEFAULTS
        | {
            "models": {
                **__import__("subhue.core.config", fromlist=["DEFAULTS"]).DEFAULTS["models"],
                "env_root": str(tmp_path / "envs"),
            },
            "binaries": {"ffmpeg_path": "", "ffprobe_path": ""},
        },
    )
    assert 1800 <= probed["duration_ms"] <= 2600

    mux_res = __import__("subhue.cli.io_cmd", fromlist=["_impl_mux"])._impl_mux(
        str(sample_video), None, str(fx_path), False, None
    )
    assert mux_res["ok"] is True
    mux_out = Path(mux_res["output"])
    assert mux_out.is_file() and mux_out.suffix == ".mkv"
    assert mux_out.stat().st_size > 1000
    assert mux_res["attachments"]

    imported = _impl_import_sub(str(sample_video), None, exported["files"]["ass"])
    assert imported["ok"] is True
    assert imported["report"]["deleted_segments"] == []
    assert imported["report"]["text_changed"] == []


def test_audio_only_burn_requires_cover_and_cover_burn(tmp_path, monkeypatch, sample_audio, sample_video, system_font):
    project, ws, family = _setup_project(tmp_path, monkeypatch, sample_audio, system_font)
    from subhue.core.config import DEFAULTS

    cfg = DEFAULTS | {
        "models": {**DEFAULTS["models"], "env_root": str(tmp_path / "envs")},
        "binaries": {"ffmpeg_path": "", "ffprobe_path": ""},
    }
    media = probe_media(sample_audio, cfg)
    media["fingerprint"] = ws.manifest["video"]["fingerprint"]
    media["video_path"] = str(sample_audio)
    ws.set_media(media)
    ir = make_ir(
        segments=[make_segment("seg_0001", 300, 2500, "Audio line", language="en", translations={"zh-CN": "Sound"})],
    )
    ir.media = MediaInfo.model_validate(media)
    ir.media.has_video = False
    ir.media.display_width = 1920
    ir.media.display_height = 1080
    ir.media.aspect_profile = "landscape"
    format_layout(ir)
    ws.write_stage("07_formatted", ir)
    fx_path = project / "fx.json"
    fx_path.write_text(
        json.dumps(
            {
                "font": family,
                "orig_style": {"font_size": 48},
                "translation_style": {"font_size": 30},
            }
        ),
        encoding="utf-8",
    )
    from subhue.schema.response import SubhueError

    with pytest.raises(SubhueError) as exc:
        _impl_burn(
            str(sample_audio),
            None,
            str(fx_path),
            None,
            None,
            None,
            False,
            False,
            False,
            None,
            None,
            None,
            False,
            None,
            False,
        )
    assert exc.value.error_code == "AUDIO_ONLY_REQUIRES_COVER"

    cover = project / "cover.png"
    subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "color=c=blue:s=640x360", "-frames:v", "1", str(cover)],
        check=True,
    )
    out = project / "audio_burn.mp4"
    res = _impl_burn(
        str(sample_audio),
        None,
        str(fx_path),
        "web",
        "cpu",
        "00:00-00:02",
        False,
        False,
        False,
        str(cover),
        None,
        "mp4",
        False,
        str(out),
        False,
    )
    assert res["ok"] is True
    assert out.is_file() and out.stat().st_size > 1000
