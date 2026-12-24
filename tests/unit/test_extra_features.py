from __future__ import annotations

import itertools
import json
import shutil
import subprocess
from pathlib import Path

import pytest
from conftest import make_ir, make_segment
from PIL import Image, ImageChops
from typer.testing import CliRunner

from subhue.cli.main import app
from subhue.core.workspace import Workspace
from subhue.media.burner import build_burn_command, retime_ass
from subhue.media.chunker import chunk_ranges
from subhue.providers.gemini import (
    DEFAULT_GEMINI_MODEL,
    GeminiPolicyBlock,
    build_request_body,
    extract_response_payload,
    parse_timestamp_ms,
)
from subhue.schema.ir import MediaInfo

runner = CliRunner()


def _json(result):
    assert result.exit_code == 0, result.output
    return json.loads(result.stdout)


def test_chunk_ranges_uses_silence_valley_and_overlap():
    duration = 1_200_000
    intervals = [
        (0, 200_000),
        (210_000, 400_000),
        (420_000, 600_000),
        (620_000, 800_000),
        (820_000, 1_000_000),
        (1_020_000, 1_200_000),
    ]
    chunks = chunk_ranges(
        duration, intervals, target_chunk_ms=420_000, min_chunk_ms=300_000, max_chunk_ms=480_000, overlap_ms=7_000
    )
    assert len(chunks) >= 2
    assert chunks[0]["start_ms"] == 0
    assert chunks[-1]["end_ms"] == duration
    for prev, cur in itertools.pairwise(chunks):
        assert cur["start_ms"] == prev["end_ms"] - 7_000
        assert cur["start_ms"] > prev["start_ms"]
    small = chunk_ranges(100_000, [(0, 100_000)])
    assert small == [{"index": 0, "start_ms": 0, "end_ms": 100_000}]


@pytest.mark.parametrize("duration", [480_000, 480_001, 600_000, 1_200_000])
def test_chunk_ranges_enforces_maximum_through_final_chunk(duration):
    chunks = chunk_ranges(duration, [(0, duration)])
    assert (len(chunks) == 1) == (duration <= 480_000)
    assert chunks[0]["start_ms"] == 0
    assert chunks[-1]["end_ms"] == duration
    for chunk in chunks:
        assert 0 < chunk["end_ms"] - chunk["start_ms"] <= 480_000
    for left, right in itertools.pairwise(chunks):
        assert left["end_ms"] - right["start_ms"] == 7_000
        assert right["start_ms"] > left["start_ms"]


def test_burn_command_hdr_and_audio_paths():
    media = {"is_vfr": True}
    cmd = build_burn_command(
        src_video="in.mkv",
        out_file="out.mp4",
        ass_name="sub.ass",
        fonts_name="fonts",
        media=media,
        quality="high",
        hwaccel="cpu",
        encoders={"libx264": True, "libx265": True},
        container="mp4",
        hdr_mode="tonemap",
    )
    joined = " ".join(cmd["args"])
    assert "zscale=t=linear" in joined and "tonemap=hable" in joined
    assert "ass=sub.ass:fontsdir=fonts" in joined
    assert "-fps_mode passthrough" in joined
    assert "-map_chapters 0" in joined
    assert "-c:a copy" in joined
    hdr = build_burn_command(
        src_video="in.mkv",
        out_file="out.mkv",
        ass_name="sub.ass",
        fonts_name="fonts",
        media={},
        quality="high",
        hwaccel="cpu",
        encoders={"libx264": True, "libx265": True},
        container="mkv",
        hdr_mode="preserve",
        hdr_reference_white_nits=203,
    )
    hjoined = " ".join(hdr["args"])
    assert "npl=203" in hjoined and "zscale=t=smpte2084" in hjoined
    assert "overlay=format=auto" in hjoined
    assert hdr["encoder"]["codec"] == "libx265"
    assert "-pix_fmt yuv420p10le" in hjoined
    assert "-tag:v hvc1" not in hjoined
    assert "-c:a copy" in hjoined
    web = build_burn_command(
        src_video="in.mp4",
        out_file="out.mp4",
        ass_name="sub.ass",
        fonts_name="fonts",
        media={},
        quality="web",
        hwaccel="auto",
        encoders={"libx264": True},
        container="mp4",
        audio_codec="dts",
    )
    wjoined = " ".join(web["args"])
    assert "-movflags +faststart" in wjoined
    assert "-c:a aac" in wjoined
    assert "libx264" in wjoined


def test_retime_ass_clips_and_shifts():
    ass = (
        "[Events]\n"
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
        "Dialogue: 2,0:00:00.30,0:00:01.70,Orig,A,0,0,0,seg_1#orig,Hello\n"
        "Dialogue: 2,0:00:02.50,0:00:03.00,Orig,A,0,0,0,seg_2#orig,Later\n"
    )
    out = retime_ass(ass, 500, 2500)
    lines = [l for l in out.splitlines() if l.startswith("Dialogue:")]
    assert len(lines) == 1
    parts = lines[0].split(",", 9)
    assert parts[1] == "0:00:00.00"
    assert parts[2] == "0:00:01.20"
    assert parts[9] == "Hello"


def test_gemini_protocol_helpers():
    assert DEFAULT_GEMINI_MODEL == "gemini-helium"
    assert parse_timestamp_ms("01:02.500") == 62_500
    assert parse_timestamp_ms("00:05") == 5_000
    assert parse_timestamp_ms("75.5") == 75_500
    assert parse_timestamp_ms(1500) == 1500
    body = build_request_body("https://files/abc", "video/mp4", "sys", 2)
    assert body["generationConfig"]["responseMimeType"] == "application/json"
    assert "segments" in body["generationConfig"]["responseSchema"]["properties"]
    assert body["contents"][0]["parts"][0]["file_data"]["file_uri"] == "https://files/abc"
    ok = extract_response_payload(
        {"candidates": [{"finishReason": "STOP", "content": {"parts": [{"text": '{"segments": []}'}]}}]}
    )
    assert ok == {"segments": []}
    with pytest.raises(GeminiPolicyBlock) as exc:
        extract_response_payload({"candidates": [{"finishReason": "RECITATION", "content": {"parts": []}}]})
    assert exc.value.reason == "RECITATION"
    with pytest.raises(GeminiPolicyBlock):
        extract_response_payload({"promptFeedback": {"blockReason": "SAFETY"}})


def test_ttc_subset_font_keeps_name_table(tmp_path):
    candidates = list(Path(r"C:\Windows\Fonts").glob("*.ttc")) if Path(r"C:\Windows\Fonts").is_dir() else []
    if not candidates:
        pytest.skip("no .ttc font on this machine")
    ttc = None
    for candidate in candidates:
        from subhue.export.fonts import _read_font_names

        entries = _read_font_names(candidate)
        if entries and entries[0]["families"]:
            ttc = (candidate, entries[0]["families"][0], entries[0]["font_number"])
            break
    if not ttc:
        pytest.skip("no readable .ttc font")
    path, family, number = ttc
    from fontTools.ttLib import TTFont

    from subhue.export.fonts import subset_font

    out = subset_font(path, "Hello 你好", tmp_path / "sub.ttf", font_number=number, family_hint=family)
    assert out.is_file()
    font = TTFont(str(out))
    names = [rec.toUnicode() for rec in font["name"].names if rec.nameID in {1, 16}]
    assert any(family.lower() == n.lower() for n in names)
    font.close()


def test_srt_roundtrip_matches_existing_segments():
    from subhue.export.importer import import_events, parse_subtitle_file
    from subhue.export.srt_vtt import render_srt
    from subhue.schema.fx_plan import FxPlan

    segs = [
        make_segment("seg_0001", 1000, 3000, "Hello world", translations={"zh-CN": "你好世界"}),
        make_segment("seg_0002", 4000, 6000, "Second line", translations={"zh-CN": "第二行"}),
    ]
    ir = make_ir(segments=segs)
    srt = render_srt(ir, FxPlan())
    tmp = Path(__file__).parent / "_tmp_roundtrip.srt"
    try:
        tmp.write_text(srt, encoding="utf-8")
        events = parse_subtitle_file(tmp)
        new_ir, report = import_events(ir, events)
        assert len(new_ir.segments) == 2
        assert report["deleted_segments"] == []
        assert report["split_created"] == []
        assert new_ir.segments[0].text == "Hello world"
        assert new_ir.segments[0].translations["zh-CN"] == "你好世界"
        assert new_ir.segments[1].translations["zh-CN"] == "第二行"
    finally:
        tmp.unlink(missing_ok=True)


def test_cli_diff_inspect_cleanup(tmp_path, monkeypatch, sample_video):
    project = tmp_path / "proj"
    project.mkdir()
    monkeypatch.chdir(project)
    probe = _json(runner.invoke(app, ["probe", str(sample_video)]))
    assert probe["ok"] is True
    ws = Workspace.find(project, video_path=sample_video)
    ws.load_manifest()
    media = ws.media
    assert media is not None
    media["fingerprint"] = ws.manifest["video"]["fingerprint"]
    ir = make_ir(segments=[make_segment("seg_0001", 500, 3000, "请不吝点赞订阅", language="zh-CN")])
    ir.media = MediaInfo.model_validate(media)
    ws.write_stage("01_raw", ir)
    dry = _json(runner.invoke(app, ["inspect", "--for", str(sample_video)]))
    assert dry["counts"]["warning"] >= 1 or dry["counts"]["error"] >= 1
    ws.write_stage("02_proposed", ir)
    diff = _json(runner.invoke(app, ["diff", "--for", str(sample_video)]))
    assert diff["segments_a"] == diff["segments_b"] == 1
    (ws.run_dir / "chunks").mkdir(parents=True, exist_ok=True)
    (ws.run_dir / "chunks" / "x.part").write_text("x", encoding="utf-8")
    cleaned = _json(runner.invoke(app, ["cleanup", "--for", str(sample_video)]))
    assert cleaned["ok"] is True
    assert not (ws.run_dir / "chunks").exists()


def test_reconcile_stage_align_degrade_refine_format_cli(tmp_path, monkeypatch, sample_video, system_font):
    project = tmp_path / "proj"
    project.mkdir()
    (project / "config.toml").write_text(
        f'[models]\nenv_root = "{(tmp_path / "empty_envs").as_posix()}"\n',
        encoding="utf-8",
    )
    font_path, font_family = system_font
    (project / "fonts").mkdir()
    shutil.copy2(font_path, project / "fonts" / font_path.name)
    monkeypatch.chdir(project)
    probe = _json(runner.invoke(app, ["probe", str(sample_video)]))
    assert probe["ok"] is True
    ws = Workspace.find(project, video_path=sample_video)
    ws.load_manifest()
    media = ws.media
    assert media is not None
    media["fingerprint"] = ws.manifest["video"]["fingerprint"]
    ir = make_ir(
        segments=[
            make_segment("seg_0001", 200, 1500, "君の声が聞こえる", language="ja", kind="singing", text_source="asr"),
            make_segment("seg_0002", 1700, 3200, "夜空に響いて", language="ja", kind="singing", text_source="asr"),
        ],
    )
    ir.media = MediaInfo.model_validate(media)
    ws.write_stage("01_raw", ir)

    ref_file = project / "lyrics.txt"
    ref_file.write_text(
        "[color=#FFEE22]君の声が聞こえる[/color]\n[color=#FFEE55]夜空に響いて[/color]\n",
        encoding="utf-8",
    )
    rec = _json(runner.invoke(app, ["reconcile", "--for", str(sample_video), "--ref", str(ref_file), "--propose"]))
    assert rec["proposals"] == 2
    assert rec["matched_ref_lines"] == 2
    with_ref = _json(runner.invoke(app, ["view", "--for", str(sample_video), "--with-ref"]))
    assert len(with_ref["proposals"]) == 2

    patch = {
        "base_revision": 0,
        "mode": "reconcile_resolve",
        "operations": [
            {"op": "adopt_proposal", "proposal_id": p["proposal_id"], "fields": ["text", "color_spans"]}
            for p in with_ref["proposals"]
        ],
    }
    patch_file = project / "resolve.json"
    patch_file.write_text(json.dumps(patch, ensure_ascii=False), encoding="utf-8")
    resolved = _json(runner.invoke(app, ["patch", "--for", str(sample_video), "--file", str(patch_file)]))
    assert resolved["revision"] == 1
    assert resolved["target_stage"] == "03_resolved"

    aligned = _json(
        runner.invoke(
            app,
            ["align", "--for", str(sample_video), "--aligner", "qwen3", "--no-vocal-sep", "--degrade"],
        )
    )
    assert aligned["degraded"] is True
    assert aligned["interpolated"] == 2

    timing = _json(runner.invoke(app, ["refine-timing", "--for", str(sample_video), "--no-shots"]))
    assert timing["frozen"] is True
    layout = _json(runner.invoke(app, ["format-layout", "--for", str(sample_video)]))
    assert layout["stage"] == "07_formatted"

    view = _json(runner.invoke(app, ["view", "--for", str(sample_video), "--compact", "--window", "0:1"]))
    assert view["revision"] == 1
    assert len(view["segments"]) == 1
    assert len(view["lookahead"]) == 1
    tr_patch = {
        "base_revision": view["revision"],
        "mode": "translate_only",
        "operations": [
            {"op": "set_translation", "seg_id": "seg_0001", "lang": "zh-CN", "text": "听见你的声音"},
            {"op": "set_translation", "seg_id": "seg_0002", "lang": "zh-CN", "text": "回响在夜空中"},
        ],
    }
    tr_file = project / "tr.json"
    tr_file.write_text(json.dumps(tr_patch, ensure_ascii=False), encoding="utf-8")
    translated = _json(runner.invoke(app, ["patch", "--for", str(sample_video), "--file", str(tr_file)]))
    assert translated["target_stage"] == "06_translated"
    stale_view = _json(runner.invoke(app, ["view", "--for", str(sample_video)]))
    assert stale_view["stage"] == "06_translated"
    layout2 = _json(runner.invoke(app, ["format-layout", "--for", str(sample_video)]))
    assert layout2["base_stage"] == "06_translated"
    lint = _json(runner.invoke(app, ["lint", "--for", str(sample_video), "--font", font_family]))
    assert lint["ok"] is True, lint["issues"]
    # shift is applied to the fresh latest snapshot
    shifted = _json(runner.invoke(app, ["shift", "--for", str(sample_video), "--offset-ms", "100"]))
    assert shifted["offset_ms"] == 100
    assert shifted["stage"] == "07_formatted"
    # a new upstream translate patch makes formatted snapshot stale and blocks export
    view2 = _json(runner.invoke(app, ["view", "--for", str(sample_video), "--compact"]))
    stale_patch = {
        "base_revision": view2["revision"],
        "mode": "translate_only",
        "operations": [
            {"op": "set_translation", "seg_id": "seg_0001", "lang": "zh-CN", "text": "听见你的声音"},
        ],
    }
    stale_file = project / "tr2.json"
    stale_file.write_text(json.dumps(stale_patch, ensure_ascii=False), encoding="utf-8")
    _json(runner.invoke(app, ["patch", "--for", str(sample_video), "--file", str(stale_file)]))
    stale_export = runner.invoke(app, ["export", "--for", str(sample_video)])
    assert stale_export.exit_code == 2
    assert json.loads(stale_export.stdout)["error"]["code"] == "STALE_SNAPSHOT"


def test_clip_preview_and_range_burn_subtitle_visible(tmp_path, monkeypatch, sample_video, system_font):
    project = tmp_path / "proj"
    project.mkdir()
    (project / "config.toml").write_text(
        f'[models]\nenv_root = "{(tmp_path / "empty_envs").as_posix()}"\n',
        encoding="utf-8",
    )
    font_path, font_family = system_font
    (project / "fonts").mkdir()
    shutil.copy2(font_path, project / "fonts" / font_path.name)
    monkeypatch.chdir(project)
    probe = _json(runner.invoke(app, ["probe", str(sample_video)]))
    assert probe["ok"] is True
    ws = Workspace.find(project, video_path=sample_video)
    ws.load_manifest()
    media = ws.media
    assert media is not None
    media["fingerprint"] = ws.manifest["video"]["fingerprint"]
    ir = make_ir(
        segments=[
            make_segment(
                "seg_0001",
                400,
                3000,
                "Hello world",
                language="en",
                translations={"zh-CN": "Hello world"},
                color_spans=[{"start_grapheme": 0, "end_grapheme": 11, "colors": ["#FFEE22", "#FF9955"]}],
            )
        ]
    )
    ir.media = MediaInfo.model_validate(media)
    from subhue.postprocess.layout import format_layout

    format_layout(ir)
    ws.write_stage("07_formatted", ir)
    fx = project / "fx_clip.json"
    fx.write_text(
        json.dumps(
            {
                "font": font_family,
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
    preview = _json(
        runner.invoke(
            app,
            [
                "preview-frame",
                "--for",
                str(sample_video),
                "--fx-plan",
                str(fx),
                "--at",
                "00:01",
                "--scale",
                "360",
                "--out",
                str(project / "clip.png"),
            ],
        )
    )
    assert preview["frames"][0]["telemetry"]["subtitle_present"] is True
    assert Path(preview["frames"][0]["image_path"]).is_file()
    assert preview["telemetry_ok"] is True, json.dumps(preview["frames"][0]["telemetry"])

    out = project / "range_burn.mp4"
    burn = _json(
        runner.invoke(
            app,
            [
                "burn",
                "--for",
                str(sample_video),
                "--fx-plan",
                str(fx),
                "--range",
                "00:00-00:02",
                "--quality",
                "web",
                "--hwaccel",
                "cpu",
                "--out",
                str(out),
            ],
        )
    )
    assert burn["ok"] is True and out.is_file()
    frame_with = project / "burn_frame.png"
    frame_base = project / "burn_base.png"
    subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-ss", "0.9", "-i", str(out), "-frames:v", "1", str(frame_with)], check=True
    )
    subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-ss", "0.9", "-i", str(sample_video), "-frames:v", "1", str(frame_base)],
        check=True,
    )
    a = Image.open(frame_with).convert("RGB")
    b = Image.open(frame_base).convert("RGB")
    d = ImageChops.difference(a, b)
    assert d.convert("L").point(lambda v: 255 if v > 12 else 0).getbbox() is not None
