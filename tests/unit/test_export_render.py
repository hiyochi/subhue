from __future__ import annotations

import pytest

from subcli.export.ass_renderer import ass_time, render_ass
from subcli.export.color_math import (
    ass_bgr,
    contrast_color,
    gradient_color,
    hex_to_rgb,
    oklab_to_rgb,
    relative_luminance,
    rgb_to_hex,
    rgb_to_oklab,
)
from subcli.export.importer import import_events, parse_subtitle_file
from subcli.export.srt_vtt import render_srt, render_vtt
from subcli.schema.fx_plan import FxPlan

from conftest import make_ir, make_media, make_segment


def test_oklab_roundtrip_and_gradient():
    color = "#FFEE22"
    rgb = hex_to_rgb(color)
    lab = rgb_to_oklab(rgb)
    assert rgb_to_hex(oklab_to_rgb(lab)) == color
    mid = gradient_color(["#FF0000", "#0000FF"], 0.5)
    r, g, b = hex_to_rgb(mid)
    assert abs(r - b) < 40
    assert max(r, g, b) - min(r, g, b) > 20  # not muddy gray
    assert gradient_color(["#FFEE22"], 0.3) == "#FFEE22"
    multi = gradient_color(["#FFEE22", "#44DDFF", "#DD33CC"], 0.5)
    assert multi.startswith("#")
    assert ass_bgr("#FFEE22") == "22EEFF"
    assert relative_luminance("#FFFFFF") > relative_luminance("#000000")
    assert contrast_color(["#FFEE22"]) == "#101010"
    assert contrast_color(["#000000"]) == "#FFFFFF"


def test_ass_time():
    assert ass_time(0) == "0:00:00.00"
    assert ass_time(65_432) == "0:01:05.43"


def test_render_ass_core_features_and_effects():
    segs = [
        make_segment(
            "seg_0001",
            1000,
            4500,
            "キラキラ",
            kind="singing",
            speaker_ids=["spk_0", "spk_1"],
            color_spans=[{"start_grapheme": 0, "end_grapheme": 4, "colors": ["#FFEE22", "#FFEE55"]}],
            translations={"zh-CN": "闪闪发亮"},
            translation_color_spans={"zh-CN": [{"start_grapheme": 0, "end_grapheme": 2, "colors": ["#FFEE22"]}]},
            layout={"orig_breaks": [2], "tr_breaks": {"zh-CN": [2]}},
        ),
        make_segment(
            "seg_0002",
            5000,
            8000,
            "和声测试",
            kind="singing",
            track=1,
            speaker_ids=["spk_1"],
            translations={},
        ),
    ]
    ir = make_ir(
        segments=segs,
        media=make_media(rotation=90, display_width=1080, display_height=1920, aspect_profile="portrait"),
    )
    plan = FxPlan(font="TestFont", safe_zones={"top": 60, "bottom": 150, "left": 50, "right": 50})
    out = render_ass(ir, plan)
    text = out["ass_text"]
    assert "PlayResX: 1080" in text
    assert "PlayResY: 1920" in text
    assert "seg_0001#orig" in text
    assert "seg_0001#tr:zh-CN" in text
    assert "seg_0001#fx" in text
    assert "seg_0002#orig" in text
    assert "\\N" in text
    assert "22EEFF" in text.upper()
    assert out["play_res"] == {"x": 1080, "y": 1920}
    # collision avoidance: orig margin_v must exceed translation margin_v
    orig_line = next(l for l in text.splitlines() if "seg_0001#orig" in l)
    tr_line = next(l for l in text.splitlines() if "seg_0001#tr:zh-CN" in l)
    orig_margin = int(orig_line.split(",")[7])
    tr_margin = int(tr_line.split(",")[7])
    assert orig_margin > tr_margin
    assert tr_margin >= 150 + 70


def test_render_modes_display_filtering_and_editable():
    seg = make_segment(
        "seg_0001",
        0,
        2000,
        "AB",
        speaker_ids=["spk_0"],
        color_spans=[{"start_grapheme": 0, "end_grapheme": 2, "colors": ["#FF0000", "#00FF00"]}],
        translations={"zh-CN": "译文"},
    )
    ir = make_ir(segments=[seg])
    editable = render_ass(ir, FxPlan(editable=True))
    assert "#fx" not in editable["ass_text"]
    assert "\\clip" not in editable["ass_text"]
    only_tr = render_ass(ir, FxPlan(display_mode="translated_only"))
    assert "#orig" not in only_tr["ass_text"]
    assert "#tr:zh-CN" in only_tr["ass_text"]
    only_orig = render_ass(ir, FxPlan(display_mode="original_only"))
    assert "#orig" in only_orig["ass_text"]
    assert "#tr:" not in only_orig["ass_text"]
    clip = render_ass(ir, FxPlan(render_mode="clip", clip_steps=10))
    text = clip["ass_text"]
    assert "\\clip(0," in text
    assert text.count("#orig") >= 10
    assert ",1920," in text  # last strip right boundary clamped to PlayResX
    assert clip["stats"]["clip_strips"] == 10


def test_render_translation_mirror_fallback_gradient():
    seg = make_segment(
        "seg_0001",
        0,
        2000,
        "abc",
        speaker_ids=["spk_0", "spk_1"],
        translations={"zh-CN": "中文译文"},
    )
    ir = make_ir(segments=[seg])
    out = render_ass(ir, FxPlan(display_mode="translated_only"))
    tr_line = next(l for l in out["ass_text"].splitlines() if "#tr:zh-CN" in l)
    expected_first = gradient_color(["#FFEE22", "#FFEE55"], 0.5 / 4)
    assert f"&H{ass_bgr(expected_first)}&" in tr_line.upper()
    assert tr_line.upper().count("\\C&H") >= 4


def test_srt_vtt_and_import_roundtrip():
    seg = make_segment(
        "seg_0001",
        1000,
        3000,
        "キラキラ",
        color_spans=[{"start_grapheme": 0, "end_grapheme": 4, "colors": ["#FFEE22"]}],
        translations={"zh-CN": "闪闪"},
        layout={"orig_breaks": [], "tr_breaks": {}},
        words=[{"text": "キラ", "start_ms": 1000, "end_ms": 2000}, {"text": "キラ", "start_ms": 2000, "end_ms": 3000}],
    )
    seg2 = make_segment("seg_0002", 3500, 5000, "second line", language="en", translations={"zh-CN": "第二行"})
    ir = make_ir(segments=[seg, seg2])
    srt = render_srt(ir, FxPlan())
    assert "00:00:01,000 --> 00:00:03,000" in srt
    assert "キラキラ" in srt and "闪闪" in srt
    vtt = render_vtt(ir, FxPlan())
    assert vtt.startswith("WEBVTT")
    assert "00:00:01.000 --> 00:00:03.000" in vtt

    out = render_ass(ir, FxPlan(font="TestFont"), editable=True)
    tmp = __import__("pathlib").Path(__file__).parent / "_tmp_roundtrip.ass"
    try:
        tmp.write_text(out["ass_text"], encoding="utf-8")
        events = parse_subtitle_file(tmp)
        new_ir, report = import_events(ir, events)
        assert len(new_ir.segments) == 2
        assert new_ir.segments[0].text == "キラキラ"
        assert new_ir.segments[0].start_ms == 1000
        assert new_ir.segments[0].translations["zh-CN"] == "闪闪"
        assert report["deleted_segments"] == []
        assert report["split_created"] == []
        assert report["color_spans_dirty"] == []
    finally:
        tmp.unlink(missing_ok=True)


def test_import_time_text_split_new_delete_contract():
    seg = make_segment(
        "seg_0001",
        1000,
        3000,
        "キラキラ",
        color_spans=[{"start_grapheme": 0, "end_grapheme": 4, "colors": ["#FFEE22"]}],
        words=[{"text": "キラ", "start_ms": 1000, "end_ms": 2000}, {"text": "キラ", "start_ms": 2000, "end_ms": 3000}],
    )
    seg2 = make_segment("seg_0002", 4000, 6000, "second")
    seg3 = make_segment("seg_0003", 7000, 9000, "deleted line")
    seg4 = make_segment("seg_0004", 10_000, 11_500, "dirty line", color_spans=[{"start_grapheme": 0, "end_grapheme": 5, "colors": ["#FFEE22"]}])
    ir = make_ir(segments=[seg, seg2, seg3, seg4])

    # time-only change on seg_0001
    ir_time, report = import_events(
        ir,
        [
            {"seg_id": "seg_0001", "kind": "orig", "start_ms": 2000, "end_ms": 6000, "text": "キラキラ"},
            {"seg_id": "seg_0002", "kind": "orig", "start_ms": 4000, "end_ms": 6000, "text": "second"},
            {"seg_id": "seg_0004", "kind": "orig", "start_ms": 10_000, "end_ms": 11_500, "text": "dirty line"},
        ],
    )
    updated = {s.id: s for s in ir_time.segments}
    assert "seg_0001" in report["time_only"]
    assert updated["seg_0001"].words[0].start_ms == 2000
    assert updated["seg_0001"].words[1].end_ms == 6000
    assert updated["seg_0001"].color_spans[0].colors == ["#FFEE22"]
    assert "seg_0003" in report["deleted_segments"]
    assert report["stale"] is True

    # text edit outside span -> migrated clean
    ir_app, report_app = import_events(
        ir,
        [
            {"seg_id": "seg_0001", "kind": "orig", "start_ms": 1000, "end_ms": 3000, "text": "キラキラ!"},
            {"seg_id": "seg_0002", "kind": "orig", "start_ms": 4000, "end_ms": 6000, "text": "second"},
            {"seg_id": "seg_0003", "kind": "orig", "start_ms": 7000, "end_ms": 9000, "text": "deleted line"},
            {"seg_id": "seg_0004", "kind": "orig", "start_ms": 10_000, "end_ms": 11_500, "text": "dirty line"},
        ],
    )
    seg_a = next(s for s in ir_app.segments if s.id == "seg_0001")
    assert "seg_0001" in report_app["text_changed"]
    assert seg_a.ext.get("color_spans_dirty") is not True
    assert seg_a.color_spans[0].end_grapheme == 4

    # text edit inside span -> dirty + stale alignment
    ir_dirty, report_dirty = import_events(
        ir,
        [
            {"seg_id": "seg_0001", "kind": "orig", "start_ms": 1000, "end_ms": 3000, "text": "キラキラ"},
            {"seg_id": "seg_0002", "kind": "orig", "start_ms": 4000, "end_ms": 6000, "text": "second"},
            {"seg_id": "seg_0003", "kind": "orig", "start_ms": 7000, "end_ms": 9000, "text": "deleted line"},
            {"seg_id": "seg_0004", "kind": "orig", "start_ms": 10_000, "end_ms": 11_500, "text": "dirt line"},
        ],
    )
    seg_d = next(s for s in ir_dirty.segments if s.id == "seg_0004")
    assert "seg_0004" in report_dirty["color_spans_dirty"]
    assert seg_d.ext["color_spans_dirty"] is True
    assert seg_d.ext["alignment_status"] == "stale"

    # split duplicate + unmarked new line + fx ignored
    ir_split, report_split = import_events(
        ir,
        [
            {"seg_id": "seg_0001", "kind": "orig", "start_ms": 1000, "end_ms": 2000, "text": "キラ"},
            {"seg_id": "seg_0001", "kind": "orig", "start_ms": 2000, "end_ms": 3000, "text": "キラ"},
            {"seg_id": "seg_0002", "kind": "orig", "start_ms": 4000, "end_ms": 6000, "text": "second"},
            {"seg_id": "seg_0003", "kind": "orig", "start_ms": 7000, "end_ms": 9000, "text": "deleted line"},
            {"seg_id": "seg_0004", "kind": "orig", "start_ms": 10_000, "end_ms": 11_500, "text": "dirty line"},
            {"seg_id": "seg_0001", "kind": "fx", "start_ms": 1000, "end_ms": 2000, "text": "glow"},
            {"seg_id": None, "kind": "unmarked", "start_ms": 20_000, "end_ms": 21_000, "text": "brand new"},
        ],
    )
    assert len(report_split["split_created"]) == 1
    assert len(report_split["new_segments"]) == 1  # unmarked new line; split extra is tracked separately
    assert report_split["stale"] is True
    texts = {s.text for s in ir_split.segments}
    assert {"キラ", "second", "deleted line", "dirty line", "brand new"}.issubset(texts)
    assert "glow" not in texts
