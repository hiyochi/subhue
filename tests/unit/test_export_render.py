from __future__ import annotations

from conftest import make_ir, make_media, make_segment

from subhue.export.ass_renderer import ass_time, render_ass
from subhue.export.color_math import (
    ass_bgr,
    contrast_color,
    gradient_color,
    hex_to_rgb,
    oklab_to_rgb,
    relative_luminance,
    rgb_to_hex,
    rgb_to_oklab,
)
from subhue.export.importer import import_events, parse_subtitle_file
from subhue.export.srt_vtt import render_srt, render_vtt
from subhue.schema.fx_plan import FxPlan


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
    plan = FxPlan(
        font="TestFont",
        glow_fx=True,
        translation_style={"color_mode": "mirror"},
        safe_zones={"top": 60, "bottom": 150, "left": 50, "right": 50},
    )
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
    out = render_ass(ir, FxPlan(display_mode="translated_only", translation_style={"color_mode": "mirror"}))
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
    seg4 = make_segment(
        "seg_0004",
        10_000,
        11_500,
        "dirty line",
        color_spans=[{"start_grapheme": 0, "end_grapheme": 5, "colors": ["#FFEE22"]}],
    )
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


def test_glow_blur_wrap_fade_karaoke_and_mc_outline():
    segs = [
        make_segment(
            "seg_0001",
            1000,
            3000,
            "キラ キラ",
            kind="singing",
            speaker_ids=["spk_0", "spk_1"],
            color_spans=[{"start_grapheme": 0, "end_grapheme": 5, "colors": ["#FF0000", "#0000FF"]}],
            translations={"zh-CN": "闪闪"},
            layout={"orig_breaks": [2], "tr_breaks": {}},
            words=[
                {"text": "キラ", "start_ms": 1000, "end_ms": 2000},
                {"text": "キラ", "start_ms": 2200, "end_ms": 3000},
            ],
        ),
        make_segment(
            "seg_0002",
            4000,
            6000,
            "ありがとう",
            kind="singing",
            speaker_ids=["spk_0"],
            words=[{"text": "arigatou", "start_ms": 4000, "end_ms": 6000}],
        ),
        make_segment(
            "seg_0003",
            7000,
            9000,
            "MC 说话中",
            kind="speech",
            speaker_ids=["spk_0"],
            translations={"zh-CN": "主持发言"},
        ),
    ]
    ir = make_ir(segments=segs)
    plan = FxPlan(
        font="TestFont",
        glow_fx=True,
        glow_blur=7.5,
        fade_in_ms=150,
        fade_out_ms=200,
        karaoke=True,
        mc_outline_color="#144672",
    )
    out = render_ass(ir, plan)
    lines = out["ass_text"].splitlines()

    fx1 = next(ln for ln in lines if "seg_0001#fx" in ln)
    assert "\\1a&HFF&" in fx1
    assert "\\3a&H50&" in fx1
    assert "\\blur7.5" in fx1
    assert "\\N" in fx1
    assert "\\fad(150,200)" in fx1
    assert fx1.upper().count("\\3C&H") >= 2  # per-grapheme gradient glow

    orig1 = next(ln for ln in lines if "seg_0001#orig" in ln)
    assert "\\fad(150,200)" in orig1
    assert "\\2c&HFFFFFF&" in orig1
    assert "{\\kf50}キ" in orig1
    assert "{\\kf50}ラ\\N" in orig1
    assert "{\\kf20} " in orig1
    assert "{\\kf40}キ" in orig1
    assert "{\\kf40}ラ" in orig1

    # romanized words on CJK lyric -> proportional fallback (still emits \kf across all 5 graphemes)
    orig2 = next(ln for ln in lines if "seg_0002#orig" in ln)
    assert orig2.count("\\kf") == 5

    # speech/MC skips karaoke and uses mc_outline_color on both orig and tr
    orig3 = next(ln for ln in lines if "seg_0003#orig" in ln)
    tr3 = next(ln for ln in lines if "seg_0003#tr:zh-CN" in ln)
    assert "\\kf" not in orig3
    assert f"\\3c&H{ass_bgr('#144672')}&".upper() in orig3.upper()
    assert f"\\3c&H{ass_bgr('#144672')}&".upper() in tr3.upper()

    # editable export strips fx, fade, and karaoke tags
    editable = render_ass(ir, plan, editable=True)["ass_text"]
    assert "#fx" not in editable
    assert "\\fad(" not in editable
    assert "\\kf" not in editable


def test_stage_subtitle_files_writes_utf8_bom(tmp_path):
    from subhue.media.burner import stage_subtitle_files

    staged = stage_subtitle_files(tmp_path / "stage", "[Script Info]\nTitle: 字幕テスト\n")
    raw = staged["sub"].read_bytes()
    assert raw.startswith(b"\xef\xbb\xbf")


def test_amber_concert_preset_spacing_blur_solid_tr_and_pre_color():
    from pathlib import Path

    preset_path = Path(__file__).resolve().parents[2] / "skill" / "templates" / "styles" / "live_concert_amber.json"
    plan = FxPlan.model_validate_json(preset_path.read_text(encoding="utf-8"))
    seg = make_segment(
        "seg_0001",
        0,
        2000,
        "まんまるスマイル♪",
        kind="singing",
        speaker_ids=["spk_0"],
        color_spans=[{"start_grapheme": 0, "end_grapheme": 9, "colors": ["#FFEE22"]}],
        translations={"zh-CN": "那形成圆圆弧线的笑容♪"},
    )
    out = render_ass(make_ir(segments=[seg]), plan)
    text = out["ass_text"]
    assert "Style: Orig,M PLUS Rounded 1c,46," in text
    assert ",1.2,0,1,3.2,1.2,2," in text
    assert "Style: Trans,WenYuan Rounded SC,52," in text
    assert ",1.5,0,1,3.4,1.2,2," in text
    assert "Style: Glow,M PLUS Rounded 1c,46," in text
    assert ",7.5,0.0,2," in text
    orig_line = next(ln for ln in text.splitlines() if "seg_0001#orig" in ln)
    tr_line = next(ln for ln in text.splitlines() if "seg_0001#tr:zh-CN" in ln)
    assert "seg_0001#fx" not in text
    assert "\\blur0.8" in orig_line
    assert "\\2c&HFFFFFF&" in orig_line
    assert "\\blur0.8" in tr_line
    assert "\\c&HFFFFFF&" in tr_line
    assert "\\3c&H183666&" in tr_line


def test_check_plan_fonts_separates_orig_and_translation_fonts(tmp_path, monkeypatch):
    from subhue.cli import io_cmd

    calls: list[tuple[list[str], str]] = []

    def fake_check(families, text, _dirs):
        calls.append((list(families), text))
        if families == ["FontJP"] and "简" in text:
            return {"ok": False, "resolved": {}, "missing_fonts": [], "missing_glyphs": ["简"]}
        return {"ok": True, "resolved": {families[0]: {"path": "x.otf"}}, "missing_fonts": [], "missing_glyphs": []}

    monkeypatch.setattr("subhue.export.fonts.check_fonts", fake_check)
    ir = make_ir(segments=[make_segment("seg_0001", 0, 1000, "かな", translations={"zh-CN": "简体"})])
    plan = FxPlan(font="FontJP", translation_font="FontCN", display_mode="bilingual")
    res = io_cmd._check_plan_fonts(ir, plan, ["FontJP", "FontCN"], [tmp_path])
    assert res["ok"] is True
    assert res["missing_glyphs"] == []
    assert calls == [(["FontJP"], "かな"), (["FontCN"], "简体")]


def test_karaoke_rejects_collapsed_or_gapped_word_timings():
    import re

    # Regression for live seg_0015: 0ms collapsed 'つ' + 2669ms gap before 'に' stalled \kf on 'に' for 278cs
    seg = make_segment(
        "seg_0015",
        31100,
        34700,
        "世界はひとつになる",
        kind="singing",
        words=[
            {"text": "世界", "start_ms": 31100, "end_ms": 31224},
            {"text": "は", "start_ms": 31224, "end_ms": 31721},
            {"text": "ひと", "start_ms": 31721, "end_ms": 31845},
            {"text": "つ", "start_ms": 31845, "end_ms": 31845},
            {"text": "に", "start_ms": 34514, "end_ms": 34638},
            {"text": "なる", "start_ms": 34638, "end_ms": 34700},
        ],
    )
    out = render_ass(make_ir(segments=[seg]), FxPlan(font="TestFont", karaoke=True, glow_fx=False))
    orig = next(ln for ln in out["ass_text"].splitlines() if "seg_0015#orig" in ln)
    kfs = [int(v) for v in re.findall(r"\\kf(\d+)", orig)]
    assert len(kfs) == 9
    assert sum(kfs) == 360
    assert max(kfs) <= 45  # smooth proportional fallback instead of 278cs stall on に


def test_concert_stage_fx_title_card_calls_and_segment_roles():
    segs = [
        make_segment("seg_0001", 1000, 3000, "通常歌词", kind="singing", translations={"zh-CN": "普通歌词"}),
        make_segment("seg_0002", 3000, 5000, "副歌合唱", kind="singing", translations={"zh-CN": "副歌"}),
        make_segment("seg_0003", 5000, 7000, "フェスティバルだ！", kind="singing", translations={"zh-CN": "嘉年华！"}),
        make_segment("seg_0004", 7000, 8500, "★ せーのっ！ ★", kind="singing"),
        make_segment("seg_0005", 9000, 11000, "大家晚上好", kind="singing", translations={"zh-CN": "晚上好"}),
    ]
    ir = make_ir(segments=segs)
    plan = FxPlan(
        font="FontJP",
        translation_font="FontCN",
        accent_font="FontAccent",
        glow_fx=True,
        karaoke=True,
        mc_outline_color="#144068",
        chorus_outline_color="#884814",
        title_card={"start_ms": 500, "end_ms": 4000, "title": "えがおのオーケストラっ！", "subtitle": "LIVE"},
        calls=[{"start_ms": 200, "end_ms": 1200, "text": "★ いくよっ！ ★"}],
        segment_roles={
            "seg_0001": "lyric",
            "seg_0002": "chorus",
            "seg_0003": "hook",
            "seg_0004": "call",
            "seg_0005": "mc",
        },
    )
    families: list[str] = []
    out = render_ass(ir, plan, font_families_out=families)
    text = out["ass_text"]
    lines = text.splitlines()
    assert families == ["FontJP", "FontCN", "FontAccent"]
    assert "Style: Chorus,FontJP," in text
    assert "Style: Hook,FontAccent," in text
    assert "Style: Call,FontAccent," in text
    assert "Style: CardTitle,FontAccent," in text
    assert "Style: CardVector,Arial," in text
    assert text.count("title_card#fx") == 4
    assert "call_1#fx" in text
    # lyric stays clean (no glow even with global glow_fx=True)
    assert not any("seg_0001#fx" in ln for ln in lines)
    assert any("seg_0001#orig" in ln and "\\kf" in ln for ln in lines)
    # chorus gets selective soft glow + \kf
    assert any("seg_0002#fx" in ln and "\\blur6" in ln for ln in lines)
    assert any("seg_0002#orig" in ln and "\\kf" in ln for ln in lines)
    # hook gets bounce pop, glow, twin vector stars, and no \kf
    hook_orig = next(ln for ln in lines if "seg_0003#orig" in ln)
    assert "\\fscx108\\fscy108" in hook_orig
    assert "\\kf" not in hook_orig
    hook_fx = [ln for ln in lines if "seg_0003#fx" in ln]
    assert len(hook_fx) == 3  # 1 glow + 2 flanking stars
    assert sum("\\p1" in ln for ln in hook_fx) == 2
    # call segment renders as top-center badge only
    assert not any("seg_0004#orig" in ln for ln in lines)
    assert any("seg_0004#fx" in ln and "Call" in ln and "\\fscx114\\fscy114" in ln for ln in lines)
    # mc role uses mc_outline_color and skips \kf and glow
    mc_orig = next(ln for ln in lines if "seg_0005#orig" in ln)
    assert "\\kf" not in mc_orig
    assert f"\\3c&H{ass_bgr('#144068')}&".upper() in mc_orig.upper()
    assert not any("seg_0005#fx" in ln for ln in lines)

    # editable mode strips all derived FX (title card, calls, hook stars, glows)
    ed = render_ass(ir, plan, editable=True)["ass_text"]
    assert "#fx" not in ed
    assert "title_card" not in ed
    assert "call_1" not in ed
    assert "\\p1" not in ed


def test_check_plan_fonts_routes_accent_font_separately(tmp_path, monkeypatch):
    from subhue.cli import io_cmd

    seen: list[tuple[list[str], str]] = []

    def fake_check(families, text, _dirs):
        seen.append((list(families), text))
        return {"ok": True, "resolved": {}, "missing_fonts": [], "missing_glyphs": []}

    monkeypatch.setattr("subhue.export.fonts.check_fonts", fake_check)
    ir = make_ir(
        segments=[
            make_segment("seg_0001", 0, 1000, "通常", translations={"zh-CN": "译文"}),
            make_segment("seg_0002", 1000, 2000, "フック！", translations={"zh-CN": "高潮"}),
        ]
    )
    plan = FxPlan(
        font="FontJP",
        translation_font="FontCN",
        accent_font="FontAccent",
        title_card={"start_ms": 0, "end_ms": 1000, "title": "タイトル", "subtitle": "SUB"},
        calls=[{"start_ms": 100, "end_ms": 500, "text": "★"}],
        segment_roles={"seg_0002": "hook"},
    )
    res = io_cmd._check_plan_fonts(ir, plan, ["FontJP", "FontCN", "FontAccent"], [tmp_path])
    assert res["ok"] is True
    assert seen == [
        (["FontJP"], "SUB通常"),
        (["FontCN"], "译文高潮"),
        (["FontAccent"], "タイトル★フック！"),
    ]


def test_per_segment_orig_margin_does_not_inflate_from_other_two_line_translations():
    # Regression for live2_starry: a single 2-line MC translation previously pushed ALL 1-line lyrics up by 1 extra line height
    segs = [
        make_segment("seg_0001", 0, 2000, "単行歌詞", translations={"zh-CN": "单行译文"}),
        make_segment(
            "seg_0002",
            3000,
            6000,
            "長い主持发言",
            kind="speech",
            translations={"zh-CN": "第一行主持译文第二行"},
            layout={"orig_breaks": [], "tr_breaks": {"zh-CN": [7]}},
        ),
    ]
    plan = FxPlan(
        font="TestFont",
        safe_zones={"top": 36, "bottom": 32, "left": 40, "right": 40},
        orig_style={"font_size": 46, "margin_v": 62},
        translation_style={"font_size": 52, "margin_v": 0, "gap": 0},
        collision_avoidance=True,
    )
    out = render_ass(make_ir(segments=segs), plan)
    lines = out["ass_text"].splitlines()
    m1 = int(next(ln for ln in lines if "seg_0001#orig" in ln).split(",")[7])
    m2 = int(next(ln for ln in lines if "seg_0002#orig" in ln).split(",")[7])
    assert m1 == 32 + int(52 * 1.25)  # 97px (1-line translation)
    assert m2 == 32 + 2 * int(52 * 1.25)  # 162px (2-line translation)


def test_seekladoom_kfx_swap_pop_char_fade_wipe_sparkles_and_split_tone():
    from pathlib import Path

    from subhue.export.ass_fx import vector_shape

    # Vector shapes render valid libass drawing commands centered near (0, 0).
    for shape in ("star5", "sparkle4", "diamond", "note8", "snowflake"):
        cmd = vector_shape(shape, 28)
        assert cmd.startswith("{\\p1}m ")
        assert cmd.endswith("{\\p0}")

    segs = [
        make_segment(
            "seg_0001",
            1000,
            3000,
            "輝き",
            kind="singing",
            speaker_ids=["spk_0"],
            color_spans=[{"start_grapheme": 0, "end_grapheme": 2, "colors": ["#FF3366", "#3399FF"]}],
            words=[{"text": "輝", "start_ms": 1000, "end_ms": 2000}, {"text": "き", "start_ms": 2000, "end_ms": 3000}],
        ),
        make_segment(
            "seg_0002",
            3200,
            5200,
            "響け！",
            kind="singing",
            speaker_ids=["spk_1"],
            color_spans=[{"start_grapheme": 0, "end_grapheme": 3, "colors": ["#FFAA00"]}],
        ),
        make_segment("seg_0003", 5400, 7000, "白文字", kind="singing", speaker_ids=[]),
    ]
    ir = make_ir(segments=segs)

    # 1. Color-swap karaoke (Bandori S3 OP1 / Little Busters! pattern) + sparkle particles + split-tone hook
    swap_plan = FxPlan(
        font="TestFont",
        karaoke=True,
        karaoke_style="swap",
        karaoke_pre_color="#FFFFFF",
        char_stagger_ms=30,
        orig_style={"outline_color": "#203B8E"},
        sparkle_fx=True,
        sparkle_shape="sparkle4",
        hook_shape="note8",
        hook_split_tone=True,
        segment_roles={"seg_0001": "chorus", "seg_0002": "hook", "seg_0003": "lyric"},
    )
    out_swap = render_ass(ir, swap_plan)
    text_swap = out_swap["ass_text"]
    lines_swap = text_swap.splitlines()
    # swap emits 3-phase #fx lines with \t color-swap and suppresses static #orig for sung lines
    assert not any("seg_0001#orig" in ln for ln in lines_swap)
    seg1_swaps = [ln for ln in lines_swap if "seg_0001#fx" in ln and "\\t(0," in ln and "\\3c&H" in ln]
    assert len(seg1_swaps) == 2
    expected_g0 = ass_bgr(gradient_color(["#FF3366", "#3399FF"], 0.25))
    assert f"\\1c&H{expected_g0}&\\3c&HFFFFFF&" in seg1_swaps[0]
    # uncolored white text swaps against outline_color instead of white-on-white
    seg3_swap = next(ln for ln in lines_swap if "seg_0003#fx" in ln and "\\t(0," in ln and "\\3c&H" in ln)
    assert f"\\1c&H{ass_bgr('#203B8E')}&".upper() in seg3_swap.upper()
    # hook gets note8 flanking shapes + split-tone midline \clip + sparkles
    hook_lines = [ln for ln in lines_swap if "seg_0002#fx" in ln]
    assert any("\\clip(0," in ln and "\\1c&H" in ln for ln in hook_lines)
    assert any("\\p1" in ln and " b " in ln for ln in hook_lines)  # note8 uses cubic Bezier
    assert any("\\move(" in ln and "\\1a&H90&" in ln for ln in lines_swap)  # glitter sparkles
    # deterministic across calls
    assert render_ass(ir, swap_plan)["ass_text"] == text_swap
    # editable export strips ALL derived FX cleanly
    ed = render_ass(ir, swap_plan, editable=True)["ass_text"]
    assert "#fx" not in ed
    assert "\\p1" not in ed
    assert "\\clip(" not in ed
    assert "seg_0001#orig" in ed

    # 2. Pop highlight karaoke (wav.ass pattern)
    pop_plan = FxPlan(font="TestFont", karaoke=True, karaoke_style="pop", glow_fx=False)
    pop_text = render_ass(ir, pop_plan)["ass_text"]
    assert "\\fscx124\\fscy124" in pop_text

    # 3. Staggered per-character fade transition (non-karaoke)
    fade_plan = FxPlan(font="TestFont", karaoke=False, char_transition="fade", char_stagger_ms=30, glow_fx=False)
    fade_lines = render_ass(ir, fade_plan)["ass_text"].splitlines()
    assert not any("seg_0001#orig" in ln for ln in fade_lines)
    seg1_fades = [ln for ln in fade_lines if "seg_0001#fx" in ln and "\\fad(" in ln]
    assert len(seg1_fades) == 2

    # 4. Animated horizontal \clip wipe transition
    wipe_plan = FxPlan(font="TestFont", karaoke=True, karaoke_style="kf", char_transition="wipe", glow_fx=False)
    wipe_lines = render_ass(ir, wipe_plan)["ass_text"].splitlines()
    seg1_wipe = next(ln for ln in wipe_lines if "seg_0001#orig" in ln)
    assert "\\clip(" in seg1_wipe and "\\t(0," in seg1_wipe

    # 5. Built-in live_concert_kfx preset validates and renders cleanly
    preset_path = Path(__file__).resolve().parents[2] / "skill" / "templates" / "styles" / "live_concert_kfx.json"
    kfx_plan = FxPlan.model_validate_json(preset_path.read_text(encoding="utf-8"))
    kfx_out = render_ass(ir, kfx_plan)["ass_text"]
    assert "\\t(0," in kfx_out and "\\3c&H" in kfx_out


def test_geometry_inspired_continuity_gradient_align_focus_and_stratified_sparkles():
    import re

    from subhue.export.ass_fx import compute_continuity_map, render_focus_blur_tag, vector_shape

    # 1. Continuous-segment fade suppression (gap <= 80ms)
    s1 = make_segment("seg_0001", 1000, 3000, "第一句", kind="singing")
    s2 = make_segment("seg_0002", 3040, 5000, "紧接句", kind="singing")
    s3 = make_segment("seg_0003", 5500, 7500, "隔开句", kind="singing")
    cmap = compute_continuity_map([s1, s2, s3], gap_ms=80)
    assert cmap["seg_0001"] == (False, True)
    assert cmap["seg_0002"] == (True, False)
    assert cmap["seg_0003"] == (False, False)

    ir_cont = make_ir(segments=[s1, s2, s3])
    cont_plan = FxPlan(
        font="TestFont",
        fade_in_ms=200,
        fade_out_ms=200,
        glow_fx=False,
        suppress_continuous_fade=True,
        continuous_gap_ms=80,
    )
    lines = render_ass(ir_cont, cont_plan)["ass_text"].splitlines()
    l1 = next(ln for ln in lines if "seg_0001#orig" in ln)
    l2 = next(ln for ln in lines if "seg_0002#orig" in ln)
    l3 = next(ln for ln in lines if "seg_0003#orig" in ln)
    assert "\\fad(200,0)" in l1
    assert "\\fad(0,200)" in l2
    assert "\\fad(200,200)" in l3

    # 2. Bilingual gradient width alignment: shorter line samples centered sub-range
    long_orig = make_segment(
        "seg_0001",
        0,
        3000,
        "あいうえおかきくけこ",
        speaker_ids=["spk_0", "spk_1"],
        translations={"zh-CN": "短译"},
    )
    ir_bi = make_ir(segments=[long_orig])
    a2 = render_ass(
        ir_bi,
        FxPlan(
            font="TestFont",
            bilingual_gradient_align=True,
            glow_fx=False,
            translation_style={"color_mode": "mirror"},
        ),
    )["ass_text"]
    u2 = render_ass(
        ir_bi,
        FxPlan(
            font="TestFont",
            bilingual_gradient_align=False,
            glow_fx=False,
            translation_style={"color_mode": "mirror"},
        ),
    )["ass_text"]
    tr_a2 = next(ln for ln in a2.splitlines() if "#tr:zh-CN" in ln)
    tr_u2 = next(ln for ln in u2.splitlines() if "#tr:zh-CN" in ln)
    assert tr_a2 != tr_u2

    # 3. Focus bokeh blur transition (single-line, respects continuity)
    f_tag = render_focus_blur_tag(2000, base_blur=0.5, fade_in_ms=300, fade_out_ms=300, peak_blur=24.0)
    assert f_tag == "{\\blur24\\t(0,300,\\blur0.5)\\t(1700,2000,\\blur24)}"
    focus_plan = FxPlan(
        font="TestFont",
        char_transition="focus",
        text_blur=0.5,
        focus_blur_max=20.0,
        fade_in_ms=250,
        fade_out_ms=250,
        glow_fx=False,
    )
    flines = render_ass(ir_cont, focus_plan)["ass_text"].splitlines()
    assert any("seg_0001#orig" in ln and "\\blur20\\t(0,250,\\blur0.5)" in ln for ln in flines)
    # seg_0002 has suppressed fade-in so it starts crisp at \blur0.5
    assert any("seg_0002#orig" in ln and "\\blur0.5\\t(" in ln for ln in flines)

    # 4. Bezier 4-point star + stratified sparkles
    b4 = vector_shape("bezier_star4", 24)
    assert b4.startswith("{\\p1}m ") and " b " in b4 and b4.endswith("{\\p0}")
    sp_plan = FxPlan(
        font="TestFont",
        sparkle_fx=True,
        sparkle_shape="bezier_star4",
        sparkle_density=4,
        glow_fx=False,
        segment_roles={"seg_0001": "chorus"},
    )
    sp_lines = [
        ln
        for ln in render_ass(make_ir(segments=[long_orig]), sp_plan)["ass_text"].splitlines()
        if "\\move(" in ln and "seg_0001#fx" in ln
    ]
    assert len(sp_lines) >= 4
    xs = sorted(int(m.group(1)) for ln in sp_lines if (m := re.search(r"\\move\((\d+),", ln)) is not None)
    # Stratified buckets guarantee particles span across a healthy horizontal range.
    assert xs[-1] - xs[0] > 120


def test_spoken_segments_suppress_global_glow_focus_and_wipe():
    speech_seg = make_segment("seg_0001", 0, 2500, "Regular dialogue.", kind="speech")
    song_seg = make_segment("seg_0002", 3000, 5500, "Singing line!", kind="singing")
    ir = make_ir(segments=[speech_seg, song_seg])

    # Even without segment_roles={"seg_0001": "mc"}, speech suppresses glow and focus/wipe transitions.
    focus_plan = FxPlan(
        font="TestFont",
        glow_fx=True,
        char_transition="focus",
        focus_blur_max=20.0,
        fade_in_ms=200,
        fade_out_ms=200,
    )
    focus_lines = render_ass(ir, focus_plan)["ass_text"].splitlines()
    assert not any("seg_0001#fx" in ln for ln in focus_lines)
    assert any("seg_0002#fx" in ln for ln in focus_lines)
    speech_focus = next(ln for ln in focus_lines if "seg_0001#orig" in ln)
    song_focus = next(ln for ln in focus_lines if "seg_0002#orig" in ln)
    assert "\\blur20" not in speech_focus
    assert "\\blur20" in song_focus

    wipe_plan = FxPlan(font="TestFont", glow_fx=False, char_transition="wipe")
    wipe_lines = render_ass(ir, wipe_plan)["ass_text"].splitlines()
    speech_wipe = next(ln for ln in wipe_lines if "seg_0001#orig" in ln)
    song_wipe = next(ln for ln in wipe_lines if "seg_0002#orig" in ln)
    assert "\\clip(" not in speech_wipe
    assert "\\clip(" in song_wipe


def test_overlapping_calls_stack_into_distinct_vertical_lanes():
    call_seg = make_segment("seg_0001", 1000, 2500, "Hey!", kind="singing")
    ir = make_ir(segments=[call_seg])
    plan = FxPlan(
        font="TestFont",
        glow_fx=False,
        segment_roles={"seg_0001": "call"},
        calls=[
            {"start_ms": 900, "end_ms": 2200, "text": "Fuwa!"},
            {"start_ms": 1100, "end_ms": 2400, "text": "Oh!"},
            {"start_ms": 3000, "end_ms": 4000, "text": "Later!"},
        ],
    )
    lines = [ln for ln in render_ass(ir, plan)["ass_text"].splitlines() if ",Call," in ln]
    assert len(lines) == 4
    margins = {ln.split(",", 9)[0] + ":" + ln.split(",", 9)[8]: int(ln.split(",", 9)[7]) for ln in lines}
    # Three overlapping calls must occupy three distinct vertical MarginV lanes.
    overlap_vals = {
        margins["Dialogue: 3:call_1#fx"],
        margins["Dialogue: 3:call_2#fx"],
        margins["Dialogue: 3:seg_0001#fx"],
    }
    assert len(overlap_vals) == 3
    # Non-overlapping later call reuses lane 0.
    assert margins["Dialogue: 3:call_3#fx"] == min(overlap_vals)


def test_bilingual_call_translation_and_top_harmony_avoidance():
    import re

    call_seg = make_segment(
        "seg_0001",
        1000,
        2500,
        "Hey!",
        kind="singing",
        translations={"zh-CN": "嗨！"},
    )
    top_overlap = make_segment("seg_0002", 1200, 2200, "Harmony A", kind="singing", track=1)
    top_later = make_segment("seg_0003", 4000, 5000, "Harmony B", kind="singing", track=1)
    ir = make_ir(segments=[call_seg, top_overlap, top_later])

    plan_bi = FxPlan(
        font="TestFont",
        display_mode="bilingual",
        glow_fx=False,
        segment_roles={"seg_0001": "call"},
        calls=[{"start_ms": 900, "end_ms": 2400, "text": "Fuwa!"}],
        safe_zones={"top": 40, "bottom": 40, "left": 40, "right": 40},
        orig_style={"top_margin_v": 40, "font_size": 46},
    )
    out_bi = render_ass(ir, plan_bi)
    assert out_bi["stats"]["translation_lines"] == 1
    lines = out_bi["ass_text"].splitlines()
    call_orig = next(ln for ln in lines if "seg_0001#fx" in ln)
    call_tr = next(ln for ln in lines if "seg_0001#tr:zh-CN" in ln)
    top_a = next(ln for ln in lines if "seg_0002#orig" in ln)
    top_b = next(ln for ln in lines if "seg_0003#orig" in ln)
    assert "嗨！" in call_tr
    call_orig_y = int(call_orig.split(",", 9)[7])
    call_tr_y = int(call_tr.split(",", 9)[7])
    assert call_tr_y > call_orig_y
    m_a = re.search(r"\\pos\(\d+,(\d+)\)", top_a)
    m_b = re.search(r"\\pos\(\d+,(\d+)\)", top_b)
    assert m_a is not None and m_b is not None
    top_a_y = int(m_a.group(1))
    top_b_y = int(m_b.group(1))
    # Overlapping top-track harmony shifts cleanly below the bilingual call + translation.
    assert top_a_y > call_tr_y
    # Non-overlapping harmony stays at normal top margin (40 + 40 = 80).
    assert top_b_y == 80

    # translated_only renders the translation inside the Call badge itself.
    plan_tr = plan_bi.model_copy(update={"display_mode": "translated_only"})
    tr_lines = render_ass(ir, plan_tr)["ass_text"].splitlines()
    assert not any("seg_0001#fx" in ln for ln in tr_lines)
    tr_badge = next(ln for ln in tr_lines if "seg_0001#tr:zh-CN" in ln)
    assert "嗨！" in tr_badge


def test_bilingual_tr_top_and_render_time_punctuation_cleanup():
    seg = make_segment(
        "seg_0001",
        0,
        3000,
        "and refuses to make things easy,",
        kind="speech",
        translations={"zh-CN": "为什么一款不断让我们阵亡、"},
    )
    seg2 = make_segment(
        "seg_0002",
        3200,
        6000,
        "Have you ever asked yourself, why?",
        kind="speech",
        translations={"zh-CN": "你是否曾问过自己，魂系游戏为何如此让人上瘾？"},
    )
    ir = make_ir(segments=[seg, seg2])

    plan = FxPlan(
        font="TestFont",
        display_mode="bilingual",
        bilingual_order="tr_top",
        strip_trailing_punct=True,
        replace_inner_cjk_punct=True,
        glow_fx=False,
        safe_zones={"top": 48, "bottom": 48, "left": 80, "right": 80},
        orig_style={"margin_v": 6, "font_size": 38},
        translation_style={"margin_v": 0, "font_size": 54, "gap": 8, "color_mode": "solid"},
    )
    lines = render_ass(ir, plan)["ass_text"].splitlines()
    s1_orig = next(ln for ln in lines if "seg_0001#orig" in ln)
    s1_tr = next(ln for ln in lines if "seg_0001#tr:zh-CN" in ln)
    s2_orig = next(ln for ln in lines if "seg_0002#orig" in ln)
    s2_tr = next(ln for ln in lines if "seg_0002#tr:zh-CN" in ln)

    # tr_top places Chinese translation higher (smaller MarginV/larger wait -> larger MarginV from bottom!).
    assert int(s1_tr.split(",", 9)[7]) > int(s1_orig.split(",", 9)[7])
    # Trailing punctuation stripped on both, keeping English inner comma and CJK question mark.
    assert s1_orig.endswith("and refuses to make things easy")
    assert s1_tr.endswith("为什么一款不断让我们阵亡")
    assert s2_orig.endswith("Have you ever asked yourself, why?")
    assert s2_tr.endswith("你是否曾问过自己 魂系游戏为何如此让人上瘾？")

    # editable export preserves original IR punctuation verbatim.
    ed_lines = render_ass(ir, plan, editable=True)["ass_text"].splitlines()
    ed_s1_orig = next(ln for ln in ed_lines if "seg_0001#orig" in ln)
    ed_s1_tr = next(ln for ln in ed_lines if "seg_0001#tr:zh-CN" in ln)
    assert ed_s1_orig.endswith("and refuses to make things easy,")
    assert ed_s1_tr.endswith("为什么一款不断让我们阵亡、")


def test_anime_split_singing_layout_and_collision_avoidance():
    import re
    from pathlib import Path

    talk = make_segment("seg_0001", 0, 2000, "おはよう！", kind="speech", translations={"zh-CN": "早上好！"})
    song = make_segment("seg_0002", 2500, 5000, "輝く空へ", kind="singing", translations={"zh-CN": "飞向闪耀的天空"})
    song_overlap = make_segment(
        "seg_0003", 5500, 8000, "夢の続き", kind="singing", translations={"zh-CN": "梦想的延续"}
    )
    talk_overlap = make_segment("seg_0004", 5800, 7600, "第26話！", kind="speech", translations={"zh-CN": "第26话！"})
    ir = make_ir(segments=[talk, song, song_overlap, talk_overlap])

    preset_path = Path(__file__).resolve().parents[2] / "skill" / "templates" / "styles" / "anime.json"
    preset_data = __import__("json").loads(preset_path.read_text(encoding="utf-8"))
    preset_data["calls"] = [{"start_ms": 5600, "end_ms": 7500, "text": "Hai!"}]
    plan = FxPlan.model_validate(preset_data)
    lines = render_ass(ir, plan)["ass_text"].splitlines()

    # 1. Speech sits bottom-stacked with Chinese translation above original (tr_top).
    t1_orig = next(ln for ln in lines if "seg_0001#orig" in ln)
    t1_tr = next(ln for ln in lines if "seg_0001#tr:zh-CN" in ln)
    assert "\\an2" in t1_orig and "\\an2" in t1_tr
    assert int(t1_tr.split(",", 9)[7]) > int(t1_orig.split(",", 9)[7])

    # 2. Singing (no overlap) splits: original at TOP (\an8), translation at BOTTOM (\an2).
    s2_orig = next(ln for ln in lines if "seg_0002#orig" in ln)
    s2_tr = next(ln for ln in lines if "seg_0002#tr:zh-CN" in ln)
    assert "\\an8" in s2_orig and "\\an2" in s2_tr

    # 3. Singing overlapping both a top CALL and bottom dialogue avoids both.
    call_ln = next(ln for ln in lines if "call_1#fx" in ln)
    s3_orig = next(ln for ln in lines if "seg_0003#orig" in ln)
    s3_tr = next(ln for ln in lines if "seg_0003#tr:zh-CN" in ln)
    t4_tr = next(ln for ln in lines if "seg_0004#tr:zh-CN" in ln)
    call_y = int(call_ln.split(",", 9)[7])
    m_s3 = re.search(r"\\pos\(\d+,(\d+)\)", s3_orig)
    assert m_s3 is not None
    s3_orig_y = int(m_s3.group(1))
    assert s3_orig_y > call_y
    assert int(s3_tr.split(",", 9)[7]) > int(t4_tr.split(",", 9)[7])

    # 4. editable export keeps round-trip safe bottom layout.
    ed_lines = render_ass(ir, plan, editable=True)["ass_text"].splitlines()
    ed_s2_orig = next(ln for ln in ed_lines if "seg_0002#orig" in ln)
    assert "\\an2" in ed_s2_orig


def test_lyric_color_and_outline_only_apply_to_unmarked_singing_lines():
    from subhue.schema.ir import ColorSpan

    talk = make_segment("seg_0001", 0, 2000, "Talk line", kind="speech", speaker_ids=[], translations={"zh-CN": "对话"})
    unmarked_song = make_segment(
        "seg_0002", 2500, 4500, "Unmarked lyric", kind="singing", speaker_ids=[], translations={"zh-CN": "未标色歌词"}
    )
    marked_song = make_segment(
        "seg_0003",
        5000,
        7000,
        "Colored",
        kind="singing",
        speaker_ids=[],
        color_spans=[ColorSpan(start_grapheme=0, end_grapheme=7, colors=["#FF3377"])],
        translations={"zh-CN": "标色歌词"},
    )
    ir = make_ir(segments=[talk, unmarked_song, marked_song])
    plan = FxPlan(
        font="TestFont",
        glow_fx=False,
        lyric_color="#E6FCFD",
        lyric_outline_color="#5CBCE4",
        lyric_font_size=52,
        lyric_outline_width=3.4,
        lyric_shadow=0.0,
        mc_outline_color="#101218",
        translation_style={"color_mode": "solid", "fallback_color": "#FFFFFF", "outline_color": "#101218"},
    )
    lines = render_ass(ir, plan)["ass_text"].splitlines()
    l_talk = next(ln for ln in lines if "seg_0001#orig" in ln)
    l_talk_tr = next(ln for ln in lines if "seg_0001#tr:zh-CN" in ln)
    l_unmarked = next(ln for ln in lines if "seg_0002#orig" in ln)
    l_unmarked_tr = next(ln for ln in lines if "seg_0002#tr:zh-CN" in ln)
    l_marked = next(ln for ln in lines if "seg_0003#orig" in ln)
    l_marked_tr = next(ln for ln in lines if "seg_0003#tr:zh-CN" in ln)

    # Talk stays pure white with mc_outline_color and untouched size/shadow.
    assert "\\c&HFFFFFF&" in l_talk
    assert "\\3c&H181210&" in l_talk
    assert "\\fs52" not in l_talk
    assert "\\c&HFFFFFF&" in l_talk_tr
    assert "\\3c&H181210&" in l_talk_tr
    # Unmarked singing orig + tr use Staff-table lyric theme (#E6FCFD -> FDFCE6, #5CBCE4 -> E4BC5C).
    assert "\\c&HFDFCE6&" in l_unmarked
    assert "\\3c&HE4BC5C&" in l_unmarked
    assert "\\fs52\\bord3.4\\shad0" in l_unmarked
    assert "\\c&HFDFCE6&" in l_unmarked_tr
    assert "\\3c&HE4BC5C&" in l_unmarked_tr
    assert "\\bord3.4\\shad0" in l_unmarked_tr
    # Marked singing preserves explicit [color=#FF3377] (-> 7733FF) on orig, while tr uses Staff-table palette.
    assert "\\c&H7733FF&" in l_marked
    assert "\\3c&HE4BC5C&" in l_marked
    assert "\\c&HFDFCE6&" in l_marked_tr
    assert "\\3c&HE4BC5C&" in l_marked_tr


def test_colored_outline_mode_tint_and_match():
    from subhue.export.color_math import ass_bgr, tint_outline
    from subhue.schema.ir import ColorSpan

    seg = make_segment(
        "seg_0001",
        0,
        2500,
        "AB",
        kind="singing",
        speaker_ids=[],
        color_spans=[ColorSpan(start_grapheme=0, end_grapheme=1, colors=["#FF3377"])],
    )
    ir = make_ir(segments=[seg])

    # tint: marked 'A' gets Oklab darkened same-hue outline; unmarked 'B' keeps Staff-table #3CC4FC.
    tint_plan = FxPlan(
        font="TestFont",
        glow_fx=False,
        lyric_color="#F4FCFC",
        lyric_outline_color="#3CC4FC",
        colored_outline_mode="tint",
    )
    tint_line = next(ln for ln in render_ass(ir, tint_plan)["ass_text"].splitlines() if "seg_0001#orig" in ln)
    expected_tint = ass_bgr(tint_outline("#FF3377"))
    assert f"\\3c&H{expected_tint}&" in tint_line
    assert f"\\3c&H{ass_bgr('#3CC4FC')}&" in tint_line

    # match: marked 'A' outline equals fill (#FF3377 -> 7733FF); unmarked 'B' keeps #3CC4FC.
    match_plan = tint_plan.model_copy(update={"colored_outline_mode": "match"})
    match_line = next(ln for ln in render_ass(ir, match_plan)["ass_text"].splitlines() if "seg_0001#orig" in ln)
    assert f"\\3c&H{ass_bgr('#FF3377')}&" in match_line
    assert f"\\3c&H{ass_bgr('#3CC4FC')}&" in match_line


def test_style_match_english_sample_selection():
    from subhue.export.style_match import _select_samples

    assert _select_samples("en") == "Hamburgefonstiv"
    assert _select_samples("en-US") == "Hamburgefonstiv"


def test_build_extra_styles_accent_bold_and_scale_y():
    from subhue.export.ass_fx import build_extra_styles

    # Multi-weight accent font follows plan.bold.
    plan_multi = FxPlan(font="TestFont", accent_font="WenYuan Rounded SC", bold=True, calls=[])
    styles_multi, _, _ = build_extra_styles(plan_multi, {"hook", "call"}, scale_y=1.0, editable=False)
    hook_multi = next(s for s in styles_multi if s.startswith("Style: Hook,"))
    assert ",100,100," in hook_multi
    assert ",-1,0,0,0,100,100," in hook_multi

    # Single-weight display accent font defaults to Bold=0.
    plan_single = FxPlan(font="TestFont", accent_font="Smiley Sans", bold=True)
    styles_single, _, _ = build_extra_styles(plan_single, {"hook"}, scale_y=1.0, editable=False)
    hook_single = next(s for s in styles_single if s.startswith("Style: Hook,"))
    assert ",0,0,0,0,100,100," in hook_single

    # Explicit accent_bold overrides default.
    plan_override_on = FxPlan(font="TestFont", accent_font="Smiley Sans", bold=True, accent_bold=True)
    styles_on, _, _ = build_extra_styles(plan_override_on, {"hook"}, scale_y=1.0, editable=False)
    assert ",-1,0,0,0,100,100," in next(s for s in styles_on if s.startswith("Style: Hook,"))

    plan_override_off = FxPlan(font="TestFont", accent_font="WenYuan Rounded SC", bold=True, accent_bold=False)
    styles_off, _, _ = build_extra_styles(plan_override_off, {"hook"}, scale_y=1.0, editable=False)
    assert ",0,0,0,0,100,100," in next(s for s in styles_off if s.startswith("Style: Hook,"))

    # scale_y=2.0 (4K) scales outline_width, shadow, spacing, and CardVector font_size/outline_width.
    plan_card = FxPlan(
        font="TestFont",
        accent_font="WenYuan Rounded SC",
        bold=True,
        title_card={"start_ms": 0, "end_ms": 2000, "title": "Title", "subtitle": "Sub"},
    )
    styles_4k, _, _ = build_extra_styles(plan_card, {"hook", "call"}, scale_y=2.0, editable=False)
    by_name = {s.split(",")[0].removeprefix("Style: "): s.split(",") for s in styles_4k}
    assert float(by_name["Call"][13]) == 3.0  # spacing 1.5 * 2
    assert float(by_name["Call"][16]) == 8.0  # outline 4.0 * 2
    assert float(by_name["Call"][17]) == 3.0  # shadow 1.5 * 2
    assert float(by_name["CardTitle"][13]) == 3.0
    assert float(by_name["CardTitle"][16]) == 7.6  # 3.8 * 2
    assert float(by_name["CardTitle"][17]) == 3.0
    assert float(by_name["CardSub"][13]) == 2.0  # 1.0 * 2
    assert float(by_name["CardSub"][16]) == 5.0  # 2.5 * 2
    assert float(by_name["CardSub"][17]) == 2.0
    assert int(by_name["CardVector"][2]) == 80  # 40 * 2
    assert float(by_name["CardVector"][16]) == 4.0  # 2.0 * 2


def test_layout_metrics_uses_font_metrics_and_fallback(monkeypatch):
    from subhue.export.ass_renderer import _layout_metrics

    plan = FxPlan(font="TestFont")
    # Fallback without font_info uses 1.25.
    m_fb = _layout_metrics(plan, 1920, 1080, orig_lines=1, tr_lines=1)
    assert m_fb["tr_line_h"] == int(plan.translation_style.font_size * 1.25)
    assert m_fb["orig_line_h"] == int(plan.orig_style.font_size * 1.25)

    # With font_info, uses _font_libass_metrics multiplier (clamped >= 1.15).
    monkeypatch.setattr(
        "subhue.export.ass_renderer._font_libass_metrics",
        lambda path, _idx: (0.8, 1.38) if "orig" in path else (0.8, 1.0),
    )
    m_real = _layout_metrics(
        plan,
        1920,
        1080,
        orig_lines=1,
        tr_lines=1,
        orig_font_info=("orig.otf", 0),
        tr_font_info=("tr.otf", 0),
    )
    assert m_real["orig_line_h"] == int(plan.orig_style.font_size * 1.38)
    assert m_real["tr_line_h"] == int(plan.translation_style.font_size * 1.15)


def test_estimate_text_px_accepts_font_info_and_uses_pil(monkeypatch):
    import math

    from subhue.export.ass_fx import estimate_text_px

    w_heur = estimate_text_px("AB", 40, 2.0)
    assert math.isfinite(w_heur) and w_heur > 0

    class _FakeFont:
        def getlength(self, text: str) -> float:
            return len(text) * 25.0

    monkeypatch.setattr("subhue.export.ass_fx._font_libass_metrics", lambda _p, _i: (0.75, 1.0))
    monkeypatch.setattr("subhue.export.ass_fx._load_pil_font", lambda _p, _i, _s: _FakeFont())
    w_pil = estimate_text_px("AB", 40, 2.0, font_info=("fake.otf", 0))
    assert w_pil == 52.0  # 2 * 25.0 + 1 * 2.0
    assert estimate_text_px("", 40, 2.0, font_info=("fake.otf", 0)) == 0.0


def test_older_presets_explicitly_define_style_fields():
    import json
    from pathlib import Path

    styles_dir = Path(__file__).resolve().parents[2] / "skill" / "templates" / "styles"
    for name in ("portrait.json", "square.json", "live_concert_multi.json"):
        data = json.loads((styles_dir / name).read_text(encoding="utf-8"))
        for key in ("bilingual_order", "bold", "translation_bold", "text_blur"):
            assert key in data, f"{name} missing {key}"
        assert "shadow" in data.get("translation_style", {}), f"{name} missing translation_style.shadow"


def test_lyric_fonts_spacing_and_top_track_scale():
    import json
    from pathlib import Path

    from subhue.cli.common import plan_font_families

    talk = make_segment("seg_0001", 0, 2000, "おはよう", kind="speech", track=0, translations={"zh-CN": "早上好"})
    talk_top = make_segment("seg_0002", 200, 1800, "こっち！", kind="speech", track=1, translations={"zh-CN": "这边！"})
    song = make_segment("seg_0003", 2500, 5000, "夜の歌", kind="singing", track=0, translations={"zh-CN": "夜晚之歌"})
    ir = make_ir(segments=[talk, talk_top, song])

    plan = FxPlan(
        font="WenYuan Rounded SC",
        translation_font="WenYuan Rounded SC",
        display_mode="bilingual",
        bilingual_order="tr_top",
        singing_layout="split_orig_top",
        glow_fx=True,
        lyric_font="Source Han Serif JP",
        lyric_translation_font="Source Han Serif CN",
        lyric_spacing=1.5,
        lyric_translation_spacing=3.2,
        top_track_scale=0.89,
        orig_style={"font_size": 40, "spacing": 0.8},
        translation_style={"font_size": 60, "spacing": 1.5},
    )
    assert "Source Han Serif JP" in plan_font_families(plan)
    assert "Source Han Serif CN" in plan_font_families(plan)

    rendered = render_ass(ir, plan)
    assert "Source Han Serif JP" in rendered["font_families"]
    assert "Source Han Serif CN" in rendered["font_families"]
    lines = rendered["ass_text"].splitlines()

    # Primary bottom speech stays untouched.
    t1_orig = next(ln for ln in lines if "seg_0001#orig" in ln)
    t1_tr = next(ln for ln in lines if "seg_0001#tr:zh-CN" in ln)
    assert "\\fnSource Han Serif" not in t1_orig
    assert "\\fs36" not in t1_orig
    assert "\\fs53" not in t1_tr

    # Secondary top speech (track=1) scales down by 0.89 (40->36, 60->53).
    t2_orig = next(ln for ln in lines if "seg_0002#orig" in ln)
    t2_tr = next(ln for ln in lines if "seg_0002#tr:zh-CN" in ln)
    assert "\\fs36" in t2_orig
    assert "\\fs53" in t2_tr

    # Singing line (track=0 split_orig_top) switches to serif + spacing, does NOT shrink.
    s3_orig = next(ln for ln in lines if "seg_0003#orig" in ln)
    s3_fx = next(ln for ln in lines if "seg_0003#fx" in ln)
    s3_tr = next(ln for ln in lines if "seg_0003#tr:zh-CN" in ln)
    assert "\\fnSource Han Serif JP" in s3_orig and "\\fsp1.5" in s3_orig and "\\fs36" not in s3_orig
    assert "\\fnSource Han Serif JP" in s3_fx and "\\fsp1.5" in s3_fx
    assert "\\fnSource Han Serif CN" in s3_tr and "\\fsp3.2" in s3_tr and "\\fs53" not in s3_tr

    # Editable export strips lyric font overrides and top-track scaling tags.
    editable_out = render_ass(ir, plan, editable=True)
    assert "Source Han Serif JP" not in editable_out["font_families"]
    ed_lines = editable_out["ass_text"].splitlines()
    assert "\\fnSource Han Serif" not in next(ln for ln in ed_lines if "seg_0003#orig" in ln)
    assert "\\fs36" not in next(ln for ln in ed_lines if "seg_0002#orig" in ln)

    # Preset updates match group 3 lessons.
    styles_dir = Path(__file__).resolve().parents[2] / "skill" / "templates" / "styles"
    lyric = json.loads((styles_dir / "lyric_cinema.json").read_text(encoding="utf-8"))
    assert lyric["translation_bold"] is True
    assert lyric["translation_style"]["spacing"] == 3.2
    assert lyric["orig_style"]["shadow"] == 0.0
    assert lyric["translation_style"]["shadow"] == 0.0
    for name in ("anime.json", "rounded_rose.json"):
        d = json.loads((styles_dir / name).read_text(encoding="utf-8"))
        assert d["top_track_scale"] == 0.89
        assert d["singing_layout"] == "split_orig_top"


def test_lyric_style_tags_propagate_to_char_karaoke_fade_clip_and_comment_role():
    from subhue.schema.ir import ColorSpan, Word

    # 1. Char karaoke (swap) receives lyric_font / lyric_spacing / bord / shad.
    w1 = Word(text="あ", start_ms=0, end_ms=400)
    w2 = Word(text="い", start_ms=400, end_ms=800)
    song_kfx = make_segment("seg_0001", 0, 1000, "あい", kind="singing", words=[w1, w2])
    plan_swap = FxPlan(
        font="WenYuan Rounded SC",
        glow_fx=False,
        lyric_font="Source Han Serif JP",
        lyric_spacing=1.5,
        lyric_outline_width=1.8,
        lyric_shadow=0.0,
        karaoke=True,
        karaoke_style="swap",
    )
    swap_lines = [
        ln for ln in render_ass(make_ir(segments=[song_kfx]), plan_swap)["ass_text"].splitlines() if "#fx" in ln
    ]
    assert swap_lines
    assert all("\\fnSource Han Serif JP" in ln and "\\fsp1.5" in ln and "\\bord1.8" in ln for ln in swap_lines)

    # 2. Char fade receives lyric_font / lyric_spacing.
    plan_fade = FxPlan(
        font="WenYuan Rounded SC",
        glow_fx=False,
        lyric_font="Source Han Serif JP",
        lyric_spacing=2.0,
        char_transition="fade",
    )
    fade_lines = [
        ln for ln in render_ass(make_ir(segments=[song_kfx]), plan_fade)["ass_text"].splitlines() if "#fx" in ln
    ]
    assert fade_lines
    assert all("\\fnSource Han Serif JP" in ln and "\\fsp2" in ln for ln in fade_lines)

    # 3. Clip gradient mode receives lyric_font / lyric_spacing.
    song_clip = make_segment(
        "seg_0002",
        0,
        1500,
        "輝く",
        kind="singing",
        color_spans=[ColorSpan(start_grapheme=0, end_grapheme=2, colors=["#FF4488", "#44DDFF"])],
    )
    plan_clip = FxPlan(
        font="WenYuan Rounded SC",
        render_mode="clip",
        clip_steps=4,
        glow_fx=False,
        lyric_font="Source Han Serif JP",
        lyric_spacing=2.5,
    )
    clip_lines = [
        ln for ln in render_ass(make_ir(segments=[song_clip]), plan_clip)["ass_text"].splitlines() if "#orig" in ln
    ]
    assert len(clip_lines) == 4
    assert all("\\fnSource Han Serif JP" in ln and "\\fsp2.5" in ln for ln in clip_lines)

    # 4. Comment role renders top-left corner note with neutral thin black outline and smaller size.
    note = make_segment("seg_0003", 0, 2000, "注釈", kind="speech", translations={"zh-CN": "术语注释"})
    plan_cm = FxPlan(
        font="WenYuan Rounded SC",
        translation_font="WenYuan Rounded SC",
        display_mode="bilingual",
        orig_style={"font_size": 40},
        segment_roles={"seg_0003": "comment"},
    )
    cm_lines = [
        ln for ln in render_ass(make_ir(segments=[note]), plan_cm)["ass_text"].splitlines() if "seg_0003#fx" in ln
    ]
    assert len(cm_lines) == 1
    assert "\\an7" in cm_lines[0]
    assert "\\fs31" in cm_lines[0]  # round(40 * 0.78)
    assert "\\3c&H000000&" in cm_lines[0]
    assert "术语注释\\N注釈" in cm_lines[0]

    # 5. Top secondary track scales vertical spacing proportionally with top_track_scale.
    top_seg = make_segment("seg_0004", 0, 2000, "はい", kind="speech", track=1, translations={"zh-CN": "是的"})
    p_full = FxPlan(
        display_mode="bilingual",
        bilingual_order="tr_top",
        top_track_scale=1.0,
        orig_style={"font_size": 40},
        translation_style={"font_size": 60},
    )
    p_scaled = FxPlan(
        display_mode="bilingual",
        bilingual_order="tr_top",
        top_track_scale=0.89,
        orig_style={"font_size": 40},
        translation_style={"font_size": 60},
    )
    l_full = next(
        ln for ln in render_ass(make_ir(segments=[top_seg]), p_full)["ass_text"].splitlines() if "seg_0004#orig" in ln
    )
    l_scaled = next(
        ln for ln in render_ass(make_ir(segments=[top_seg]), p_scaled)["ass_text"].splitlines() if "seg_0004#orig" in ln
    )
    assert int(l_scaled.split(",", 9)[7]) < int(l_full.split(",", 9)[7])
