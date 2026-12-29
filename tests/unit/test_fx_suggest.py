from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

from subhue.cli import io_cmd
from subhue.core.workspace import Workspace
from subhue.export.fx_suggest import (
    build_fx_suggestion,
    classify_theme,
    load_style_preset,
    suggest_segment_roles,
)
from subhue.schema.fx_plan import FxPlan
from subhue.schema.ir import MediaInfo, Segment, SourceInfo, TranscriptIR


def _make_ir(
    segments: list[Segment],
    *,
    aspect: Literal["landscape", "portrait", "square"] = "landscape",
    duration_ms: int = 120000,
) -> TranscriptIR:
    return TranscriptIR(
        media=MediaInfo(
            file_name="demo.mp4",
            duration_ms=duration_ms,
            coded_width=1920 if aspect == "landscape" else 1080,
            coded_height=1080 if aspect == "landscape" else (1920 if aspect == "portrait" else 1080),
            display_width=1920 if aspect == "landscape" else 1080,
            display_height=1080 if aspect == "landscape" else (1920 if aspect == "portrait" else 1080),
            aspect_profile=aspect,
        ),
        source=SourceInfo(provider="moss", model="test", modality="audio"),
        segments=segments,
    )


def _seg(
    idx: int,
    start_ms: int,
    end_ms: int,
    text: str,
    kind: Literal["speech", "singing", "sound_event", "music"] = "singing",
) -> Segment:
    return Segment(
        id=f"seg_{idx:04d}",
        start_ms=start_ms,
        end_ms=end_ms,
        text=text,
        kind=kind,
    )


def test_classify_theme_aspect_and_non_singing():
    assert classify_theme("portrait", has_singing=True, has_multi_color=False, palette_rgb=[])["preset"] == "portrait"
    assert classify_theme("square", has_singing=True, has_multi_color=False, palette_rgb=[])["preset"] == "square"
    assert (
        classify_theme("landscape", has_singing=False, has_multi_color=False, palette_rgb=[])["preset"] == "landscape"
    )
    assert (
        classify_theme("landscape", has_singing=True, has_multi_color=False, palette_rgb=[])["preset"]
        == "live_concert_multi"
    )


def test_build_fx_suggestion_samples_frames_for_speech_only_landscape(tmp_path: Path, monkeypatch):
    from subhue.export import fx_suggest

    video = tmp_path / "talk.mp4"
    video.write_bytes(b"fake")
    ir = _make_ir([_seg(1, 0, 3000, "Hello everyone.", kind="speech")], duration_ms=10000)

    called = False

    def _fake_sample(_cfg, _path, _dur, count=6):
        nonlocal called
        called = True
        return [(220, 170, 80)] * 20

    monkeypatch.setattr(fx_suggest, "sample_video_palette", _fake_sample)
    res = build_fx_suggestion(ir, {}, video, sample_frames=True)
    assert called is True
    assert res["recommended_preset"] == "landscape"
    assert res["palette"]["sampled_pixels"] == 20
    assert res["palette"]["chromatic_pixels"] == 20


def test_classify_theme_stage_palettes():
    amber = [(230, 160, 50)] * 40 + [(20, 20, 20)] * 10
    assert (
        classify_theme("landscape", has_singing=True, has_multi_color=True, palette_rgb=amber)["preset"]
        == "live_concert_amber"
    )

    starry = [(190, 70, 175)] * 35 + [(90, 50, 180)] * 15
    assert (
        classify_theme("landscape", has_singing=True, has_multi_color=True, palette_rgb=starry)["preset"]
        == "live_concert_starry"
    )

    mixed = [(230, 160, 50)] * 25 + [(190, 70, 175)] * 25
    assert (
        classify_theme("landscape", has_singing=True, has_multi_color=True, palette_rgb=mixed)["preset"]
        == "live_concert_multi"
    )

    neutral = [(20, 20, 20)] * 30 + [(240, 240, 240)] * 20
    assert (
        classify_theme("landscape", has_singing=True, has_multi_color=False, palette_rgb=neutral)["preset"]
        == "live_concert_multi"
    )


def test_all_presets_load_and_validate():
    for name in (
        "anime",
        "landscape",
        "portrait",
        "square",
        "live_concert_multi",
        "live_concert_amber",
        "live_concert_starry",
        "live_concert_kfx",
        "rounded_soft",
        "rounded_rose",
        "lyric_cinema",
        "variety_pop",
    ):
        data, path = load_style_preset(name)
        assert path.is_file()
        parsed = FxPlan.model_validate(data)
        if name in {"anime", "landscape", "rounded_rose"}:
            assert parsed.glow_fx is False
            assert parsed.translation_style.color_mode == "solid"
        if name == "rounded_rose":
            assert parsed.orig_style.outline_color == "#C77A77"
            assert parsed.translation_style.outline_color == "#C77A77"
            assert parsed.orig_style.shadow == 0.0
            assert parsed.translation_style.shadow == 0.0
            assert parsed.text_blur == 0.0


def test_language_aware_font_selection_in_build_fx_suggestion():
    from subhue.export.fx_suggest import _detect_script_lang, recommend_font_for_lang

    assert _detect_script_lang(["ありがとうMUSiC♪ 永遠に"]) == "ja"
    assert _detect_script_lang(["你好世界，今天天气真好"]) == "zh"
    assert _detect_script_lang(["Hello world, welcome back!"]) == "en"

    assert recommend_font_for_lang("en", "sans", installed_families={"inter"}) == "Inter"
    assert recommend_font_for_lang("en", "sans", installed_families={"poppins", "inter"}) == "Poppins"
    assert recommend_font_for_lang("ja", "rounded", installed_families={"m plus rounded 1c"}) == "M PLUS Rounded 1c"
    assert recommend_font_for_lang("zh", "serif", installed_families=set()) == "Source Han Serif CN"

    # English speech switches to Poppins when installed locally, keeping zh translation on Source Han Sans CN.
    en_ir = _make_ir([_seg(1, 0, 2000, "Hello everyone welcome to this video", kind="speech")])
    en_ir.segments[0].translations["zh-CN"] = "大家好，欢迎来到本视频"
    res_en = build_fx_suggestion(
        en_ir,
        {},
        sample_frames=False,
        installed_families={"source han sans cn", "poppins"},
    )
    assert res_en["font_selection"]["orig_lang"] == "en"
    assert res_en["fx_plan"]["font"] == "Poppins"
    assert res_en["fx_plan"]["translation_font"] == "Source Han Sans CN"
    assert any("orig_lang=en" in a for a in res_en["adjustments"])

    # If only Source Han Sans CN is installed, avoid switching to missing Poppins.
    res_fallback = build_fx_suggestion(
        en_ir,
        {},
        sample_frames=False,
        installed_families={"source han sans cn"},
    )
    assert res_fallback["fx_plan"]["font"] == "Source Han Sans CN"

    # Japanese singing upgrades live_concert_multi CN -> JP when Source Han Sans JP is installed.
    ja_ir = _make_ir([_seg(1, 0, 3000, "ありがとうMUSiC♪ 永遠に", kind="singing")])
    res_ja = build_fx_suggestion(
        ja_ir,
        {},
        sample_frames=False,
        installed_families={"source han sans cn", "source han sans jp"},
    )
    assert res_ja["recommended_preset"] == "live_concert_multi"
    assert res_ja["fx_plan"]["font"] == "Source Han Sans JP"
    assert res_ja["fx_plan"]["translation_font"] == "Source Han Sans CN"

    # Explicit --preset preserves preset fonts verbatim.
    res_explicit = build_fx_suggestion(
        en_ir,
        {},
        sample_frames=False,
        preset="landscape",
        installed_families={"source han sans cn", "poppins"},
    )
    assert res_explicit["fx_plan"]["font"] == "WenYuan Rounded SC"


def test_rounded_default_profile_chains_and_screencast_sans():
    from subhue.core.config import DEFAULTS, deep_merge

    cfg = deep_merge(DEFAULTS, {})

    # Global default prefers rounded (WenYuan Rounded SC) with sans fallback.
    zh_ir = _make_ir([_seg(1, 0, 2000, "你好世界，欢迎来到节目", kind="speech")])
    res_rounded = build_fx_suggestion(
        zh_ir,
        cfg,
        sample_frames=False,
        installed_families={"wenyuan rounded sc", "source han sans cn"},
    )
    assert res_rounded["font_selection"]["category"] == "rounded"
    assert res_rounded["font_selection"]["style_source"] == "config:fonts.preferred_style"
    assert res_rounded["fx_plan"]["font"] == "WenYuan Rounded SC"

    # Without rounded font installed, falls back cleanly to Source Han Sans CN.
    res_sans_fb = build_fx_suggestion(
        zh_ir,
        cfg,
        sample_frames=False,
        installed_families={"source han sans cn"},
    )
    assert res_sans_fb["fx_plan"]["font"] == "Source Han Sans CN"

    # screencast profile overrides preferred_style -> sans.
    res_sc = build_fx_suggestion(
        zh_ir,
        cfg,
        sample_frames=False,
        profile="screencast",
        installed_families={"wenyuan rounded sc", "source han sans cn"},
    )
    assert res_sc["font_selection"]["category"] == "sans"
    assert res_sc["font_selection"]["style_source"] == "profile:screencast"
    assert res_sc["fx_plan"]["font"] == "Source Han Sans CN"

    # anime profile automatically selects anime preset.
    res_anime = build_fx_suggestion(
        zh_ir,
        cfg,
        sample_frames=False,
        profile="anime",
        installed_families={"wenyuan rounded sc", "source han sans cn"},
    )
    assert res_anime["recommended_preset"] == "anime"

    # profile.font_candidates overrides global [fonts.chains] and default chains.
    custom_cfg = deep_merge(
        cfg,
        {
            "fonts": {"chains": {"zh": ["Swei Half Moon CJK SC", "Source Han Sans CN"]}},
            "profiles": {
                "my_vlog": {
                    "extends": "podcast",
                    "font_candidates": {"zh": ["Resource Han Rounded CN", "Source Han Sans CN"]},
                }
            },
        },
    )
    res_global_chain = build_fx_suggestion(
        zh_ir,
        custom_cfg,
        sample_frames=False,
        installed_families={"swei half moon cjk sc", "resource han rounded cn", "source han sans cn"},
    )
    assert res_global_chain["fx_plan"]["font"] == "Swei Half Moon CJK SC"

    res_profile_chain = build_fx_suggestion(
        zh_ir,
        custom_cfg,
        sample_frames=False,
        profile="my_vlog",
        installed_families={"swei half moon cjk sc", "resource han rounded cn", "source han sans cn"},
    )
    assert res_profile_chain["fx_plan"]["font"] == "Resource Han Rounded CN"

    # Explicit --font-style beats profile.font_style.
    res_cli_style = build_fx_suggestion(
        zh_ir,
        cfg,
        sample_frames=False,
        profile="screencast",
        font_style="rounded",
        installed_families={"wenyuan rounded sc", "source han sans cn"},
    )
    assert res_cli_style["font_selection"]["category"] == "rounded"
    assert res_cli_style["font_selection"]["style_source"] == "cli"
    assert res_cli_style["fx_plan"]["font"] == "WenYuan Rounded SC"


def test_resolution_scaling_original_only_boost_and_multi_preset():
    # 1. live_concert_multi harmonized with amber/starry/kfx.
    multi, _ = load_style_preset("live_concert_multi")
    assert multi["orig_style"]["font_size"] == 48
    assert multi["translation_style"]["font_size"] == 50

    # 2. original_only promotes small tr_top orig style (40 -> 60, bold/spacing/outline/shadow on landscape 1080p).
    ir_1080 = _make_ir([_seg(1, 0, 2000, "Hello world", kind="speech")])
    res_orig = build_fx_suggestion(
        ir_1080,
        {},
        sample_frames=False,
        display_mode="original_only",
        installed_families={"source han sans cn"},
    )
    assert res_orig["fx_plan"]["orig_style"]["font_size"] == 60
    assert res_orig["fx_plan"]["orig_style"]["outline_width"] == 3.0
    assert res_orig["fx_plan"]["orig_style"]["spacing"] == 1.5
    assert res_orig["fx_plan"]["orig_style"]["shadow"] == 0.0
    assert res_orig["fx_plan"]["bold"] is True
    assert res_orig["fx_plan"]["safe_zones"]["bottom"] == 32
    assert any("original_only mode" in a for a in res_orig["adjustments"])

    # 3. 4K (2160p) scales landscape metrics 2.0x; 720p scales 0.67x.
    ir_4k = _make_ir([_seg(1, 0, 2000, "你好世界", kind="speech")])
    ir_4k.media.display_width = 3840
    ir_4k.media.display_height = 2160
    res_4k = build_fx_suggestion(ir_4k, {}, sample_frames=False, installed_families={"source han sans cn"})
    assert res_4k["fx_plan"]["orig_style"]["font_size"] == 80
    assert res_4k["fx_plan"]["translation_style"]["font_size"] == 120
    assert res_4k["fx_plan"]["safe_zones"]["bottom"] == 64
    assert any("3840x2160" in a and "2.00x" in a for a in res_4k["adjustments"])

    ir_720 = _make_ir([_seg(1, 0, 2000, "你好世界", kind="speech")])
    ir_720.media.display_width = 1280
    ir_720.media.display_height = 720
    res_720 = build_fx_suggestion(ir_720, {}, sample_frames=False, installed_families={"source han sans cn"})
    assert res_720["fx_plan"]["orig_style"]["font_size"] == 27
    assert res_720["fx_plan"]["translation_style"]["font_size"] == 40
    assert any("1280x720" in a and "0.67x" in a for a in res_720["adjustments"])

    # 4. 1080p stays untouched (no scaling adjustment).
    res_1080 = build_fx_suggestion(ir_1080, {}, sample_frames=False, installed_families={"source han sans cn"})
    assert not any("scaled preset metrics" in a for a in res_1080["adjustments"])


def test_suggest_segment_roles_chorus_mc_hook_and_vocalize():
    segs = [
        _seg(1, 0, 3000, "それでは聴いてください！", kind="speech"),
        _seg(2, 10000, 14000, "毎日世界中がキラキラドキドキで"),
        _seg(3, 20000, 24000, "ありがとうMUSiC♪ 永遠に(永遠に)"),
        _seg(4, 24000, 28000, "喜怒哀楽どんな瞬間も"),
        _seg(5, 28000, 32000, "君さえいれば"),
        _seg(6, 32000, 40000, "Lalala......"),
        _seg(7, 45000, 49000, "一人じゃ知り得なかった景色"),
        _seg(8, 60000, 64000, "ありがとうMUSiC♪ 永遠に"),
        _seg(9, 64000, 68000, "特別な夜を越えて"),
        _seg(10, 68000, 72000, "君さえいれば"),
        _seg(11, 72000, 78000, "世界はひとつ"),
        _seg(12, 78000, 86000, "ララララ"),
        _seg(13, 86000, 89000, "ありがとう！", kind="speech"),
    ]
    ir = _make_ir(segs, duration_ms=90000)
    roles, stats = suggest_segment_roles(ir)

    assert roles["seg_0001"] == "mc"
    assert roles["seg_0013"] == "mc"
    assert roles["seg_0003"] == "chorus"
    assert roles["seg_0004"] == "chorus"  # bridged gap between chorus anchors
    assert roles["seg_0005"] == "chorus"
    assert roles["seg_0008"] == "chorus"
    assert roles["seg_0009"] == "chorus"  # bridged gap
    assert roles["seg_0010"] == "chorus"
    assert roles["seg_0011"] == "hook"
    assert "seg_0002" not in roles
    assert "seg_0006" not in roles
    assert "seg_0007" not in roles
    assert "seg_0012" not in roles
    assert stats["mc"] == 2
    assert stats["chorus"] == 6
    assert stats["hook"] == 1
    assert stats["hook_seg_id"] == "seg_0011"


def test_build_fx_suggestion_and_cli_impl(tmp_path: Path, monkeypatch):
    video = tmp_path / "song.mp4"
    video.write_bytes(b"fake")
    ws = Workspace.create(tmp_path, video)
    ir = _make_ir(
        [
            _seg(1, 0, 3000, "こんにちは！", kind="speech"),
            _seg(2, 10000, 14000, "ありがとうミュージック永遠に"),
            _seg(3, 50000, 54000, "ありがとうミュージック永遠に"),
            _seg(4, 54000, 58000, "世界はひとつ"),
        ],
        duration_ms=60000,
    )
    ws.write_stage("03_resolved", ir)

    res_pure = build_fx_suggestion(ir, {}, video, sample_frames=False)
    assert res_pure["recommended_preset"] == "live_concert_multi"
    assert res_pure["segment_roles"]["seg_0001"] == "mc"
    assert res_pure["segment_roles"]["seg_0002"] == "chorus"
    assert res_pure["segment_roles"]["seg_0003"] == "chorus"
    assert res_pure["segment_roles"]["seg_0004"] == "hook"

    monkeypatch.chdir(tmp_path)
    out_file = tmp_path / "fx_draft.json"
    cli_res = io_cmd._impl_suggest_fx(
        str(video),
        str(ws.run_dir),
        sample_frames=False,
        samples=4,
        out=str(out_file),
    )
    assert cli_res["ok"] is True
    assert cli_res["output"] == str(out_file)
    assert out_file.is_file()
    parsed = FxPlan.model_validate(json.loads(out_file.read_text(encoding="utf-8")))
    assert parsed.segment_roles["seg_0004"] == "hook"


def test_bilingual_style_match_math_and_ink_metrics():
    from subhue.export.style_match import match_bilingual_styles, visual_top_margin_compensation

    ref_m = {"ink_w": 0.65, "ink_h": 0.65, "aspect": 1.0, "advance": 0.69, "sidebearing": 0.02}
    tgt_m = {"ink_w": 0.58, "ink_h": 0.62, "aspect": 0.9355, "advance": 0.66, "sidebearing": 0.04}
    res = match_bilingual_styles(
        ref_m,
        tgt_m,
        ref_font_size=50,
        ref_outline_width=3.0,
        ref_shadow=1.5,
        ref_spacing=1.0,
        area_ratio=1.0,
        play_res_y=1080,
        opposing_edges=True,
        ref_margin_v=40,
    )
    # Smaller ink box needs larger Fontsize to hit equal ink area.
    assert res["font_size"] > 50
    # area_ratio=1.0 -> stroke_scale == 1.0 -> outline/shadow unchanged.
    assert res["outline_width"] == 3.0
    assert res["shadow"] == 1.5
    assert 92.0 <= res["scale_y"] <= 108.0
    assert res["opposing_margin_compensation_px"] == visual_top_margin_compensation(40, 1080)

    # S=2.0 -> stroke scales by 2^(1/6) ~= 1.1225
    bigger = match_bilingual_styles(
        ref_m,
        ref_m,
        ref_font_size=50,
        ref_outline_width=3.0,
        ref_shadow=1.0,
        area_ratio=2.0,
    )
    assert bigger["font_size"] == round(50 * (2.0**0.5))
    assert abs(bigger["outline_width"] - round(3.0 * (2.0 ** (1.0 / 6.0)), 2)) < 1e-6


def test_apply_bilingual_match_respects_tr_top(monkeypatch):
    from subhue.export import style_match

    def fake_metrics(_path, _num=0, *, sample_text=None, lang_hint=None):
        return {"ink_w": 0.65, "ink_h": 0.65, "aspect": 1.0, "advance": 0.69, "sidebearing": 0.02}

    monkeypatch.setattr(style_match, "measure_font_ink_metrics", fake_metrics)
    plan_data = {
        "bilingual_order": "tr_top",
        "orig_style": {"font_size": 38, "outline_width": 2.2, "shadow": 0.4, "spacing": 0.4, "margin_v": 6},
        "translation_style": {"font_size": 54, "outline_width": 2.8, "shadow": 0.5, "spacing": 1.5, "margin_v": 0},
    }
    res = style_match.apply_bilingual_match_to_plan(
        plan_data,
        ("orig.ttf", 0),
        ("tr.otf", 0),
        ref_lang="en",
        target_lang="zh-CN",
        area_ratio=1.0,
    )
    assert res["match"]["target_style"] == "orig_style"
    assert res["plan"]["translation_style"]["font_size"] == 54
    assert res["plan"]["orig_style"]["font_size"] == 54


def test_find_font_prefers_regular_over_bold_within_same_dir(tmp_path: Path):
    from subhue.export.fonts import find_font

    high_dir = tmp_path / "high"
    low_dir = tmp_path / "low"
    index = [
        {"path": str(low_dir / "Poppins-Bold.ttf"), "font_number": 0, "families": ["Poppins"], "styles": ["Bold"]},
        {
            "path": str(low_dir / "Poppins-Medium.ttf"),
            "font_number": 0,
            "families": ["Poppins", "Poppins Medium"],
            "styles": ["Medium", "Regular"],
        },
        {
            "path": str(low_dir / "Poppins-Regular.ttf"),
            "font_number": 0,
            "families": ["Poppins"],
            "styles": ["Regular"],
        },
    ]
    picked = find_font("Poppins", [high_dir, low_dir], index=index)
    assert picked is not None
    assert Path(picked["path"]).name == "Poppins-Regular.ttf"

    # Higher-priority dir still wins even if it only contains Bold.
    index_override = [
        {"path": str(high_dir / "MyFont-Bold.otf"), "font_number": 0, "families": ["MyFont"], "styles": ["Bold"]},
        {"path": str(low_dir / "MyFont-Regular.otf"), "font_number": 0, "families": ["MyFont"], "styles": ["Regular"]},
    ]
    picked_override = find_font("MyFont", [high_dir, low_dir], index=index_override)
    assert picked_override is not None
    assert Path(picked_override["path"]).name == "MyFont-Bold.otf"


def test_parse_box_spec_and_analyze_region_palette():
    from subhue.export.fx_suggest import analyze_region_palette, parse_box_spec

    assert parse_box_spec("0.25,0.1,0.5,0.4", 1920, 1080) == (480, 108, 960, 432)
    assert parse_box_spec("100,200,500,600", 1920, 1080) == (100, 200, 500, 600)

    # Cream background wall + ice-cyan fill + sky-blue outline.
    pixels = [(250, 236, 204)] * 500 + [(220, 252, 252)] * 120 + [(92, 188, 228)] * 80
    res = analyze_region_palette(pixels, top=4)
    assert res["sampled_pixels"] == 700
    assert res["background_colors"][0]["hex"] == "#FCECCC"
    assert res["fill_candidates"][0]["hex"] == "#DCFCFC"
    assert res["outline_candidates"][0]["hex"] == "#5CBCE4"
    assert res["suggested"] == {"lyric_color": "#DCFCFC", "lyric_outline_color": "#5CBCE4"}


def test_parse_ass_style_to_fx_plan_and_cli_import_ass(tmp_path: Path, monkeypatch):
    from typer.testing import CliRunner

    from subhue.cli.main import app
    from subhue.export.fx_suggest import parse_ass_style_to_fx_plan

    sample_ass = """[Script Info]
PlayResX: 1280
PlayResY: 720

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,DFYuanW7-A,45,&H00FFFFFF,&H00FFFFFF,&H00777AC7,&H008D9FCB,0,0,0,0,100,100,1,0,1,2,0,2,15,15,15,1
Style: Default_up,DFYuanW7-A,40,&H00FFFFFF,&H00FFFFFF,&H00777AC7,&H008D9FCB,0,0,0,0,100,100,1,0,1,2,0,8,15,15,15,1
"""
    parsed = parse_ass_style_to_fx_plan(sample_ass, style_name="Default")
    plan = parsed["fx_plan"]
    meta = parsed["meta"]
    assert meta["source_play_res"] == [1280, 720]
    assert meta["top_track_scale"] == 0.89
    assert plan["font"] == "DFYuanW7-A"
    assert plan["bold"] is False
    assert plan["translation_style"]["font_size"] == 68  # round(45 * 1.5)
    assert plan["translation_style"]["outline_color"] == "#C77A77"
    assert plan["translation_style"]["spacing"] == 1.5
    assert plan["translation_style"]["shadow"] == 0.0
    assert plan["safe_zones"]["bottom"] == 22  # round(15 * 1.5) = 22 (banker's rounding)
    assert plan["top_track_scale"] == 0.89

    ass_file = tmp_path / "group3.ass"
    ass_file.write_text(sample_ass, encoding="utf-8-sig")
    runner = CliRunner()
    proj = tmp_path / "proj"
    proj.mkdir()
    monkeypatch.chdir(proj)
    res = runner.invoke(
        app,
        ["style", "import-ass", str(ass_file), "--name", "my_rose", "--scope", "project"],
    )
    assert res.exit_code == 0, res.stdout
    saved = proj / ".subhue" / "styles" / "my_rose.json"
    assert saved.is_file()
