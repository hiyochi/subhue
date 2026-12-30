from __future__ import annotations

from conftest import make_ir, make_segment

from subhue.postprocess.layout import compute_breaks, format_layout, layout_text
from subhue.postprocess.linter import lint_ir
from subhue.postprocess.shift import shift_timeline
from subhue.postprocess.timing import refine_timing
from subhue.schema.ir import split_graphemes


def test_layout_breaks_kinsoku_and_no_orphan():
    text = "你好世界，这是一句很长的歌词需要安全折行测试。"
    breaks = compute_breaks(text, 8)
    assert breaks
    graphemes = split_graphemes(text)
    for brk in breaks:
        assert graphemes[brk] not in "，。！？、"
    line_lengths = []
    prev = 0
    for brk in breaks + [len(graphemes)]:
        line_lengths.append(brk - prev)
        prev = brk
    assert line_lengths[-1] >= 2
    assert "".join(graphemes) == text


def test_layout_avoids_splitting_english_words():
    text = "this is a wonderfully long english sentence that should wrap cleanly"
    breaks = compute_breaks(text, 12)
    graphemes = split_graphemes(text)
    assert breaks
    for brk in breaks:
        assert not (graphemes[brk - 1].isalnum() and graphemes[brk].isalnum())
        assert graphemes[brk] != " "


def test_layout_avoids_splitting_katakana_words():
    text = "それでは聞いてください、サークルサンクスミュージック。"
    breaks = compute_breaks(text, 18.0)
    graphemes = split_graphemes(text)
    assert breaks
    # Should wrap after the comma instead of cutting inside サークルサンクスミュージック.
    assert "".join(graphemes[: breaks[0]]) == "それでは聞いてください、"
    assert "".join(graphemes[breaks[0] :]) == "サークルサンクスミュージック。"


def test_format_layout_relaxes_long_speech_mc_to_two_lines():
    orig = "この最高の景色をここにいる全員で一緒に見たいんだよね。マイゴ、アベムチカ、無限大ミュータタイプのみんな。"
    tr = "我想和今天来到这里的每一个人一起看到这最棒的景色啊。MyGO!!!!!、Ave Mujica、梦限大 MewType 的大家！"
    ir = make_ir(
        segments=[
            make_segment("seg_0001", 0, 15000, orig, kind="speech", translations={"zh-CN": tr}),
            make_segment("seg_0002", 16000, 30000, orig, kind="singing"),
        ]
    )
    report = format_layout(ir, aspect_profile="landscape")
    assert report["relaxed_speech_lines"] == 2
    assert report["speech_max_units"] == 30.0
    orig_g = split_graphemes(orig)
    orig_breaks = ir.segments[0].layout.orig_breaks
    assert len(orig_breaks) == 1
    assert "".join(orig_g[: orig_breaks[0]]) == "この最高の景色をここにいる全員で一緒に見たいんだよね。"
    assert "".join(orig_g[orig_breaks[0] :]) == "マイゴ、アベムチカ、無限大ミュータタイプのみんな。"

    tr_g = split_graphemes(tr)
    tr_breaks = ir.segments[0].layout.tr_breaks["zh-CN"]
    assert len(tr_breaks) == 1
    assert "".join(tr_g[: tr_breaks[0]]) == "我想和今天来到这里的每一个人一起看到这最棒的景色啊。"
    assert "".join(tr_g[tr_breaks[0] :]) == "MyGO!!!!!、Ave Mujica、梦限大 MewType 的大家！"

    # Singing segments keep the standard 24-unit wrapping limit.
    assert len(ir.segments[1].layout.orig_breaks) >= 2

    # Explicit max_units disables automatic speech relaxation.
    report_explicit = format_layout(ir, aspect_profile="landscape", max_units=24.0)
    assert report_explicit["relaxed_speech_lines"] == 0
    assert len(ir.segments[0].layout.orig_breaks) >= 2


def test_format_layout_is_non_destructive_and_timing_polish():
    segs = [
        make_segment(
            "seg_0001", 1000, 1500, "短", translations={"zh-CN": "短"}, layout={"orig_breaks": [9], "tr_breaks": {}}
        ),
        make_segment("seg_0002", 1600, 3000, "下一句"),
        make_segment("seg_0003", 4000, 4200, "太短了需要补足到六百毫秒"),
    ]
    ir = make_ir(segments=segs)
    original_texts = [s.text for s in ir.segments]
    original_trs = [dict(s.translations) for s in ir.segments]
    report = format_layout(ir, aspect_profile="landscape")
    assert [s.text for s in ir.segments] == original_texts
    assert [s.translations for s in ir.segments] == original_trs
    # short gap 100ms absorbed (seg1 end extended to seg2 start)
    assert ir.segments[0].end_ms == 1600
    assert ir.segments[0].layout.orig_breaks == []
    # min duration 600ms padded for seg3
    assert ir.segments[2].end_ms - ir.segments[2].start_ms >= 600
    assert report["breaks"] >= 1 or report["absorbed_gaps"] == 1


def test_layout_aspect_thresholds():
    long_text = "这是一个足够长的句子用来测试不同画幅的折行阈值差异"
    land = layout_text(long_text, "landscape")
    port = layout_text(long_text, "portrait")
    assert len(port) >= len(land)


def test_refine_timing_splits_speech_but_locks_singing():
    words = [
        {"text": "第一句", "start_ms": 0, "end_ms": 1000},
        {"text": "第二句", "start_ms": 1500, "end_ms": 2500},
    ]
    segs = [
        make_segment("seg_0001", 0, 2500, "第一句第二句", kind="speech", words=words),
        make_segment(
            "seg_0002",
            3000,
            5500,
            "歌詞ここ",
            kind="singing",
            words=[
                {"text": "歌詞", "start_ms": 3000, "end_ms": 4000},
                {"text": "ここ", "start_ms": 4300, "end_ms": 5500},
            ],
        ),
    ]
    ir = make_ir(segments=segs)
    report = refine_timing(ir, lock_singing=True, pause_ms=300)
    speech_segs = [s for s in ir.segments if s.kind == "speech"]
    singing_segs = [s for s in ir.segments if s.kind == "singing"]
    assert len(speech_segs) == 2
    assert len(singing_segs) == 1
    assert singing_segs[0].text == "歌詞ここ"
    assert report["split_segments"] == 1
    assert speech_segs[0].end_ms == 1000
    assert speech_segs[1].start_ms == 1500


def test_refine_timing_preserves_text_when_words_are_romanized():
    words = [
        {"text": "sored", "start_ms": 60, "end_ms": 260},
        {"text": "e", "start_ms": 820, "end_ms": 840},
        {"text": "hakiite", "start_ms": 1640, "end_ms": 3260},
    ]
    segs = [
        make_segment("seg_0001", 0, 11030, "それでは聞いてください", kind="speech", words=words),
    ]
    ir = make_ir(segments=segs)
    report = refine_timing(ir, lock_singing=True, pause_ms=300)
    assert report["split_segments"] == 0
    assert len(ir.segments) == 1
    assert ir.segments[0].text == "それでは聞いてください"


def test_refine_timing_overlap_and_vad_closure():
    segs = [
        make_segment("seg_0001", 1000, 3200, "a", track=0),
        make_segment("seg_0002", 3000, 5000, "b", track=0),
        make_segment("seg_0003", 3100, 4000, "c", track=1),
    ]
    ir = make_ir(segments=segs)
    report = refine_timing(
        ir,
        speech_intervals=[(850, 3100), (2900, 5200)],
        lock_singing=True,
    )
    a, b, c = ir.segments
    assert a.end_ms <= b.start_ms
    assert report["trimmed_overlaps"] >= 1
    assert report["cross_track_overlap"] is True
    assert c.end_ms == 4000
    assert "overlapping_tracks" in c.ext


def test_shift_timeline_and_section():
    ir = make_ir(
        segments=[
            make_segment(
                "seg_0001", 1000, 3000, "a", chapter_id="ch_01", words=[{"text": "a", "start_ms": 1000, "end_ms": 3000}]
            ),
            make_segment("seg_0002", 31_000, 33_000, "b", chapter_id="ch_02"),
        ]
    )
    report = shift_timeline(ir, 2000)
    assert report["shifted_segments"] == 2
    assert ir.segments[0].start_ms == 3000
    assert ir.segments[0].words[0].start_ms == 3000
    assert ir.segments[1].start_ms == 33_000
    assert ir.chapters[0].start_ms == 2000
    report2 = shift_timeline(ir, -1000, section="ch_02")
    assert report2["shifted_segments"] == 1
    assert ir.segments[1].start_ms == 32_000
    assert ir.segments[0].start_ms == 3000


def test_lint_detects_issues():
    segs = [
        make_segment("seg_0001", 0, 300, "请不吝点赞订阅", translations={}),
        make_segment(
            "seg_0002",
            1000,
            3000,
            "normal text here",
            translations={"zh-CN": "正常"},
            color_spans=[{"start_grapheme": 0, "end_grapheme": 6, "colors": ["#FFEE22"]}],
            ext={"color_spans_dirty": True},
        ),
        make_segment("seg_0003", 2500, 4000, "overlap", translations={}),
        make_segment(
            "seg_0004", 5000, 7000, "一个非常非常快语速的超级长句子超过语速上限测试", ext={"alignment_status": "stale"}
        ),
    ]
    ir = make_ir(segments=segs)
    result = lint_ir(ir, manifest_stages={"07_formatted": {"stale": True}})
    codes = {i["code"] for i in result["issues"]}
    assert "HALLUCINATION" in codes
    assert "FLICKER" in codes
    assert "SAME_TRACK_OVERLAP" in codes
    assert "MISSING_TRANSLATION" in codes
    assert "COLOR_SPANS_DIRTY" in codes
    assert "ALIGNMENT_STALE" in codes
    assert "HIGH_CPS" in codes
    assert "STALE_STAGE" in codes
    assert result["ok"] is False


def test_format_layout_balances_two_line_breaks_at_phrase_boundaries():
    text = "那么，剧场版《BanG Dream! Ave Mujica Prima aurora》"
    ir = make_ir(
        segments=[
            make_segment("seg_0001", 0, 4000, text, kind="speech", translations={"zh-CN": text}),
        ]
    )
    format_layout(ir, aspect_profile="portrait", max_units=18.0)
    breaks = ir.segments[0].layout.tr_breaks["zh-CN"]
    assert len(breaks) == 1
    g = split_graphemes(text)
    line1 = "".join(g[: breaks[0]]).strip()
    line2 = "".join(g[breaks[0] :]).strip()
    assert line1 == "那么，剧场版《BanG Dream!"
    assert line2 == "Ave Mujica Prima aurora》"


def test_refine_timing_preserves_spaces_for_english_split():
    words = [
        {"text": "Have", "start_ms": 200, "end_ms": 400},
        {"text": "you", "start_ms": 400, "end_ms": 550},
        {"text": "ever", "start_ms": 550, "end_ms": 800},
        {"text": "asked", "start_ms": 800, "end_ms": 1200},
        {"text": "yourself", "start_ms": 1200, "end_ms": 1500},
        {"text": "why", "start_ms": 1900, "end_ms": 2100},
        {"text": "are", "start_ms": 2100, "end_ms": 2300},
        {"text": "Souls", "start_ms": 2300, "end_ms": 2700},
        {"text": "games", "start_ms": 2700, "end_ms": 3100},
        {"text": "so", "start_ms": 3100, "end_ms": 3300},
        {"text": "addictive?", "start_ms": 3300, "end_ms": 3900},
    ]
    ir = make_ir(
        segments=[
            make_segment(
                "seg_0001",
                200,
                3900,
                "Have you ever asked yourself why are Souls games so addictive?",
                language="en",
                kind="speech",
                words=words,
            )
        ]
    )
    report = refine_timing(ir, lock_singing=True, pause_ms=300)
    assert report["split_segments"] == 1
    assert [s.text for s in ir.segments] == [
        "Have you ever asked yourself",
        "why are Souls games so addictive?",
    ]


def test_format_layout_prefers_comma_over_space_in_two_line_break():
    text = "For the longest time, I played all kinds of games"
    ir = make_ir(
        segments=[
            make_segment("seg_0001", 0, 3000, text, language="en", kind="speech"),
        ]
    )
    format_layout(ir, aspect_profile="landscape")
    breaks = ir.segments[0].layout.orig_breaks
    assert len(breaks) == 1
    g = split_graphemes(text)
    assert "".join(g[: breaks[0]]).strip() == "For the longest time,"
    assert "".join(g[breaks[0] :]).strip() == "I played all kinds of games"


def test_format_layout_dynamic_aspect_ratio_and_fx_plan_budget():
    from subhue.schema.fx_plan import FxPlan

    # 1. Standard 16:9 stays on default 24.0.
    ir_16_9 = make_ir(segments=[make_segment("s0", 0, 2000, "你好世界")])
    ir_16_9.media.display_width = 1920
    ir_16_9.media.display_height = 1080
    rep_std = format_layout(ir_16_9, aspect_profile="landscape")
    assert rep_std["limit_source"] == "default"
    assert rep_std["line_limits"]["orig"] == 24.0

    # 2. 4:3 narrows proportionally (~18.0); 21:9 widens (~31.5).
    ir_4_3 = make_ir(segments=[make_segment("s0", 0, 2000, "你好世界")])
    ir_4_3.media.display_width = 1440
    ir_4_3.media.display_height = 1080
    rep_4_3 = format_layout(ir_4_3, aspect_profile="landscape")
    assert rep_4_3["limit_source"] == "aspect_ratio"
    assert rep_4_3["line_limits"]["orig"] == 18.0

    ir_21_9 = make_ir(segments=[make_segment("s0", 0, 2000, "你好世界")])
    ir_21_9.media.display_width = 2520
    ir_21_9.media.display_height = 1080
    rep_21_9 = format_layout(ir_21_9, aspect_profile="landscape")
    assert rep_21_9["limit_source"] == "aspect_ratio"
    assert rep_21_9["line_limits"]["orig"] == 31.5

    # 3. fx_plan calculates real pixel budget (width - margins) / (font_size * 1.02 + spacing).
    plan = FxPlan.model_validate(
        {
            "safe_zones": {"top": 40, "bottom": 40, "left": 80, "right": 80},
            "orig_style": {"font_size": 40, "margin_h": 80, "spacing": 0.0},
            "translation_style": {"font_size": 54, "spacing": 1.5},
        }
    )
    rep_fx = format_layout(ir_16_9, aspect_profile="landscape", fx_plan=plan)
    assert rep_fx["limit_source"] == "fx_plan"
    # avail_w = 1920 - 160 = 1760; orig = 1760 / 40.8 = 43.1 -> clamped 36.0; tr = 1760 / 56.58 = 31.1 -> 31.0.
    assert rep_fx["line_limits"]["orig"] == 36.0
    assert rep_fx["line_limits"]["translation"] == 31.0

    # 4. Explicit CLI limit overrides everything.
    rep_cli = format_layout(ir_4_3, aspect_profile="landscape", max_units=20.0, fx_plan=plan)
    assert rep_cli["limit_source"] == "cli"
    assert rep_cli["line_limits"] == {"orig": 20.0, "translation": 20.0}
