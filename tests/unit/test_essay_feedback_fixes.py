from __future__ import annotations

import json
from pathlib import Path

import pytest

from subhue.align.helpers import finalize_aligned_segments, interpolate_words, tighten_segment_to_words
from subhue.cli.edit_cmd import _impl_patch, _impl_view
from subhue.cli.pipeline_stages import impl_resegment
from subhue.cli.translate_cmd import _impl_translate_export, _impl_translate_import
from subhue.core.jobs import refresh_job, start_async
from subhue.core.workspace import Workspace, write_json_atomic
from subhue.export.fx_suggest import build_fx_suggestion
from subhue.postprocess.linter import lint_ir
from subhue.postprocess.resegment import merge_short_segments, resegment_ir
from subhue.postprocess.timing import refine_timing
from subhue.schema.ir import MediaInfo, Segment, SourceInfo, TranscriptIR, Word
from subhue.schema.patch import PatchRequest, apply_patch
from subhue.schema.response import SubhueError


def _make_ir(segments: list[Segment], *, duration_ms: int = 120_000, primary_language: str = "en") -> TranscriptIR:
    return TranscriptIR(
        media=MediaInfo(
            file_name="essay.webm",
            has_video=True,
            duration_ms=duration_ms,
            display_width=1920,
            display_height=1080,
            aspect_profile="landscape",
        ),
        source=SourceInfo(provider="qwen3-asr", model="qwen3-asr-1.7b", primary_language=primary_language),
        segments=segments,
    )


def _words(pairs: list[tuple[str, int, int]]) -> list[Word]:
    return [Word(text=t, start_ms=s, end_ms=e) for t, s, e in pairs]


def test_refresh_job_empty_log_sets_diagnostic_summary(tmp_path: Path) -> None:
    jobs_dir = tmp_path / ".subwork" / "jobs"
    logs_dir = tmp_path / ".subwork" / "logs"
    jobs_dir.mkdir(parents=True)
    logs_dir.mkdir(parents=True)
    log_path = logs_dir / "job_deadbeef.log"
    log_path.write_text("", encoding="utf-8")
    write_json_atomic(
        jobs_dir / "job_deadbeef.json",
        {
            "job_id": "job_deadbeef",
            "pid": 999999999,
            "status": "running",
            "exit_code": None,
            "log_path": str(log_path),
            "progress": {"phase": "transcribe"},
        },
    )
    job = refresh_job(tmp_path, "job_deadbeef")
    assert job["status"] == "crashed"
    assert job["last_phase"] == "transcribe"
    assert "log is empty" in job["error_summary"]


def test_refresh_job_nonempty_json_error_extracts_summary(tmp_path: Path) -> None:
    jobs_dir = tmp_path / ".subwork" / "jobs"
    logs_dir = tmp_path / ".subwork" / "logs"
    jobs_dir.mkdir(parents=True)
    logs_dir.mkdir(parents=True)
    log_path = logs_dir / "job_err00001.log"
    log_path.write_text(
        json.dumps({"ok": False, "error": {"code": "CUDA_OOM", "message": "out of memory"}}) + "\n",
        encoding="utf-8",
    )
    write_json_atomic(
        jobs_dir / "job_err00001.json",
        {
            "job_id": "job_err00001",
            "pid": 999999999,
            "status": "running",
            "exit_code": None,
            "log_path": str(log_path),
        },
    )
    job = refresh_job(tmp_path, "job_err00001")
    assert job["status"] == "crashed"
    assert job["error_summary"] == "CUDA_OOM: out of memory"
    assert "CUDA_OOM" in job["log_tail"]


def test_start_async_sets_faulthandler_and_initial_phase(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict = {}

    class _DummyProc:
        pid = 12345

    def _fake_popen(cmd, **kwargs):
        captured["cmd"] = cmd
        captured["env"] = kwargs["env"]
        return _DummyProc()

    monkeypatch.setattr("subhue.core.jobs.subprocess.Popen", _fake_popen)
    job = start_async(tmp_path, ["version"], description="check")
    assert job["last_phase"] == "spawning"
    assert captured["env"]["PYTHONFAULTHANDLER"] == "1"


def test_tighten_segment_to_words_and_finalize_clears_words_dirty() -> None:
    seg = Segment(
        id="seg_0010",
        start_ms=97725,
        end_ms=116000,
        text="Hina Matsuri comedy",
        words=_words([("Hina", 109760, 110200), ("Matsuri", 110250, 110900), ("comedy", 111000, 114685)]),
        ext={"alignment_status": "stale", "words_dirty": True, "align_note": "collapsed_span"},
    )
    ir = _make_ir([seg], duration_ms=120_000)
    stats = finalize_aligned_segments(
        ir,
        [seg],
        {0: [seg]},
        {
            "seg_0010": [
                {"text": "Hina", "start_ms": 109760, "end_ms": 110200},
                {"text": "Matsuri", "start_ms": 110250, "end_ms": 110900},
                {"text": "comedy", "start_ms": 111000, "end_ms": 114685},
            ]
        },
        aligner_name="qwen3",
        is_coarse_bounds=False,
        audio_path=None,
        speech_intervals=None,
        media_duration_ms=120_000,
    )
    assert stats["tightened_segments"] == 1
    assert seg.start_ms == 109660
    assert seg.end_ms == 114785
    assert seg.ext["alignment_status"] == "aligned"
    assert "words_dirty" not in seg.ext
    assert "align_note" not in seg.ext


def test_tighten_segment_noop_within_threshold() -> None:
    seg = Segment(
        id="seg_0001",
        start_ms=1000,
        end_ms=3000,
        text="Hello world",
        words=_words([("Hello", 1200, 1900), ("world", 2000, 2800)]),
    )
    assert tighten_segment_to_words(seg) is False
    assert (seg.start_ms, seg.end_ms) == (1000, 3000)


def test_interpolate_words_uses_word_tokens_for_latin() -> None:
    seg = Segment(id="seg_0380", start_ms=1000, end_ms=3000, text="not stopping.", language="en")
    words = interpolate_words(seg)
    assert [w.text for w in words] == ["not", "stopping."]


def test_resegment_avoids_splitting_proper_noun_and_merges_short() -> None:
    seg = Segment(
        id="seg_0001",
        start_ms=0,
        end_ms=6000,
        text="This is Hina Matsuri by Masao Otake and two leads",
        words=_words(
            [
                ("This", 0, 200),
                ("is", 220, 400),
                ("Hina", 450, 900),
                ("Matsuri", 1400, 1900),
                ("by", 1950, 2100),
                ("Masao", 2150, 2500),
                ("Otake", 3000, 3500),
                ("and", 3550, 3700),
                ("two", 3750, 4000),
                ("leads", 4500, 5000),
            ]
        ),
    )
    ir = _make_ir([seg])
    resegment_ir(ir, pause_ms=450, max_duration_ms=7500, max_chars=84, merge_short=True)
    assert len(ir.segments) == 1
    assert ir.segments[0].text == "This is Hina Matsuri by Masao Otake and two leads"


def test_merge_short_segments_absorbs_one_word_fragment() -> None:
    s1 = Segment(
        id="seg_0001",
        start_ms=1000,
        end_ms=1300,
        text="Just",
        words=_words([("Just", 1000, 1300)]),
    )
    s2 = Segment(
        id="seg_0002",
        start_ms=1500,
        end_ms=3200,
        text="wanna play video games",
        words=_words([("wanna", 1500, 1800), ("play", 1850, 2200), ("video", 2250, 2600), ("games", 2650, 3200)]),
    )
    merged, count = merge_short_segments([s1, s2], min_duration_ms=650, min_words=2)
    assert count == 1
    assert len(merged) == 1
    assert merged[0].text == "Just wanna play video games"


def test_refine_timing_does_not_shatter_one_word_fragments_and_tightens() -> None:
    seg = Segment(
        id="seg_0001",
        start_ms=0,
        end_ms=12000,
        text="Just wanna play video games.",
        words=_words(
            [
                ("Just", 9000, 9200),
                ("wanna", 9600, 9900),
                ("play", 9950, 10200),
                ("video", 10250, 10600),
                ("games.", 10650, 11000),
            ]
        ),
        ext={"resegmented": True},
    )
    ir = _make_ir([seg])
    report = refine_timing(ir, pause_ms=300, preserve_cues=False)
    assert report["split_segments"] == 0
    assert report["tightened_segments"] == 1
    assert len(ir.segments) == 1
    assert ir.segments[0].start_ms == 8900
    assert ir.segments[0].end_ms == 11100


def test_resegment_saves_backup_and_restores_from_aligned(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    video = tmp_path / "essay.webm"
    video.write_bytes(b"fake video bytes")
    ws = Workspace.create(tmp_path, video)
    seg = Segment(
        id="seg_0001",
        start_ms=0,
        end_ms=9000,
        text="First sentence here. Second sentence follows right after.",
        words=_words(
            [
                ("First", 0, 400),
                ("sentence", 450, 900),
                ("here.", 950, 1400),
                ("Second", 2200, 2700),
                ("sentence", 2750, 3300),
                ("follows", 3350, 3900),
                ("right", 3950, 4300),
                ("after.", 4350, 4900),
            ]
        ),
    )
    ir = _make_ir([seg])
    ws.write_stage("04_aligned", ir)
    res1 = impl_resegment(str(video), None, max_duration_ms=5500, pause_ms=450, merge_short=True)
    assert res1["after_segments"] == 2
    assert res1["pre_resegment_backup"]
    res2 = impl_resegment(str(video), None, max_duration_ms=10000, pause_ms=2000, from_aligned=True, merge_short=True)
    assert res2["restored_from_backup"] is True
    assert res2["before_segments"] == 1


def test_accept_review_waives_warning_and_clears_review() -> None:
    seg = Segment(
        id="seg_0483",
        start_ms=1000,
        end_ms=8532,
        text="only handle the seclusion for",
        words=_words(
            [
                ("only", 1000, 1200),
                ("handle", 1200, 1400),
                ("the", 1400, 1600),
                ("seclusion", 1600, 8320),
                ("for", 8320, 8532),
            ]
        ),
    )
    ir = _make_ir([seg])
    before = lint_ir(ir)
    assert before["counts"]["warning"] >= 2

    req = PatchRequest.model_validate(
        {
            "base_revision": ir.revision,
            "mode": "proofread",
            "operations": [
                {
                    "op": "accept_review",
                    "seg_id": "seg_0483",
                    "codes": ["SPEECH_LONG_CUE", "STRETCHED_WORD"],
                    "reason": "intentional comedic pause",
                }
            ],
        }
    )
    new_ir, _ = apply_patch(ir, req)
    after = lint_ir(new_ir)
    assert after["counts"]["warning"] == 0
    assert after["accepted_reviews"] == 2
    assert any(i.get("accepted") and i.get("accepted_reason") == "intentional comedic pause" for i in after["issues"])

    req_clear = PatchRequest.model_validate(
        {
            "base_revision": new_ir.revision,
            "mode": "proofread",
            "operations": [{"op": "clear_review", "seg_id": "seg_0483"}],
        }
    )
    cleared_ir, _ = apply_patch(new_ir, req_clear)
    assert lint_ir(cleared_ir)["counts"]["warning"] >= 2


def test_suggest_fx_mixed_script_upgrades_font_and_warns_title_overlap() -> None:
    segs = [
        Segment(id="seg_0001", start_ms=800, end_ms=3200, text="Hinamatsuri is a brilliant comedy essay about family."),
        Segment(
            id="seg_0002", start_ms=3500, end_ms=6500, text="It mixes deadpan humor with genuine emotional payoffs."
        ),
        Segment(id="seg_0003", start_ms=7000, end_ms=9000, text="お前にムカついたからだ。"),
    ]
    ir = _make_ir(segs)
    res = build_fx_suggestion(
        ir,
        {"fonts": {"preferred_style": "rounded"}},
        sample_frames=False,
        title="Hinamatsuri",
        subtitle="超能力女儿",
        installed_families={"nunito", "m plus rounded 1c", "source han sans jp", "wenyuan rounded sc"},
    )
    assert res["font_selection"]["font"] != "Nunito"
    assert res["font_selection"]["cjk_fallback_lang"] == "ja"
    assert any("title_card" in w and "overlaps" in w for w in res["warnings"])


def test_translate_export_import_source_hash_validation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    video = tmp_path / "essay.webm"
    video.write_bytes(b"fake video bytes")
    ws = Workspace.create(tmp_path, video)
    ir = _make_ir([Segment(id="seg_0001", start_ms=0, end_ms=2000, text="Original line")])
    ws.write_stage("05_timed", ir)

    tsv_path = tmp_path / "tr.tsv"
    _impl_translate_export(str(video), None, str(tsv_path), lang="zh-CN")
    content = tsv_path.read_text(encoding="utf-8")
    assert "source_hash" in content.splitlines()[0]
    tsv_path.write_text(
        content.replace("Original line\t", "Original line\t原始译文"),
        encoding="utf-8",
    )
    # Modify source text in workspace after export.
    ir_changed = _make_ir([Segment(id="seg_0001", start_ms=0, end_ms=2000, text="Changed line")])
    ws.write_stage("05_timed", ir_changed)

    with pytest.raises(SubhueError) as exc_info:
        _impl_translate_import(str(video), None, str(tsv_path), lang="zh-CN")
    assert exc_info.value.error_code == "SOURCE_MISMATCH"

    ok_res = _impl_translate_import(str(video), None, str(tsv_path), lang="zh-CN", ignore_source_mismatch=True)
    assert ok_res["imported"] == 1


def test_patch_dry_run_preview_and_adjacent_duplicate_detection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    video = tmp_path / "essay.webm"
    video.write_bytes(b"fake video bytes")
    ws = Workspace.create(tmp_path, video)
    ir = _make_ir(
        [
            Segment(id="seg_0001", start_ms=0, end_ms=2000, text="Same line"),
            Segment(id="seg_0002", start_ms=2100, end_ms=4000, text="Different line"),
        ]
    )
    ws.write_stage("05_timed", ir)
    patch_file = tmp_path / "p.json"
    write_json_atomic(
        patch_file,
        {
            "base_revision": 0,
            "mode": "proofread",
            "operations": [{"op": "set_text", "seg_id": "seg_0002", "text": "Same line"}],
        },
    )
    res = _impl_patch(str(video), None, str(patch_file), dry_run=True)
    assert res["changes_preview"][0]["old"] == "Different line"
    assert res["changes_preview"][0]["new"] == "Same line"
    assert res["changes_preview"][0]["prev_text"] == "Same line"
    assert res["duplicate_warnings"][0]["code"] == "ADJACENT_DUPLICATE_TEXT"


def test_view_compact_includes_duration_and_cps(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    video = tmp_path / "essay.webm"
    video.write_bytes(b"fake video bytes")
    ws = Workspace.create(tmp_path, video)
    ir = _make_ir(
        [Segment(id="seg_0001", start_ms=0, end_ms=2000, text="Hello world", translations={"zh-CN": "你好世界"})]
    )
    ws.write_stage("06_translated", ir)
    res = _impl_view(str(video), None, compact=True)
    seg = res["segments"][0]
    assert seg["duration_ms"] == 2000
    assert seg["orig_cps"] == 5.5
    assert seg["tr_cps"] == 2.0


def test_lint_fx_plan_warns_info_on_non_singing_orig_top_zh() -> None:
    from subhue.postprocess.linter import lint_fx_plan
    from subhue.schema.fx_plan import FxPlan

    ir = _make_ir([Segment(id="seg_0001", start_ms=0, end_ms=2000, text="Hello world", translations={"zh-CN": "你好"})])
    plan = FxPlan(display_mode="bilingual", bilingual_order="orig_top", translation_language="zh-CN")
    issues = lint_fx_plan(ir, plan)
    assert any(i["code"] == "FX_ORIG_TOP_NON_SINGING" and i["severity"] == "info" for i in issues)

    plan_tr = FxPlan(display_mode="bilingual", bilingual_order="tr_top", translation_language="zh-CN")
    issues_tr = lint_fx_plan(ir, plan_tr)
    assert not any(i["code"] == "FX_ORIG_TOP_NON_SINGING" for i in issues_tr)


def test_suggest_fx_warns_when_overriding_bilingual_order(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from subhue.cli.io_cmd import _impl_suggest_fx

    monkeypatch.chdir(tmp_path)
    video = tmp_path / "essay.webm"
    video.write_bytes(b"fake video bytes")
    ws = Workspace.create(tmp_path, video)
    ir = _make_ir([Segment(id="seg_0001", start_ms=0, end_ms=2000, text="Hello world", translations={"zh-CN": "你好"})])
    ws.write_stage("06_translated", ir)

    res = _impl_suggest_fx(str(video), None, sample_frames=False, bilingual_order="orig_top")
    assert res["fx_plan"]["bilingual_order"] == "orig_top"
    assert any("overriding preset default bilingual_order" in w and "ABOVE translation" in w for w in res["warnings"])


def test_verify_echoes_bilingual_order(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from subhue.cli.plan_cmd import _impl_verify

    monkeypatch.chdir(tmp_path)
    video = tmp_path / "essay.webm"
    video.write_bytes(b"fake video bytes")
    ws = Workspace.create(tmp_path, video)
    ir = _make_ir([Segment(id="seg_0001", start_ms=0, end_ms=2000, text="Hello world", translations={"zh-CN": "你好"})])
    ws.write_stage("06_translated", ir)
    res = _impl_verify(str(video), None, bilingual_order="tr_top")
    assert res["bilingual_order"] == "tr_top"


def test_suggest_fx_picks_glyph_complete_cjk_font_and_card_sub_uses_tr_font(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from subhue.cli.common import check_plan_fonts
    from subhue.export.ass_fx import build_extra_styles
    from subhue.schema.fx_plan import FxPlan, TitleCard

    def _fake_check_fonts(families, text, dirs):
        fam = families[0]
        if fam == "M PLUS Rounded 1c":
            return {"ok": False, "resolved": {}, "missing_fonts": [], "missing_glyphs": ["儿"]}
        if fam == "Source Han Sans CN":
            return {"ok": True, "resolved": {}, "missing_fonts": [], "missing_glyphs": []}
        return {"ok": False, "resolved": {}, "missing_fonts": [], "missing_glyphs": ["お"]}

    monkeypatch.setattr("subhue.export.fonts.check_fonts", _fake_check_fonts)
    segs = [
        Segment(
            id="seg_0001",
            start_ms=800,
            end_ms=5200,
            text="Hinamatsuri is a brilliant comedy essay about family, humor, and emotional payoffs.",
        ),
        Segment(
            id="seg_0002",
            start_ms=5500,
            end_ms=8500,
            text="It mixes deadpan timing with absurd situations that still feel genuinely heartfelt.",
        ),
        Segment(id="seg_0003", start_ms=8800, end_ms=10800, text="お前にムカついたからだ。"),
    ]
    ir = _make_ir(segs)
    res = build_fx_suggestion(
        ir,
        {"fonts": {"preferred_style": "rounded"}},
        sample_frames=False,
        project_dir=tmp_path,
        installed_families={"nunito", "m plus rounded 1c", "source han sans cn"},
    )
    assert res["font_selection"]["font"] == "Source Han Sans CN"

    # Chinese-only title_card subtitle renders in translation_font without forcing orig font change.
    plan = FxPlan(
        font="Nunito",
        translation_font="WenYuan Rounded SC",
        title_card=TitleCard(start_ms=500, end_ms=4500, title="Hinamatsuri", subtitle="超能力女儿"),
    )
    styles, _, _ = build_extra_styles(plan, roles_used=set(), scale_y=1.0, editable=False)
    card_sub = next(s for s in styles if s.startswith("Style: CardSub,"))
    assert card_sub.startswith("Style: CardSub,WenYuan Rounded SC,")

    routed_fonts: list[tuple[str, str]] = []

    def _spy_check(families, text, dirs):
        routed_fonts.append((families[0], text))
        return {"ok": True, "resolved": {}, "missing_fonts": [], "missing_glyphs": []}

    monkeypatch.setattr("subhue.export.fonts.check_fonts", _spy_check)
    ir_en = _make_ir(
        [Segment(id="seg_0001", start_ms=0, end_ms=2000, text="English only", translations={"zh-CN": "中"})]
    )
    check_plan_fonts(ir_en, plan, ["Nunito", "WenYuan Rounded SC"], [])
    tr_checked = [txt for fam, txt in routed_fonts if fam == "WenYuan Rounded SC"]
    orig_checked = [txt for fam, txt in routed_fonts if fam == "Nunito"]
    assert any("超能力女儿" in txt for txt in tr_checked)
    assert all("超能力女儿" not in txt for txt in orig_checked)


def test_preview_frame_visual_lines_detects_per_frame_script() -> None:
    from subhue.cli.io_preview import _frame_visual_lines
    from subhue.schema.fx_plan import FxPlan

    plan = FxPlan(display_mode="bilingual", bilingual_order="tr_top", translation_language="zh-CN")
    seg_en = Segment(id="seg_0001", start_ms=0, end_ms=2000, text="Hello world")
    seg_ja = Segment(id="seg_0002", start_ms=2000, end_ms=4000, text="お前にムカついたからだ。")
    assert _frame_visual_lines(seg_en, "en", plan) == ["translation (zh-CN)", "orig (en)"]
    assert _frame_visual_lines(seg_ja, "en", plan) == ["translation (zh-CN)", "orig (ja)"]


def test_qwen_missing_lang_warning_notes_mixed_scripts() -> None:
    from subhue.providers.qwen_asr import _build_missing_lang_warning

    mixed = _build_missing_lang_warning(["This is an English essay.", "お前にムカついた。"], "en")
    assert "mixed-script" in mixed
    assert "omit `--language en`" in mixed

    pure = _build_missing_lang_warning(["This is an English essay.", "Pure English commentary."], "en")
    assert "mixed-script" not in pure
    assert "pass `--language en`" in pure


def test_lint_internal_gap_timing_squeeze_glossary_leak_and_split_imbalance() -> None:
    s1 = Segment(
        id="seg_0162",
        start_ms=1000,
        end_ms=15647,
        text="When I hear",
        translations={"zh-CN": "每当我听见"},
        words=_words([("When", 1000, 1300), ("I", 1300, 1500), ("hear", 1500, 15647)]),
    )
    s2 = Segment(
        id="seg_0734",
        start_ms=15647,
        end_ms=16527,
        text="that rock and roll, it gets down to my soul.",
        translations={"zh-CN": "摇滚直击灵魂。"},
    )
    s3 = Segment(
        id="seg_0495",
        start_ms=20000,
        end_ms=29840,
        text="story is",
        translations={"zh-CN": "故事"},
        words=_words([("story", 20000, 20200), ("is", 29600, 29840)]),
    )
    s4 = Segment(
        id="seg_0496",
        start_ms=29840,
        end_ms=30700,
        text="two chapters only.",
        translations={"zh-CN": "其实真的只有两话而已啊。"},
    )
    s5 = Segment(
        id="seg_0753",
        start_ms=32000,
        end_ms=35000,
        text="Robo-Nitta drives.",
        translations={"zh-CN": "Robo-Nitta 在开车。"},
    )
    ir = _make_ir([s1, s2, s3, s4, s5])
    res = lint_ir(ir, display_mode="bilingual", target_language="zh-CN", glossary_terms=["Nitta"])
    codes = {i["code"] for i in res["issues"]}
    assert "STRETCHED_WORD" in codes
    assert "TIMING_SQUEEZE" in codes
    assert "INTERNAL_WORD_GAP" in codes
    assert "SPLIT_TR_IMBALANCE" in codes
    assert "GLOSSARY_TERM_LEAK" in codes


def test_accept_review_emits_warning_for_long_stretched_word() -> None:
    seg = Segment(
        id="seg_0162",
        start_ms=1000,
        end_ms=15647,
        text="When I hear",
        words=_words([("When", 1000, 1300), ("I", 1300, 1500), ("hear", 1500, 15647)]),
    )
    ir = _make_ir([seg])
    req = PatchRequest.model_validate(
        {
            "base_revision": ir.revision,
            "mode": "proofread",
            "operations": [
                {"op": "accept_review", "seg_id": "seg_0162", "codes": ["STRETCHED_WORD"], "reason": "checked"}
            ],
        }
    )
    _new_ir, summary = apply_patch(ir, req)
    assert any("seg_0162" in w and "misalignment" in w for w in summary.get("warnings", []))


def test_suggest_fx_boosts_outline_on_bright_non_singing_video() -> None:
    segs = [Segment(id="seg_0001", start_ms=0, end_ms=3000, text="Manga essay line.")]
    ir = _make_ir(segs)
    bright_pixels = [(220, 220, 220)] * 20
    from unittest.mock import patch

    with patch("subhue.export.fx_suggest.sample_video_palette", return_value=bright_pixels):
        res = build_fx_suggestion(ir, {}, video_path=Path("dummy.mp4"), sample_frames=True)
    assert float(res["fx_plan"]["orig_style"]["outline_width"]) >= 2.8
    assert any("bright video frames detected" in a for a in res["adjustments"])


def test_bbox_telemetry_flags_low_contrast_on_bright_background(tmp_path: Path) -> None:
    from PIL import Image

    from subhue.cli.io_preview import bbox_telemetry
    from subhue.schema.fx_plan import FxPlan

    base_png = tmp_path / "base.png"
    with_png = tmp_path / "with.png"
    base = Image.new("RGB", (200, 100), (245, 245, 245))
    overlay = base.copy()
    for x in range(40, 160):
        for y in range(60, 85):
            overlay.putpixel((x, y), (20, 20, 20))
    base.save(base_png)
    overlay.save(with_png)

    thin_plan = FxPlan(orig_style={"outline_width": 2.4})
    tel_thin = bbox_telemetry(with_png, base_png, thin_plan, 1.0, orig_lines=1, tr_lines=1)
    assert tel_thin["low_contrast"] is True
    assert tel_thin["bg_mean_luma"] >= 240.0

    thick_plan = FxPlan(orig_style={"outline_width": 3.0})
    tel_thick = bbox_telemetry(with_png, base_png, thick_plan, 1.0, orig_lines=1, tr_lines=1)
    assert tel_thick["low_contrast"] is False


def test_merge_short_merges_dangling_english_and_cjk_micro_lines() -> None:
    en1 = Segment(id="seg_0001", start_ms=0, end_ms=650, text="The")
    en2 = Segment(id="seg_0002", start_ms=700, end_ms=2500, text="rest of the cast")
    merged_en, cnt_en = merge_short_segments([en1, en2], min_duration_ms=600)
    assert cnt_en == 1
    assert merged_en[0].text == "The rest of the cast"

    ja1 = Segment(id="seg_0003", start_ms=5000, end_ms=5600, text="何", language="ja")
    ja2 = Segment(id="seg_0004", start_ms=5650, end_ms=6300, text="してきた？", language="ja")
    merged_ja, cnt_ja = merge_short_segments([ja1, ja2], min_duration_ms=600)
    assert cnt_ja == 1
    assert merged_ja[0].text == "何してきた？"


def test_verify_includes_qa_summary(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from subhue.cli.plan_cmd import _impl_verify

    monkeypatch.chdir(tmp_path)
    video = tmp_path / "essay.webm"
    video.write_bytes(b"fake video bytes")
    ws = Workspace.create(tmp_path, video)
    ir = _make_ir(
        [
            Segment(id="seg_0001", start_ms=0, end_ms=2000, text="Repeat line", translations={"zh-CN": "重复行"}),
            Segment(id="seg_0002", start_ms=2000, end_ms=4000, text="Repeat line", translations={"zh-CN": "重复行"}),
        ]
    )
    ws.write_stage("06_translated", ir)
    res = _impl_verify(str(video), None, bilingual_order="tr_top")
    qa = res["qa_summary"]
    assert qa["adjacent_dup_count"] == 1
    assert qa["max_orig_cps"] == 5.5
    assert qa["max_tr_cps"] == 1.5
