from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from conftest import make_ir, make_segment

from subhue.cli.common import load_fx_plan_with_source, load_glossary, seed_workspace_glossary
from subhue.cli.pipeline_stages import impl_refine_timing
from subhue.cli.plan_cmd import _impl_verify, _verify_artifact
from subhue.core.workers.asr import _has_repetition_loop
from subhue.core.workspace import Workspace
from subhue.export.fx_suggest import _detect_script_lang
from subhue.media.ffmpeg import detect_shots
from subhue.postprocess.linter import lint_fx_plan, lint_ir
from subhue.postprocess.resegment import resegment_ir
from subhue.postprocess.timing import refine_timing
from subhue.schema.fx_plan import FxPlan
from subhue.schema.ir import Word
from subhue.schema.patch import PatchRequest, apply_patch
from subhue.schema.response import SubhueError


def test_detect_script_lang_english_dominant_with_kana_quotes():
    texts = [
        "Hey everyone welcome back to my reaction video where we talk about karuta and characters today",
        "That scene where they shout はい or ありがとう was super intense and emotional",
        "Honestly I think this episode has some of the best pacing in the entire anime series",
    ]
    assert _detect_script_lang(texts) == "en"
    assert _detect_script_lang(["ありがとうMUSiC♪ 永遠に"]) == "ja"
    assert _detect_script_lang(["你好世界，今天天气真好"]) == "zh"
    # Duration weighting keeps long English segments dominant over a brief Japanese clip.
    assert (
        _detect_script_lang(["Hello world this is commentary", "こんにちはありがとう"], weights=[60000, 1000]) == "en"
    )
    assert _detect_script_lang(["Hello", "こんにちはありがとう世界"], weights=[1000, 60000]) == "ja"


def test_lint_fx_plan_ignore_fields_and_verify_cli_display_mode(tmp_path: Path, monkeypatch):
    ir = make_ir(
        segments=[
            make_segment("seg_0001", 0, 2000, "Hello", translations={"zh-CN": "你好"}),
        ]
    )
    baseline = {
        "summary": {
            "display_mode": "bilingual",
            "bilingual_order": "tr_top",
            "font": "Poppins",
        }
    }
    plan = FxPlan(display_mode="translated_only", bilingual_order="tr_top", font="Poppins")
    issues_default = lint_fx_plan(ir, plan, baseline=baseline)
    assert any(i["code"] == "FX_BASELINE_DRIFT" for i in issues_default)
    issues_ignored = lint_fx_plan(ir, plan, baseline=baseline, ignore_fields={"display_mode"})
    assert not any(i["code"] == "FX_BASELINE_DRIFT" for i in issues_ignored)

    video = tmp_path / "demo.mp4"
    video.write_bytes(b"fake")
    ws = Workspace.create(tmp_path, video, run_name="run1")
    ws.write_stage("06_translated", ir)
    fx_path = ws.fx_plan_path
    fx_path.write_text(
        FxPlan(display_mode="bilingual", bilingual_order="tr_top", font="Poppins").model_dump_json(indent=2),
        encoding="utf-8",
    )
    ws.load_manifest()
    ws.manifest["fx_plan_baseline"] = baseline
    ws.save_manifest()
    monkeypatch.chdir(tmp_path)

    res = _impl_verify(video=None, work_dir=str(ws.run_dir), display_mode="translated_only")
    assert not any(i["code"] == "FX_BASELINE_DRIFT" for i in res["review_items"])

    res_order = _impl_verify(
        video=None,
        work_dir=str(ws.run_dir),
        display_mode="translated_only",
        bilingual_order="orig_top",
    )
    assert not any(i["code"] == "FX_BASELINE_DRIFT" for i in res_order["review_items"])


def test_patch_delete_segment_allowed_when_frozen_preserves_ids():
    segs = [
        make_segment("seg_0001", 0, 1000, "First"),
        make_segment("seg_0002", 1000, 1000, "Loop"),
        make_segment("seg_0003", 1000, 1000, "Loop"),
        make_segment("seg_0004", 2000, 3000, "Fourth"),
    ]
    ir = make_ir(segments=segs)
    req = PatchRequest(
        base_revision=ir.revision,
        mode="proofread",
        operations=[{"op": "delete_segment", "seg_ids": ["seg_0002", "seg_0003"]}],
    )
    new_ir, summary = apply_patch(ir, req, structure_frozen=True)
    assert [s.id for s in new_ir.segments] == ["seg_0001", "seg_0004"]
    assert summary["structural_changed"] is False

    # Missing segment id raises SEGMENT_NOT_FOUND.
    bad_req = PatchRequest(
        base_revision=new_ir.revision,
        mode="proofread",
        operations=[{"op": "delete_segment", "seg_id": "seg_9999"}],
    )
    with pytest.raises(SubhueError) as exc:
        apply_patch(new_ir, bad_req, structure_frozen=True)
    assert exc.value.error_code == "SEGMENT_NOT_FOUND"


def test_patch_set_text_supports_inline_translation():
    ir = make_ir(segments=[make_segment("seg_0001", 0, 2000, "Pro CD is great", translations={})])
    req = PatchRequest(
        base_revision=ir.revision,
        mode="proofread",
        operations=[
            {
                "op": "set_text",
                "seg_id": "seg_0001",
                "text": "ProZD is great",
                "lang": "zh-CN",
                "translation": "ProZD 很棒",
            }
        ],
    )
    new_ir, summary = apply_patch(ir, req, structure_frozen=True)
    assert new_ir.segments[0].text == "ProZD is great"
    assert new_ir.segments[0].translations["zh-CN"] == "ProZD 很棒"
    assert "translation[zh-CN]" in summary["summaries"][0]

    # Updating translation alone with identical text should not be skipped as a no-op.
    req2 = PatchRequest(
        base_revision=new_ir.revision,
        mode="proofread",
        operations=[
            {
                "op": "set_text",
                "seg_id": "seg_0001",
                "text": "ProZD is great",
                "translation": "ProZD 太棒了",
            }
        ],
    )
    new_ir2, _ = apply_patch(new_ir, req2, structure_frozen=True)
    assert new_ir2.segments[0].translations["zh-CN"] == "ProZD 太棒了"


def test_lint_ir_flags_zero_duration_as_error():
    segs = [
        make_segment("seg_0001", 1000, 1000, "Collapsed"),
        make_segment("seg_0002", 2000, 2200, "Short"),
        make_segment("seg_0003", 3000, 3000, "Excluded", ext={"exclude_from_delivery": True}),
    ]
    res = lint_ir(make_ir(segments=segs))
    zero_issues = [i for i in res["issues"] if i["code"] == "ZERO_DURATION"]
    assert len(zero_issues) == 1
    assert zero_issues[0]["seg_id"] == "seg_0001"
    assert zero_issues[0]["severity"] == "error"
    assert not any(i["code"] == "FLICKER" and i["seg_id"] == "seg_0001" for i in res["issues"])
    assert any(i["code"] == "FLICKER" and i["seg_id"] == "seg_0002" for i in res["issues"])


def test_verify_artifact_ass_detects_zero_duration_and_repeat_loops(tmp_path: Path):
    ass = tmp_path / "sample.ass"
    ass.write_text(
        "[Events]\n"
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
        "Dialogue: 0,0:00:01.00,0:00:02.00,Default,,0,0,0,,Hello world\n"
        "Dialogue: 1,0:00:01.00,0:00:02.00,Default,,0,0,0,,Hello world\n"
        "Dialogue: 2,0:00:01.00,0:00:02.00,Default,,0,0,0,,Hello world\n"
        "Dialogue: 0,0:00:02.00,0:00:02.00,Default,,0,0,0,,Ghost line\n"
        "Dialogue: 0,0:00:03.00,0:00:04.00,Default,,0,0,0,,Same line\n"
        "Dialogue: 0,0:00:04.00,0:00:05.00,Default,,0,0,0,,Same line\n"
        "Dialogue: 0,0:00:05.00,0:00:06.00,Default,,0,0,0,,Same line\n",
        encoding="utf-8",
    )
    info, blockers = _verify_artifact(ass, {}, expected_segments=7)
    assert info["dialogue_events"] == 7
    assert info["zero_duration_events"] == 1
    assert info["repeat_loop_events"] == 1
    assert any("zero-duration" in b for b in blockers)


def test_has_repetition_loop_detects_phrase_and_char_loops():
    assert _has_repetition_loop(
        "Mhm. Yeah, I'm starting to get jealous. Yeah, I'm starting to get jealous. Yeah, I'm starting to get jealous."
    )
    assert _has_repetition_loop("そうですねそうですねそうですねそうですね")
    assert not _has_repetition_loop("This is a completely normal reaction commentary sentence with no loops.")


def test_bilingual_order_override_and_workspace_glossary_seeding(tmp_path: Path):
    video = tmp_path / "demo.mp4"
    video.write_bytes(b"fake")
    ws = Workspace.create(tmp_path, video, run_name="run1")
    ws.fx_plan_path.write_text(FxPlan(bilingual_order="tr_top").model_dump_json(indent=2), encoding="utf-8")

    plan, _, _ = load_fx_plan_with_source(None, ws=ws, bilingual_order="orig_top")
    assert plan.bilingual_order == "orig_top"

    with pytest.raises(SubhueError) as exc:
        load_fx_plan_with_source(None, ws=ws, bilingual_order="invalid_order")
    assert exc.value.error_code == "BAD_BILINGUAL_ORDER"

    added = seed_workspace_glossary(ws, ["ProZD", "Karuta", "ProZD"])
    assert added == 2
    assert load_glossary(ws.project_dir, ws=ws) == {"ProZD": "", "Karuta": ""}

    # Project-level glossary overrides seeded empty workspace entries without clobbering.
    (tmp_path / "glossary.json").write_text('{"Karuta": "歌牌"}', encoding="utf-8")
    merged: dict[str, Any] = load_glossary(ws.project_dir, ws=ws)
    assert merged == {"ProZD": "", "Karuta": "歌牌"}
    # Re-seeding does not overwrite existing keys.
    assert seed_workspace_glossary(ws, ["Karuta", "Chihaya"]) == 1


def test_refine_timing_reports_repeat_loop_and_zero_duration_warnings(tmp_path: Path, monkeypatch):
    video = tmp_path / "demo.mp4"
    video.write_bytes(b"fake")
    ws = Workspace.create(tmp_path, video, run_name="run_rt")
    segs = [
        make_segment("seg_0001", 1000, 1000, "Loop line"),
        make_segment("seg_0002", 1000, 1000, "Loop line"),
        make_segment("seg_0003", 1000, 1000, "Loop line"),
        make_segment("seg_0004", 2000, 3000, "Normal line"),
    ]
    ws.write_stage("04_aligned", make_ir(segments=segs))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("subhue.cli.pipeline_stages.ensure_media", lambda _ws, _cfg: {"has_video": False})

    res = impl_refine_timing(video=None, work_dir=str(ws.run_dir), shots=False, freeze=True)
    assert res["zero_duration_count"] == 3
    assert res["repeat_loop_count"] == 1
    assert any("repeat-loop" in w for w in res.get("warnings", []))
    assert any("zero-duration" in w for w in res.get("warnings", []))


def test_resegment_repairs_or_marks_collapsed_zero_duration_clauses():
    seg = make_segment(
        "seg_0001",
        0,
        5000,
        "Hello world. Too bad.",
        words=[
            Word(text="Hello", start_ms=0, end_ms=500),
            Word(text="world.", start_ms=500, end_ms=1000),
            Word(text="Too", start_ms=2000, end_ms=2000),
            Word(text="bad.", start_ms=2000, end_ms=2000),
        ],
        ext={"alignment_status": "aligned", "aligner": "qwen3"},
    )
    ir = make_ir(segments=[seg])
    rep = resegment_ir(ir)
    assert rep.get("collapsed_repaired", 0) >= 1
    second = next(s for s in ir.segments if "Too bad" in s.text)
    assert second.end_ms > second.start_ms
    assert second.ext.get("alignment_status") == "interpolated"
    assert second.ext.get("align_note") == "collapsed_span"


def test_refine_timing_marks_segments_collapsed_by_overlap_trim():
    segs = [
        make_segment("seg_0001", 1000, 1100, "Ah!"),
        make_segment("seg_0002", 1000, 2000, "Wait"),
    ]
    ir = make_ir(segments=segs)
    rep = refine_timing(ir, lock_singing=True)
    assert rep["collapsed_by_trim"] == 1
    first = next(s for s in ir.segments if s.id == "seg_0001")
    assert first.end_ms == first.start_ms
    assert first.ext.get("alignment_status") == "interpolated"
    assert first.ext.get("align_note") == "collapsed_span"


def test_lint_ir_detects_stretched_word_and_sparse_long_gap():
    stretched = make_segment(
        "seg_0001",
        0,
        10640,
        "He takes this very",
        words=[
            Word(text="He", start_ms=0, end_ms=1440),
            Word(text="takes", start_ms=1440, end_ms=1600),
            Word(text="this", start_ms=1600, end_ms=1600),
            Word(text="very", start_ms=1600, end_ms=10640),
        ],
    )
    sparse = make_segment(
        "seg_0002",
        20000,
        36380,
        "Mhm. Yeah,",
        words=[
            Word(text="Mhm.", start_ms=20000, end_ms=20000),
            Word(text="Yeah,", start_ms=36380, end_ms=36380),
        ],
    )
    normal = make_segment(
        "seg_0003",
        40000,
        43000,
        "Normal speech line here",
        words=[
            Word(text="Normal", start_ms=40000, end_ms=40700),
            Word(text="speech", start_ms=40700, end_ms=41400),
            Word(text="line", start_ms=41400, end_ms=42100),
            Word(text="here", start_ms=42100, end_ms=43000),
        ],
    )
    res = lint_ir(make_ir(segments=[stretched, sparse, normal]))
    stretched_ids = {i["seg_id"] for i in res["issues"] if i["code"] == "STRETCHED_WORD"}
    assert stretched_ids == {"seg_0001", "seg_0002"}


def test_detect_shots_downscales_before_scdet(monkeypatch):
    captured: list[str] = []

    class _Proc:
        stderr = "lavfi.scd.time=1.25\nlavfi.scd.time=3.50\n"

    def _fake_run(_cfg, _tool, args, timeout=0):
        captured.extend(args)
        return _Proc()

    monkeypatch.setattr("subhue.media.ffmpeg.run_binary", _fake_run)
    shots = detect_shots("dummy.mp4", {})
    assert shots == [1250, 3500]
    vf_idx = captured.index("-vf") + 1
    assert captured[vf_idx].startswith("fps=10,scale=320:-2,scdet=")
    assert "-threads" in captured
