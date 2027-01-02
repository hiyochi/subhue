from __future__ import annotations

import json
from pathlib import Path

import pytest

from subhue.cli import align_cmd, edit_cmd, fx_cmd, io_cmd, pipeline_cmd, plan_cmd
from subhue.core.workspace import Workspace
from subhue.postprocess.linter import lint_ir
from subhue.providers.base import evaluate_keyterms
from subhue.schema.ir import MediaInfo, Segment, SourceInfo, TranscriptIR, Word


def _make_ir(segments: list[Segment], *, duration_ms: int = 30_000) -> TranscriptIR:
    return TranscriptIR(
        media=MediaInfo(
            file_name="demo.mp4",
            duration_ms=duration_ms,
            coded_width=1920,
            coded_height=1080,
            display_width=1920,
            display_height=1080,
            fps=30.0,
            aspect_profile="landscape",
        ),
        source=SourceInfo(provider="qwen3-asr", model="Qwen/Qwen3-ASR-0.6B", primary_language="en"),
        segments=segments,
    )


def _create_ws(tmp_path: Path) -> Workspace:
    video = tmp_path / "demo.mp4"
    video.write_bytes(b"fake-video")
    return Workspace.create(tmp_path, video)


def test_view_compact_with_words_and_non_compact(tmp_path: Path, monkeypatch):
    ws = _create_ws(tmp_path)
    seg = Segment(
        id="seg_0001",
        start_ms=240,
        end_ms=1860,
        text="Have you ever",
        words=[
            Word(text="Have", start_ms=240, end_ms=500),
            Word(text="you", start_ms=510, end_ms=900),
            Word(text="ever", start_ms=910, end_ms=1860),
        ],
    )
    ws.write_stage("04_aligned", _make_ir([seg]))
    monkeypatch.setattr(edit_cmd, "workspace_required", lambda _v, _w: ws)

    compact_no_words = edit_cmd._impl_view(None, str(ws.run_dir), compact=True)
    assert "words" not in compact_no_words["segments"][0]

    compact_words = edit_cmd._impl_view(None, str(ws.run_dir), compact=True, with_words=True)
    assert compact_words["segments"][0]["words"] == [
        ["Have", 240, 500],
        ["you", 510, 900],
        ["ever", 910, 1860],
    ]

    full_words = edit_cmd._impl_view(None, str(ws.run_dir), compact=False, with_words=True)
    assert full_words["segments"][0]["words"][0]["text"] == "Have"
    assert full_words["segments"][0]["words"][0]["start_ms"] == 240


def test_export_json_and_jsonl_contract(tmp_path: Path, monkeypatch):
    ws = _create_ws(tmp_path)
    seg = Segment(
        id="seg_0001",
        start_ms=240,
        end_ms=1860,
        text="Have you ever",
        translations={"zh-CN": "你有没有"},
        words=[Word(text="Have", start_ms=240, end_ms=500)],
    )
    ws.write_stage("04_aligned", _make_ir([seg]))
    monkeypatch.setattr(io_cmd, "workspace_required", lambda _v, _w: ws)
    monkeypatch.setattr(io_cmd, "project_dir", lambda: tmp_path)
    monkeypatch.setattr(
        io_cmd,
        "_render_with_font_check",
        lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("should not render ASS for JSON/JSONL")),
    )

    out_json = tmp_path / "out.json"
    res_json = io_cmd._impl_export(None, str(ws.run_dir), format="json", out=str(out_json))
    assert res_json["ok"] is True
    assert res_json["with_words"] is True
    raw_bytes = out_json.read_bytes()
    assert not raw_bytes.startswith(b"\xef\xbb\xbf")
    doc = json.loads(raw_bytes.decode("utf-8"))
    assert doc["schema_version"] == "1.0.0"
    assert doc["segments"][0]["translation"] == "你有没有"
    assert doc["segments"][0]["words"] == [{"text": "Have", "start_ms": 240, "end_ms": 500}]

    out_jsonl = tmp_path / "out.jsonl"
    res_jsonl = io_cmd._impl_export(
        None, str(ws.run_dir), format="jsonl", out=str(out_jsonl), with_words=True, compact_words=True
    )
    assert res_jsonl["compact_words"] is True
    lines = out_jsonl.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    row = json.loads(lines[0])
    assert row["words"] == [["Have", 240, 500]]

    out_no_words = tmp_path / "no_words.jsonl"
    io_cmd._impl_export(None, str(ws.run_dir), format="jsonl", out=str(out_no_words), with_words=False)
    row_no_words = json.loads(out_no_words.read_text(encoding="utf-8").strip())
    assert "words" not in row_no_words


def test_linter_flags_long_speech_cue():
    ir = _make_ir(
        [
            Segment(id="seg_0001", start_ms=0, end_ms=13_500, text="Long chunk of speech.", kind="speech"),
            Segment(id="seg_0002", start_ms=14_000, end_ms=18_500, text="Normal cue.", kind="speech"),
        ]
    )
    res = lint_ir(ir)
    long_issues = [i for i in res["issues"] if i["code"] == "SPEECH_LONG_CUE"]
    assert [i["seg_id"] for i in long_issues] == ["seg_0001"]
    assert long_issues[0]["severity"] == "warning"


def test_evaluate_keyterms_hits_misses_and_suspects():
    res = evaluate_keyterms(
        ["FromSoftware", "Yharnam", "Lordran", "Sekiro"],
        [
            ("seg_0001", "FromSoftware made Yarnham and Lorden."),
            ("seg_0002", "Nothing else matches here."),
        ],
    )
    assert res["keyterms_hit"] == ["FromSoftware"]
    assert res["keyterms_missed"] == ["Yharnam", "Lordran", "Sekiro"]
    suspect_terms = {s["term"]: s for s in res["keyterms_suspects"]}
    assert suspect_terms["Yharnam"]["seg_id"] == "seg_0001"
    assert "arnham" in suspect_terms["Yharnam"]["candidate"].lower()
    assert suspect_terms["Lordran"]["seg_id"] == "seg_0001"


def test_plan_model_guidance_for_long_qwen_06b(monkeypatch):
    monkeypatch.setattr(
        plan_cmd,
        "models_status",
        lambda _cfg: {"models": {"qwen3-asr-1.7b": {"cached": True}}},
    )
    mg = plan_cmd._build_model_guidance(
        cfg={"defaults": {}},
        provider="qwen3-asr",
        profile={},
        media_summary={"duration_ms": 436_000},
    )
    assert mg is not None
    assert mg["selected_model"] == "Qwen/Qwen3-ASR-0.6B"
    assert mg["recommended_model"] == "Qwen/Qwen3-ASR-1.7B"
    assert mg["qwen_1_7b_cached"] is True
    assert mg["needs_resegment"] is True
    assert mg["estimated_raw_chunks"] == 30
    assert any("resegment" in n for n in mg["notes"])
    assert any("1.7b" in n.lower() for n in mg["notes"])


def test_align_warns_on_chunk_level_speech_and_chains_resegment(tmp_path: Path, monkeypatch):
    ws = _create_ws(tmp_path)
    long_seg = Segment(
        id="seg_0001",
        start_ms=0,
        end_ms=13_000,
        text="First sentence ends here. Second sentence follows right after.",
        kind="speech",
        words=[
            Word(text="First", start_ms=0, end_ms=500),
            Word(text="sentence", start_ms=520, end_ms=1200),
            Word(text="ends", start_ms=1220, end_ms=1600),
            Word(text="here.", start_ms=1620, end_ms=2000),
            Word(text="Second", start_ms=3000, end_ms=3600),
            Word(text="sentence", start_ms=3620, end_ms=4400),
            Word(text="follows", start_ms=4420, end_ms=5200),
            Word(text="right", start_ms=5220, end_ms=6000),
            Word(text="after.", start_ms=6020, end_ms=13000),
        ],
    )
    ws.write_stage("01_raw", _make_ir([long_seg]))
    monkeypatch.setattr(align_cmd, "workspace_required", lambda _v, _w: ws)
    monkeypatch.setattr(align_cmd, "project_dir", lambda: tmp_path)
    monkeypatch.setattr(align_cmd, "_ensure_media", lambda _ws, _cfg: {"has_video": False})
    monkeypatch.setattr(align_cmd, "run_alignment", lambda *_a, **_kw: {"aligner": "qwen3", "aligned": 1})

    res = align_cmd._impl_align(None, str(ws.run_dir), vocal_sep=False)
    assert res["segment_stats"]["needs_resegment"] is True
    assert "resegment" in res["next"]
    assert any("resegment" in w for w in res["warnings"])

    monkeypatch.setattr(
        "subhue.cli.pipeline_stages.workspace_required",
        lambda _v, _w: ws,
    )
    res_chained = align_cmd._impl_align(None, str(ws.run_dir), vocal_sep=False, resegment=True)
    assert res_chained["resegment"]["after_segments"] >= 2
    assert "warnings" not in res_chained or not any("chunk-level speech" in w for w in res_chained["warnings"])


def test_suggest_fx_avoid_bottom_raises_safe_zone(tmp_path: Path, monkeypatch):
    ws = _create_ws(tmp_path)
    ws.write_stage("04_aligned", _make_ir([Segment(id="seg_0001", start_ms=0, end_ms=2000, text="Hello")]))
    monkeypatch.setattr(fx_cmd, "workspace_required", lambda _v, _w: ws)
    monkeypatch.setattr(fx_cmd, "project_dir", lambda: tmp_path)
    monkeypatch.setattr(
        fx_cmd,
        "build_fx_suggestion",
        lambda *_a, **_kw: {
            "recommended_preset": "landscape",
            "preset_path": "landscape.json",
            "reason": "test",
            "palette": {},
            "font_selection": {},
            "segment_roles": {},
            "role_stats": {},
            "review_items": [],
            "adjustments": [],
            "warnings": [],
            "fx_plan": {"version": "1.0.0", "safe_zones": {"top": 36, "bottom": 48, "left": 48, "right": 48}},
        },
    )
    monkeypatch.setattr(
        fx_cmd,
        "_check_plan_fonts",
        lambda *_a, **_kw: {"resolved": {}, "missing_fonts": [], "missing_glyphs": []},
    )
    monkeypatch.setattr(
        fx_cmd,
        "font_search_dirs",
        lambda *_a, **_kw: [],
    )
    out_plan = tmp_path / "fx_plan.json"
    res = fx_cmd._impl_suggest_fx(None, str(ws.run_dir), sample_frames=False, out=str(out_plan), avoid_bottom=110)
    assert res["fx_plan"]["safe_zones"]["bottom"] == 110
    assert json.loads(out_plan.read_text(encoding="utf-8"))["safe_zones"]["bottom"] == 110
    assert any("--avoid-bottom" in a for a in res["adjustments"])

    # Does not shrink an existing larger safe_zones.bottom
    res_lower = fx_cmd._impl_suggest_fx(None, str(ws.run_dir), sample_frames=False, avoid_bottom=20)
    assert res_lower["fx_plan"]["safe_zones"]["bottom"] == 48
    assert not any("--avoid-bottom" in a for a in res_lower["adjustments"])

    # Manifest persists compact fx_plan usage summary & sha256
    manifest = ws.load_manifest()
    assert manifest["fx_plan"]["action"] == "suggest_fx"
    assert manifest["fx_plan"]["summary"]["strip_trailing_punct"] is True
    assert manifest["fx_plan"]["summary"]["translation_color_mode"] == "solid"


def test_plan_model_guidance_for_short_qwen_utterance(monkeypatch):
    monkeypatch.setattr(
        plan_cmd,
        "models_status",
        lambda _cfg: {"models": {"qwen3-asr-1.7b": {"cached": True}}},
    )
    mg = plan_cmd._build_model_guidance(
        cfg={"defaults": {}},
        provider="qwen3-asr",
        profile={"aligner": "qwen3", "model": "qwen3-asr-1.7b"},
        media_summary={"duration_ms": 44_907},
    )
    assert mg is not None
    assert mg["asr_chunk_count"] == 1
    assert mg["segmentation_level"] == "utterance"
    assert mg["requires_word_alignment"] is True
    assert mg["needs_resegment"] is True
    assert mg["recommended_next"] == "align --aligner qwen3 --resegment"
    assert mg["estimated_raw_chunks"] is None


def test_transcribe_next_action_uses_profile_aligner_before_freeze(tmp_path: Path, monkeypatch):
    from typing import ClassVar

    from subhue.providers.base import ProviderOutput, ProviderSegment

    video = tmp_path / "short.mp4"
    video.write_bytes(b"v" * 32)
    ws = Workspace.create(tmp_path, video)
    media = {
        "file_name": video.name,
        "coded_width": 1920,
        "coded_height": 1080,
        "display_width": 1920,
        "display_height": 1080,
        "duration_ms": 44_907,
        "has_video": True,
        "fingerprint": ws.manifest["video"]["fingerprint"],
    }
    ws.set_media(media)

    class _FakeProvider:
        name = "qwen3-asr"
        capabilities: ClassVar[dict[str, bool]] = {"has_word_timestamps": False}

        def transcribe(self, _ctx):
            return ProviderOutput(
                provider="qwen3-asr",
                model="Qwen/Qwen3-ASR-1.7B",
                modality="audio",
                primary_language="en",
                segments=[ProviderSegment(start_ms=0, end_ms=44_907, text="Hello world this is a long clip.")],
                capabilities={"has_word_timestamps": False},
                report={"raw_segments": 1},
            )

    monkeypatch.setattr(pipeline_cmd, "project_dir", lambda: tmp_path)
    monkeypatch.setattr(pipeline_cmd, "_ensure_media", lambda _ws, _cfg: media)
    monkeypatch.setattr(pipeline_cmd, "_provider_for", lambda _name, _cfg: _FakeProvider())
    monkeypatch.setattr(
        pipeline_cmd,
        "_resolve_profile_cfg",
        lambda *_a, **_kw: (
            "commentary",
            {
                "provider": "qwen3-asr",
                "provider_chain": ["qwen3-asr"],
                "modality": "audio",
                "vocal_sep": False,
                "align_mode": "direct",
                "aligner": "qwen3",
                "selected_tier": "local",
                "selection_reason": "test",
            },
            [],
        ),
    )

    res = pipeline_cmd._impl_transcribe(
        video=str(video),
        work_dir=str(ws.run_dir),
        profile_arg="commentary",
        provider="qwen3-asr",
    )
    assert res["next_action"] == {
        "command": "align",
        "args": {"aligner": "qwen3", "resegment": True},
        "reason": "single_long_segment_without_word_timestamps",
    }
    assert "align --aligner qwen3 --resegment" in res["next"]
    assert "align --aligner ctc" not in res["next"]
    assert res["next"].index("align") < res["next"].index("refine-timing")


def test_fx_plan_safe_defaults():
    from subhue.schema.fx_plan import FxPlan

    plan = FxPlan()
    assert plan.strip_trailing_punct is True
    assert plan.replace_inner_cjk_punct is True
    assert plan.glow_fx is False
    assert plan.translation_style.color_mode == "solid"
    assert plan.translation_style.fallback_color == "#FFFFFF"


def test_agent_resegment_prepare_and_apply_splits_and_groups(tmp_path: Path, monkeypatch):
    from subhue.cli.pipeline_stages import impl_resegment

    ws = _create_ws(tmp_path)
    s1 = Segment(
        id="seg_0014",
        start_ms=35360,
        end_ms=38560,
        text="once you've started",
        language="en",
        kind="speech",
        words=[
            Word(text="once", start_ms=35360, end_ms=35700),
            Word(text="you've", start_ms=35700, end_ms=36100),
            Word(text="started", start_ms=36100, end_ms=36600),
        ],
        ext={"alignment_status": "aligned", "aligner": "qwen3"},
    )
    s2 = Segment(
        id="seg_0015",
        start_ms=38560,
        end_ms=41600,
        text="playing? I think so",
        language="en",
        kind="speech",
        words=[
            Word(text="playing?", start_ms=38560, end_ms=39100),
            Word(text="I", start_ms=39300, end_ms=39450),
            Word(text="think", start_ms=39450, end_ms=39900),
            Word(text="so", start_ms=39900, end_ms=40400),
        ],
        ext={"alignment_status": "aligned", "aligner": "qwen3"},
    )
    ws.write_stage("04_aligned", _make_ir([s1, s2], duration_ms=45_000))
    monkeypatch.setattr("subhue.cli.pipeline_stages.workspace_required", lambda _v, _w: ws)

    prep = impl_resegment(None, str(ws.run_dir), strategy="agent", prepare=True)
    assert prep["mode"] == "prepare"
    assert prep["segment_count"] == 2
    assert prep["segments"][1]["words"][0] == {
        "i": 0,
        "g": 3,
        "text": "playing?",
        "start_ms": 38560,
        "end_ms": 39100,
    }

    # Cross-segment regrouping moves "playing?" back onto sentence 1 while preserving word timestamps.
    bounds_groups = tmp_path / "groups.json"
    bounds_groups.write_text(
        json.dumps(
            {
                "base_revision": 0,
                "groups": [
                    {"from": ["seg_0014", 0], "to": ["seg_0015", 0]},
                    {"from": ["seg_0015", 1], "to": ["seg_0015", 3]},
                ],
            }
        ),
        encoding="utf-8",
    )
    res_groups = impl_resegment(None, str(ws.run_dir), strategy="agent", apply_path=str(bounds_groups))
    assert res_groups["strategy"] == "agent"
    assert res_groups["after_segments"] == 2
    ir_after = ws.load_stage("04_aligned")
    assert ir_after.segments[0].text == "once you've started playing?"
    assert (ir_after.segments[0].start_ms, ir_after.segments[0].end_ms) == (35360, 39100)
    assert ir_after.segments[1].text == "I think so"
    assert (ir_after.segments[1].start_ms, ir_after.segments[1].end_ms) == (39300, 40400)
    assert ir_after.segments[0].ext["alignment_status"] == "aligned"
    assert ir_after.segments[0].ext["aligner"] == "qwen3"

    # Per-segment splits mode splits a single cue deterministically.
    seg_id = ir_after.segments[0].id
    bounds_splits = tmp_path / "splits.json"
    bounds_splits.write_text(
        json.dumps({"base_revision": ir_after.revision, "splits": [{"seg_id": seg_id, "split_before_words": [2]}]}),
        encoding="utf-8",
    )
    res_splits = impl_resegment(None, str(ws.run_dir), strategy="agent", apply_path=str(bounds_splits))
    assert res_splits["after_segments"] == 3
    assert ws.load_stage("04_aligned").segments[0].text == "once you've"
    assert ws.load_stage("04_aligned").segments[1].text == "started playing?"


def test_plan_short_video_guidance():
    g_comm = plan_cmd._build_short_video_guidance(
        profile_name="commentary",
        media_summary={"duration_ms": 44_907},
        offline=False,
        no_host_audio=False,
        allow_cloud_upload=True,
    )
    assert g_comm is not None
    assert g_comm["recommended_tier"] == "host_agent"
    assert g_comm["recommended_modality"] == "audio+keyframes"

    g_speech = plan_cmd._build_short_video_guidance(
        profile_name="speech",
        media_summary={"duration_ms": 30_000},
        offline=False,
        no_host_audio=False,
        allow_cloud_upload=True,
    )
    assert g_speech is not None
    assert g_speech["recommended_tier"] == "host_agent"
    assert g_speech["recommended_modality"] == "audio"

    g_offline = plan_cmd._build_short_video_guidance(
        profile_name="commentary",
        media_summary={"duration_ms": 30_000},
        offline=True,
        no_host_audio=False,
        allow_cloud_upload=True,
    )
    assert g_offline is not None
    assert g_offline["recommended_tier"] == "local"

    assert (
        plan_cmd._build_short_video_guidance(
            profile_name="commentary",
            media_summary={"duration_ms": 180_000},
            offline=False,
            no_host_audio=False,
            allow_cloud_upload=True,
        )
        is None
    )


def test_stats_command_aggregates_metrics_and_handles_legacy(tmp_path: Path, monkeypatch):
    from subhue.cli.common import record_stage_metric
    from subhue.cli.workspace_cmd import _impl_stats

    ws = _create_ws(tmp_path)
    monkeypatch.setattr("subhue.cli.common.workspace_required", lambda _v, _w: ws)

    # Works cleanly on legacy workspace with no metrics recorded
    empty_stats = _impl_stats(None, str(ws.run_dir))
    assert empty_stats["ok"] is True
    assert empty_stats["events_recorded"] == 0
    assert empty_stats["cli_total_ms"] == 0
    assert empty_stats["stages"] == {}

    record_stage_metric(ws, "transcribe", duration_ms=15_000, media_duration_ms=45_000)
    record_stage_metric(ws, "align", duration_ms=9_000, media_duration_ms=45_000)
    record_stage_metric(ws, "resegment", duration_ms=250)
    stats = _impl_stats(None, str(ws.run_dir))
    assert stats["events_recorded"] == 3
    assert stats["cli_total_ms"] == 24_250
    assert stats["stages"]["transcribe"]["last_rtf"] == pytest.approx(0.3333, rel=1e-3)
    assert stats["stages"]["align"]["count"] == 1
    assert len(stats["inter_command_gaps_ms"]) == 2

    record_stage_metric(
        ws,
        "transcribe",
        duration_ms=10_000,
        media_duration_ms=45_000,
        extra={"model_load_ms": 2_500, "inference_ms": 6_800, "worker_ms": 9_300, "peak_vram_mb": 4_120.5},
    )
    record_stage_metric(
        ws,
        "align",
        duration_ms=5_000,
        media_duration_ms=45_000,
        extra={"audio_extract_ms": 400, "model_load_ms": 1_200, "inference_ms": 3_100, "peak_vram_mb": 2_048.0},
    )
    stats_w = _impl_stats(None, str(ws.run_dir))
    assert stats_w["worker_summary"] == {
        "model_load_ms": 3_700,
        "inference_ms": 9_900,
        "audio_extract_ms": 400,
        "worker_ms": 9_300,
        "peak_vram_mb": 4_120.5,
    }
    assert stats_w["stages"]["align"]["audio_extract_ms"] == 400


def test_lint_unbalanced_quotes_and_fx_plan_safety_hints():
    from subhue.postprocess.linter import lint_fx_plan
    from subhue.schema.fx_plan import FxPlan

    ir = _make_ir(
        [
            Segment(
                id="seg_0001",
                start_ms=0,
                end_ms=3000,
                text="What makes these games so addictive?”",
                kind="speech",
                translations={"zh-CN": "为什么让人上瘾？"},
            )
        ]
    )
    lint = lint_ir(ir)
    assert any(i["code"] == "UNBALANCED_QUOTES" and i["severity"] == "info" for i in lint["issues"])

    risky_plan = FxPlan(
        font="Segoe UI",
        translation_font="Microsoft YaHei",
        glow_fx=True,
        strip_trailing_punct=False,
        replace_inner_cjk_punct=False,
        translation_style={"color_mode": "solid", "fallback_color": "#FFE4A8"},
    )
    fx_codes = {i["code"] for i in lint_fx_plan(ir, risky_plan)}
    assert {
        "FX_SPEECH_GLOW",
        "FX_TRANSLATION_COLOR",
        "FX_SYSTEM_DEFAULT_FONT",
        "FX_PUNCT_CLEANUP_OFF",
    }.issubset(fx_codes)
    assert all(i["severity"] == "info" for i in lint_fx_plan(ir, risky_plan))

    # Clean non-singing Chinese bilingual FxPlan (tr_top, matching landscape.json) emits zero safety hints.
    assert lint_fx_plan(ir, FxPlan(bilingual_order="tr_top")) == []
    # Bare FxPlan() defaults to orig_top, which emits an informational order reminder on non-singing zh bilingual.
    default_issues = lint_fx_plan(ir, FxPlan())
    assert [i["code"] for i in default_issues] == ["FX_ORIG_TOP_NON_SINGING"]
    assert default_issues[0]["severity"] == "info"


def test_fx_plan_baseline_drift_elevated_margin_and_verify(tmp_path: Path):
    from subhue.cli.common import record_fx_plan_usage
    from subhue.cli.plan_cmd import _impl_verify
    from subhue.postprocess.linter import lint_fx_plan
    from subhue.schema.fx_plan import FxPlan

    video = tmp_path / "essay.mp4"
    video.write_bytes(b"v" * 32)
    ws = Workspace.create(tmp_path, video)
    ir = _make_ir(
        [
            Segment(
                id="seg_0001",
                start_ms=0,
                end_ms=3000,
                text="Have you ever asked yourself",
                kind="speech",
                translations={"zh-CN": "你有没有问过自己"},
            )
        ]
    )
    ws.write_stage("07_formatted", ir)

    baseline_plan = FxPlan(
        bilingual_order="tr_top",
        font="Nunito",
        translation_font="WenYuan Rounded SC",
        strip_trailing_punct=True,
        replace_inner_cjk_punct=True,
        fade_in_ms=120,
        fade_out_ms=120,
        safe_zones={"top": 32, "bottom": 32, "left": 80, "right": 80},
        orig_style={"margin_v": 0, "font_size": 40},
        translation_style={"margin_v": 0, "font_size": 60},
    )
    baseline_path = tmp_path / "baseline.json"
    baseline_path.write_text(baseline_plan.model_dump_json(), encoding="utf-8")
    record_fx_plan_usage(ws, "suggest_fx", str(baseline_path), baseline_plan)

    drifted_plan = FxPlan(
        font="Arial",
        translation_font="Source Han Sans CN",
        strip_trailing_punct=False,
        replace_inner_cjk_punct=False,
        fade_in_ms=0,
        fade_out_ms=0,
        safe_zones={"top": 32, "bottom": 40, "left": 80, "right": 80},
        orig_style={"margin_v": 204, "font_size": 42},
        translation_style={"margin_v": 204, "font_size": 64},
    )
    drifted_path = tmp_path / "drifted.json"
    drifted_path.write_text(drifted_plan.model_dump_json(), encoding="utf-8")
    record_fx_plan_usage(ws, "export", str(drifted_path), drifted_plan)

    ws.load_manifest()
    assert ws.manifest["fx_plan"]["action"] == "export"
    assert ws.manifest["fx_plan_baseline"]["action"] == "suggest_fx"
    assert ws.manifest["fx_plan_baseline"]["summary"]["orig_style.margin_v"] == 0
    assert ws.manifest["fx_plan"]["summary"]["orig_style.margin_v"] == 204

    # Matching baseline produces zero drift or margin warnings.
    assert lint_fx_plan(ir, baseline_plan, baseline=ws.manifest["fx_plan_baseline"]) == []

    # Without baseline, elevated margins still trigger FX_ELEVATED_MARGIN, while presets stay quiet.
    no_base_issues = lint_fx_plan(ir, drifted_plan)
    assert any(i["code"] == "FX_ELEVATED_MARGIN" and i["severity"] == "warning" for i in no_base_issues)
    concert_plan = FxPlan(orig_style={"margin_v": 62}, translation_style={"margin_v": 0})
    assert not any(i["code"] == "FX_ELEVATED_MARGIN" for i in lint_fx_plan(ir, concert_plan))
    portrait_ir = ir.model_copy(
        update={
            "media": ir.media.model_copy(
                update={"aspect_profile": "portrait", "display_width": 1080, "display_height": 1920}
            )
        }
    )
    portrait_plan = FxPlan(
        safe_zones={"top": 80, "bottom": 520, "left": 40, "right": 96},
        orig_style={"margin_v": 6},
        translation_style={"margin_v": 0},
    )
    assert not any(i["code"] == "FX_ELEVATED_MARGIN" for i in lint_fx_plan(portrait_ir, portrait_plan))

    # verify surfaces FX_BASELINE_DRIFT + FX_ELEVATED_MARGIN as review_items (non-blocking needs_review).
    ver_drift = _impl_verify(work_dir=str(ws.run_dir), fx_plan=str(drifted_path), strict=True)
    review_codes = {i["code"] for i in ver_drift["review_items"]}
    assert {"FX_BASELINE_DRIFT", "FX_ELEVATED_MARGIN"}.issubset(review_codes)
    assert ver_drift["delivery_status"] == "needs_review"
    drift_item = next(i for i in ver_drift["review_items"] if i["code"] == "FX_BASELINE_DRIFT")
    drift_fields = {d["field"] for d in drift_item["diffs"]}
    assert {
        "font",
        "translation_font",
        "strip_trailing_punct",
        "replace_inner_cjk_punct",
        "orig_style.margin_v",
        "translation_style.margin_v",
        "safe_zones.bottom",
        "fade_in_ms",
    }.issubset(drift_fields)

    ver_clean = _impl_verify(work_dir=str(ws.run_dir), fx_plan=str(baseline_path), strict=True)
    assert not any(i["code"] in {"FX_BASELINE_DRIFT", "FX_ELEVATED_MARGIN"} for i in ver_clean["review_items"])
    assert ver_clean["delivery_status"] == "ready"


def test_worker_execute_request_attaches_worker_ms(monkeypatch):
    from subhue.core import worker

    monkeypatch.setitem(worker.TASKS, "_test_dummy_task", lambda _p: {"value": 42})
    resp, ok = worker._execute_request("dummy", json.dumps({"task": "_test_dummy_task", "payload": {}}))
    assert ok is True
    assert resp["value"] == 42
    assert isinstance(resp["worker_metrics"]["worker_ms"], int)
    assert resp["worker_metrics"]["worker_ms"] >= 0


def test_export_default_path_next_to_video_and_overwrite_guard(tmp_path: Path, monkeypatch):
    from subhue.schema.response import SubhueError

    video_dir = tmp_path / "media"
    video_dir.mkdir()
    proj_dir = tmp_path / "proj"
    proj_dir.mkdir()
    video = video_dir / "essay.mp4"
    video.write_bytes(b"v" * 32)
    ws = Workspace.create(proj_dir, video)
    ir = _make_ir(
        [Segment(id="seg_0001", start_ms=0, end_ms=2000, text="Hello world", translations={"zh-CN": "你好世界"})]
    )
    ws.write_stage("06_translated", ir)
    monkeypatch.setattr(io_cmd, "project_dir", lambda: proj_dir)
    monkeypatch.setattr(io_cmd, "workspace_required", lambda _v, _w: ws)

    res = io_cmd._impl_export(str(video), None, format="ass")
    expected = proj_dir / "essay.ensc.ass"
    assert Path(res["files"]["ass"]) == expected
    assert expected.is_file()

    # Second export without --overwrite raises OUTPUT_EXISTS
    with pytest.raises(SubhueError) as exc_mod:
        io_cmd._impl_export(str(video), None, format="ass")
    assert exc_mod.value.error_code == "OUTPUT_EXISTS"

    # --overwrite replaces existing deliverable
    res_ov = io_cmd._impl_export(str(video), None, format="ass", overwrite=True)
    assert Path(res_ov["files"]["ass"]) == expected

    # --editable stays inside workspace exports/
    res_ed = io_cmd._impl_export(str(video), None, format="ass", editable=True)
    assert Path(res_ed["files"]["ass"]) == ws.run_dir / "exports" / "essay.ass"
