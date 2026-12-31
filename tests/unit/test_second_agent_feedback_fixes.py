from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest

from subhue.cli.common import parse_time_ms
from subhue.cli.io_cmd import _impl_export
from subhue.cli.io_preview import run_preview_frame
from subhue.cli.pipeline_stages import impl_resegment
from subhue.core.runner import ENV_GROUPS
from subhue.core.workspace import Workspace, write_json_atomic
from subhue.postprocess.layout import format_layout
from subhue.postprocess.resegment import apply_agent_resegment
from subhue.postprocess.timing import refine_timing
from subhue.providers.base import detect_keyterm_echoes, evaluate_keyterms
from subhue.schema.fx_plan import FxPlan
from subhue.schema.ir import MediaInfo, Segment, SourceInfo, TranscriptIR, Word
from subhue.schema.response import SubhueError


def _make_ir(segments: list[Segment], *, duration_ms: int = 60_000) -> TranscriptIR:
    return TranscriptIR(
        media=MediaInfo(
            file_name="talk.mp4",
            has_video=True,
            duration_ms=duration_ms,
            display_width=1920,
            display_height=1080,
            aspect_profile="landscape",
        ),
        source=SourceInfo(provider="qwen3-asr", model="qwen3-asr-1.7b", primary_language="en"),
        segments=segments,
    )


def _words(pairs: list[tuple[str, int, int]]) -> list[Word]:
    return [Word(text=t, start_ms=s, end_ms=e) for t, s, e in pairs]


def test_refine_timing_protects_agent_and_manual_cues_by_default() -> None:
    s_agent = Segment(
        id="seg_0001",
        start_ms=0,
        end_ms=3000,
        text="Hello world",
        words=_words([("Hello", 0, 500), ("world", 1500, 2000)]),
        ext={"resegment_strategy": "agent"},
    )
    s_manual = Segment(
        id="seg_0002",
        start_ms=4000,
        end_ms=7000,
        text="Keep together",
        words=_words([("Keep", 4000, 4500), ("together", 5500, 6000)]),
        ext={"align_note": "manual_timing"},
    )
    ir = _make_ir([s_agent, s_manual])
    rep = refine_timing(ir, pause_ms=300)
    assert rep["split_segments"] == 0
    assert rep["protected_agent_cues"] == 2
    assert rep["before_segments"] == 2
    assert rep["after_segments"] == 2

    # Explicit resplit=True overrides protection and records resplit_seg_ids.
    ir2 = _make_ir([s_agent.model_copy(deep=True)])
    rep2 = refine_timing(ir2, pause_ms=300, resplit=True)
    assert rep2["split_segments"] == 1
    assert rep2["resplit_seg_ids"] == ["seg_0001"]


def test_agent_groups_enforces_full_contiguous_coverage() -> None:
    seg = Segment(
        id="seg_0001",
        start_ms=0,
        end_ms=4000,
        text="one two three four",
        words=_words([("one", 0, 500), ("two", 600, 1000), ("three", 1100, 1600), ("four", 1700, 2200)]),
    )
    # Missing leading word
    with pytest.raises(SubhueError, match="start at global word index 0"):
        apply_agent_resegment(_make_ir([seg.model_copy(deep=True)]), {"groups": [{"from": 1, "to": 3}]})
    # Gap in middle
    with pytest.raises(SubhueError, match="missing word"):
        apply_agent_resegment(
            _make_ir([seg.model_copy(deep=True)]),
            {"groups": [{"from": 0, "to": 0}, {"from": 2, "to": 3}]},
        )
    # Missing trailing word
    with pytest.raises(SubhueError, match="end at global word index 3"):
        apply_agent_resegment(_make_ir([seg.model_copy(deep=True)]), {"groups": [{"from": 0, "to": 2}]})
    # Complete coverage succeeds
    ir_ok = _make_ir([seg.model_copy(deep=True)])
    res = apply_agent_resegment(ir_ok, {"groups": [{"from": 0, "to": 1}, {"from": 2, "to": 3}]})
    assert res["after_segments"] == 2


def test_parse_time_ms_supports_explicit_ms_suffix() -> None:
    assert parse_time_ms("12500ms") == 12500
    assert parse_time_ms("12.5s") == 12500
    assert parse_time_ms("12.5") == 12500
    assert parse_time_ms("01:02.500") == 62500


def test_preview_frame_rejects_out_of_range_times_with_bad_range(tmp_path: Path) -> None:
    video = tmp_path / "talk.mp4"
    video.write_bytes(b"v" * 32)
    ws = Workspace.create(tmp_path, video)
    ir = _make_ir([Segment(id="seg_0001", start_ms=0, end_ms=2000, text="Hi")], duration_ms=10_000)
    rendered_info = {
        "rendered": {"ass_text": "", "play_res": {"x": 1920, "y": 1080}},
        "plan": FxPlan(),
        "font_files": [],
        "font_check": {"missing_fonts": [], "missing_glyphs": []},
        "warnings": [],
        "degraded": False,
    }
    with pytest.raises(SubhueError) as exc_info:
        run_preview_frame(ws, {}, "07_formatted", ir, rendered_info, times="1000,2000")
    assert exc_info.value.error_code == "BAD_RANGE"
    assert exc_info.value.details["sample_times_ms"] == [1_000_000, 2_000_000]


def test_format_layout_does_not_absorb_gap_over_long_cue_threshold() -> None:
    s1 = Segment(id="seg_0001", start_ms=0, end_ms=6880, text="Almost seven seconds long line.")
    s2 = Segment(id="seg_0002", start_ms=7015, end_ms=9000, text="Next cue.")
    ir = _make_ir([s1, s2])
    rep = format_layout(ir, flicker_gap_ms=200)
    assert rep["absorbed_gaps"] == 0
    assert ir.segments[0].end_ms == 6880


def test_keyterm_echo_excluded_from_hit_count() -> None:
    keyterms = ["Hinamatsuri", "Nitta", "Anzu", "Hitomi", "Sabu"]
    segs = [
        ("seg_0001", "Today we talk about normal comedy.", 0, 2000, 0.9),
        ("seg_0002", "Hinamatsuri Nitta Anzu Hitomi Sabu", 55000, 58000, 0.4),
    ]
    echoes = detect_keyterm_echoes(keyterms, segs, media_duration_ms=60_000)
    echo_ids = {str(e["seg_id"]) for e in echoes}
    assert "seg_0002" in echo_ids
    filtered = [(sid, txt) for sid, txt, *_ in segs if sid not in echo_ids]
    kt = evaluate_keyterms(keyterms, filtered)
    assert kt["keyterms_hit"] == []
    assert len(kt["keyterms_missed"]) == 5


def test_resegment_commentary_style_and_agent_dry_run_cues_preview(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    video = tmp_path / "talk.mp4"
    video.write_bytes(b"v" * 64)
    ws = Workspace.create(tmp_path, video)
    seg = Segment(
        id="seg_0001",
        start_ms=0,
        end_ms=4000,
        text="alpha beta gamma delta",
        words=_words([("alpha", 0, 500), ("beta", 1100, 1600), ("gamma", 1700, 2200), ("delta", 2300, 2800)]),
    )
    ws.write_stage("04_aligned", _make_ir([seg]))

    # commentary style raises defaults to pause_ms=700, max_duration_ms=7500.
    res = impl_resegment(str(video), None, style="commentary", dry_run=True)
    assert res["pause_ms"] == 700
    assert res["max_duration_ms"] == 7500

    # agent --apply --dry-run includes cues_preview.
    bfile = tmp_path / "b.json"
    write_json_atomic(bfile, {"base_revision": 0, "groups": [{"from": 0, "to": 1}, {"from": 2, "to": 3}]})
    res_agent = impl_resegment(str(video), None, strategy="agent", apply_path=str(bfile), dry_run=True)
    assert len(res_agent["cues_preview"]) == 2
    assert res_agent["cues_preview"][0]["word_count"] == 2


def test_export_plain_name_omits_fansub_suffix(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    video = tmp_path / "Essay Video.mp4"
    video.write_bytes(b"v" * 32)
    ws = Workspace.create(tmp_path, video)
    ir = _make_ir([Segment(id="seg_0001", start_ms=0, end_ms=2000, text="Hello", translations={"zh-CN": "你好"})])
    ws.write_stage("07_formatted", ir)
    fake_render = {
        "rendered": {"ass_text": "[Script Info]\n", "stats": {}, "play_res": {"x": 1920, "y": 1080}},
        "plan": FxPlan(display_mode="bilingual", bilingual_order="tr_top", translation_language="zh-CN"),
        "font_check": {"ok": True, "missing_fonts": [], "missing_glyphs": []},
        "degraded": False,
        "warnings": [],
    }
    with patch("subhue.cli.io_cmd._render_with_font_check", return_value=fake_render):
        res = _impl_export(str(video), None, format="ass", plain_name=True)
    assert Path(res["files"]["ass"]).name == "Essay Video.ass"


def test_local_asr_env_pins_pyav_below_19() -> None:
    assert "av<19" in ENV_GROUPS["local-asr"]["packages"]


def test_normalize_compare_text_handles_numbers_and_contractions() -> None:
    from subhue.cli.pipeline_cmd import _normalize_compare_text

    assert _normalize_compare_text("Over 1,600 games, don't stop!") == "over 1600 games do not stop"
    assert _normalize_compare_text("It's gonna be two days.") == "it is going to be 2 days"


def test_start_async_records_python_executable(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from subhue.core.jobs import start_async

    class _DummyProc:
        pid = 54321

    monkeypatch.setattr("subhue.core.jobs.subprocess.Popen", lambda *_a, **_kw: _DummyProc())
    job = start_async(tmp_path, ["version"])
    assert job["python_executable"]
    assert job["last_phase"] == "spawning"
