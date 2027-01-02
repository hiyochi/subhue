from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from subhue.align.reconcile import propose_matches
from subhue.cli import edit_cmd, env_cmd, pipeline_stages
from subhue.core import jobs, runner
from subhue.core.workers.align_media import _clamp_word_dicts, _realign_tokens_to_text
from subhue.core.workspace import Workspace
from subhue.postprocess.layout import compute_breaks, format_layout
from subhue.postprocess.linter import lint_ir
from subhue.postprocess.resegment import resegment_ir
from subhue.postprocess.timing import refine_timing
from subhue.schema.ir import MediaInfo, Segment, SourceInfo, TranscriptIR, Word, split_graphemes
from subhue.schema.patch import PatchRequest, apply_patch
from subhue.schema.response import SubhueError


def _make_ir(segments: list[Segment], *, lang: str = "en", duration_ms: int = 30_000) -> TranscriptIR:
    return TranscriptIR(
        media=MediaInfo(
            file_name="demo.mp4",
            duration_ms=duration_ms,
            width=1920,
            height=1080,
            fps=30.0,
            aspect_profile="landscape",
        ),
        source=SourceInfo(provider="qwen3-asr", model="test", primary_language=lang),
        segments=segments,
    )


def _create_ws(tmp_path: Path) -> Workspace:
    video = tmp_path / "demo.mp4"
    video.write_bytes(b"fake-video")
    return Workspace.create(tmp_path, video)


def test_runner_worker_failed_includes_stdout_and_metadata(tmp_path: Path, monkeypatch):
    fake_py = tmp_path / "python.exe"
    fake_py.write_text("", encoding="utf-8")
    monkeypatch.setattr(runner, "env_python", lambda _cfg, _extra: fake_py)
    monkeypatch.setattr(
        runner.subprocess,
        "run",
        lambda *a, **kw: SimpleNamespace(returncode=5, stdout=b"native crash line", stderr=b""),
    )
    cfg = {"models": {"cache_dir": str(tmp_path), "env_root": str(tmp_path)}}
    with pytest.raises(SubhueError) as exc:
        runner.run_worker("align-qwen", "transcribe_qwen_asr", {}, cfg)
    err = exc.value
    assert err.error_code == "WORKER_FAILED"
    assert err.details["returncode"] == 5
    assert err.details["stdout"] == "native crash line"
    assert err.details["extra"] == "align-qwen"
    assert err.details["task"] == "transcribe_qwen_asr"
    assert err.hint


def test_jobs_refresh_crashed_includes_log_tail(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(jobs, "pid_alive", lambda _pid: False)
    log_file = tmp_path / ".subwork" / "logs" / "job_deadbeef.log"
    log_file.parent.mkdir(parents=True)
    log_file.write_text("boom trace line\n", encoding="utf-8")
    jpath = jobs.job_path(tmp_path, "job_deadbeef")
    jpath.parent.mkdir(parents=True, exist_ok=True)
    jpath.write_text(
        json.dumps(
            {
                "job_id": "job_deadbeef",
                "pid": 999999,
                "status": "running",
                "log_path": str(log_file),
            }
        ),
        encoding="utf-8",
    )
    refreshed = jobs.refresh_job(tmp_path, "job_deadbeef")
    assert refreshed["status"] == "crashed"
    assert "boom trace line" in refreshed["log_tail"]


def test_workspace_stale_propagates_across_missing_middle_stage(tmp_path: Path):
    ws = _create_ws(tmp_path)
    ir = _make_ir([Segment(id="seg_0001", start_ms=0, end_ms=2000, text="Hello world.")])
    ws.write_stage("01_raw", ir)
    ws.write_stage("04_aligned", ir)
    ws.write_stage("05_timed", ir)

    # Modify 01_raw; 02_proposed and 03_resolved do not exist.
    ir2 = ir.model_copy(deep=True)
    ir2.segments[0].text = "Hello updated world."
    ws.write_stage("01_raw", ir2)

    stages = ws.refresh_stale()
    assert stages["04_aligned"]["stale"] is True
    assert stages["05_timed"]["stale"] is True


def test_view_compact_selects_04_aligned(tmp_path: Path, monkeypatch):
    ws = _create_ws(tmp_path)
    ir3 = _make_ir([Segment(id="seg_0001", start_ms=0, end_ms=2000, text="Resolved")])
    ir3.revision = 2
    ir4 = _make_ir([Segment(id="seg_0001", start_ms=0, end_ms=2000, text="Aligned")])
    ir4.revision = 3
    ws.write_stage("03_resolved", ir3)
    ws.write_stage("04_aligned", ir4)

    monkeypatch.setattr(edit_cmd, "workspace_required", lambda _v, _w: ws)
    res = edit_cmd._impl_view(None, str(ws.run_dir), compact=True)
    assert res["stage"] == "04_aligned"
    assert res["revision"] == 3
    assert "refine-timing" in res["next"]


def test_patch_proofread_selects_04_aligned(tmp_path: Path, monkeypatch):
    ws = _create_ws(tmp_path)
    ir1 = _make_ir([Segment(id="seg_0001", start_ms=0, end_ms=4000, text="One long raw segment.")])
    ir4 = _make_ir(
        [
            Segment(id="seg_0001", start_ms=0, end_ms=2000, text="First part."),
            Segment(id="seg_0002", start_ms=2000, end_ms=4000, text="Second part."),
        ]
    )
    ws.write_stage("01_raw", ir1)
    ws.write_stage("04_aligned", ir4)

    patch_file = tmp_path / "proofread.json"
    patch_file.write_text(
        json.dumps(
            {
                "base_revision": 0,
                "mode": "proofread",
                "operations": [{"op": "set_text", "seg_id": "seg_0002", "text": "Second edited."}],
            }
        ),
        encoding="utf-8",
    )

    monkeypatch.setattr(edit_cmd, "workspace_required", lambda _v, _w: ws)
    res = edit_cmd._impl_patch(None, str(ws.run_dir), str(patch_file))
    assert res["ok"] is True
    assert res["base_stage"] == "04_aligned"
    assert res["target_stage"] == "04_aligned"
    updated = ws.load_stage("04_aligned")
    assert updated.segments[1].text == "Second edited."


def test_cli_subprocess_exits_zero_without_trailing_dict():
    import subprocess
    import sys

    proc = subprocess.run(
        [sys.executable, "-m", "subhue", "env", "status"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=30,
    )
    assert proc.returncode == 0, f"stderr={proc.stderr!r} stdout={proc.stdout!r}"
    assert proc.stderr.strip() == "", f"unexpected stderr: {proc.stderr!r}"
    data = json.loads(proc.stdout)
    assert "gpu" in data


def test_unfreeze_and_error_hints(tmp_path: Path, monkeypatch):
    ws = _create_ws(tmp_path)
    ir = _make_ir([Segment(id="seg_0001", start_ms=0, end_ms=2000, text="Hello world.")])
    ws.write_stage("01_raw", ir)
    ws.manifest["frozen"] = True
    ws.save_manifest()

    monkeypatch.setattr(pipeline_stages, "workspace_required", lambda _v, _w: ws)
    monkeypatch.setattr(edit_cmd, "workspace_required", lambda _v, _w: ws)

    with pytest.raises(SubhueError) as exc_frz:
        pipeline_stages.impl_reconcile(None, str(ws.run_dir), str(tmp_path / "ref.txt"))
    assert exc_frz.value.error_code == "STRUCTURE_FROZEN"
    assert "unfreeze" in (exc_frz.value.hint or "")

    with pytest.raises(SubhueError) as exc_np:
        edit_cmd._impl_rollback(None, str(ws.run_dir), 0)
    assert exc_np.value.error_code == "NO_PATCHES"
    assert "unfreeze" in (exc_np.value.hint or "")

    unfrz = pipeline_stages.impl_unfreeze(None, str(ws.run_dir))
    assert unfrz["was_frozen"] is True
    assert unfrz["frozen"] is False
    assert ws.load_manifest()["frozen"] is False


def test_patch_set_text_kind_set_kind_set_layout_and_extra_forbid():
    ir = _make_ir(
        [
            Segment(
                id="seg_0001",
                start_ms=0,
                end_ms=3000,
                text="Hello world this is a test",
                kind="singing",
                translations={"zh-CN": "你好世界这是一个测试"},
            )
        ]
    )
    req = PatchRequest.model_validate(
        {
            "base_revision": 0,
            "mode": "proofread",
            "operations": [
                {"op": "set_text", "seg_id": "seg_0001", "text": "Hello world this is speech", "kind": "speech"},
                {"op": "set_layout", "seg_id": "seg_0001", "orig_breaks": [6], "tr_breaks": [4], "lang": "zh-CN"},
            ],
        }
    )
    new_ir, summary = apply_patch(ir, req)
    assert new_ir.segments[0].kind == "speech"
    assert new_ir.segments[0].layout.orig_breaks == [6]
    assert new_ir.segments[0].layout.tr_breaks["zh-CN"] == [4]
    assert "kind=speech" in summary["summaries"][0]

    # set_kind standalone op
    req_kind = PatchRequest.model_validate(
        {
            "base_revision": new_ir.revision,
            "mode": "reconcile_resolve",
            "operations": [{"op": "set_kind", "seg_id": "seg_0001", "kind": "music"}],
        }
    )
    new_ir2, _ = apply_patch(new_ir, req_kind)
    assert new_ir2.segments[0].kind == "music"

    # Unknown field rejected
    with pytest.raises(ValidationError):
        PatchRequest.model_validate(
            {
                "base_revision": 0,
                "mode": "proofread",
                "operations": [{"op": "set_text", "seg_id": "seg_0001", "text": "x", "bogus": 1}],
            }
        )

    # Forbidden op reports allowed_ops & options
    req_bad = PatchRequest.model_validate(
        {
            "base_revision": 0,
            "mode": "translate_only",
            "operations": [{"op": "split_segment", "seg_id": "seg_0001", "split_grapheme": 5}],
        }
    )
    with pytest.raises(SubhueError) as exc:
        apply_patch(ir, req_bad)
    assert exc.value.error_code == "PATCH_OP_FORBIDDEN"
    assert "set_translation" in exc.value.details["allowed_ops"]
    assert exc.value.options


def test_reconcile_inherits_speech_kind_when_auto():
    ir = _make_ir(
        [Segment(id="seg_0001", start_ms=0, end_ms=3000, text="This is a normal podcast sentence", kind="speech")]
    )
    res = propose_matches(ir, "This is a normal podcast sentence", default_kind="speech", inherit_source_kind=True)
    assert res.proposals[0]["proposed_lines"][0]["kind"] == "speech"

    res_sing = propose_matches(
        ir, "This is a normal podcast sentence", default_kind="singing", inherit_source_kind=False
    )
    assert res_sing.proposals[0]["proposed_lines"][0]["kind"] == "singing"


def test_layout_no_leading_space_and_split_limits():
    text = "The hardest part about building habits is that doing the easy things easy,"
    breaks = compute_breaks(text, 24.0)
    graphemes = split_graphemes(text)
    for b in breaks:
        assert not graphemes[b].isspace(), f"break at leading space: {text[b : b + 10]!r}"

    # Orphan tail prevention: short final word should not sit alone when pull-down fits.
    tail_breaks = compute_breaks("We build systems that actually feel rewarding.", 20.0)
    if tail_breaks:
        tail = text_tail = "We build systems that actually feel rewarding."[tail_breaks[-1] :]
        assert " " in tail.strip() or len(text_tail.strip()) > 10

    ir = _make_ir(
        [
            Segment(
                id="seg_0001",
                start_ms=0,
                end_ms=4000,
                text="This is a moderately long English subtitle line",
                kind="speech",
                translations={"zh-CN": "这是一条中等长度的中文翻译字幕行"},
            )
        ]
    )
    report = format_layout(ir, orig_max_units=16.0, tr_max_units=20.0)
    assert report["line_limits"] == {"orig": 16.0, "translation": 20.0}


def test_linter_language_aware_cps():
    en_ir = _make_ir(
        [
            Segment(
                id="seg_0001",
                start_ms=0,
                end_ms=2000,
                text="This is thirty six chars of English!",
                language="en",
                kind="speech",
            )
        ],
        lang="en",
    )
    en_codes = [i["code"] for i in lint_ir(en_ir)["issues"]]
    assert "HIGH_CPS" not in en_codes

    zh_ir = _make_ir(
        [
            Segment(
                id="seg_0001",
                start_ms=0,
                end_ms=1000,
                text="这是一句非常长而且念得飞快的中文字幕",
                language="zh-CN",
                kind="speech",
            )
        ],
        lang="zh-CN",
    )
    zh_codes = [i["code"] for i in lint_ir(zh_ir)["issues"]]
    assert "HIGH_CPS" in zh_codes


def test_realign_merged_tokens_and_clamp_words():
    merged = [
        {"text": "hardestthe", "start_ms": 0, "end_ms": 1000},
        {"text": "mindblowing", "start_ms": 1000, "end_ms": 2000},
        {"text": "sixyearold", "start_ms": 2000, "end_ms": 3000},
    ]
    rebuilt = _realign_tokens_to_text(merged, "hardest the mind-blowing six-year-old")
    assert [w["text"] for w in rebuilt] == ["hardest", "the", "mind-blowing", "six-year-old"]
    assert rebuilt[0]["start_ms"] == 0
    assert rebuilt[-1]["end_ms"] == 3000

    clamped = _clamp_word_dicts([{"text": "a", "start_ms": 900, "end_ms": 1500}], 1000, 1200)
    assert clamped == [{"text": "a", "start_ms": 1000, "end_ms": 1200}]

    ir = _make_ir(
        [
            Segment(
                id="seg_0001",
                start_ms=0,
                end_ms=2000,
                text="Hello world",
                kind="speech",
                words=[
                    Word(text="Hello", start_ms=0, end_ms=1200),
                    Word(text="world", start_ms=1000, end_ms=2400),
                ],
            )
        ]
    )
    refine_timing(ir)
    assert ir.segments[0].words[0].end_ms <= ir.segments[0].words[1].start_ms
    assert ir.segments[0].words[-1].end_ms <= ir.segments[0].end_ms


def test_resegment_splits_sentences_preserving_text():
    seg = Segment(
        id="seg_0001",
        start_ms=0,
        end_ms=6000,
        text="First sentence ends here. Second sentence follows quickly!",
        kind="speech",
        words=[
            Word(text="First", start_ms=0, end_ms=400),
            Word(text="sentence", start_ms=400, end_ms=900),
            Word(text="ends", start_ms=900, end_ms=1300),
            Word(text="here.", start_ms=1300, end_ms=1800),
            Word(text="Second", start_ms=2200, end_ms=2700),
            Word(text="sentence", start_ms=2700, end_ms=3300),
            Word(text="follows", start_ms=3300, end_ms=4000),
            Word(text="quickly!", start_ms=4000, end_ms=4800),
        ],
    )
    ir = _make_ir([seg])
    report = resegment_ir(ir)
    assert report["before_segments"] == 1
    assert report["after_segments"] == 2
    assert ir.segments[0].text == "First sentence ends here."
    assert ir.segments[1].text == "Second sentence follows quickly!"
    assert ir.segments[1].start_ms == 2200


def test_default_style_templates_use_source_han_sans_cn():
    templates_dir = Path(env_cmd.__file__).resolve().parents[3] / "skill" / "templates" / "styles"
    for name in ("portrait.json", "square.json", "live_concert_multi.json"):
        data = json.loads((templates_dir / name).read_text(encoding="utf-8"))
        assert data["font"] == "Source Han Sans CN"
    for name in ("anime.json", "live_concert_amber.json"):
        data = json.loads((templates_dir / name).read_text(encoding="utf-8"))
        assert data["font"] == "M PLUS Rounded 1c"
        assert data["translation_font"] == "WenYuan Rounded SC"
    landscape = json.loads((templates_dir / "landscape.json").read_text(encoding="utf-8"))
    assert landscape["font"] == "WenYuan Rounded SC"
    assert landscape["translation_font"] == "WenYuan Rounded SC"


def test_doctor_reports_system_font_when_project_fonts_empty(tmp_path: Path, monkeypatch):
    import subhue.export.fonts as fonts_mod

    monkeypatch.chdir(tmp_path)
    sys_font = tmp_path / "sys_fonts" / "SourceHanSansCN-Bold.otf"
    sys_font.parent.mkdir(parents=True)
    sys_font.write_bytes(b"fake")

    monkeypatch.setattr(fonts_mod, "font_search_dirs", lambda _cfg, _proj: [sys_font.parent])
    monkeypatch.setattr(
        fonts_mod,
        "build_font_index",
        lambda _dirs, **_kw: [
            {
                "path": str(sys_font),
                "font_number": 0,
                "families": ["Source Han Sans CN"],
                "styles": ["Bold"],
            }
        ],
    )
    monkeypatch.setattr(fonts_mod, "font_cmap", lambda _path, _num=0: {0x266A, ord("A")})

    res = env_cmd._impl_doctor()
    fonts = res["fonts"]
    assert fonts["count"] == 0
    assert fonts["music_note_ready"] is True
    info = fonts["resolved_defaults"]["Source Han Sans CN"]
    assert info == {"path": str(sys_font), "source": "system", "has_music_note": True}
    assert fonts["resolved_defaults"]["Noto Sans CJK SC"] is None


def test_align_section_prefers_fresh_04_aligned_over_02_proposed(tmp_path: Path, monkeypatch):
    from subhue.cli import pipeline_cmd

    ws = _create_ws(tmp_path)
    ir2 = _make_ir([Segment(id="seg_0001", start_ms=0, end_ms=4000, text="Raw proposed")])
    ir4 = _make_ir([Segment(id="seg_0001", start_ms=0, end_ms=4000, text="Patched aligned")])
    ws.write_stage("02_proposed", ir2)
    ws.write_stage("04_aligned", ir4)

    seen: dict[str, str] = {}

    def _fake_align(ir, _cfg, **_kw):
        seen["text"] = ir.segments[0].text
        return {"aligned": 1, "interpolated": 0, "tracks": 1, "windows": 1}

    monkeypatch.setattr(pipeline_cmd, "workspace_required", lambda _v, _w: ws)
    monkeypatch.setattr(
        pipeline_cmd,
        "_ensure_media",
        lambda _ws, _cfg: {"has_video": True, "audio_channels": 2, "audio_start_offset_ms": 0},
    )
    monkeypatch.setattr(pipeline_cmd, "run_alignment", _fake_align)
    monkeypatch.setattr(pipeline_cmd, "detect_speech_intervals_auto", lambda *_a, **_kw: [])

    def _fake_extract(_media, out_wav: Path, *_a, **_kw) -> Path:
        out_wav.parent.mkdir(parents=True, exist_ok=True)
        out_wav.write_bytes(b"RIFF" + b"0" * 64)
        return out_wav

    monkeypatch.setattr(pipeline_cmd, "extract_audio", _fake_extract)

    res = pipeline_cmd._impl_align(None, str(ws.run_dir), section="00:00-00:04", vocal_sep=False)
    assert res["base_stage"] == "04_aligned"
    assert seen["text"] == "Patched aligned"
