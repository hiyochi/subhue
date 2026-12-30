from __future__ import annotations

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from subhue.cli import edit_cmd, io_cmd, io_preview, pipeline_cmd, pipeline_stages, plan_cmd
from subhue.cli.main import app
from subhue.core.workspace import Workspace
from subhue.postprocess.linter import lint_ir
from subhue.postprocess.resegment import resegment_ir
from subhue.schema.fx_plan import FxPlan
from subhue.schema.ir import ColorSpan, MediaInfo, Segment, SourceInfo, TranscriptIR, Word
from subhue.schema.patch import PatchRequest, apply_patch
from subhue.schema.response import SubhueError


def _make_ir(segments: list[Segment], *, duration_ms: int = 30000, provider: str = "qwen3-asr") -> TranscriptIR:
    return TranscriptIR(
        media=MediaInfo(
            file_name="essay.mp4",
            duration_ms=duration_ms,
            width=1920,
            height=1080,
            display_width=1920,
            display_height=1080,
            aspect_profile="landscape",
            has_video=True,
        ),
        source=SourceInfo(provider=provider, primary_language="en"),
        segments=segments,
    )


def _init_ws(tmp_path: Path, name: str = "essay.mp4") -> tuple[Path, Workspace]:
    video = tmp_path / name
    video.write_bytes(b"VID" * 32)
    ws = Workspace.create(tmp_path, video)
    ws.set_media(
        {
            "file_name": name,
            "duration_ms": 30000,
            "width": 1920,
            "height": 1080,
            "display_width": 1920,
            "display_height": 1080,
            "aspect_profile": "landscape",
            "has_video": True,
            "audio_stream_index": 0,
        }
    )
    return video, ws


def test_align_overwrite_guard_and_force_backup(tmp_path: Path, monkeypatch):
    video, ws = _init_ws(tmp_path)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(pipeline_cmd, "_ensure_media", lambda _ws, _cfg: ws.media)
    monkeypatch.setattr(pipeline_cmd, "_prepare_align_audio", lambda *_a, **_kw: {"wav": None, "intervals": []})

    raw_ir = _make_ir([Segment(id="seg_0001", start_ms=0, end_ms=5000, text="one two three four")])
    aligned_ir = _make_ir(
        [
            Segment(
                id="seg_0001",
                start_ms=0,
                end_ms=2500,
                text="one two",
                translations={"zh-CN": "一二"},
            ),
            Segment(
                id="seg_0002",
                start_ms=2500,
                end_ms=5000,
                text="three four",
                translations={"zh-CN": "三四"},
            ),
        ]
    )
    aligned_ir.revision = 2
    ws.write_stage("01_raw", raw_ir)
    ws.write_stage("04_aligned", aligned_ir)

    with pytest.raises(SubhueError) as exc:
        pipeline_cmd._impl_align(str(video), None, aligner="qwen3", vocal_sep=False)
    assert exc.value.error_code == "ALIGN_WOULD_OVERWRITE"

    def _fake_align(ir, _cfg, **_kw):
        return {"aligned": len(ir.segments), "interpolated": 0, "aligner": "qwen3", "tracks": 1, "windows": 1}

    monkeypatch.setattr(pipeline_cmd, "run_alignment", _fake_align)
    res = pipeline_cmd._impl_align(str(video), None, aligner="qwen3", vocal_sep=False, force=True)
    assert res["ok"] is True
    assert Path(res["overwrote_backup"]).is_file()
    assert "align_overwrite_" in Path(res["overwrote_backup"]).name


def test_align_only_stale_and_seg_ids_preserve_other_segments(tmp_path: Path, monkeypatch):
    video, ws = _init_ws(tmp_path)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(pipeline_cmd, "_ensure_media", lambda _ws, _cfg: ws.media)
    monkeypatch.setattr(pipeline_cmd, "_prepare_align_audio", lambda *_a, **_kw: {"wav": None, "intervals": []})

    aligned_ir = _make_ir(
        [
            Segment(
                id="seg_0001",
                start_ms=0,
                end_ms=2000,
                text="keep me",
                translations={"zh-CN": "保留"},
                words=[Word(text="keep", start_ms=0, end_ms=1000), Word(text="me", start_ms=1000, end_ms=2000)],
                ext={"alignment_status": "aligned"},
            ),
            Segment(
                id="seg_0002",
                start_ms=2000,
                end_ms=4000,
                text="fix me",
                translations={"zh-CN": "修复"},
                ext={"alignment_status": "stale", "words_dirty": True},
            ),
        ]
    )
    ws.write_stage("04_aligned", aligned_ir)

    seen_ids: list[str] = []

    def _fake_align(ir, _cfg, **_kw):
        seen_ids.extend(s.id for s in ir.segments)
        for s in ir.segments:
            s.words = [Word(text="fix", start_ms=2100, end_ms=2900), Word(text="me", start_ms=2900, end_ms=3900)]
            s.ext["alignment_status"] = "aligned"
            s.ext.pop("words_dirty", None)
        return {"aligned": len(ir.segments), "interpolated": 0, "aligner": "qwen3", "tracks": 1, "windows": 1}

    monkeypatch.setattr(pipeline_cmd, "run_alignment", _fake_align)
    res = pipeline_cmd._impl_align(str(video), None, aligner="qwen3", scoped=True, only_stale=True, vocal_sep=False)
    assert seen_ids == ["seg_0002"]
    assert res["targeted_segments"] == ["seg_0002"]

    after = ws.load_stage("04_aligned")
    assert after.segments[0].translations == {"zh-CN": "保留"}
    assert after.segments[0].words[0].start_ms == 0
    assert after.segments[1].translations == {"zh-CN": "修复"}
    assert after.segments[1].ext["alignment_status"] == "aligned"
    assert after.segments[1].words[0].start_ms == 2100

    # No stale segments left -> skips cleanly without invoking aligner.
    called = {"n": 0}
    monkeypatch.setattr(pipeline_cmd, "run_alignment", lambda *_a, **_kw: called.__setitem__("n", called["n"] + 1))
    skipped = pipeline_cmd._impl_align(str(video), None, aligner="qwen3", scoped=True, only_stale=True, vocal_sep=False)
    assert skipped["skipped"] == "no_stale_segments"
    assert called["n"] == 0


def test_transcribe_overwrite_guard_and_compare_mode(tmp_path: Path, monkeypatch):
    video, ws = _init_ws(tmp_path)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(pipeline_cmd, "_ensure_media", lambda _ws, _cfg: ws.media)

    base_ir = _make_ir(
        [
            Segment(
                id="seg_0001",
                start_ms=0,
                end_ms=2000,
                text="Hello world",
                words=[Word(text="Hello", start_ms=0, end_ms=900), Word(text="world", start_ms=900, end_ms=2000)],
            )
        ],
        provider="faster-whisper",
    )
    ws.write_stage("01_raw", base_ir)

    with pytest.raises(SubhueError) as exc:
        pipeline_cmd._impl_transcribe(str(video), None, provider="qwen3-asr")
    assert exc.value.error_code == "STAGE_EXISTS"

    from subhue.providers.base import ProviderOutput, ProviderSegment

    fake_out = ProviderOutput(
        provider="qwen3-asr",
        model="qwen3-asr-1.7b",
        segments=[
            ProviderSegment(
                start_ms=100,
                end_ms=2100,
                text="Hello brave world",
                language="en",
                kind="speech",
                speaker_ids=[],
                words=[
                    {"text": "Hello", "start_ms": 100, "end_ms": 800},
                    {"text": "brave", "start_ms": 800, "end_ms": 1300},
                    {"text": "world", "start_ms": 1300, "end_ms": 2100},
                ],
                confidence=0.95,
            )
        ],
        speakers={},
        report={},
    )

    class _FakeProv:
        def __init__(self) -> None:
            self.capabilities = {"has_word_timestamps": True}

        def transcribe(self, _ctx):
            return fake_out

    monkeypatch.setattr(pipeline_cmd, "_provider_for", lambda _name, _cfg: _FakeProv())

    # --compare leaves 01_raw untouched and separates formatting diffs from content diffs.
    cmp_res = pipeline_cmd._impl_transcribe(str(video), None, compare="qwen3-asr", vocal_sep=False)
    assert cmp_res["mode"] == "compare"
    assert cmp_res["baseline_unchanged"] is True
    assert cmp_res["diff_count"] >= 1
    assert "normalized_similarity" in cmp_res
    assert "raw_diff_count" in cmp_res
    assert "formatting_diff_count" in cmp_res
    assert "formatting_diffs" in cmp_res
    assert ws.load_stage("01_raw").source.provider == "faster-whisper"

    # --overwrite backs up previous 01_raw and reports replacement counts.
    ov_res = pipeline_cmd._impl_transcribe(str(video), None, provider="qwen3-asr", overwrite=True, vocal_sep=False)
    assert ov_res["replaced_stage"]["previous_segments"] == 1
    assert ov_res["replaced_stage"]["new_segments"] == 1
    assert Path(ov_res["replaced_stage"]["backup"]).is_file()
    assert ws.load_stage("01_raw").source.provider == "qwen3-asr"


def test_set_text_hyphenation_noop_and_empty_color_spans():
    seg = Segment(
        id="seg_0001",
        start_ms=0,
        end_ms=3000,
        text="I love Souls like games",
        words=[
            Word(text="I", start_ms=0, end_ms=300),
            Word(text="love", start_ms=300, end_ms=800),
            Word(text="Souls", start_ms=800, end_ms=1300),
            Word(text="like", start_ms=1300, end_ms=1800),
            Word(text="games", start_ms=1800, end_ms=2600),
        ],
        ext={"alignment_status": "aligned"},
    )
    ir = _make_ir([seg])

    # Exact no-op leaves state untouched.
    noop_ir, _ = apply_patch(
        ir,
        PatchRequest(
            base_revision=0, mode="proofread", operations=[{"op": "set_text", "seg_id": "seg_0001", "text": seg.text}]
        ),
    )
    assert noop_ir.segments[0].ext.get("alignment_status") == "aligned"
    assert not noop_ir.segments[0].ext.get("color_spans_dirty")

    # Hyphenation merge remaps word timestamps without marking alignment stale.
    hyph_ir, _ = apply_patch(
        ir,
        PatchRequest(
            base_revision=0,
            mode="proofread",
            operations=[{"op": "set_text", "seg_id": "seg_0001", "text": "I love Souls-like games"}],
        ),
    )
    hs = hyph_ir.segments[0]
    assert hs.ext.get("alignment_status") == "aligned"
    assert not hs.ext.get("words_dirty")
    assert len(hs.words) == 4
    assert hs.words[2].text == "Souls-like"
    assert (hs.words[2].start_ms, hs.words[2].end_ms) == (800, 1800)
    assert not hs.ext.get("color_spans_dirty")

    # Split/merge without color spans must not set color_spans_dirty.
    split_ir, _ = apply_patch(
        hyph_ir,
        PatchRequest(
            base_revision=hyph_ir.revision,
            mode="proofread",
            operations=[{"op": "split_segment", "seg_id": "seg_0001", "split_before_word": 2}],
        ),
    )
    assert all(not s.ext.get("color_spans_dirty") for s in split_ir.segments)

    merged_ir, _ = apply_patch(
        split_ir,
        PatchRequest(
            base_revision=split_ir.revision,
            mode="proofread",
            operations=[{"op": "merge_segments", "seg_ids": [s.id for s in split_ir.segments]}],
        ),
    )
    assert not merged_ir.segments[0].ext.get("color_spans_dirty")

    # Even if color_spans_dirty is somehow set on an empty-span segment, linter stays quiet.
    empty_dirty_ir = _make_ir(
        [Segment(id="seg_0001", start_ms=0, end_ms=2000, text="clean", color_spans=[], ext={"color_spans_dirty": True})]
    )
    assert not any(i["code"] == "COLOR_SPANS_DIRTY" for i in lint_ir(empty_dirty_ir)["issues"])

    # Clipped spans that stay non-empty still warn.
    colored_ir = _make_ir(
        [
            Segment(
                id="seg_0001",
                start_ms=0,
                end_ms=2000,
                text="hello world",
                color_spans=[ColorSpan(start_grapheme=0, end_grapheme=5, colors=["#FFEE22"])],
            )
        ]
    )
    edited_colored, _ = apply_patch(
        colored_ir,
        PatchRequest(
            base_revision=0,
            mode="proofread",
            operations=[{"op": "set_text", "seg_id": "seg_0001", "text": "hi world"}],
        ),
    )
    assert edited_colored.segments[0].ext.get("color_spans_dirty") is True
    assert any(i["code"] == "COLOR_SPANS_DIRTY" for i in lint_ir(edited_colored)["issues"])


def test_safe_zone_tolerance_and_accept_baseline_cli(tmp_path: Path, monkeypatch):
    from PIL import Image, ImageDraw

    plan = FxPlan(safe_zones={"top": 32, "bottom": 32, "left": 48, "right": 48})
    base_png = tmp_path / "base.png"
    ok_png = tmp_path / "ok.png"
    bad_png = tmp_path / "bad.png"
    Image.new("RGB", (1920, 1080), (0, 0, 0)).save(base_png)
    ok_img = Image.new("RGB", (1920, 1080), (0, 0, 0))
    ImageDraw.Draw(ok_img).rectangle((100, 900, 1800, 1049), fill=(255, 255, 255))
    ok_img.save(ok_png)
    bad_img = Image.new("RGB", (1920, 1080), (0, 0, 0))
    ImageDraw.Draw(bad_img).rectangle((100, 900, 1800, 1059), fill=(255, 255, 255))
    bad_img.save(bad_png)

    # Bottom margin 30px vs 32px safe zone passes with 3px anti-aliasing/descender tolerance.
    t_ok = io_preview.bbox_telemetry(ok_png, base_png, plan, 1.0)
    assert t_ok["margins"]["bottom"] == 30
    assert t_ok["safe_zone_tolerance_px"] == 3
    assert t_ok["safe_zone_violation"] is False
    # Clearly violating margin (20px) still fails.
    t_bad = io_preview.bbox_telemetry(bad_png, base_png, plan, 1.0)
    assert t_bad["margins"]["bottom"] == 20
    assert t_bad["safe_zone_violation"] is True

    # fx-plan accept-baseline clears FX_BASELINE_DRIFT cleanly.
    video, ws = _init_ws(tmp_path)
    monkeypatch.chdir(tmp_path)
    ws.write_stage(
        "07_formatted",
        _make_ir([Segment(id="seg_0001", start_ms=0, end_ms=2000, text="Hello", translations={"zh-CN": "你好"})]),
    )
    monkeypatch.setattr(
        io_cmd, "_check_plan_fonts", lambda *_a, **_kw: {"resolved": {}, "missing_fonts": [], "missing_glyphs": []}
    )
    monkeypatch.setattr(io_cmd, "font_search_dirs", lambda *_a, **_kw: [])
    io_cmd._impl_suggest_fx(str(video), None, sample_frames=False)
    data = json.loads(ws.fx_plan_path.read_text(encoding="utf-8"))
    data["orig_style"]["margin_v"] = 4
    ws.fx_plan_path.write_text(json.dumps(data), encoding="utf-8")

    runner = CliRunner()
    res = runner.invoke(app, ["fx-plan", "accept-baseline", "--for", str(video), "--reason", "safe zone calibration"])
    assert res.exit_code == 0, res.output
    ver = plan_cmd._impl_verify(str(video), None, strict=True, require_ready=True)
    assert ver["delivery_status"] == "ready"


def test_resegment_enforces_hard_max_chars():
    words = []
    t = 0
    sentence = "This is a deliberately very long English sentence that keeps going until it ends!"
    for tok in sentence.split():
        words.append(Word(text=tok, start_ms=t, end_ms=t + 220))
        t += 240
    seg = Segment(id="seg_0001", start_ms=0, end_ms=t, text=sentence, language="en", words=words)
    ir = _make_ir([seg], duration_ms=t + 2000)
    rep = resegment_ir(ir, max_chars=45, max_duration_ms=10000)
    assert rep["after_segments"] >= 2
    assert all(len(s.text) <= 45 for s in ir.segments)


def test_impl_resegment_bilingual_fx_plan_dynamic_limits_and_missing_dims(tmp_path: Path, monkeypatch):
    video, ws = _init_ws(tmp_path)
    monkeypatch.chdir(tmp_path)
    plan = FxPlan(display_mode="bilingual")
    plan_path = tmp_path / "fx_plan.json"
    plan_path.write_text(plan.model_dump_json(), encoding="utf-8")

    sentence = "This is a deliberately very long English sentence that keeps going until it ends!"
    words = [Word(text=tok, start_ms=i * 240, end_ms=i * 240 + 220) for i, tok in enumerate(sentence.split())]
    seg = Segment(id="seg_0001", start_ms=0, end_ms=len(words) * 240, text=sentence, language="en", words=words)

    # Valid dimensions derive effective_max_chars from the bilingual fx_plan using ir.media.aspect_profile.
    ws.write_stage("04_aligned", _make_ir([seg], duration_ms=10000))
    res = pipeline_stages.impl_resegment(str(video), None, max_chars=0, use_sbd=False, fx_plan=str(plan_path))
    assert res["max_chars_source"] == "fx_plan:explicit"
    assert 36 <= res["effective_max_chars"] <= 68

    # Missing dimensions cause compute_dynamic_line_limits to return None; fallback to default without crashing.
    ir_no_dims = _make_ir([seg], duration_ms=10000)
    ir_no_dims.media.display_width = 0
    ir_no_dims.media.display_height = 0
    ws.write_stage("04_aligned", ir_no_dims)
    res_no_dims = pipeline_stages.impl_resegment(str(video), None, max_chars=0, use_sbd=False, fx_plan=str(plan_path))
    assert res_no_dims["max_chars_source"] == "default"
    assert res_no_dims["effective_max_chars"] == 0


def test_cli_consistency_probe_view_lint_verify_and_plan_note(tmp_path: Path, monkeypatch):
    video, ws = _init_ws(tmp_path)
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("SUBHUE_HOST_AGENT_SUPPORTS_AUDIO", raising=False)

    # probe supports --for alias.
    runner = CliRunner()
    monkeypatch.setattr("subhue.cli.workspace_cmd.probe_media", lambda *_a, **_kw: ws.media)
    probe_res = runner.invoke(app, ["probe", "--for", str(video)])
    assert probe_res.exit_code == 0, probe_res.output

    # view --compact defaults to 07_formatted and includes alignment_status + word_count.
    ir_fmt = _make_ir(
        [
            Segment(
                id="seg_0001",
                start_ms=0,
                end_ms=2000,
                text="Hello world",
                translations={"zh-CN": "你好世界"},
                words=[Word(text="Hello", start_ms=0, end_ms=1000), Word(text="world", start_ms=1000, end_ms=2000)],
                ext={"alignment_status": "stale"},
            )
        ]
    )
    ws.write_stage("06_translated", ir_fmt)
    ws.write_stage("07_formatted", ir_fmt)
    v_res = edit_cmd._impl_view(str(video), None, compact=True)
    assert v_res["stage"] == "07_formatted"
    assert v_res["segments"][0]["alignment_status"] == "stale"
    assert v_res["segments"][0]["word_count"] == 2
    assert edit_cmd._impl_view(str(video), None, compact=True, stage="06_translated")["stage"] == "06_translated"

    # lint --fail-on-warning raises while --strict alone stays exit 0 on warnings.
    ok_strict = edit_cmd._impl_lint(str(video), None, strict=True)
    assert ok_strict["counts"]["warning"] >= 1
    with pytest.raises(SubhueError) as lint_exc:
        edit_cmd._impl_lint(str(video), None, strict=True, fail_on_warning=True)
    assert lint_exc.value.error_code == "LINT_WARNINGS"

    # verify --require-ready fails on needs_review while --strict alone stays ok.
    ver_ok = plan_cmd._impl_verify(str(video), None, strict=True)
    assert ver_ok["delivery_status"] == "needs_review"
    with pytest.raises(SubhueError) as ver_exc:
        plan_cmd._impl_verify(str(video), None, strict=True, require_ready=True)
    assert ver_exc.value.error_code == "VERIFY_NOT_READY"

    # plan adds host_agent_audio_assumed note when env var is unset and host_agent is selected.
    plan_res = plan_cmd._impl_plan(profile_arg="commentary", provider="host_agent")
    assert any(n.get("kind") == "host_agent_audio_assumed" for n in plan_res["authorization_notes"])
