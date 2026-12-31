from __future__ import annotations

import io
import json
from pathlib import Path
from types import SimpleNamespace

from conftest import make_ir, make_segment

from subhue.cli.common import seed_workspace_glossary
from subhue.cli.edit_cmd import _impl_inspect, _impl_patch, _impl_view, _state_at_rev
from subhue.cli.io_cmd import _default_burn_path, _impl_export, _subtitle_lang_tag
from subhue.core.workers.asr import _apply_qwen_decode_guards
from subhue.core.workspace import Workspace, read_snapshot_json
from subhue.postprocess.linter import has_repetition_loop, lint_ir
from subhue.postprocess.resegment import prepare_agent_resegment, resegment_ir
from subhue.postprocess.timing import refine_timing
from subhue.providers.qwen_asr import suggest_primary_language
from subhue.schema.ir import Word
from subhue.schema.patch import PatchRequest


def test_patch_before_snapshot_gzip_and_legacy_rollback(tmp_path: Path):
    video = tmp_path / "demo.mp4"
    video.write_bytes(b"fake")
    ws = Workspace.create(tmp_path, video, run_name="gz_run")
    ir0 = make_ir(segments=[make_segment("seg_0001", 0, 1000, "Hello")])
    ir1 = ir0.model_copy(deep=True)
    ir1.revision = 1
    ir1.segments[0].translations["zh-CN"] = "你好"
    ws.write_stage("06_translated", ir1)
    ws.record_patch(
        1, {"base_revision": 0, "mode": "translate_only", "operations": []}, ir0, ir1, target_stage="06_translated"
    )

    gz_path = ws.patches_dir() / "rev_0001.before.json.gz"
    assert gz_path.is_file()
    assert not (ws.patches_dir() / "rev_0001.before.json").exists()
    assert read_snapshot_json(gz_path)["revision"] == 0

    state0 = _state_at_rev(ws, 0)
    assert state0.revision == 0
    assert state0.segments[0].translations == {}

    restored = ws.rollback("06_translated", 0)
    assert restored.revision == 0
    assert not gz_path.exists()


def test_suggest_primary_language_and_repetition_loop():
    assert suggest_primary_language(["Hey everyone welcome back to the reaction video today"]) == "en"
    assert suggest_primary_language(["Hey everyone welcome back to the reaction video", "はい"]) == "en"
    assert suggest_primary_language(["こんにちは世界、今日はとてもいい天気ですね"]) == "ja"
    assert suggest_primary_language(["你好世界，今天天气真好，我们一起来聊聊这部有趣的动画吧"]) == "zh"
    assert suggest_primary_language(["안녕하세요 여러분 오늘도 반갑습니다 정말 좋습니다"]) == "ko"
    assert suggest_primary_language(["hi"]) is None

    assert has_repetition_loop(
        "Yeah I'm starting to get jealous. Yeah I'm starting to get jealous. Yeah I'm starting to get jealous."
    )
    assert has_repetition_loop("そうですねそうですねそうですねそうですね")
    assert not has_repetition_loop("Normal English commentary sentence without any loop.")


def test_lint_ir_flags_translation_equals_source():
    segs = [
        make_segment("seg_0001", 0, 2000, "千早。太一。", translations={"zh-CN": "千早。太一。"}),
        make_segment("seg_0002", 2000, 4000, "Hello", translations={"zh-CN": "你好"}),
        make_segment("seg_0003", 4000, 6000, "Music", kind="music", translations={"zh-CN": "Music"}),
    ]
    res = lint_ir(make_ir(segments=segs))
    eq_ids = [i["seg_id"] for i in res["issues"] if i["code"] == "TRANSLATION_EQUALS_SOURCE"]
    assert eq_ids == ["seg_0001"]


def test_view_compact_untranslated_only_and_unclosed_quote_context(tmp_path: Path, monkeypatch):
    video = tmp_path / "demo.mp4"
    video.write_bytes(b"fake")
    ws = Workspace.create(tmp_path, video, run_name="view_run")
    segs = [
        make_segment("seg_0001", 0, 1000, "She said", translations={"zh-CN": "她说：『哦，"}),
        make_segment("seg_0002", 1000, 2000, "yeah", translations={}),
        make_segment("seg_0003", 2000, 3000, "okay", translations={}),
        make_segment("seg_0004", 3000, 4000, "next", translations={}),
        make_segment("seg_0005", 4000, 5000, "sfx", kind="sound_event", translations={}),
    ]
    ws.write_stage("06_translated", make_ir(segments=segs))
    monkeypatch.chdir(tmp_path)

    res = _impl_view(
        video=None,
        work_dir=str(ws.run_dir),
        compact=True,
        untranslated_only=True,
        limit=2,
        context=1,
        lang="zh-CN",
    )
    assert [s["id"] for s in res["segments"]] == ["seg_0002", "seg_0003"]
    assert res["total_untranslated"] == 3
    assert res["remaining_untranslated"] == 1
    assert res["unclosed_quotes_in_context"] == ["『』"]
    assert res["context"][0]["translations"]["zh-CN"] == "她说：『哦，"


def test_inspect_emit_patch_and_keyterms_suspects(tmp_path: Path, monkeypatch):
    video = tmp_path / "demo.mp4"
    video.write_bytes(b"fake")
    ws = Workspace.create(tmp_path, video, run_name="insp_run")
    segs = [
        make_segment("seg_0001", 0, 1000, "Loop"),
        make_segment("seg_0002", 1000, 2000, "Loop"),
        make_segment("seg_0003", 2000, 3000, "Loop"),
        make_segment("seg_0004", 3000, 4000, "Normal", ext={"alignment_status": "stale"}),
    ]
    ws.write_stage("04_aligned", make_ir(segments=segs))
    ws.load_manifest()
    ws.manifest["transcribe_report"] = {
        "keyterms_suspects": [{"term": "Chihaya Ayase", "candidate": "Chihaya has", "seg_id": "seg_0004"}]
    }
    ws.save_manifest()
    monkeypatch.chdir(tmp_path)

    draft_path = tmp_path / "draft_fix.json"
    res = _impl_inspect(video=None, work_dir=str(ws.run_dir), emit_patch=str(draft_path))
    assert res["keyterms_suspects"][0]["term"] == "Chihaya Ayase"
    assert res["emitted_patch"]["delete_segment_ids"] == ["seg_0003"]
    assert res["emitted_patch"]["stale_alignment_seg_ids"] == ["seg_0004"]
    loaded = PatchRequest.model_validate(json.loads(draft_path.read_text(encoding="utf-8")))
    assert loaded.mode == "proofread"
    assert loaded.operations[0].op == "delete_segment"
    assert loaded.operations[0].seg_ids == ["seg_0003"]


def test_refine_timing_trims_stretched_word_with_vad():
    seg = make_segment(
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
    ir = make_ir(segments=[seg])
    rep = refine_timing(ir, speech_intervals=[(0, 2200)], lock_singing=True)
    assert rep["stretched_words_trimmed"] == 1
    assert ir.segments[0].end_ms == 2200
    assert ir.segments[0].words[-1].end_ms == 2200
    assert ir.segments[0].ext.get("stretched_word_trimmed") is True


def test_prepare_agent_resegment_only_long():
    ir = make_ir(
        segments=[
            make_segment("seg_0001", 0, 2500, "Short"),
            make_segment("seg_0002", 3000, 12000, "Very long segment"),
        ]
    )
    prep = prepare_agent_resegment(ir, only_long=True, long_ms=7000)
    assert prep["segment_count"] == 1
    assert prep["segments"][0]["seg_id"] == "seg_0002"
    assert prep["only_long"] is True


def test_patch_reads_from_stdin(tmp_path: Path, monkeypatch):
    video = tmp_path / "demo.mp4"
    video.write_bytes(b"fake")
    ws = Workspace.create(tmp_path, video, run_name="stdin_run")
    ir = make_ir(segments=[make_segment("seg_0001", 0, 1000, "Hello", translations={})])
    ws.write_stage("05_timed", ir)
    monkeypatch.chdir(tmp_path)
    payload = json.dumps(
        {
            "base_revision": ir.revision,
            "mode": "translate_only",
            "operations": [{"op": "set_translation", "seg_id": "seg_0001", "lang": "zh-CN", "text": "你好"}],
        }
    )
    monkeypatch.setattr("sys.stdin", io.StringIO(payload))
    res = _impl_patch(video=None, work_dir=str(ws.run_dir), file="-")
    assert res["ok"] is True
    assert res["revision"] == 1
    assert ws.load_stage("06_translated").segments[0].translations["zh-CN"] == "你好"


def test_apply_qwen_decode_guards_sets_generation_config():
    gen_cfg = SimpleNamespace(repetition_penalty=1.0, no_repeat_ngram_size=0)
    fake_model = SimpleNamespace(model=SimpleNamespace(generation_config=gen_cfg))
    applied = _apply_qwen_decode_guards(fake_model, {"no_repeat_ngram_size": 4})
    assert applied == {"repetition_penalty": 1.08, "no_repeat_ngram_size": 4}
    assert gen_cfg.repetition_penalty == 1.08
    assert gen_cfg.no_repeat_ngram_size == 4

    # Gracefully returns empty dict when model lacks generation_config.
    assert _apply_qwen_decode_guards(SimpleNamespace(), {}) == {}


def test_resegment_fallback_splits_overlong_text_without_words():
    long_ja = "びっくりした太一が同じ高校にいるなんて片道一時間半もかかるところあと三年も行けって本当に大変だよなあ"
    seg = make_segment("seg_0001", 0, 14000, long_ja, language="ja", words=[])
    ir = make_ir(segments=[seg])
    rep = resegment_ir(ir, max_duration_ms=5500, max_chars=24)
    assert rep["after_segments"] >= 2
    assert "".join(s.text for s in ir.segments) == long_ja
    assert all(s.ext.get("alignment_status") == "interpolated" for s in ir.segments)


def test_view_compact_emits_prior_term_translations(tmp_path: Path, monkeypatch):
    video = tmp_path / "demo.mp4"
    video.write_bytes(b"fake")
    ws = Workspace.create(tmp_path, video, run_name="gloss_hint")
    seed_workspace_glossary(ws, ["Karuta", "ProZD"])
    segs = [
        make_segment("seg_0001", 0, 1500, "I love karuta!", translations={"zh-CN": "我超喜欢歌牌！"}),
        make_segment("seg_0002", 1500, 3000, "Karuta is intense", translations={}),
    ]
    ws.write_stage("06_translated", make_ir(segments=segs))
    monkeypatch.chdir(tmp_path)
    res = _impl_view(video=None, work_dir=str(ws.run_dir), compact=True, untranslated_only=True, limit=5)
    assert "Karuta" in res["prior_term_translations"]
    assert res["prior_term_translations"]["Karuta"]["sample_translation"] == "我超喜欢歌牌！"
    assert "ProZD" not in res["prior_term_translations"]


def test_subtitle_lang_tag_and_export_default_naming(tmp_path: Path, monkeypatch):
    en_ir = make_ir(
        segments=[
            make_segment("seg_0001", 0, 2000, "Hello everyone welcome", language="en", translations={"zh-CN": "大家好"})
        ]
    )
    inferred_en_ir = make_ir(
        segments=[
            make_segment("seg_0001", 0, 2000, "Hello everyone welcome", language=None, translations={"zh-CN": "大家好"})
        ]
    )
    ja_ir = make_ir(
        segments=[
            make_segment("seg_0001", 0, 2000, "こんにちは世界", language="ja", translations={"zh-CN": "你好世界"})
        ]
    )
    ko_ir = make_ir(
        segments=[make_segment("seg_0001", 0, 2000, "안녕하세요", language="ko", translations={"zh-CN": "你好"})]
    )
    assert _subtitle_lang_tag("bilingual", en_ir, "zh-CN") == "ensc"
    assert _subtitle_lang_tag("bilingual", inferred_en_ir, "zh-CN") == "ensc"
    assert _subtitle_lang_tag("bilingual", en_ir, "zh-TW") == "entc"
    assert _subtitle_lang_tag("bilingual", ja_ir, "zh-CN") == "jpsc"
    assert _subtitle_lang_tag("bilingual", ja_ir, "zh-TW") == "jptc"
    assert _subtitle_lang_tag("bilingual", ko_ir, "zh-CN") == "ko-sc"
    assert _subtitle_lang_tag("translated_only", en_ir, "zh-CN") == "sc"
    assert _subtitle_lang_tag("translated_only", en_ir, "zh-TW") == "tc"
    assert _subtitle_lang_tag("original_only", en_ir, "zh-CN") == "en"
    assert _subtitle_lang_tag("original_only", ja_ir, "zh-CN") == "jp"

    video = tmp_path / "Show Ep1 [abc123].mkv"
    video.write_bytes(b"fake")
    ws = Workspace.create(tmp_path, video, run_name="exp_tag")
    ws.write_stage("06_translated", en_ir)
    monkeypatch.chdir(tmp_path)

    r_default = _impl_export(None, str(ws.run_dir), format="srt")
    assert Path(r_default["files"]["srt"]).name == "Show Ep1 [abc123].ensc.srt"

    r_bi = _impl_export(None, str(ws.run_dir), format="srt", display_mode="bilingual", overwrite=True)
    assert Path(r_bi["files"]["srt"]).name == "Show Ep1 [abc123].ensc.srt"

    r_sc = _impl_export(None, str(ws.run_dir), format="srt", display_mode="translated_only")
    assert Path(r_sc["files"]["srt"]).name == "Show Ep1 [abc123].sc.srt"

    r_orig = _impl_export(None, str(ws.run_dir), format="srt", display_mode="original_only")
    assert Path(r_orig["files"]["srt"]).name == "Show Ep1 [abc123].en.srt"

    from subhue.schema.fx_plan import FxPlan

    burn_full = _default_burn_path(ws, FxPlan(display_mode="bilingual"), "mp4", 14, None, ir=en_ir)
    assert burn_full.name == "Show Ep1 [abc123].ensc.mp4"
    burn_prev = _default_burn_path(ws, FxPlan(display_mode="translated_only"), "mp4", 14, (40000, 55000), ir=en_ir)
    assert burn_prev.name == "Show Ep1 [abc123].preview.00m40s-00m55s.sc.mp4"
