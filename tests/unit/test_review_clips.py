from __future__ import annotations

import copy
import json
import shutil
from pathlib import Path

import pytest
from conftest import make_ir, make_segment
from typer.testing import CliRunner

from subhue.cli import review_cmd
from subhue.cli.main import app
from subhue.core import config as cfg_mod
from subhue.core.workspace import Workspace
from subhue.media.ffmpeg import probe_media
from subhue.schema.ir import MediaInfo
from subhue.schema.response import EXIT_USAGE, SubhueError

runner = CliRunner()


def test_collect_flagged_segments_and_merge_windows():
    ir = make_ir(
        segments=[
            make_segment("seg_0001", 1000, 3000, "MC intro", kind="speech"),
            make_segment("seg_0002", 4000, 6000, "sing ok", kind="singing"),
            make_segment("seg_0003", 6500, 8000, "overlap line", kind="singing", ext={"overlapping_tracks": True}),
            make_segment("seg_0004", 20000, 22000, "collapsed", kind="singing", ext={"align_note": "collapsed_span"}),
        ]
    )
    flagged = review_cmd._collect_flagged_segments(ir)
    ids = [f["seg_id"] for f in flagged]
    assert ids == ["seg_0001", "seg_0003", "seg_0004"]
    assert "mc_verify" in flagged[0]["reasons"]
    assert "overlapping_tracks" in flagged[1]["reasons"]
    assert "ALIGN_COLLAPSED" in flagged[2]["reasons"]

    # Filtering by code keeps only matching items
    only_collapsed = review_cmd._collect_flagged_segments(ir, codes_filter={"align_collapsed"})
    assert [f["seg_id"] for f in only_collapsed] == ["seg_0004"]

    # Adjacent windows merge within gap and stay bounded by max_duration_ms
    wins = review_cmd._merge_clip_windows(
        flagged,
        duration_ms=30000,
        pad_ms=1000,
        merge_gap_ms=2000,
        max_duration_ms=15000,
    )
    assert len(wins) == 2
    assert wins[0]["start_ms"] == 0 and wins[0]["end_ms"] == 9000
    assert [it["seg_id"] for it in wins[0]["items"]] == ["seg_0001", "seg_0003"]
    assert wins[1]["start_ms"] == 19000 and wins[1]["end_ms"] == 23000


def test_review_clips_reuses_stem_and_respects_modality(tmp_path, monkeypatch):
    project = tmp_path / "proj"
    project.mkdir()
    video = project / "live.mp4"
    video.write_bytes(b"v" * 64)
    ws = Workspace.create(project, video)
    media = {
        "file_name": video.name,
        "coded_width": 1280,
        "coded_height": 720,
        "display_width": 1280,
        "display_height": 720,
        "duration_ms": 60_000,
        "has_video": True,
        "fingerprint": ws.manifest["video"]["fingerprint"],
    }
    ws.set_media(media)
    ir = make_ir(
        revision=3,
        segments=[
            make_segment("seg_0001", 2000, 4000, "MC one", kind="speech"),
            make_segment("seg_0002", 20000, 22000, "bad span", kind="singing", ext={"align_note": "collapsed_span"}),
            make_segment("seg_0003", 40000, 42000, "overlap", kind="singing", ext={"overlapping_tracks": True}),
        ],
    )
    ir.media = MediaInfo.model_validate(media)
    ws.write_stage("04_aligned", ir)
    stem = ws.run_dir / "stems" / "vocals_stereo.wav"
    stem.parent.mkdir(parents=True, exist_ok=True)
    stem.write_bytes(b"STEM")
    monkeypatch.chdir(project)

    seen_audio_src: list[str] = []
    seen_sheets: list[tuple[int, int]] = []

    def fake_audio(src, dst, *_a, **_kw):
        seen_audio_src.append(str(src))
        Path(dst).parent.mkdir(parents=True, exist_ok=True)
        Path(dst).write_bytes(b"M4A")
        return Path(dst)

    def fake_sheet(src, dst, *_a, cols=4, rows=2, **_kw):
        seen_sheets.append((cols, rows))
        Path(dst).parent.mkdir(parents=True, exist_ok=True)
        Path(dst).write_bytes(b"PNG")
        return Path(dst)

    monkeypatch.setattr(review_cmd, "encode_audio_chunk_capped", fake_audio)
    monkeypatch.setattr(review_cmd, "make_keyframe_sheet", fake_sheet)

    res = review_cmd._impl_review_clips(
        video=str(video),
        modality="audio+keyframes",
        pad_ms=500,
        max_clips=2,
    )
    assert res["ok"] is True
    assert res["total_candidates"] == 3
    assert res["exported_clips"] == 2
    assert res["truncated"] is True
    assert res["vocal_stem_used"] == str(stem)
    # Priority keeps ALIGN_COLLAPSED and overlapping_tracks ahead of mc_verify when truncated
    exported_ids = [sid for clip in res["clips"] for sid in clip["seg_ids"]]
    assert exported_ids == ["seg_0002", "seg_0003"]
    assert res["duration_ratio"] < 0.2
    assert seen_audio_src == [str(stem), str(stem)]
    assert seen_sheets == [(2, 1), (2, 1)]
    manifest = json.loads(Path(res["manifest_path"]).read_text(encoding="utf-8"))
    assert manifest["base_revision"] == 3

    with pytest.raises(SubhueError) as exc_mod:
        review_cmd._impl_review_clips(video=str(video), modality="bad")
    assert exc_mod.value.error_code == "BAD_MODALITY"
    assert exc_mod.value.exit_code == EXIT_USAGE


def test_review_clips_cli_real_ffmpeg(tmp_path, monkeypatch, sample_video):
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        pytest.skip("ffmpeg not installed")
    project = tmp_path / "proj"
    project.mkdir()
    monkeypatch.chdir(project)
    cfg = copy.deepcopy(cfg_mod.DEFAULTS)
    ws = Workspace.create(project, sample_video)
    media = probe_media(sample_video, cfg)
    media["fingerprint"] = ws.manifest["video"]["fingerprint"]
    ws.set_media(media)
    ir = make_ir(
        segments=[make_segment("seg_0001", 500, 1500, "check me", kind="speech", ext={"align_note": "collapsed_span"})]
    )
    ir.media = MediaInfo.model_validate(media)
    ws.write_stage("04_aligned", ir)

    res = runner.invoke(
        app,
        ["review-clips", "--for", str(sample_video), "--modality", "audio+keyframes", "--json"],
    )
    assert res.exit_code == 0, res.output
    data = json.loads(res.stdout)
    assert data["ok"] is True
    assert data["exported_clips"] == 1
    assert Path(data["clips"][0]["audio_path"]).is_file()
    assert Path(data["clips"][0]["keyframes_path"]).is_file()


def test_review_clips_explicit_range_and_fps(tmp_path, monkeypatch):
    project = tmp_path / "proj"
    project.mkdir()
    video = project / "essay.mp4"
    video.write_bytes(b"v" * 64)
    ws = Workspace.create(project, video)
    media = {
        "file_name": video.name,
        "coded_width": 1280,
        "coded_height": 720,
        "display_width": 1280,
        "display_height": 720,
        "duration_ms": 45_000,
        "has_video": True,
        "fingerprint": ws.manifest["video"]["fingerprint"],
    }
    ws.set_media(media)
    ir = make_ir(
        revision=2,
        segments=[
            make_segment("seg_0001", 10_000, 15_000, "Before"),
            make_segment("seg_0002", 20_000, 24_000, "Lies of P boss"),
            make_segment("seg_0003", 30_000, 35_000, "After"),
        ],
    )
    ir.media = MediaInfo.model_validate(media)
    ws.write_stage("04_aligned", ir)
    monkeypatch.chdir(project)

    seen_ranges: list[tuple[int, int]] = []
    seen_sheets: list[tuple[int, int]] = []

    def fake_audio(_src, dst, *_a, start_ms=0, end_ms=0, **_kw):
        seen_ranges.append((start_ms, end_ms))
        Path(dst).parent.mkdir(parents=True, exist_ok=True)
        Path(dst).write_bytes(b"M4A")
        return Path(dst)

    def fake_sheet(_src, dst, *_a, cols=4, rows=2, **_kw):
        seen_sheets.append((cols, rows))
        Path(dst).parent.mkdir(parents=True, exist_ok=True)
        Path(dst).write_bytes(b"PNG")
        return Path(dst)

    monkeypatch.setattr(review_cmd, "encode_audio_chunk_capped", fake_audio)
    monkeypatch.setattr(review_cmd, "make_keyframe_sheet", fake_sheet)

    res = review_cmd._impl_review_clips(
        video=str(video),
        modality="audio+keyframes",
        fps=3.0,
        range_="00:19-00:27",
    )
    assert res["ok"] is True
    assert res["exported_clips"] == 1
    assert res["range"] == "00:19-00:27"
    assert seen_ranges == [(19_000, 27_000)]
    assert seen_sheets == [(4, 6)]
    assert res["clips"][0]["seg_ids"] == ["seg_0002"]
    assert res["clips"][0]["reasons"] == ["manual_range"]

    with pytest.raises(SubhueError) as exc_mod:
        review_cmd._impl_review_clips(video=str(video), range_="01:00-01:10")
    assert exc_mod.value.error_code == "BAD_RANGE"


def test_low_confidence_lint_and_proper_noun_review_items():
    from subhue.export.fx_suggest import collect_review_items
    from subhue.postprocess.linter import lint_ir
    from subhue.schema.ir import Word

    seg_low = make_segment("seg_0001", 0, 3000, "maybe wrong phrase").model_copy(update={"confidence": 0.42})
    seg_low_word = make_segment("seg_0002", 3100, 6000, "Last of Us boss").model_copy(
        update={
            "words": [
                Word(text="Last", start_ms=3100, end_ms=3600, confidence=0.28),
                Word(text="of", start_ms=3600, end_ms=3800, confidence=0.91),
                Word(text="Us", start_ms=3800, end_ms=4200, confidence=0.31),
            ]
        }
    )
    seg_ok = make_segment("seg_0003", 6100, 9000, "completely fine line").model_copy(update={"confidence": 0.92})
    seg_enum = make_segment(
        "seg_0004",
        9100,
        13000,
        "I played Sekiro, Dark Souls III, Demon's Souls, Elden Ring, Last of Us.",
    )
    seg_cjk = make_segment("seg_0005", 13100, 16000, "我玩了《只狼》《黑暗之魂 3》")
    ir = make_ir(revision=1, segments=[seg_low, seg_low_word, seg_ok, seg_enum, seg_cjk])

    lint = lint_ir(ir)
    low_issues = [i for i in lint["issues"] if i["code"] == "LOW_CONFIDENCE"]
    assert {i["seg_id"] for i in low_issues} == {"seg_0001", "seg_0002"}
    assert all(i["severity"] == "warning" for i in low_issues)
    word_issue = next(i for i in low_issues if i["seg_id"] == "seg_0002")
    assert word_issue["low_confidence_words"] == ["Last", "Us"]

    items = collect_review_items(ir)
    proper_ids = {i["seg_id"] for i in items if i["reason"] == "proper_noun_check"}
    assert proper_ids == {"seg_0004", "seg_0005"}


def test_evaluate_keyterms_phonetic_matching():
    from subhue.providers.base import evaluate_keyterms

    res = evaluate_keyterms(
        ["匹诺曹", "Soulslike", "FromSoftware"],
        [
            ("seg_0001", "我喜欢玩皮诺曹的谎言"),
            ("seg_0002", "It is hard to put down a Souls like game."),
            ("seg_0003", "Made by FromSoftware."),
        ],
    )
    assert res["keyterms_hit"] == ["FromSoftware"]
    assert set(res["keyterms_missed"]) == {"匹诺曹", "Soulslike"}
    suspects = {s["term"]: s for s in res["keyterms_suspects"]}
    assert "匹诺曹" in suspects
    assert suspects["匹诺曹"]["candidate"] == "皮诺曹"
    assert suspects["匹诺曹"]["match_type"] == "phonetic"
    assert "Soulslike" in suspects
    assert suspects["Soulslike"]["score"] == 100.0


def test_review_clips_cross_check_and_diff_transcripts(tmp_path, monkeypatch):
    from subhue.cli import pipeline_cmd
    from subhue.providers.base import ProviderOutput, ProviderSegment

    diff = review_cmd.diff_transcripts(
        "I played Elden Ring, Last of Us, Dark Souls.",
        "I played elden ring Lies of P dark souls!",
    )
    assert diff["disagreements"] == [
        {"type": "replace", "original": "Last", "alternative": "Lies"},
        {"type": "replace", "original": "Us", "alternative": "P"},
    ]
    assert 0.5 < diff["similarity"] < 0.9

    project = tmp_path / "proj"
    project.mkdir()
    video = project / "essay.mp4"
    video.write_bytes(b"v" * 64)
    ws = Workspace.create(project, video)
    media = {
        "file_name": video.name,
        "coded_width": 1280,
        "coded_height": 720,
        "display_width": 1280,
        "display_height": 720,
        "duration_ms": 30_000,
        "has_video": True,
        "fingerprint": ws.manifest["video"]["fingerprint"],
    }
    ws.set_media(media)
    ir = make_ir(
        revision=3,
        segments=[make_segment("seg_0001", 10_000, 14_000, "Elden Ring, Last of Us, Dark Souls.")],
    )
    ir.media = MediaInfo.model_validate(media)
    ws.write_stage("04_aligned", ir)
    monkeypatch.chdir(project)

    seen_overrides: list[str] = []

    def fake_audio(_src, dst, *_a, **_kw):
        Path(dst).parent.mkdir(parents=True, exist_ok=True)
        Path(dst).write_bytes(b"M4A")
        return Path(dst)

    def fake_run_binary(_cfg, _bin, args, **_kw):
        Path(args[-1]).write_bytes(b"WAV")

    class DummyProvider:
        def transcribe(self, ctx):
            seen_overrides.append(str(ctx.extra.get("audio_path_override")))
            assert ctx.profile["model"] == "small"
            return ProviderOutput(
                provider="faster-whisper",
                model="small",
                modality="audio",
                primary_language="en",
                segments=[ProviderSegment(start_ms=0, end_ms=4000, text="Elden Ring, Lies of P, Dark Souls.")],
                capabilities={"has_word_timestamps": True, "has_diarization": False, "has_confidence": True},
            )

    monkeypatch.setattr(review_cmd, "encode_audio_chunk_capped", fake_audio)
    monkeypatch.setattr(review_cmd, "run_binary", fake_run_binary)
    monkeypatch.setattr(pipeline_cmd, "_provider_for", lambda _name, _cfg: DummyProvider())

    res = review_cmd._impl_review_clips(
        video=str(video),
        range_="00:10-00:14",
        cross_check="faster-whisper",
        cross_check_model="small",
    )
    assert len(seen_overrides) == 1 and seen_overrides[0].endswith("clip_16k.wav")
    assert res["cross_check"] == {
        "provider": "faster-whisper",
        "model": "small",
        "clips_checked": 1,
        "clips_with_disagreements": 1,
        "total_disagreements": 2,
    }
    cc = res["clips"][0]["cross_check"]
    assert cc["disagreements"] == [
        {"type": "replace", "original": "Last", "alternative": "Lies"},
        {"type": "replace", "original": "Us", "alternative": "P"},
    ]
    assert "cross-check found 2 disagreement" in res["next"]


def test_review_clips_keyframes_only_and_guidance(tmp_path, monkeypatch):
    from subhue.cli.plan_cmd import _build_short_video_guidance

    guidance = _build_short_video_guidance(
        profile_name="commentary",
        media_summary={"duration_ms": 45_000},
        offline=False,
        no_host_audio=True,
        allow_cloud_upload=True,
    )
    assert guidance is not None
    assert guidance["recommended_modality"] == "keyframes"

    project = tmp_path / "proj"
    project.mkdir()
    video = project / "essay.mp4"
    video.write_bytes(b"v" * 64)
    ws = Workspace.create(project, video)
    media = {
        "file_name": video.name,
        "coded_width": 1280,
        "coded_height": 720,
        "display_width": 1280,
        "display_height": 720,
        "duration_ms": 30_000,
        "has_video": True,
        "fingerprint": ws.manifest["video"]["fingerprint"],
    }
    ws.set_media(media)
    ir = make_ir(revision=1, segments=[make_segment("seg_0001", 10_000, 14_000, "Lies of P boss")])
    ir.media = MediaInfo.model_validate(media)
    ws.write_stage("04_aligned", ir)
    monkeypatch.chdir(project)

    audio_called = False

    def fail_audio(*_a, **_kw):
        nonlocal audio_called
        audio_called = True
        raise AssertionError("audio should not be encoded for --modality keyframes")

    def fake_sheet(_src, dst, *_a, **_kw):
        Path(dst).parent.mkdir(parents=True, exist_ok=True)
        Path(dst).write_bytes(b"PNG")
        return Path(dst)

    monkeypatch.setattr(review_cmd, "encode_audio_chunk_capped", fail_audio)
    monkeypatch.setattr(review_cmd, "make_keyframe_sheet", fake_sheet)

    res = review_cmd._impl_review_clips(video=str(video), modality="keyframes", fps=2.0, range_="00:10-00:14")
    assert not audio_called
    assert "audio_path" not in res["clips"][0]
    assert Path(res["clips"][0]["keyframes_path"]).is_file()


def test_set_text_word_sync_bilingual_cps_and_refine_timing_ids():
    from subhue.postprocess.linter import lint_ir
    from subhue.postprocess.resegment import _split_segment_by_words
    from subhue.postprocess.timing import refine_timing
    from subhue.schema.ir import Word
    from subhue.schema.patch import PatchRequest, apply_patch

    # 1. set_text preserves timestamps on same word count, flags stale on changed count
    ir = make_ir(
        revision=1,
        segments=[
            make_segment("seg_0001", 0, 2000, "Last of Us").model_copy(
                update={
                    "words": [
                        Word(text="Last", start_ms=0, end_ms=500),
                        Word(text="of", start_ms=500, end_ms=800),
                        Word(text="Us", start_ms=800, end_ms=1400),
                    ],
                    "ext": {"alignment_status": "aligned"},
                }
            )
        ],
    )
    patched_same, report_same = apply_patch(
        ir,
        PatchRequest(
            base_revision=1,
            mode="proofread",
            operations=[{"op": "set_text", "seg_id": "seg_0001", "text": "Lies of P"}],
        ),
    )
    s1 = patched_same.segments[0]
    assert [w.text for w in s1.words] == ["Lies", "of", "P"]
    assert [(w.start_ms, w.end_ms) for w in s1.words] == [(0, 500), (500, 800), (800, 1400)]
    assert s1.ext["alignment_status"] == "aligned"
    assert "synced 3 word(s)" in report_same["summaries"][0]

    patched_diff, report_diff = apply_patch(
        patched_same,
        PatchRequest(
            base_revision=2,
            mode="proofread",
            operations=[{"op": "set_text", "seg_id": "seg_0001", "text": "Bloodborne"}],
        ),
    )
    assert patched_diff.segments[0].ext["words_dirty"] is True
    assert patched_diff.segments[0].ext["alignment_status"] == "stale"
    assert "marked alignment stale" in report_diff["summaries"][0]

    # 2. Bilingual HIGH_CPS checks translation CPS as warning and source CPS as info
    bi_ir = make_ir(
        revision=1,
        segments=[
            make_segment(
                "seg_0001",
                0,
                1000,
                "Why does a game that constantly kills us feel good?",
                translations={"zh-CN": "它为什么好玩？"},
            )
        ],
    )
    bi_lint = lint_ir(bi_ir, display_mode="bilingual", target_language="zh-CN")
    assert not any(i["code"] == "HIGH_CPS" for i in bi_lint["issues"])
    assert any(i["code"] == "ORIG_HIGH_CPS" and i["severity"] == "info" for i in bi_lint["issues"])

    # 3. refine_timing renumbers IDs chronologically after pause splits
    t_ir = make_ir(
        revision=1,
        segments=[
            make_segment("seg_0001", 0, 3000, "First second").model_copy(
                update={
                    "words": [
                        Word(text="First", start_ms=0, end_ms=500),
                        Word(text="second", start_ms=1200, end_ms=1700),
                    ]
                }
            ),
            make_segment("seg_0002", 2500, 3500, "Third"),
        ],
    )
    t_res = refine_timing(t_ir, pause_ms=300)
    assert [s.id for s in t_ir.segments] == ["seg_0001", "seg_0002", "seg_0003"]
    assert t_res["id_map"]

    # 4. resegment does not strand a 1-word tail right before hard punctuation
    r_seg = make_segment("seg_0001", 0, 6200, "hard to put down once you've started playing?").model_copy(
        update={
            "words": [
                Word(text="hard", start_ms=0, end_ms=600),
                Word(text="to", start_ms=600, end_ms=1200),
                Word(text="put", start_ms=1200, end_ms=1800),
                Word(text="down", start_ms=1800, end_ms=2600),
                Word(text="once", start_ms=2600, end_ms=3400),
                Word(text="you've", start_ms=3400, end_ms=4400),
                Word(text="started", start_ms=4400, end_ms=5600),
                Word(text="playing?", start_ms=5600, end_ms=6200),
            ]
        }
    )
    split_parts = _split_segment_by_words(
        r_seg,
        max_duration_ms=5500,
        pause_ms=300,
        min_duration_ms=600,
        max_chars=120,
        cjk=False,
        existing_ids={"seg_0001"},
    )
    assert all(p.text.strip() != "playing?" for p in split_parts)
