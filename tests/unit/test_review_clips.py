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
    ir = make_ir(segments=[make_segment("seg_0001", 500, 1500, "check me", kind="speech")])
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
