from __future__ import annotations

import itertools
from pathlib import Path

from conftest import make_ir, make_segment
from metrics import boundary_mae_ms, cer, evaluate_transcript, wer

from subhue.align.anchor import dtw_align_chars
from subhue.media.chunker import chunk_ranges, detect_speech_intervals_auto, detect_speech_intervals_silero


def test_golden_wer_cer_and_boundary_mae():
    assert wer("hello world", "Hello, world!") == 0.0
    assert wer("the quick brown fox", "the quick red fox") == 0.25
    assert wer("", "") == 0.0
    assert wer("", "extra") == 1.0

    assert cer("君の声が聞こえる", "君の声が聞こえる") == 0.0
    assert cer("abcdef", "abxdef") == 1 / 6
    assert boundary_mae_ms([(100, 1000), (2000, 3000)], [(120, 980), (2050, 2950)]) == 35.0

    summary = evaluate_transcript(
        [(100, 1000, "hello world"), (2000, 3000, "good bye")],
        [(120, 980, "hello world"), (2040, 2960, "good bye")],
    )
    assert summary == {"wer": 0.0, "cer": 0.0, "boundary_mae_ms": 30.0}


def test_chunk_ranges_prefers_silence_gap_with_shot_cut():
    duration = 1_000_000
    speech = [
        (0, 400_000),
        (405_000, 430_000),
        (435_000, 1_000_000),
    ]
    # Gap 1 midpoint is 402_500 (further from target 420_000), gap 2 midpoint is 432_500 (closer)
    no_shots = chunk_ranges(duration, speech, target_chunk_ms=420_000, min_chunk_ms=300_000, max_chunk_ms=480_000)
    assert no_shots[0]["end_ms"] == 432_500

    # Shot cut at 403_000 inside gap 1 gives it shot_bonus_ms and snaps split to 403_000
    with_shots = chunk_ranges(
        duration,
        speech,
        target_chunk_ms=420_000,
        min_chunk_ms=300_000,
        max_chunk_ms=480_000,
        shot_cuts=[403_000],
    )
    assert with_shots[0]["end_ms"] == 403_000


def test_detect_speech_intervals_silero_returns_none_without_model(tmp_path: Path, monkeypatch):
    wav = tmp_path / "a.wav"
    wav.write_bytes(b"RIFF")
    cfg = {"models": {"cache_dir": str(tmp_path / "empty_cache"), "env_root": str(tmp_path / "envs")}}
    assert detect_speech_intervals_silero(wav, cfg) is None
    monkeypatch.setattr("subhue.media.chunker.detect_speech_intervals", lambda _p, **_kw: [(100, 900)])
    assert detect_speech_intervals_auto(wav, cfg) == [(100, 900)]
    monkeypatch.setattr("subhue.media.chunker.detect_speech_intervals_silero", lambda _p, _cfg: [(200, 800)])
    assert detect_speech_intervals_auto(wav, cfg) == [(200, 800)]


def test_dtw_align_chars_handles_noisy_anchor_and_monotonicity():
    ir = make_ir(segments=[make_segment("seg_0001", 1000, 3000, "hello", language="en")])
    seg = ir.segments[0]
    anchor_words = [
        {"text": "helo", "start_ms": 1100, "end_ms": 2700},
    ]
    words = dtw_align_chars(seg, anchor_words)
    assert "".join(w.text for w in words) == "hello"
    assert words[0].start_ms >= 1000
    assert words[-1].end_ms <= 3000
    for prev, cur in itertools.pairwise(words):
        assert cur.start_ms >= prev.start_ms
        assert cur.end_ms >= cur.start_ms
