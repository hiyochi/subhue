from __future__ import annotations

import array
import math
import wave
from pathlib import Path

from subhue.postprocess.prosody import (
    _estimate_f0_hz,
    extract_boundary_prosody_streams,
    resolve_prosody_wav,
)
from subhue.postprocess.resegment import _score_word_boundaries, resegment_ir
from subhue.schema.ir import MediaInfo, Segment, SourceInfo, TranscriptIR, Word


def _write_pcm16_wav(path: Path, samples: list[float], sample_rate: int = 16000) -> None:
    arr = array.array("h", (max(-32767, min(32767, round(x * 32767.0))) for x in samples))
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(arr.tobytes())


def _tone(freq_hz: float, dur_ms: int, amp: float, sample_rate: int = 16000, phase: float = 0.0) -> list[float]:
    n = round(sample_rate * dur_ms / 1000.0)
    return [amp * math.sin(2.0 * math.pi * freq_hz * i / sample_rate + phase) for i in range(n)]


def _make_ir(segments: list[Segment], *, duration_ms: int = 10_000) -> TranscriptIR:
    return TranscriptIR(
        media=MediaInfo(
            path="demo.webm", file_name="demo.webm", duration_ms=duration_ms, display_width=1920, display_height=1080
        ),
        source=SourceInfo(primary_language="en"),
        segments=segments,
    )


def test_prosody_detects_hidden_energy_valley_and_voiced_pitch_reset(tmp_path: Path) -> None:
    sr = 16000
    # Four 500 ms words with 0 ms aligner gaps:
    # - w0 (0..500): continuous loud 150 Hz -> w1 (500..1000): continuous loud 150 Hz (no valley, no reset)
    # - w1 -> w2 (1000..1500): 60 ms breath dip (0.01 amp) + pitch reset 150 Hz -> 220 Hz (+6.6 semitones)
    # - w2 -> w3 (1500..2000): continuous loud 220 Hz -> 220 Hz (no valley, no reset)
    samples = [
        *_tone(150.0, 500, 0.45, sr),
        *_tone(150.0, 455, 0.45, sr),
        *_tone(150.0, 45, 0.008, sr),  # 90 ms sustained breath dip across seam
        *_tone(220.0, 45, 0.008, sr),
        *_tone(220.0, 455, 0.45, sr),
        *_tone(220.0, 500, 0.45, sr),
    ]
    wav_path = tmp_path / "test_prosody.wav"
    _write_pcm16_wav(wav_path, samples, sr)

    words = [
        Word(text="aaa", start_ms=0, end_ms=500),
        Word(text="bbb", start_ms=500, end_ms=1000),
        Word(text="ccc", start_ms=1000, end_ms=1500),
        Word(text="ddd", start_ms=1500, end_ms=2000),
    ]
    streams, mode = extract_boundary_prosody_streams(wav_path, [words])
    assert mode == "wav_rms_f0"
    feats = streams[0]
    assert feats is not None
    # Seam 1 (aaa|bbb): loud continuous -> near zero
    assert feats[1][0] < 0.1
    assert feats[1][1] < 0.1
    # Seam 2 (bbb|ccc): hidden dip + upward pitch reset -> strong signal!
    assert feats[2][0] > 0.7
    assert feats[2][1] > 0.7
    # Seam 3 (ccc|ddd): loud continuous -> near zero
    assert feats[3][0] < 0.1
    assert feats[3][1] < 0.1


def test_f0_estimator_and_octave_glitch_guard(tmp_path: Path) -> None:
    sr = 16000
    f0 = _estimate_f0_hz(_tone(180.0, 180, 0.4, sr), sr)
    assert f0 is not None and abs(f0 - 180.0) < 8.0

    # Extreme >14 semitone jump (120 Hz -> 310 Hz = +16.4 st) is treated as likely octave error -> reset=0.0.
    wav_path = tmp_path / "octave_jump.wav"
    _write_pcm16_wav(wav_path, [*_tone(120.0, 300, 0.4, sr), *_tone(310.0, 300, 0.4, sr)], sr)
    words = [Word(text="a", start_ms=0, end_ms=300), Word(text="b", start_ms=300, end_ms=600)]
    streams, _ = extract_boundary_prosody_streams(wav_path, [words])
    assert streams[0] is not None
    assert streams[0][1][1] == 0.0


def test_dp_prosody_fusion_splits_at_hidden_breath_without_model_or_wordlists(tmp_path: Path) -> None:
    sr = 16000
    # 6 nonsense words, 0 ms gaps, forced to split by max_duration_ms=1300; only seam 3 (w2|w3) has dip + reset.
    samples = [
        *_tone(140.0, 350, 0.45, sr),
        *_tone(140.0, 350, 0.45, sr),
        *_tone(140.0, 305, 0.45, sr),
        *_tone(140.0, 45, 0.006, sr),
        *_tone(215.0, 45, 0.006, sr),
        *_tone(215.0, 305, 0.45, sr),
        *_tone(215.0, 350, 0.45, sr),
        *_tone(215.0, 350, 0.45, sr),
    ]
    wav_path = tmp_path / "dp_prosody.wav"
    _write_pcm16_wav(wav_path, samples, sr)

    words = [Word(text=f"tok{i}", start_ms=i * 350, end_ms=(i + 1) * 350) for i in range(6)]
    ir = _make_ir([Segment(id="seg_0001", start_ms=0, end_ms=2100, text=" ".join(w.text for w in words), words=words)])
    rep = resegment_ir(
        ir,
        max_duration_ms=1150,
        pause_ms=450,
        min_duration_ms=400,
        max_chars=40,
        use_boundary_model=False,
        use_prosody=True,
        audio_path=wav_path,
    )
    assert rep["prosody_scorer"] == "wav_rms_f0"
    assert [s.text for s in ir.segments] == ["tok0 tok1 tok2", "tok3 tok4 tok5"]


def test_prosody_valley_tapers_on_large_gap_and_degrades_cleanly(tmp_path: Path) -> None:
    # Explicit large gap should NOT double-count energy_valley bonus.
    words_gap = [Word(text="aa", start_ms=0, end_ms=300), Word(text="bb", start_ms=900, end_ms=1200)]
    s_with, _ = _score_word_boundaries(
        words_gap, ["aa", "bb"], pause_ms=450, neural_probs=None, prosody_features=[(0.0, 0.0), (1.0, 0.0)]
    )
    s_without, _ = _score_word_boundaries(
        words_gap, ["aa", "bb"], pause_ms=450, neural_probs=None, prosody_features=[(0.0, 0.0), (0.0, 0.0)]
    )
    assert s_with[1] == s_without[1]

    # Missing WAV degrades cleanly without error.
    probs, mode = extract_boundary_prosody_streams(tmp_path / "missing.wav", [words_gap])
    assert probs == [None]
    assert mode == "unavailable"

    # resolve_prosody_wav prefers vocals over plain mix.
    meta = tmp_path / "chunks" / "media"
    meta.mkdir(parents=True)
    plain = meta / "align_16k.wav"
    vocals = meta / "align_16k_vocals.wav"
    plain.write_bytes(b"RIFF")
    vocals.write_bytes(b"RIFF")
    assert resolve_prosody_wav(tmp_path) == vocals
