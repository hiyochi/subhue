from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

from subhue.align.anchor import align_with_dtw
from subhue.align.dtw import (
    align_span_words,
    is_degenerate_alignment,
    median_smooth_attention,
    trace_alignment_path,
)
from subhue.align.helpers import interpolate_words, repair_collapsed_segments
from subhue.align.qwen3 import degrade_align
from subhue.postprocess.resegment import resegment_ir
from subhue.postprocess.sbd import (
    detect_sentence_boundaries,
    needs_sbd_split,
    split_text_by_indices,
)
from subhue.providers.base import ProviderSegment
from subhue.providers.diarize import (
    assign_unlabeled_segments_by_voiceprint,
    compute_speaker_centroids,
    relink_chunk_speakers,
    relink_speakers_by_voiceprint,
)
from subhue.schema.ir import MediaInfo, Segment, SourceInfo, TranscriptIR, Word
from subhue.schema.response import SubhueError


def _make_ir(segments: list[Segment], language: str = "en") -> TranscriptIR:
    return TranscriptIR(
        media=MediaInfo(file_name="demo.mp4", duration_ms=10_000),
        source=SourceInfo(provider="qwen3-asr", primary_language=language),
        segments=segments,
    )


def test_interpolate_words_uses_active_vad_intervals_and_jumps_silence() -> None:
    seg = Segment(id="seg_0001", start_ms=0, end_ms=4000, text="abcd", kind="speech")
    # Silence gap between 1000 and 3000 ms
    words = interpolate_words(seg, speech_intervals=[(200, 1000), (3000, 3800)])
    assert [w.text for w in words] == ["a", "b", "c", "d"]
    assert words[0].start_ms >= 200
    assert words[1].end_ms <= 1000
    assert words[2].start_ms >= 3000
    assert words[3].end_ms <= 3800
    assert all(words[i].end_ms <= words[i + 1].start_ms for i in range(len(words) - 1))


def test_interpolate_words_falls_back_linearly_when_no_vad_overlap() -> None:
    seg = Segment(id="seg_0001", start_ms=1000, end_ms=3000, text="ab", kind="speech")
    words = interpolate_words(seg, speech_intervals=[(5000, 6000)])
    assert [(w.start_ms, w.end_ms) for w in words] == [(1000, 2000), (2000, 3000)]


def test_repair_collapsed_segments_tags_vad_note() -> None:
    seg = Segment(id="seg_0001", start_ms=0, end_ms=2000, text="你好世界", kind="speech")
    repair_collapsed_segments([seg], [0], media_duration_ms=2000, speech_intervals=[(300, 900), (1400, 1800)])
    assert seg.ext["alignment_status"] == "interpolated"
    assert seg.ext["align_note"] == "collapsed_span_vad"
    assert seg.words[0].start_ms >= 300
    assert seg.words[-1].end_ms <= 1800


def test_degrade_align_threads_vad_intervals() -> None:
    ir = _make_ir([Segment(id="seg_0001", start_ms=0, end_ms=4000, text="ab", kind="speech")])
    report = degrade_align(ir, reason="missing", speech_intervals=[(500, 1000), (3000, 3500)])
    assert report["degraded"] is True
    assert report["vad_interpolated"] == 1
    assert ir.segments[0].words[0].start_ms >= 500
    assert ir.segments[0].words[-1].end_ms <= 3500


def test_voiceprint_centroid_relink_and_unlabeled_assignment() -> None:
    ref_centroids = compute_speaker_centroids(
        {
            "spk_alice": [[1.0, 0.0, 0.0], [0.98, 0.05, 0.0]],
            "spk_bob": [[0.0, 1.0, 0.0]],
        }
    )
    matches = relink_speakers_by_voiceprint(
        {
            "c1_spk_0": [[0.95, 0.1, 0.0]],
            "c1_spk_1": [[0.0, 0.0, 1.0]],
        },
        ref_centroids,
        threshold=0.7,
        one_to_one=True,
    )
    assert matches["c1_spk_0"]["auto_linked"] is True
    assert matches["c1_spk_0"]["matched_speaker_id"] == "spk_alice"
    assert matches["c1_spk_1"]["auto_linked"] is False
    assert matches["c1_spk_1"]["matched_speaker_id"] is None

    unlabeled = assign_unlabeled_segments_by_voiceprint(
        {0: [0.05, 0.99, 0.0], 1: [0.0, 0.0, 1.0]},
        ref_centroids,
        threshold=0.7,
    )
    assert unlabeled[0]["speaker_id"] == "spk_bob"
    assert unlabeled[1]["speaker_id"] is None


def test_relink_chunk_speakers_applies_remaps_and_skips_missing_env(tmp_path: Path) -> None:
    segs = [
        ProviderSegment(start_ms=0, end_ms=1000, text="hi", speaker_ids=["spk_alice"]),
        ProviderSegment(start_ms=1200, end_ms=2200, text="yo", speaker_ids=["c1_spk_0"]),
        ProviderSegment(start_ms=2400, end_ms=3400, text="hey", speaker_ids=[]),
    ]
    speakers = {
        "spk_alice": {"name": "Alice", "style": {"color": "#FFD166"}},
        "c1_spk_0": {"name": "c1_spk_0", "style": {"color": "#FFFFFF"}},
    }
    audio = tmp_path / "analysis_16k.wav"
    audio.write_bytes(b"RIFF")

    fake_res = {
        "model": "wespeaker-resnet293",
        "embeddings": [
            {"index": 0, "embedding": [1.0, 0.0]},
            {"index": 1, "embedding": [0.99, 0.05]},
            {"index": 2, "embedding": [0.97, 0.1]},
        ],
    }
    with patch("subhue.providers.diarize.run_worker", return_value=fake_res):
        report = relink_chunk_speakers(segs, speakers, audio, {}, apply=True)

    assert report["status"] == "applied"
    assert report["segments_relinked"] == 2
    assert segs[1].speaker_ids == ["spk_alice"]
    assert segs[2].speaker_ids == ["spk_alice"]
    assert "c1_spk_0" not in speakers

    segs_skip = [
        ProviderSegment(start_ms=0, end_ms=1000, text="hi", speaker_ids=["spk_alice"]),
        ProviderSegment(start_ms=1200, end_ms=2200, text="yo", speaker_ids=["c1_spk_0"]),
    ]
    speakers_skip = {
        "spk_alice": {"name": "Alice", "style": {"color": "#FFD166"}},
        "c1_spk_0": {"name": "c1_spk_0", "style": {"color": "#FFFFFF"}},
    }
    with patch(
        "subhue.providers.diarize.run_worker",
        side_effect=SubhueError("MODEL_NOT_CACHED", "missing wespeaker", exit_code=10),
    ):
        skipped = relink_chunk_speakers(segs_skip, speakers_skip, audio, {}, apply=True)
    assert skipped["status"] == "skipped"
    assert "MODEL_NOT_CACHED" in skipped["reason"]


def test_whisper_dtw_math_and_degenerate_detection() -> None:
    smoothed = median_smooth_attention([[0.0, 10.0, 0.0, 0.0, 0.0]], kernel_size=3)
    assert smoothed[0][1] == 0.0

    # Diagonal preference path for 3 tokens across 6 frames.
    weights = [
        [0.9, 0.9, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.9, 0.9, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.9, 0.9],
    ]
    path = trace_alignment_path([[-w for w in row] for row in weights])
    assert path[0] == (0, 0)
    assert path[-1] == (2, 5)

    aligned = align_span_words(["hello", "my", "world"], weights, frame_ms=20.0, offset_ms=100, kernel_size=1)
    assert len(aligned) == 3
    assert aligned[0]["start_ms"] == 100
    assert aligned[-1]["end_ms"] == 220
    assert aligned[0]["end_ms"] <= aligned[1]["start_ms"] <= aligned[2]["start_ms"]

    collapsed = [
        Word(text="a", start_ms=100, end_ms=100),
        Word(text="b", start_ms=100, end_ms=100),
        Word(text="c", start_ms=100, end_ms=100),
    ]
    assert is_degenerate_alignment(collapsed, 0, 1000) is True
    healthy = [
        Word(text="a", start_ms=100, end_ms=300),
        Word(text="b", start_ms=300, end_ms=600),
        Word(text="c", start_ms=600, end_ms=900),
    ]
    assert is_degenerate_alignment(healthy, 0, 1000) is False


def test_align_with_dtw_primary_whisper_and_anchor_vad_fallback(tmp_path: Path) -> None:
    audio = tmp_path / "audio.wav"
    audio.write_bytes(b"RIFF")
    ir = _make_ir(
        [
            Segment(id="seg_0001", start_ms=0, end_ms=1000, text="hello world"),
            Segment(id="seg_0002", start_ms=1500, end_ms=3000, text="alpha beta"),
            Segment(id="seg_0003", start_ms=3500, end_ms=5500, text="zzz"),
        ]
    )

    def fake_worker(env: str, task: str, payload: dict, cfg: dict, timeout: int = 0) -> dict:
        if task == "align_whisper_dtw":
            return {
                "available": True,
                "results": [
                    {
                        "segment_id": "seg_0001",
                        "words": [
                            {"text": "hello", "start_ms": 50, "end_ms": 400, "confidence": 0.9},
                            {"text": "world", "start_ms": 420, "end_ms": 950, "confidence": 0.85},
                        ],
                    },
                    {
                        "segment_id": "seg_0002",
                        "words": [],  # triggers anchor DTW fallback
                    },
                    {
                        "segment_id": "seg_0003",
                        "words": [{"text": "zzz", "start_ms": 3600, "end_ms": 3610}],  # degenerate -> fallback
                        "retried": True,
                    },
                ],
            }
        if task == "transcribe_faster_whisper":
            return {
                "segments": [
                    {
                        "start_ms": 1500,
                        "end_ms": 3000,
                        "text": "alpha beta",
                        "words": [
                            {"text": "alpha", "start_ms": 1550, "end_ms": 2100},
                            {"text": "beta", "start_ms": 2200, "end_ms": 2900},
                        ],
                    }
                ]
            }
        raise AssertionError(f"unexpected task {task}")

    with patch("subhue.align.anchor.run_worker", side_effect=fake_worker):
        report = align_with_dtw(
            ir,
            {"models": {"env_root": str(tmp_path)}},
            audio_path=audio,
            speech_intervals=[(3800, 4200), (4900, 5300)],
        )

    assert report["whisper_aligned"] == 1
    assert report["anchor_fallback"] == 1
    assert report["vad_interpolated"] == 1
    assert ir.segments[0].ext["dtw_method"] == "whisper_cross_attention"
    assert ir.segments[1].ext["dtw_method"] == "anchor_dtw"
    assert ir.segments[2].ext["dtw_method"] == "vad_interpolated"
    assert ir.segments[2].words[0].start_ms >= 3800


def test_sbd_helpers_and_resegment_integration() -> None:
    seg_punct = Segment(id="seg_1", start_ms=0, end_ms=8000, text="今日は晴れです。明日も晴れです。")
    seg_sparse = Segment(
        id="seg_2",
        start_ms=0,
        end_ms=7000,
        text="今日はとてもいい天気ですね明日もきっと晴れると思います",
        language="ja",
    )
    assert needs_sbd_split(seg_punct, max_duration_ms=5500, max_chars=24) is False
    assert needs_sbd_split(seg_sparse, max_duration_ms=5500, max_chars=24) is True

    # Mark boundary right after "ですね" (index 12 -> 0-based prob at 11)
    def fake_runner(text: str) -> list[float]:
        probs = [0.05] * len(text)
        idx = text.index("ですね") + len("ですね") - 1
        probs[idx] = 0.92
        return probs

    bounds = detect_sentence_boundaries(seg_sparse.text, threshold=0.5, runner=fake_runner)
    pieces = split_text_by_indices(seg_sparse.text, bounds)
    assert pieces == ["今日はとてもいい天気ですね", "明日もきっと晴れると思います"]

    # Without model -> clean skip report
    ir_skip = _make_ir([seg_sparse.model_copy(deep=True)], language="ja")
    with patch("subhue.postprocess.resegment.resolve_sbd_model_path", return_value=None):
        skip_report = resegment_ir(ir_skip, use_sbd=True)
    assert skip_report["sbd_status"] == "skipped_no_model"
    assert len(ir_skip.segments) == 1

    # With runner -> splits segment and keeps word alignment cleanly when words exist
    text = "first clause here second clause here"
    seg_words = Segment(
        id="seg_w",
        start_ms=0,
        end_ms=7000,
        text=text,
        language="en",
        words=[
            Word(text="first", start_ms=0, end_ms=900),
            Word(text="clause", start_ms=950, end_ms=1900),
            Word(text="here", start_ms=1950, end_ms=2800),
            Word(text="second", start_ms=2900, end_ms=4200),
            Word(text="clause", start_ms=4250, end_ms=5600),
            Word(text="here", start_ms=5650, end_ms=7000),
        ],
    )
    ir_words = _make_ir([seg_words], language="en")

    def en_runner(t: str) -> list[float]:
        probs = [0.0] * len(t)
        pos = t.index("second") - 1
        probs[pos] = 0.9
        return probs

    report = resegment_ir(ir_words, use_sbd=True, sbd_runner=en_runner, max_duration_ms=5500)
    assert report["sbd_status"] == "active"
    assert report["sbd_splits"] == 1
    assert [s.text for s in ir_words.segments] == ["first clause here", "second clause here"]
    assert ir_words.segments[0].end_ms == 2800
    assert ir_words.segments[1].start_ms == 2900
    assert ir_words.segments[0].ext["resegment_source"] == "sbd"
