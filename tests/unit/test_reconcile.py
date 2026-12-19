from __future__ import annotations

from subcli.align.reconcile import propose_matches
from subcli.schema.ir import SourceInfo

from conftest import make_ir, make_media, make_segment


def _ir_with_segments(segments, language="ja"):
    return make_ir(
        segments=segments,
        source=SourceInfo(provider="test", model="unit", primary_language=language),
    )


def test_reconcile_repeated_chorus_1_to_1():
    ref = """
[color=#FFEE22]君の声が聞こえる[/color]
[color=#FFEE55]夜空に響いて[/color]
[color=#FFEE22]君の声が聞こえる[/color]
"""
    segments = [
        make_segment("seg_0001", 0, 3000, "君の声が聞こえる", kind="singing"),
        make_segment("seg_0002", 3500, 6500, "夜空に響いて", kind="singing"),
        make_segment("seg_0003", 7000, 10000, "君の声が聞こえる", kind="singing"),
    ]
    ir = _ir_with_segments(segments)
    result = propose_matches(ir, ref)
    assert len(result.proposals) == 3
    assert all(p["mapping_type"] == "1:1" for p in result.proposals)
    by_seg = {p["source_segment_ids"][0]: p for p in result.proposals}
    assert by_seg["seg_0001"]["proposed_lines"][0]["ref_line_id"] == "ref_001"
    assert by_seg["seg_0002"]["proposed_lines"][0]["ref_line_id"] == "ref_002"
    assert by_seg["seg_0003"]["proposed_lines"][0]["ref_line_id"] == "ref_003"
    assert "repeated_ref_lines" in by_seg["seg_0001"]["flags"]
    assert by_seg["seg_0001"]["proposed_lines"][0]["color_spans"][0]["colors"] == ["#FFEE22"]
    assert result.summary["matched_ref_lines"] == 3
    assert result.summary["unmatched_ref_lines"] == []


def test_reconcile_one_to_many_split():
    ref = """
[color=#FFEE22]君の声が聞こえる[/color]
[color=#FFEE55]夜空に響いて[/color]
"""
    segments = [
        make_segment("seg_0001", 0, 6000, "君の声が聞こえる 夜空に響いて", kind="singing"),
    ]
    result = propose_matches(_ir_with_segments(segments), ref)
    assert len(result.proposals) == 1
    prop = result.proposals[0]
    assert prop["mapping_type"] == "1:N"
    assert len(prop["proposed_lines"]) == 2
    assert {line["ref_line_id"] for line in prop["proposed_lines"]} == {"ref_001", "ref_002"}


def test_reconcile_many_to_one_merge():
    ref = "君の声が聞こえる\n"
    segments = [
        make_segment("seg_0001", 0, 1800, "君の声", kind="singing"),
        make_segment("seg_0002", 2000, 4200, "が聞こえる", kind="singing"),
    ]
    result = propose_matches(_ir_with_segments(segments), ref)
    assert len(result.proposals) == 1
    prop = result.proposals[0]
    assert prop["mapping_type"] == "N:1"
    assert prop["source_segment_ids"] == ["seg_0001", "seg_0002"]
    assert len(prop["proposed_lines"]) == 1


def test_reconcile_flags_unmatched_and_color_mismatch():
    ref = """
[color=#FFEE22,#44DDFF]君の声が聞こえる[/color]
まったく別の歌詞です
"""
    segments = [make_segment("seg_0001", 0, 3000, "君の声が聞こえる", kind="singing")]
    result = propose_matches(_ir_with_segments(segments), ref)
    assert len(result.proposals) == 1
    prop = result.proposals[0]
    assert "color_speaker_count_mismatch" in prop["flags"]
    assert result.summary["unmatched_ref_lines"] == ["ref_002"]


def test_reconcile_low_score_flag():
    ref = "全然違うテキスト\n"
    segments = [make_segment("seg_0001", 0, 3000, "君の声が聞こえる", kind="singing")]
    result = propose_matches(_ir_with_segments(segments), ref)
    if result.proposals:
        assert "low_phonetic_score" in result.proposals[0]["flags"]
