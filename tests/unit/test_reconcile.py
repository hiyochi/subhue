from __future__ import annotations

from conftest import make_ir, make_segment

from subhue.align.reconcile import propose_matches
from subhue.schema.ir import SourceInfo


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


def test_japanese_phonetic_word_level_and_embedded_loanwords():
    from subhue.align.phonetic import phonetic_tokens

    mimamo = [t.phonetic for t in phonetic_tokens("見守っていてくれたね", language="ja")]
    assert mimamo[0].startswith("mimamo")
    kotoba = [t.phonetic for t in phonetic_tokens("言葉なんて", language="ja")]
    assert "kotoba" in kotoba[0]
    sekai = [t.phonetic for t in phonetic_tokens("世界はひとつ", language="ja")]
    assert "sekai" in sekai[0]
    embedded = [t.phonetic for t in phonetic_tokens("ありがとうミュージック永遠に", language="ja")]
    assert embedded == ["arigatou", "music", "eien", "ni"]
    happy = [t.phonetic for t in phonetic_tokens("あったかハッピーメモリ！", language="ja")]
    assert happy == ["attaka", "happy", "memory"]


def test_reconcile_ignores_single_token_noise_rounds():
    ref = """
君の声が聞こえる
ありがとうミュージック永遠に
"""
    segments = [
        make_segment("seg_0001", 0, 5000, "君の声が聞こえる ありがとうミュージック永遠に", kind="singing"),
        make_segment("seg_0002", 20000, 23000, "ありがとう", kind="speech"),
    ]
    result = propose_matches(_ir_with_segments(segments), ref)
    matched_segs = {sid for p in result.proposals for sid in p["source_segment_ids"]}
    assert "seg_0001" in matched_segs
    assert "seg_0002" not in matched_segs
    assert result.summary["matched_ref_lines"] == 2


def test_reconcile_shared_ref_does_not_drop_other_lines_in_1n():
    ref = """
夢を熱烈に追い続けてこう
仲間がいればピンチもなんのその
言葉なんていらないんだ
君さえいれば
"""
    segments = [
        make_segment(
            "seg_0001",
            0,
            10000,
            "夢を熱烈に追い続けてこう 仲間がいればピンチもなんのその",
            kind="singing",
        ),
        make_segment(
            "seg_0002",
            10000,
            20000,
            "ピンチもなんのその 言葉なんていらないんだ 君さえいれば",
            kind="singing",
        ),
    ]
    result = propose_matches(_ir_with_segments(segments), ref)
    assert result.summary["matched_ref_lines"] == 4
    assert result.summary["unmatched_ref_lines"] == []
    by_seg = {p["source_segment_ids"][0]: p for p in result.proposals}
    assert by_seg["seg_0002"]["mapping_type"] == "1:N"
    assert {"ref_003", "ref_004"}.issubset({ln["ref_line_id"] for ln in by_seg["seg_0002"]["proposed_lines"]})
