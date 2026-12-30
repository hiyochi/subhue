from __future__ import annotations

import pytest
from conftest import make_ir, make_segment
from pydantic import ValidationError

from subhue.schema.ir import ColorSpan, migrate_ir
from subhue.schema.patch import PatchRequest, apply_patch
from subhue.schema.response import SubhueError


def test_migrate_ir_fills_defaults():
    raw = {
        "media": {
            "file_name": "old.mp4",
            "coded_width": 1280,
            "coded_height": 720,
            "duration_ms": 5000,
        },
        "segments": [{"id": "seg_0001", "start_ms": 0, "end_ms": 1000, "text": "hi"}],
    }
    ir = migrate_ir(raw)
    assert ir.revision == 0
    assert ir.media.display_width == 1280
    assert ir.media.display_height == 720
    assert ir.segments[0].layout.orig_breaks == []
    assert ir.segments[0].track == 0


def test_invariants_reject_bad_ir():
    with pytest.raises(ValidationError):
        make_ir(segments=[make_segment("seg_0001", 0, 1000, "a", speaker_ids=["ghost"])])
    with pytest.raises(ValidationError):
        make_ir(
            segments=[
                make_segment(
                    "seg_0001",
                    0,
                    1000,
                    "abc",
                    color_spans=[ColorSpan(start_grapheme=0, end_grapheme=9, colors=["#FFFFFF"])],
                )
            ]
        )
    with pytest.raises(ValidationError):
        make_ir(segments=[make_segment("seg_0001", 0, 1000, "a"), make_segment("seg_0001", 1000, 2000, "b")])
    with pytest.raises(ValidationError):
        make_ir(segments=[make_segment("seg_0001", 0, 70_000, "a")])
    with pytest.raises(ValidationError):
        make_ir(segments=[make_segment("seg_0001", 500, 100, "a")])


def test_patch_revision_conflict():
    ir = make_ir()
    req = PatchRequest(
        base_revision=99,
        mode="translate_only",
        operations=[{"op": "set_translation", "seg_id": "seg_0001", "lang": "zh-CN", "text": "你好"}],
    )
    with pytest.raises(SubhueError) as exc:
        apply_patch(ir, req)
    assert exc.value.error_code == "REVISION_CONFLICT"


def test_translate_only_locks_structure():
    ir = make_ir()
    req = PatchRequest(
        base_revision=0,
        mode="translate_only",
        operations=[{"op": "set_text", "seg_id": "seg_0001", "text": "x"}],
    )
    with pytest.raises(SubhueError) as exc:
        apply_patch(ir, req)
    assert exc.value.error_code == "PATCH_OP_FORBIDDEN"
    req_ok = PatchRequest(
        base_revision=0,
        mode="translate_only",
        operations=[
            {"op": "set_translation", "seg_id": "seg_0001", "lang": "zh-CN", "text": "你好世界"},
            {"op": "rename_speaker", "speaker_id": "spk_0", "name": "A"},
        ],
    )
    new_ir, summary = apply_patch(ir, req_ok)
    assert new_ir.revision == 1
    assert new_ir.segments[0].translations["zh-CN"] == "你好世界"
    assert summary["structural_changed"] is False


def test_translate_only_rejects_color_span_out_of_range():
    ir = make_ir()
    req = PatchRequest(
        base_revision=0,
        mode="translate_only",
        operations=[
            {
                "op": "set_translation",
                "seg_id": "seg_0001",
                "lang": "zh-CN",
                "text": "ab",
                "translation_color_spans": [{"start_grapheme": 0, "end_grapheme": 5, "colors": ["#FFEE22"]}],
            }
        ],
    )
    with pytest.raises(SubhueError) as exc:
        apply_patch(ir, req)
    assert exc.value.error_code == "COLOR_SPAN_OUT_OF_RANGE"


def test_adopt_1_to_n_splits_with_placeholder_times():
    ir = make_ir(
        segments=[make_segment("seg_0001", 1000, 5000, "キラキラ キラキラ", ext={"alignment_status": "aligned"})],
        reconcile_proposals=[
            {
                "proposal_id": "prop_001",
                "mapping_type": "1:N",
                "source_segment_ids": ["seg_0001"],
                "match_score": 0.9,
                "flags": [],
                "proposed_lines": [
                    {
                        "ref_line_id": "ref_001",
                        "text": "キラキラ",
                        "kind": "singing",
                        "color_spans": [{"start_grapheme": 0, "end_grapheme": 4, "colors": ["#FFEE22"]}],
                    },
                    {
                        "ref_line_id": "ref_002",
                        "text": "きらきら",
                        "kind": "singing",
                        "color_spans": [{"start_grapheme": 0, "end_grapheme": 4, "colors": ["#FFEE55"]}],
                        "translation": "闪闪",
                    },
                ],
            }
        ],
    )
    req = PatchRequest(
        base_revision=0,
        mode="reconcile_resolve",
        operations=[{"op": "adopt_proposal", "proposal_id": "prop_001"}],
    )
    new_ir, summary = apply_patch(ir, req)
    assert len(new_ir.segments) == 2
    assert new_ir.reconcile_proposals == []
    a, b = new_ir.segments
    assert a.id == "seg_0001"
    assert a.start_ms == 1000
    assert b.start_ms >= a.end_ms
    assert b.end_ms == 5000
    assert a.end_ms > a.start_ms and b.end_ms > b.start_ms
    assert a.text == "キラキラ"
    assert b.text == "きらきら"
    assert b.translations["zh-CN"] == "闪闪"
    assert a.ext["alignment_status"] == "coarse"
    assert b.ext["alignment_status"] == "coarse"
    assert a.color_spans[0].colors == ["#FFEE22"]
    assert summary["structural_changed"] is True


def test_adopt_n_to_one_merges_segments():
    ir = make_ir(
        segments=[
            make_segment("seg_0001", 1000, 2000, "キラキラ"),
            make_segment("seg_0002", 2100, 3500, "キラキラ"),
        ],
        reconcile_proposals=[
            {
                "proposal_id": "prop_001",
                "mapping_type": "N:1",
                "source_segment_ids": ["seg_0001", "seg_0002"],
                "match_score": 0.8,
                "flags": ["color_speaker_count_mismatch"],
                "proposed_lines": [
                    {
                        "ref_line_id": "ref_001",
                        "text": "キラキラ キラキラ",
                        "kind": "singing",
                        "color_spans": [{"start_grapheme": 0, "end_grapheme": 9, "colors": ["#AA33CC", "#FF9922"]}],
                    }
                ],
            }
        ],
    )
    req = PatchRequest(
        base_revision=0,
        mode="reconcile_resolve",
        operations=[{"op": "reject_proposal", "proposal_id": "missing"}]
        if False
        else [{"op": "adopt_proposal", "proposal_id": "prop_001", "fields": ["text", "color_spans"]}],
    )
    new_ir, _ = apply_patch(ir, req)
    assert len(new_ir.segments) == 1
    seg = new_ir.segments[0]
    assert seg.start_ms == 1000 and seg.end_ms == 3500
    assert seg.text == "キラキラ キラキラ"
    assert seg.color_spans[0].colors == ["#AA33CC", "#FF9922"]
    assert seg.ext["alignment_status"] == "coarse"


def test_reject_proposal_and_missing_proposal():
    ir = make_ir(
        reconcile_proposals=[
            {
                "proposal_id": "prop_001",
                "mapping_type": "1:1",
                "source_segment_ids": ["seg_0001"],
                "match_score": 0.9,
                "proposed_lines": [{"ref_line_id": "ref_001", "text": "x"}],
            }
        ]
    )
    req = PatchRequest(
        base_revision=0, mode="reconcile_resolve", operations=[{"op": "reject_proposal", "proposal_id": "prop_001"}]
    )
    new_ir, _ = apply_patch(ir, req)
    assert new_ir.reconcile_proposals == []
    req2 = PatchRequest(
        base_revision=1, mode="reconcile_resolve", operations=[{"op": "reject_proposal", "proposal_id": "prop_999"}]
    )
    with pytest.raises(SubhueError):
        apply_patch(new_ir, req2)


def test_proofread_speaker_merge_and_frozen_guard():
    ir = make_ir(
        segments=[
            make_segment(
                "seg_0001",
                1000,
                3000,
                "abc",
                speaker_ids=["spk_0", "c1_spk_0"],
                words=[{"text": "abc", "start_ms": 1000, "end_ms": 3000, "speaker_id": "c1_spk_0"}],
            ),
            make_segment("seg_0002", 4000, 5000, "def", speaker_ids=["spk_1"]),
        ],
        speakers={
            "spk_0": {"name": "Singer A", "style": {"color": "#FFEE22"}},
            "spk_1": {"name": "Singer B", "style": {"color": "#FFEE55"}},
            "c1_spk_0": {"name": "Guest", "style": {"color": "#CCCCCC"}},
        },
    )
    req = PatchRequest(
        base_revision=0,
        mode="proofread",
        operations=[{"op": "merge_speakers", "from_speaker_id": "c1_spk_0", "to_speaker_id": "spk_1"}],
    )
    new_ir, _ = apply_patch(ir, req)
    assert "c1_spk_0" not in new_ir.speakers
    assert new_ir.segments[0].speaker_ids == ["spk_0", "spk_1"]
    assert new_ir.segments[0].words[0].speaker_id == "spk_1"
    merge_req = PatchRequest(
        base_revision=1, mode="proofread", operations=[{"op": "merge_segments", "seg_ids": ["seg_0001", "seg_0002"]}]
    )
    with pytest.raises(SubhueError) as exc:
        apply_patch(new_ir, merge_req, structure_frozen=True)
    assert exc.value.error_code == "STRUCTURE_FROZEN"
    merged, summary = apply_patch(new_ir, merge_req, structure_frozen=False)
    assert len(merged.segments) == 1
    assert merged.segments[0].text == "abc def"
    assert summary["structural_changed"] is True


def test_set_text_marks_color_dirty_and_split_segment():
    ir = make_ir(
        segments=[
            make_segment(
                "seg_0001",
                0,
                4000,
                "キラキラ",
                color_spans=[{"start_grapheme": 0, "end_grapheme": 4, "colors": ["#FFEE22"]}],
            )
        ]
    )
    req = PatchRequest(
        base_revision=0,
        mode="proofread",
        operations=[
            {"op": "set_text", "seg_id": "seg_0001", "text": "キラキラ!"},
            {"op": "split_segment", "seg_id": "seg_0001", "split_grapheme": 2},
        ],
    )
    new_ir, _ = apply_patch(ir, req)
    assert len(new_ir.segments) == 2
    assert new_ir.segments[0].text == "キラ"
    assert new_ir.segments[1].text == "キラ!"
    assert new_ir.segments[0].end_ms <= new_ir.segments[1].start_ms
    assert new_ir.segments[0].ext["color_spans_dirty"] is True


def test_merge_segments_rejects_single_segment():
    ir = make_ir()
    req = PatchRequest(
        base_revision=0, mode="proofread", operations=[{"op": "merge_segments", "seg_ids": ["seg_0001"]}]
    )
    with pytest.raises(SubhueError):
        apply_patch(ir, req)


def test_proofread_set_timing_rescales_words_and_validates():
    ir = make_ir(
        segments=[
            make_segment(
                "seg_0001",
                1000,
                2000,
                "ab",
                words=[
                    {"text": "a", "start_ms": 1000, "end_ms": 1500},
                    {"text": "b", "start_ms": 1500, "end_ms": 2000},
                ],
            )
        ]
    )
    req = PatchRequest(
        base_revision=0,
        mode="proofread",
        operations=[{"op": "set_timing", "seg_id": "seg_0001", "start_ms": 1000, "end_ms": 3000}],
    )
    new_ir, _ = apply_patch(ir, req)
    seg = new_ir.segments[0]
    assert (seg.start_ms, seg.end_ms) == (1000, 3000)
    assert (seg.words[0].start_ms, seg.words[0].end_ms) == (1000, 2000)
    assert (seg.words[1].start_ms, seg.words[1].end_ms) == (2000, 3000)
    assert seg.ext["align_note"] == "manual_timing"

    bad = PatchRequest(
        base_revision=1,
        mode="proofread",
        operations=[{"op": "set_timing", "seg_id": "seg_0001", "start_ms": 4000, "end_ms": 3000}],
    )
    with pytest.raises(SubhueError):
        apply_patch(new_ir, bad)


def test_split_segment_preserves_words_by_word_index_and_grapheme():
    words = [
        {"text": "easy", "start_ms": 9760, "end_ms": 10000},
        {"text": "somehow", "start_ms": 10000, "end_ms": 10480},
        {"text": "make", "start_ms": 10560, "end_ms": 10800},
        {"text": "us", "start_ms": 10800, "end_ms": 11040},
    ]
    ir = make_ir(
        segments=[
            make_segment(
                "seg_0001",
                9760,
                11040,
                "easy somehow make us",
                language="en",
                words=words,
                ext={"alignment_status": "aligned", "aligner": "qwen3"},
            )
        ]
    )
    # 1. Explicit word-boundary split preserves exact timestamps and word arrays
    by_word, _ = apply_patch(
        ir,
        PatchRequest(
            base_revision=0,
            mode="proofread",
            operations=[{"op": "split_segment", "seg_id": "seg_0001", "split_before_word": 1}],
        ),
    )
    assert len(by_word.segments) == 2
    s0, s1 = by_word.segments
    assert (s0.text, s0.start_ms, s0.end_ms) == ("easy", 9760, 10000)
    assert (s1.text, s1.start_ms, s1.end_ms) == ("somehow make us", 10000, 11040)
    assert [w.text for w in s0.words] == ["easy"]
    assert [w.text for w in s1.words] == ["somehow", "make", "us"]
    assert s0.ext["alignment_status"] == "aligned"
    assert s1.ext["alignment_status"] == "aligned"
    assert s1.ext["aligner"] == "qwen3"

    # 2. split_grapheme aligned to a word boundary also preserves words automatically
    by_grapheme, _ = apply_patch(
        ir,
        PatchRequest(
            base_revision=0,
            mode="proofread",
            operations=[{"op": "split_segment", "seg_id": "seg_0001", "split_grapheme": 5}],
        ),
    )
    assert (by_grapheme.segments[0].start_ms, by_grapheme.segments[0].end_ms) == (9760, 10000)
    assert (by_grapheme.segments[1].start_ms, by_grapheme.segments[1].end_ms) == (10000, 11040)
    assert [w.text for w in by_grapheme.segments[1].words] == ["somehow", "make", "us"]

    # 3. preserve_alignment=False forces coarse proportional split
    forced_coarse, _ = apply_patch(
        ir,
        PatchRequest(
            base_revision=0,
            mode="proofread",
            operations=[
                {"op": "split_segment", "seg_id": "seg_0001", "split_grapheme": 5, "preserve_alignment": False}
            ],
        ),
    )
    assert forced_coarse.segments[0].words == []
    assert forced_coarse.segments[0].ext["alignment_status"] == "coarse"

    # 4. Explicit part start_ms/end_ms are honored when word alignment cannot be mapped
    manual_ir = make_ir(segments=[make_segment("seg_0001", 0, 4000, "alpha beta")])
    by_manual, _ = apply_patch(
        manual_ir,
        PatchRequest(
            base_revision=0,
            mode="proofread",
            operations=[
                {
                    "op": "split_segment",
                    "seg_id": "seg_0001",
                    "parts": [
                        {"text": "alpha", "start_ms": 100, "end_ms": 900},
                        {"text": "beta", "start_ms": 1200, "end_ms": 3500},
                    ],
                }
            ],
        ),
    )
    assert (by_manual.segments[0].start_ms, by_manual.segments[0].end_ms) == (100, 900)
    assert (by_manual.segments[1].start_ms, by_manual.segments[1].end_ms) == (1200, 3500)
    assert by_manual.segments[0].ext["alignment_status"] == "coarse"
    assert by_manual.segments[0].ext["align_note"] == "manual_timing"
