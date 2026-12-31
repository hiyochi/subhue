from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from subhue.align.helpers import trim_stretched_speech_word
from subhue.cli import edit_cmd, pipeline_cmd, pipeline_stages, plan_cmd, review_cmd
from subhue.core.workspace import Workspace, write_json_atomic
from subhue.export.ass_renderer import _clean_render_text
from subhue.postprocess.resegment import (
    apply_agent_resegment,
    merge_short_clauses,
    prepare_agent_resegment,
)
from subhue.providers.base import ProviderOutput, ProviderSegment
from subhue.schema.fx_plan import FxPlan
from subhue.schema.ir import MediaInfo, Segment, SourceInfo, TranscriptIR, Word, is_segment_alignment_dirty
from subhue.schema.response import SubhueError


def _make_ir(segments: list[Segment], *, revision: int = 1, lang: str = "en") -> TranscriptIR:
    return TranscriptIR(
        media=MediaInfo(
            file_name="demo.mp4",
            duration_ms=400_000,
            fps="30",
            width=1920,
            height=1080,
            display_width=1920,
            display_height=1080,
            aspect_profile="landscape",
            has_video=True,
            audio_codec="opus",
        ),
        source=SourceInfo(provider="qwen3-asr", model="qwen3-asr-1.7b", primary_language=lang),
        segments=segments,
        revision=revision,
    )


def _init_ws(tmp_path: Path) -> tuple[Path, Workspace]:
    video = tmp_path / "demo.mp4"
    video.write_bytes(b"0" * 256)
    ws = Workspace.create(tmp_path, video)
    ws.set_media(
        {
            "file_name": video.name,
            "duration_ms": 400_000,
            "coded_width": 1920,
            "coded_height": 1080,
            "display_width": 1920,
            "display_height": 1080,
            "has_video": True,
            "is_vfr": False,
            "audio_codec": "opus",
            "audio_stream_index": 1,
            "fingerprint": ws.manifest["video"]["fingerprint"],
        }
    )
    return video, ws


def test_agent_resegment_schema_hint_overlap_msg_and_dry_run_words(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    video, ws = _init_ws(tmp_path)
    monkeypatch.chdir(tmp_path)
    words = [
        Word(text="One", start_ms=0, end_ms=300),
        Word(text="two", start_ms=300, end_ms=600),
        Word(text="three", start_ms=600, end_ms=900),
        Word(text="four", start_ms=900, end_ms=1200),
    ]
    ir = _make_ir([Segment(id="seg_0001", start_ms=0, end_ms=1200, text="One two three four", words=words)])
    prep = prepare_agent_resegment(ir)
    hint = prep["schema_hint"]
    assert "BOTH INCLUSIVE" in hint
    assert "prev.to + 1" in hint
    assert '"to": 16' in hint

    with pytest.raises(SubhueError) as exc:
        apply_agent_resegment(ir, {"base_revision": 1, "groups": [{"from": 0, "to": 2}, {"from": 2, "to": 3}]})
    assert "next group must start at 3" in exc.value.message

    ws.write_stage("04_aligned", ir)
    bfile = tmp_path / "b.json"
    write_json_atomic(bfile, {"base_revision": 1, "groups": [{"from": 0, "to": 1}, {"from": 2, "to": 3}]})
    res = pipeline_stages.impl_resegment(str(video), None, strategy="agent", apply_path=str(bfile), dry_run=True)
    assert res["cues_preview"][0]["first_word"] == "One"
    assert res["cues_preview"][0]["last_word"] == "two"
    assert res["cues_preview"][0]["global_word_range"] == [0, 2]
    assert res["cues_preview"][1]["first_word"] == "three"
    assert res["cues_preview"][1]["last_word"] == "four"


def test_commentary_semantic_merge_combines_short_clauses() -> None:
    segs = [
        Segment(id="seg_0001", start_ms=0, end_ms=2200, text="As the title suggests,"),
        Segment(id="seg_0002", start_ms=2350, end_ms=4400, text="and yet the town moves."),
        Segment(id="seg_0003", start_ms=6000, end_ms=8200, text="A separate thought."),
    ]
    merged, count = merge_short_clauses(segs, max_duration_ms=7500, max_gap_ms=700)
    assert count == 1
    assert len(merged) == 2
    assert merged[0].text == "As the title suggests, and yet the town moves."
    assert merged[1].text == "A separate thought."


def test_trim_stretched_leading_word_and_view_anomalies(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    seg_lead = Segment(
        id="seg_0001",
        start_ms=250_850,
        end_ms=262_060,
        text="As the title",
        words=[
            Word(text="As", start_ms=250_850, end_ms=260_300),
            Word(text="the", start_ms=260_300, end_ms=261_000),
            Word(text="title", start_ms=261_000, end_ms=262_060),
        ],
    )
    changed = trim_stretched_speech_word(seg_lead, [(259_900, 262_060)])
    assert changed is True
    assert seg_lead.start_ms >= 259_800
    assert seg_lead.ext.get("stretched_word_trimmed") is True

    video, ws = _init_ws(tmp_path)
    monkeypatch.chdir(tmp_path)
    anom_seg = Segment(
        id="seg_0002",
        start_ms=0,
        end_ms=10_500,
        text="Long stretched cue",
        words=[
            Word(text="Long", start_ms=0, end_ms=4_500),
            Word(text="stretched", start_ms=7_000, end_ms=8_000),
            Word(text="cue", start_ms=8_000, end_ms=10_500),
        ],
    )
    ws.write_stage("05_timed", _make_ir([anom_seg], revision=1))
    view = edit_cmd._impl_view(str(video), None, compact=True)
    assert view["timing_anomaly_seg_ids"] == ["seg_0002"]
    flags = view["segments"][0]["timing_anomalies"]
    assert set(flags) == {"long_cue", "stretched_word", "internal_word_gap"}


def test_is_segment_alignment_dirty_and_scoped_align_reports_buckets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    s_aligned_dirty = Segment(
        id="seg_0001", start_ms=0, end_ms=1000, text="a", ext={"alignment_status": "aligned", "words_dirty": True}
    )
    s_stale = Segment(id="seg_0002", start_ms=1000, end_ms=2000, text="b", ext={"alignment_status": "stale"})
    assert is_segment_alignment_dirty(s_aligned_dirty) is False
    assert is_segment_alignment_dirty(s_stale) is True

    video, ws = _init_ws(tmp_path)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(pipeline_cmd, "_ensure_media", lambda _ws, _cfg: ws.media)
    monkeypatch.setattr(pipeline_cmd, "_prepare_align_audio", lambda *_a, **_kw: {"wav": None, "intervals": []})

    ws.write_stage("05_timed", _make_ir([s_aligned_dirty, s_stale], revision=1))
    ws.write_stage("06_translated", _make_ir([s_aligned_dirty], revision=2))
    skip_res = pipeline_cmd._impl_align(str(video), None, aligner="qwen3", scoped=True, only_stale=True)
    assert skip_res["aligned"] == 0
    assert skip_res["realigned_segments"] == []
    assert skip_res["interpolated_segments"] == []
    assert skip_res["skipped_segments"] == []
    assert skip_res["stale_in_other_stages"] == {"05_timed": ["seg_0002"]}

    def _fake_align(ir: TranscriptIR, _cfg: Any, **_kw: Any) -> dict[str, Any]:
        for s in ir.segments:
            s.words = [Word(text="b", start_ms=1000, end_ms=2000)]
            s.ext["alignment_status"] = "aligned"
        return {"aligned": len(ir.segments), "interpolated": 0, "aligner": "qwen3", "tracks": 1, "windows": 1}

    monkeypatch.setattr(pipeline_cmd, "run_alignment", _fake_align)
    run_res = pipeline_cmd._impl_align(
        str(video),
        None,
        aligner="qwen3",
        scoped=True,
        only_stale=True,
        stage="05_timed",
        allow_invalidate_downstream=True,
    )
    assert run_res["realigned_segments"] == ["seg_0002"]
    assert run_res["interpolated_segments"] == []
    assert run_res["skipped_segments"] == []


def test_compare_windows_proper_noun_variants_and_multi_cross_check(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert pipeline_cmd._is_proper_noun_variant("SoreMachi", "Sorimachi") is True
    assert pipeline_cmd._is_proper_noun_variant("apple", "orange") is False

    base_ir = _make_ir(
        [
            Segment(id="seg_0001", start_ms=0, end_ms=2000, text="I love SoreMachi."),
            Segment(id="seg_0002", start_ms=2000, end_ms=4000, text="It rains heavily."),
        ]
    )
    cmp_ir = _make_ir(
        [
            Segment(id="c_0001", start_ms=0, end_ms=2000, text="I love Sorimachi."),
            Segment(id="c_0002", start_ms=2000, end_ms=4000, text="It snows softly."),
        ]
    )
    final_ir = _make_ir(
        [
            Segment(id="seg_0001", start_ms=0, end_ms=2000, text="I love SoreMachi."),
            Segment(id="seg_0002", start_ms=2000, end_ms=4000, text="It rains softly."),
        ]
    )
    rows = pipeline_cmd._build_compare_windows(base_ir, cmp_ir, final_ir=final_ir)
    assert len(rows) == 2
    assert rows[0]["diff_kind"] == "proper_noun_variant"
    assert rows[0]["final_text"] == "I love SoreMachi."
    assert rows[1]["diff_kind"] == "content"
    assert rows[1]["final_text"] == "It rains softly."

    diff = review_cmd.diff_transcripts("SoreMachi is great", "Sorimachi is wonderful")
    assert diff["proper_noun_variants"] == [{"type": "replace", "original": "SoreMachi", "alternative": "Sorimachi"}]
    assert diff["disagreements"] == [{"type": "replace", "original": "great", "alternative": "wonderful"}]

    video, ws = _init_ws(tmp_path)
    monkeypatch.chdir(tmp_path)
    ws.write_stage(
        "04_aligned", _make_ir([Segment(id="seg_0001", start_ms=1000, end_ms=3000, text="SoreMachi is great")])
    )

    def fake_audio(_src, dst, *_a, **_kw):
        Path(dst).parent.mkdir(parents=True, exist_ok=True)
        Path(dst).write_bytes(b"M4A")
        return Path(dst)

    def fake_run_binary(_cfg, _bin, args, **_kw):
        Path(args[-1]).write_bytes(b"WAV")

    class DummyProvider:
        def __init__(self, name: str, text: str) -> None:
            self._name = name
            self._text = text

        def transcribe(self, _ctx):
            return ProviderOutput(
                provider=self._name,
                model="m",
                modality="audio",
                primary_language="en",
                segments=[ProviderSegment(start_ms=0, end_ms=2000, text=self._text)],
                capabilities={"has_word_timestamps": False, "has_diarization": False, "has_confidence": False},
            )

    monkeypatch.setattr(review_cmd, "encode_audio_chunk_capped", fake_audio)
    monkeypatch.setattr(review_cmd, "run_binary", fake_run_binary)
    monkeypatch.setattr(
        pipeline_cmd,
        "_provider_for",
        lambda name, _cfg: DummyProvider(
            name, "Sorimachi is great" if name == "cohere-asr" else "SoreMachi is awesome"
        ),
    )
    res = review_cmd._impl_review_clips(
        video=str(video),
        range_="00:01-00:03",
        cross_check="cohere-asr,faster-whisper",
    )
    assert res["cross_check"]["providers"] == ["cohere-asr", "faster-whisper"]
    assert len(res["clips"][0]["cross_checks"]) == 2
    assert res["cross_check"]["total_disagreements"] == 1


def test_verify_qa_summary_excludes_waived_and_attaches_seg_ids(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    video, ws = _init_ws(tmp_path)
    monkeypatch.chdir(tmp_path)
    seg = Segment(
        id="seg_0001",
        start_ms=0,
        end_ms=5000,
        text="Wait for it",
        words=[Word(text="Wait", start_ms=0, end_ms=500), Word(text="it", start_ms=3500, end_ms=5000)],
        translations={"zh-CN": "等等看"},
        ext={"accepted_reviews": [{"code": "INTERNAL_WORD_GAP", "reason": "confirmed pause"}]},
    )
    ws.write_stage("07_formatted", _make_ir([seg], revision=1))
    res = plan_cmd._impl_verify(str(video), None, display_mode="bilingual", strict=False)
    assert res["delivery_status"] == "ready"
    qa = res["qa_summary"]
    assert qa["internal_gap_count"] == 0
    assert qa["waived_count"] == 1
    assert qa["waived_by_code"] == {"INTERNAL_WORD_GAP": 1}
    assert qa["waived_seg_ids"] == {"INTERNAL_WORD_GAP": ["seg_0001"]}


def test_fx_plan_punctuation_preserve_commas() -> None:
    from subhue.export.fx_suggest import build_fx_suggestion

    plan = FxPlan(punctuation="preserve_commas")
    assert plan.strip_trailing_punct is True
    assert plan.replace_inner_cjk_punct is False
    cleaned = _clean_render_text(
        "她是个呆瓜，而我想娶她。",
        is_cjk_target=True,
        strip_trailing=plan.strip_trailing_punct,
        replace_inner_cjk=plan.replace_inner_cjk_punct,
    )
    assert cleaned == "她是个呆瓜，而我想娶她"

    plan_all = FxPlan(punctuation="preserve_all")
    assert plan_all.strip_trailing_punct is False
    assert plan_all.replace_inner_cjk_punct is False

    # Conversational profiles default to preserve_commas when no explicit preset is provided.
    ir_comm = _make_ir([Segment(id="seg_0001", start_ms=0, end_ms=3000, text="Hello there.", kind="speech")])
    sugg = build_fx_suggestion(ir_comm, {}, sample_frames=False, profile="commentary")
    assert sugg["fx_plan"]["punctuation"] == "preserve_commas"
    assert sugg["fx_plan"]["replace_inner_cjk_punct"] is False


def test_view_with_compare_overlays_candidates_side_by_side(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    video, ws = _init_ws(tmp_path)
    monkeypatch.chdir(tmp_path)
    base_ir = _make_ir(
        [
            Segment(id="seg_0001", start_ms=0, end_ms=2000, text="I love SoreMachi."),
            Segment(id="seg_0002", start_ms=2000, end_ms=4000, text="It rains heavily."),
        ],
        revision=1,
    )
    ws.write_stage("04_aligned", base_ir)
    compare_dir = ws.run_dir / "compare"
    compare_dir.mkdir(parents=True, exist_ok=True)
    cand_cohere = _make_ir(
        [
            Segment(id="c_0001", start_ms=0, end_ms=2000, text="I love Sorimachi."),
            Segment(id="c_0002", start_ms=2000, end_ms=4000, text="It snows softly."),
        ]
    )
    cand_cohere.source.provider = "cohere-asr"
    write_json_atomic(compare_dir / "cohere-asr.json", cand_cohere.model_dump(mode="json"))

    view_compact = edit_cmd._impl_view(str(video), None, compact=True, with_compare=True)
    assert view_compact["compare_providers"] == ["cohere-asr"]
    assert view_compact["segments"][0]["compare"]["cohere-asr"]["diff_kind"] == "proper_noun_variant"
    assert view_compact["segments"][1]["compare"]["cohere-asr"]["diff_kind"] == "content"

    view_full = edit_cmd._impl_view(str(video), None, compact=False, with_compare=True)
    assert view_full["compare_providers"] == ["cohere-asr"]
    assert view_full["segments"][1]["compare"]["cohere-asr"]["text"] == "It snows softly."


def test_trim_stretched_interior_word_with_vad_gap() -> None:
    seg = Segment(
        id="seg_0001",
        start_ms=10_000,
        end_ms=20_000,
        text="And wait here",
        words=[
            Word(text="And", start_ms=10_000, end_ms=10_500),
            Word(text="wait", start_ms=10_500, end_ms=19_200),
            Word(text="here", start_ms=19_200, end_ms=20_000),
        ],
    )
    # Long silent cutaway inside the middle word: speech is only active 10.0-11.0s and 17.5-20.0s.
    changed = trim_stretched_speech_word(seg, [(10_000, 11_000), (17_500, 20_000)])
    assert changed is True
    assert seg.ext.get("stretched_word_trimmed") is True
    assert seg.ext.get("interior_gap_detected") is True
    assert seg.words[1].start_ms >= 17_400


def test_patch_set_text_then_set_timing_reconciles_dirty_segments() -> None:
    from subhue.schema.patch import PatchRequest, apply_patch

    ir = _make_ir(
        [
            Segment(
                id="seg_0534",
                start_ms=201_000,
                end_ms=203_000,
                text="I really gotta watch this",
                words=[
                    Word(text="I", start_ms=201_000, end_ms=201_200),
                    Word(text="really", start_ms=201_200, end_ms=201_600),
                    Word(text="gotta", start_ms=201_600, end_ms=202_000),
                    Word(text="watch", start_ms=202_000, end_ms=202_500),
                    Word(text="this", start_ms=202_500, end_ms=203_000),
                ],
                ext={"alignment_status": "aligned"},
            )
        ]
    )
    after, summary = apply_patch(
        ir,
        PatchRequest.model_validate(
            {
                "base_revision": 1,
                "mode": "proofread",
                "operations": [
                    {"op": "set_text", "seg_id": "seg_0534", "text": "You should definitely check out this anime now"},
                    {"op": "set_timing", "seg_id": "seg_0534", "start_ms": 201_720, "end_ms": 203_320},
                ],
            }
        ),
    )
    assert after.segments[0].ext["alignment_status"] == "aligned"
    assert not after.segments[0].ext.get("words_dirty")
    assert "dirty_segments" not in summary


def test_layout_avoids_breaking_titles_and_tight_phrases() -> None:
    from subhue.postprocess.layout import _balanced_two_line_break

    zh_title = "《Soredemo Machi wa Mawatteiru》——简称《SoreMachi》（小镇转）——"
    zh_brks = _balanced_two_line_break(zh_title, max_units=22.0)
    assert zh_brks is not None
    assert zh_title[: zh_brks[0]].endswith("——")

    en_line = "I can't believe you aren't reading it yet. Have you read this series?"
    en_brks = _balanced_two_line_break(en_line, max_units=30.0)
    assert en_brks is not None
    assert en_line[: en_brks[0]].strip().endswith(".")

    en_art = "However, one day Emperor Hirohito paid a diplomatic visit to German-occupied France"
    art_brks = _balanced_two_line_break(en_art, max_units=30.0)
    assert art_brks is not None
    assert not en_art[: art_brks[0]].strip().lower().endswith(" a")


def test_review_clips_repeated_range_increments_index_and_glossary_filter(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from subhue.cli.common import translated_glossary_terms

    assert translated_glossary_terms(
        {"SHAFT": "", "SoreMachi": "   ", "Hotori": "步鸟", "Kain": {"translation": "凯恩", "variants": ["Kaim"]}}
    ) == ["Hotori", "Kain"]

    video, ws = _init_ws(tmp_path)
    monkeypatch.chdir(tmp_path)
    ws.write_stage("04_aligned", _make_ir([Segment(id="seg_0001", start_ms=1000, end_ms=3000, text="Hello world")]))

    def fake_audio(_src, dst, *_a, **_kw):
        Path(dst).parent.mkdir(parents=True, exist_ok=True)
        Path(dst).write_bytes(b"M4A")
        return Path(dst)

    monkeypatch.setattr(review_cmd, "encode_audio_chunk_capped", fake_audio)
    r1 = review_cmd._impl_review_clips(video=str(video), range_="00:01-00:03")
    r2 = review_cmd._impl_review_clips(video=str(video), range_="00:01-00:03")
    assert r1["clips"][0]["index"] == 1
    assert r2["clips"][0]["index"] == 2
    assert "clip_001_" in r1["clips"][0]["audio_path"]
    assert "clip_002_" in r2["clips"][0]["audio_path"]
    assert len(r2["history"]) == 1
    assert r2["history"][0]["clips"][0]["index"] == 1


def test_workspace_find_binds_owner_project_dir(tmp_path: Path) -> None:
    other_project = tmp_path / "videos"
    other_project.mkdir()
    video = other_project / "essay.mkv"
    video.write_bytes(b"v" * 64)
    ws_created = Workspace.create(other_project, video)

    unrelated_cwd = tmp_path / "repo"
    unrelated_cwd.mkdir()
    ws_found = Workspace.find(unrelated_cwd, work_dir=str(ws_created.run_dir))
    assert ws_found.project_dir == other_project.resolve()


def test_prepare_align_audio_reuses_vad_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _video, ws = _init_ws(tmp_path)
    wav_path = ws.run_dir / "chunks" / "media" / "align_16k.wav"
    wav_path.parent.mkdir(parents=True, exist_ok=True)
    wav_path.write_bytes(b"RIFF" + b"0" * 64)
    monkeypatch.setattr(pipeline_cmd, "_audio_cache_matches", lambda *_a, **_kw: True)
    calls = {"vad": 0}

    def _fake_vad(_wav, _cfg):
        calls["vad"] += 1
        return [(1000, 3000)]

    monkeypatch.setattr(pipeline_cmd, "detect_speech_intervals_auto", _fake_vad)
    assert ws.media is not None
    r1 = pipeline_cmd._prepare_align_audio(ws, ws.media, {}, want_vocal_sep=False)
    r2 = pipeline_cmd._prepare_align_audio(ws, ws.media, {}, want_vocal_sep=False)
    assert r1["vad_cached"] is False
    assert r2["vad_cached"] is True
    assert r2["intervals"] == [(1000, 3000)]
    assert calls["vad"] == 1


def test_review_clips_cross_check_flags_possible_drop(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    clip = tmp_path / "clip.m4a"
    clip.write_bytes(b"M4A")

    def fake_run_binary(_cfg, _bin, args, **_kw):
        Path(args[-1]).write_bytes(b"WAV")

    class DropProvider:
        def transcribe(self, _ctx):
            return ProviderOutput(
                provider="faster-whisper",
                model="large-v3",
                modality="audio",
                primary_language="en",
                segments=[ProviderSegment(start_ms=0, end_ms=2000, text="cute boy.")],
                capabilities={"has_word_timestamps": False, "has_diarization": False, "has_confidence": False},
            )

    monkeypatch.setattr(review_cmd, "run_binary", fake_run_binary)
    monkeypatch.setattr(pipeline_cmd, "_provider_for", lambda _n, _c: DropProvider())
    res = review_cmd._run_clip_cross_check(
        clip,
        "Very cute boy. Good enough for you is good enough.",
        provider_name="faster-whisper",
        model_override="large-v3",
        language="en",
        cfg={},
        base_profile={},
        profile_name="commentary",
        project_root=tmp_path,
        duration_ms=5000,
    )
    assert res["possible_drop"] is True
    assert "hint" in res
