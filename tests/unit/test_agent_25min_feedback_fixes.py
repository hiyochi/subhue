from __future__ import annotations

from pathlib import Path

import pytest

from subhue.cli import edit_cmd, pipeline_cmd, pipeline_stages, translate_cmd, workspace_cmd
from subhue.core.workspace import Workspace
from subhue.media.burner import estimate_burn_output
from subhue.postprocess.linter import lint_ir
from subhue.postprocess.resegment import _enforce_max_chars_groups, apply_agent_resegment, prepare_agent_resegment
from subhue.postprocess.timing import refine_timing
from subhue.providers.base import detect_keyterm_echoes, find_glossary_variant_hits
from subhue.schema.ir import MediaInfo, Segment, SourceInfo, TranscriptIR, Word
from subhue.schema.patch import PatchRequest, apply_patch
from subhue.schema.response import SubhueError


def _make_ir(segments: list[Segment], *, revision: int = 1, lang: str = "en") -> TranscriptIR:
    return TranscriptIR(
        media=MediaInfo(
            file_name="demo.mp4",
            duration_ms=60_000,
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
    video.write_bytes(b"0" * 1024)
    ws = Workspace.create(tmp_path, video)
    ws.set_media(
        {
            "duration_ms": 60_000,
            "width": 1920,
            "height": 1080,
            "display_width": 1920,
            "display_height": 1080,
            "has_video": True,
            "is_vfr": False,
            "audio_codec": "opus",
            "audio_stream_index": 1,
        }
    )
    return video, ws


def test_align_scoped_defaults_to_active_stage_and_guards_upstream(tmp_path: Path, monkeypatch):
    video, ws = _init_ws(tmp_path)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(pipeline_cmd, "_ensure_media", lambda _ws, _cfg: ws.media)
    monkeypatch.setattr(pipeline_cmd, "_prepare_align_audio", lambda *_a, **_kw: {"wav": None, "intervals": []})

    base_segs = [
        Segment(
            id="seg_0001",
            start_ms=0,
            end_ms=2000,
            text="Keep me intact",
            translations={"zh-CN": "保留"},
            words=[
                Word(text="Keep", start_ms=0, end_ms=600),
                Word(text="me", start_ms=600, end_ms=1100),
                Word(text="intact", start_ms=1100, end_ms=2000),
            ],
            ext={"alignment_status": "aligned", "aligner": "qwen3"},
        ),
        Segment(
            id="seg_0002",
            start_ms=2000,
            end_ms=4000,
            text="Fix me now",
            translations={"zh-CN": "修复"},
            words=[
                Word(text="Fix", start_ms=2000, end_ms=2500),
                Word(text="me", start_ms=2500, end_ms=3000),
                Word(text="now", start_ms=3000, end_ms=4000),
            ],
            ext={"alignment_status": "aligned", "aligner": "qwen3"},
        ),
    ]
    ws.write_stage("04_aligned", _make_ir(base_segs, revision=1))
    ws.write_stage("05_timed", _make_ir(base_segs, revision=2))
    stale_segs = [s.model_copy(deep=True) for s in base_segs]
    stale_segs[1].ext["alignment_status"] = "stale"
    stale_segs[1].ext["words_dirty"] = True
    ws.write_stage("06_translated", _make_ir(stale_segs, revision=3))

    def _fake_align(ir, _cfg, **_kw):
        for s in ir.segments:
            s.words = [Word(text="realigned", start_ms=2100, end_ms=3900)]
            s.ext["alignment_status"] = "aligned"
            s.ext.pop("words_dirty", None)
        return {"aligned": len(ir.segments), "interpolated": 0, "aligner": "qwen3", "tracks": 1, "windows": 1}

    monkeypatch.setattr(pipeline_cmd, "run_alignment", _fake_align)

    # Targeting upstream 04_aligned without explicit opt-in is blocked.
    with pytest.raises(SubhueError) as exc:
        pipeline_cmd._impl_align(
            str(video),
            None,
            aligner="qwen3",
            scoped=True,
            seg_ids="seg_0002",
            stage="04_aligned",
            vocal_sep=False,
        )
    assert exc.value.error_code == "ALIGN_WOULD_INVALIDATE_DOWNSTREAM"
    assert "05_timed" in exc.value.details["downstream_stages"]

    # Default scoped align operates in place on 06_translated and preserves downstream/upstream freshness.
    res = pipeline_cmd._impl_align(str(video), None, aligner="qwen3", scoped=True, only_stale=True, vocal_sep=False)
    assert res["target_stage"] == "06_translated"
    assert res["preserved_downstream"] is True
    assert res["targeted_segments"] == ["seg_0002"]
    assert res["aligned"] == 1
    ws.refresh_stale()
    assert not ws.manifest["stages"]["05_timed"]["stale"]
    assert not ws.manifest["stages"]["06_translated"]["stale"]
    after_tr = ws.load_stage("06_translated")
    assert after_tr.segments[1].translations == {"zh-CN": "修复"}
    assert after_tr.segments[1].ext["alignment_status"] == "aligned"


def test_patch_next_action_includes_stage_and_aligner(tmp_path: Path, monkeypatch):
    video, ws = _init_ws(tmp_path)
    monkeypatch.chdir(tmp_path)
    segs = [
        Segment(
            id="seg_0001",
            start_ms=0,
            end_ms=2000,
            text="Original words here",
            words=[
                Word(text="Original", start_ms=0, end_ms=700),
                Word(text="words", start_ms=700, end_ms=1300),
                Word(text="here", start_ms=1300, end_ms=2000),
            ],
            ext={"alignment_status": "aligned", "aligner": "qwen3"},
        )
    ]
    ws.write_stage("05_timed", _make_ir(segs, revision=1))
    ws.write_stage("06_translated", _make_ir(segs, revision=2))
    patch_file = tmp_path / "p.json"
    patch_file.write_text(
        '{"base_revision": 2, "mode": "proofread", "operations": [{"op": "set_text", "seg_id": "seg_0001", "text": "Completely replaced sentence now"}]}',
        encoding="utf-8",
    )
    res = edit_cmd._impl_patch(str(video), None, str(patch_file))
    assert res["next_action"]["args"]["stage"] == "06_translated"
    assert res["next_action"]["args"]["aligner"] == "qwen3"
    assert "--stage 06_translated" in res["next"]
    assert "--aligner qwen3" in res["next"]


def test_refine_timing_preserve_cues_lineage_and_cache(tmp_path: Path, monkeypatch):
    seg = Segment(
        id="seg_0001",
        start_ms=0,
        end_ms=3000,
        text="Hello world",
        translations={"zh-CN": "你好世界"},
        words=[Word(text="Hello", start_ms=0, end_ms=500), Word(text="world", start_ms=1500, end_ms=2000)],
    )
    ir_keep = _make_ir([seg.model_copy(deep=True)])
    rep_keep = refine_timing(ir_keep, pause_ms=300, preserve_cues=True)
    assert rep_keep["split_segments"] == 0
    assert rep_keep["preserve_cues"] is True
    assert len(ir_keep.segments) == 1

    ir_split = _make_ir([seg.model_copy(deep=True)])
    rep_split = refine_timing(ir_split, pause_ms=300, preserve_cues=False)
    assert rep_split["split_segments"] == 1
    assert rep_split["split_lineage"][0]["parent_id"] == "seg_0001"
    assert len(rep_split["split_lineage"][0]["children"]) == 2
    assert rep_split["split_lineage"][0]["children"][0]["word_end"] == 1
    assert rep_split["split_lineage"][0]["children"][1]["word_start"] == 1

    # Cache hit on second impl_refine_timing call.
    video, ws = _init_ws(tmp_path)
    monkeypatch.chdir(tmp_path)
    ws.write_stage("04_aligned", _make_ir([seg.model_copy(deep=True)]))
    monkeypatch.setattr(pipeline_stages, "ensure_media", lambda _ws, _cfg: ws.media)
    calls = {"shots": 0}

    def _fake_shots(_path, _cfg):
        calls["shots"] += 1
        return [1200]

    monkeypatch.setattr(pipeline_stages, "detect_shots", _fake_shots)
    r1 = pipeline_stages.impl_refine_timing(str(video), None, preserve_cues=True)
    r2 = pipeline_stages.impl_refine_timing(str(video), None, preserve_cues=True)
    assert r1["shots_cached"] is False
    assert r2["shots_cached"] is True
    assert calls["shots"] == 1


def test_set_text_dash_remap_and_word_diff():
    ir = _make_ir(
        [
            Segment(
                id="seg_0001",
                start_ms=0,
                end_ms=3000,
                text="It embodies—the year",
                words=[
                    Word(text="It", start_ms=0, end_ms=500),
                    Word(text="embodies—the", start_ms=500, end_ms=2000),
                    Word(text="year", start_ms=2000, end_ms=3000),
                ],
                ext={"alignment_status": "aligned"},
            ),
            Segment(
                id="seg_0002",
                start_ms=3000,
                end_ms=6000,
                text="The story of Kaim and Yona",
                words=[
                    Word(text="The", start_ms=3000, end_ms=3300),
                    Word(text="story", start_ms=3300, end_ms=3900),
                    Word(text="of", start_ms=3900, end_ms=4200),
                    Word(text="Kaim", start_ms=4200, end_ms=4800),
                    Word(text="and", start_ms=4800, end_ms=5200),
                    Word(text="Yona", start_ms=5200, end_ms=6000),
                ],
                ext={"alignment_status": "aligned"},
            ),
        ]
    )
    after, report = apply_patch(
        ir,
        PatchRequest.model_validate(
            {
                "base_revision": 1,
                "mode": "proofread",
                "operations": [
                    {"op": "set_text", "seg_id": "seg_0001", "text": "It embodies — the year"},
                    {"op": "set_text", "seg_id": "seg_0002", "text": "The story of Kain and Yonah too"},
                ],
            }
        ),
    )
    assert after.segments[0].ext.get("alignment_status") == "aligned"
    assert not after.segments[0].ext.get("words_dirty")
    assert after.segments[1].ext.get("alignment_status") == "interpolated"
    assert not after.segments[1].ext.get("words_dirty")
    assert "diff-remapped" in report["summaries"][1]
    assert after.segments[1].words[0].start_ms == 3000
    assert after.segments[1].words[3].text == "Kain"
    assert after.segments[1].words[-1].text == "too"


def test_lint_cps_uses_rendered_text_and_reports_char_budget():
    ir = _make_ir(
        [
            Segment(
                id="seg_0001",
                start_ms=0,
                end_ms=955,
                text="artificial shells called replicants.",
                translations={"zh-CN": "被称为‘复制体’的人造躯壳。"},
            )
        ]
    )
    res_strip = lint_ir(ir, display_mode="bilingual", target_language="zh-CN", strip_trailing_punct=True)
    issue_strip = next(i for i in res_strip["issues"] if i["code"] == "HIGH_CPS")
    assert issue_strip["raw_chars"] == 14
    assert issue_strip["rendered_chars"] == 13
    assert issue_strip["rendered_cps"] < issue_strip["raw_cps"]
    assert issue_strip["max_chars"] == 9
    assert "13/9 rendered chars" in issue_strip["message"]

    res_keep = lint_ir(ir, display_mode="bilingual", target_language="zh-CN", strip_trailing_punct=False)
    issue_keep = next(i for i in res_keep["issues"] if i["code"] == "HIGH_CPS")
    assert issue_keep["rendered_chars"] == 14


def test_keyterm_echo_detection_and_glossary_variants():
    keyterms = ["Nier", "Replicant", "Kaine", "Emil", "Yonah", "Shadowlord", "Grimoire", "Weiss"]
    segs = [
        ("seg_0001", "Welcome back to the Nier retrospective.", 0, 4000, 0.9),
        ("seg_0002", "Nier Replicant Kaine Emil Yonah Shadowlord Grimoire Weiss", 55_000, 59_000, 0.4),
    ]
    echoes = detect_keyterm_echoes(keyterms, segs, media_duration_ms=60_000)
    assert len(echoes) == 1
    assert echoes[0]["seg_id"] == "seg_0002"
    assert echoes[0]["hit_count"] == 8

    glossary = {"Kain": {"translation": "凯恩", "variants": ["Kaim", "Kayne"]}}
    hits = find_glossary_variant_hits(glossary, [("seg_0003", "Then Kaim spoke up.")])
    assert hits == [{"seg_id": "seg_0003", "canonical": "Kain", "variant": "Kaim", "text": "Then Kaim spoke up."}]


def test_translate_export_import_and_rebase(tmp_path: Path, monkeypatch):
    video, ws = _init_ws(tmp_path)
    monkeypatch.chdir(tmp_path)
    segs = [
        Segment(id="seg_0001", start_ms=0, end_ms=1000, text="Line one"),
        Segment(id="seg_0002", start_ms=1000, end_ms=2000, text="Line two"),
    ]
    ws.write_stage("05_timed", _make_ir(segs, revision=1))

    tsv = tmp_path / "tr.tsv"
    exp = translate_cmd._impl_translate_export(str(video), None, str(tsv), lang="zh-CN")
    assert exp["rows"] == 2
    tsv.write_text(
        "seg_id\tstart_ms\tend_ms\tsource\ttranslation\n"
        "seg_0001\t0\t1000\tLine one\t第一行\n"
        "seg_0002\t1000\t2000\tLine two\t第二行\n",
        encoding="utf-8",
    )
    imp = translate_cmd._impl_translate_import(str(video), None, str(tsv), lang="zh-CN")
    assert imp["imported"] == 2
    ir_after = ws.load_stage("06_translated")
    assert ir_after.segments[0].translations["zh-CN"] == "第一行"

    # Non-overlapping rebase succeeds; overlapping rebase rejects.
    rebased, r_rep = apply_patch(
        ir_after,
        PatchRequest.model_validate(
            {
                "base_revision": 1,
                "mode": "translate_only",
                "operations": [{"op": "set_translation", "seg_id": "seg_0002", "lang": "zh-CN", "text": "第二行改"}],
            }
        ),
        rebase_non_overlapping=True,
        changed_since_base={"seg_0001"},
    )
    assert r_rep["rebased_from_revision"] == 1
    assert rebased.segments[1].translations["zh-CN"] == "第二行改"

    with pytest.raises(SubhueError) as exc:
        apply_patch(
            ir_after,
            PatchRequest.model_validate(
                {
                    "base_revision": 1,
                    "mode": "translate_only",
                    "operations": [{"op": "set_translation", "seg_id": "seg_0001", "lang": "zh-CN", "text": "冲突"}],
                }
            ),
            rebase_non_overlapping=True,
            changed_since_base={"seg_0001"},
        )
    assert exc.value.error_code == "REVISION_CONFLICT"


def test_resegment_global_index_phrase_penalty_and_dry_run(tmp_path: Path, monkeypatch):
    words = [
        Word(text="crippling", start_ms=0, end_ms=300),
        Word(text="mental", start_ms=300, end_ms=600),
        Word(text="health", start_ms=600, end_ms=900),
        Word(text="problems", start_ms=900, end_ms=1300),
        Word(text="every", start_ms=1300, end_ms=1600),
        Word(text="single", start_ms=1600, end_ms=1900),
        Word(text="day", start_ms=1900, end_ms=2200),
    ]
    groups = _enforce_max_chars_groups([words], max_chars=26, cjk=False)
    assert all(g[-1].text != "mental" for g in groups[:-1])

    ir = _make_ir(
        [
            Segment(id="seg_0001", start_ms=0, end_ms=1000, text="a b", words=words[:2]),
            Segment(id="seg_0002", start_ms=1000, end_ms=2000, text="c d", words=words[2:4]),
        ]
    )
    prep = prepare_agent_resegment(ir)
    assert prep["global_word_count"] == 4
    assert prep["segments"][1]["words"][0]["g"] == 2
    rep = apply_agent_resegment(ir, {"base_revision": 1, "groups": [{"from": 0, "to": 2}, {"from": 3, "to": 3}]})
    assert rep["after_segments"] == 2
    assert rep["cross_chunk_joins"][0]["source_seg_ids"] == ["seg_0001", "seg_0002"]
    assert ir.segments[0].ext["lineage"]["global_word_range"] == [0, 3]

    # Dry-run works even when frozen.
    video, ws = _init_ws(tmp_path)
    monkeypatch.chdir(tmp_path)
    ws.write_stage(
        "04_aligned",
        _make_ir([Segment(id="seg_0001", start_ms=0, end_ms=2200, text=" ".join(w.text for w in words), words=words)]),
    )
    ws.manifest["frozen"] = True
    ws.save_manifest()
    dry = pipeline_stages.impl_resegment(str(video), None, max_chars=26, dry_run=True)
    assert dry["dry_run"] is True
    assert dry["diff_count"] >= 1


def test_burn_estimate_and_cleanup_previews(tmp_path: Path, monkeypatch):
    video, _ws = _init_ws(tmp_path)
    monkeypatch.chdir(tmp_path)
    est = estimate_burn_output(
        video,
        {"duration_ms": 60_000, "display_width": 2560, "display_height": 1440, "audio_codec": "opus"},
        quality="high",
    )
    assert est["estimated_video_kbps"] > 0
    assert est["estimated_size_bytes"] > 0

    preview_file = tmp_path / "demo.preview.0-15.bilingual.mp4"
    preview_file.write_bytes(b"p" * 2048)
    final_file = tmp_path / "demo.bilingual.mp4"
    final_file.write_bytes(b"f" * 4096)
    res = workspace_cmd._impl_cleanup(str(video), None, level="scratch", dry_run=False, include_previews=True)
    assert str(preview_file) in res["removed"]
    assert not preview_file.exists()
    assert final_file.exists()


def test_burn_codec_calibration_maxrate_and_probe_bitrate(tmp_path: Path):
    from subhue.media.burner import build_burn_command, compute_maxrate_kbps, parse_bitrate_kbps
    from subhue.media.ffmpeg import parse_probe

    # parse_probe extracts video_codec, video_bit_rate (with format fallback), and audio_bit_rate.
    sample = tmp_path / "sample.webm"
    sample.write_bytes(b"x" * 1000)
    probed = parse_probe(
        {
            "format": {"duration": "10.0", "bit_rate": "3200000"},
            "streams": [
                {"codec_type": "video", "codec_name": "av1", "width": 2560, "height": 1440, "avg_frame_rate": "30/1"},
                {
                    "codec_type": "audio",
                    "codec_name": "opus",
                    "channels": 2,
                    "sample_rate": "48000",
                    "bit_rate": "160000",
                },
            ],
        },
        sample,
    )
    assert probed["video_codec"] == "av1"
    assert probed["video_bit_rate"] == 3_040_000
    assert probed["audio_bit_rate"] == 160_000

    # auto prefers HEVC for AV1/1440p when available, calibrates NVENC CQ higher than libx264, tags hvc1, caps maxrate, and uses 192k AAC.
    cmd = build_burn_command(
        src_video="in.webm",
        out_file="out.mp4",
        ass_name="sub.ass",
        fonts_name="fonts",
        media=probed,
        quality="high",
        hwaccel="auto",
        encoders={"libx264": True, "libx265": True, "nvenc": True, "hevc_nvenc": True},
        container="mp4",
        audio_codec="opus",
    )
    assert cmd["encoder"]["codec"] == "hevc_nvenc"
    assert cmd["crf"] == 25  # high(20) + hevc_nvenc offset(5)
    assert cmd["maxrate_kbps"] == compute_maxrate_kbps(probed, "hevc_nvenc")
    joined = " ".join(cmd["args"])
    assert "-tag:v hvc1" in joined
    assert f"-maxrate {cmd['maxrate_kbps']}k" in joined
    assert "-b:a 192k" in joined

    # Explicit H.264 on AV1 applies larger generation ratio; parse_bitrate_kbps accepts M/k strings.
    assert parse_bitrate_kbps("8M") == 8000
    assert parse_bitrate_kbps("4500k") == 4500
    h264_cmd = build_burn_command(
        src_video="in.webm",
        out_file="out.mp4",
        ass_name="sub.ass",
        fonts_name="fonts",
        media=probed,
        quality="high",
        hwaccel="nvenc",
        encoders={"libx264": True, "nvenc": True},
        container="mp4",
        codec="h264",
        audio_codec="opus",
    )
    assert h264_cmd["encoder"]["codec"] == "h264_nvenc"
    assert h264_cmd["crf"] == 24  # high(20) + h264_nvenc offset(4)
    assert h264_cmd["maxrate_kbps"] > cmd["maxrate_kbps"]

    # estimate_burn_output warns when output balloons well past source size.
    tiny = tmp_path / "tiny.webm"
    tiny.write_bytes(b"z" * 1_000_000)
    est = estimate_burn_output(
        tiny,
        {
            "duration_ms": 10_000,
            "display_width": 2560,
            "display_height": 1440,
            "video_codec": "av1",
            "video_bit_rate": 2_000_000,
            "audio_codec": "opus",
        },
        quality="archival",
        codec="h264",
        hwaccel="cpu",
        encoders={"libx264": True},
    )
    assert est["source_ratio"] is not None and est["source_ratio"] >= 1.8
    assert est.get("warnings")


def test_inspect_proofread_queue_and_translate_split_review(tmp_path: Path, monkeypatch):
    video, ws = _init_ws(tmp_path)
    monkeypatch.chdir(tmp_path)
    segs = [
        Segment(id="seg_0001", start_ms=0, end_ms=1000, text="Intro line"),
        Segment(id="seg_0002", start_ms=1000, end_ms=2000, text="Then Kaim spoke up.", confidence=0.35),
        Segment(id="seg_0003", start_ms=2000, end_ms=3000, text="Outro line"),
    ]
    ws.write_stage("05_timed", _make_ir(segs, revision=1))
    ws.manifest["transcribe_report"] = {
        "keyterms_suspects": [{"term": "Kain", "candidate": "Kaim", "score": 75.0, "seg_id": "seg_0002"}],
    }
    ws.save_manifest()
    (tmp_path / "glossary.json").write_text(
        '{"Kain": {"translation": "凯恩", "variants": ["Kaim"]}}',
        encoding="utf-8",
    )
    insp = edit_cmd._impl_inspect(str(video), None)
    assert len(insp["proofread_queue"]) == 1
    pq = insp["proofread_queue"][0]
    assert pq["seg_id"] == "seg_0002"
    assert pq["prev_text"] == "Intro line"
    assert pq["next_text"] == "Outro line"
    assert set(pq["reasons"]) >= {"keyterm_suspect", "glossary_variant", "low_confidence"}

    # translate import split migration emits split_review_items and optional punct pre-split.
    ws.manifest["refine_split_lineage"] = [
        {"parent_id": "old_0001", "children": [{"seg_id": "seg_0001"}, {"seg_id": "seg_0002"}]}
    ]
    ws.save_manifest()
    tr_file = tmp_path / "split.tsv"
    tr_file.write_text(
        "seg_id\tstart_ms\tend_ms\tsource\ttranslation\nold_0001\t0\t2000\tcombined\t第一句，第二句\n",
        encoding="utf-8",
    )
    imp = translate_cmd._impl_translate_import(str(video), None, str(tr_file), lang="zh-CN", auto_split_punct=True)
    assert imp["split_review_items"][0]["mode"] == "punct_presplit"
    after = ws.load_stage("06_translated")
    assert after.segments[0].translations["zh-CN"] == "第一句，"
    assert after.segments[1].translations["zh-CN"] == "第二句"
    assert after.segments[0].ext["translations_dirty"] is True
    assert after.segments[1].ext["translations_dirty"] is True
