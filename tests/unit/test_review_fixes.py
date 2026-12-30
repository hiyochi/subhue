from __future__ import annotations

from pathlib import Path

import pytest

from subhue.align.helpers import (
    mark_overlapping_tracks,
    normalize_backend_words,
    repair_collapsed_segments,
)
from subhue.align.normalize import strip_punctuation
from subhue.align.phonetic import phonetic_tokens
from subhue.align.reconcile import _similarity
from subhue.core.env_manager import remove_env, torch_index_for
from subhue.core.jobs import job_path
from subhue.core.sanitize import redact_text
from subhue.core.workers.asr import _find_energy_valley_ms
from subhue.export.ass_fx import dialogue, escape_ass_text, style_line
from subhue.export.ass_renderer import render_ass
from subhue.export.color_math import rgb_to_oklab
from subhue.media.burner import build_burn_command
from subhue.media.ffmpeg import parse_probe
from subhue.postprocess.shift import shift_timeline
from subhue.postprocess.timing import refine_timing
from subhue.providers.cloud_asr import CloudAsrProvider
from subhue.providers.gemini_prompts import extract_response_payload, parse_timestamp_ms
from subhue.schema.fx_plan import FxPlan
from subhue.schema.ir import (
    ColorSpan,
    MediaInfo,
    ReconcileProposal,
    Segment,
    Speaker,
    SpeakerStyle,
    TranscriptIR,
    Word,
)
from subhue.schema.patch import PatchOperation, PatchRequest, apply_patch
from subhue.schema.response import SubhueError


def _make_ir(segments: list[Segment], duration_ms: int = 10_000) -> TranscriptIR:
    return TranscriptIR(
        media=MediaInfo(
            file_name="test.mp4",
            fingerprint="fp",
            duration_ms=duration_ms,
            display_width=1920,
            display_height=1080,
        ),
        speakers={"spk_1": Speaker(name="A", style=SpeakerStyle(color="#FF0055"))},
        segments=segments,
    )


def test_remove_env_rejects_traversal(tmp_path: Path) -> None:
    cfg = {"models": {"env_root": str(tmp_path / "envs")}}
    with pytest.raises(SubhueError) as exc:
        remove_env(cfg, "../../outside")
    assert exc.value.error_code == "UNKNOWN_ENV"


def test_job_path_rejects_traversal(tmp_path: Path) -> None:
    with pytest.raises(SubhueError) as exc:
        job_path(tmp_path, "../../secret")
    assert exc.value.error_code == "BAD_JOB_ID"
    assert job_path(tmp_path, "job_0123abcd").name == "job_0123abcd.json"


def test_torch_index_for_cu_tags() -> None:
    cpu_det = {"kind": "cpu", "cuda_version": None}
    assert (torch_index_for("cu124", cpu_det) or "").endswith("/cu124")
    assert (torch_index_for("cu126", cpu_det) or "").endswith("/cu126")
    assert (torch_index_for("cu130", cpu_det) or "").endswith("/cu130")


def test_moss_instance_capabilities_override_class_default() -> None:
    moss = CloudAsrProvider("moss")
    assert moss.capabilities["has_word_timestamps"] is False
    deepgram = CloudAsrProvider("deepgram")
    assert deepgram.capabilities["has_word_timestamps"] is True


def test_ass_clip_mode_does_not_overwrite_outer_color() -> None:
    seg = Segment(
        id="seg_0001",
        start_ms=0,
        end_ms=2000,
        text="HelloWorld",
        speaker_ids=["spk_1"],
        color_spans=[ColorSpan(start_grapheme=0, end_grapheme=10, colors=["#FF0000", "#0000FF"])],
    )
    ir = _make_ir([seg])
    plan = FxPlan(render_mode="clip", clip_steps=4, karaoke=False)
    rendered = render_ass(ir, plan)
    clip_lines = [line for line in rendered["ass_text"].splitlines() if r"\clip(" in line]
    assert len(clip_lines) == 4
    assert all(r"\c&HFFFFFF&" not in line for line in clip_lines)


def test_ass_karaoke_2c_is_six_hex_and_top_lanes_reuse() -> None:
    segs = [
        Segment(id="seg_0001", start_ms=0, end_ms=1000, text="一", kind="singing", track=1),
        Segment(id="seg_0002", start_ms=2000, end_ms=3000, text="二", kind="singing", track=1),
        Segment(id="seg_0003", start_ms=0, end_ms=1000, text="三", kind="singing", track=0),
    ]
    ir = _make_ir(segs)
    plan = FxPlan(karaoke=True, karaoke_pre_color="#112233")
    ass_text = render_ass(ir, plan)["ass_text"]
    assert r"\2c&H332211&" in ass_text
    assert r"\2c&H00332211&" not in ass_text
    top_lines = [line for line in ass_text.splitlines() if ",Top," in line and line.startswith("Dialogue:")]
    assert len(top_lines) == 2
    assert top_lines[0].split(",")[7] == top_lines[1].split(",")[7]


def test_ass_escape_and_field_sanitization() -> None:
    escaped = escape_ass_text(r"a\Nb{c}")
    assert "\\\u200bN" in escaped
    assert "｛c｝" in escaped
    st = style_line("Orig,Bad\n", "Font,Name", 40, "#FFFFFF", "#000000", 2.0, 0.0, bold=True)
    assert ",-1,0,0,0," in st
    assert "\n" not in st
    dlg = dialogue(0, 0, 1000, "Orig", "Spk,1\r\n", 10, "seg_1#orig", "hi")
    assert "\n" not in dlg and "\r" not in dlg


def test_rgb_to_oklab_treats_channel_one_as_dark() -> None:
    l_dark, _, _ = rgb_to_oklab((1, 1, 1))
    l_white, _, _ = rgb_to_oklab((255, 255, 255))
    assert l_dark < 0.1
    assert l_white > 0.99


def test_patch_merge_dedup_and_frozen_and_set_text_clip() -> None:
    seg = Segment(
        id="seg_0001",
        start_ms=0,
        end_ms=2000,
        text="abcdef",
        color_spans=[ColorSpan(start_grapheme=0, end_grapheme=6, colors=["#FF0000"])],
    )
    ir = _make_ir([seg])
    with pytest.raises(SubhueError) as dup_exc:
        apply_patch(
            ir,
            PatchRequest(
                mode="proofread",
                base_revision=0,
                operations=[PatchOperation(op="merge_segments", seg_ids=["seg_0001", "seg_0001"])],
            ),
        )
    assert dup_exc.value.error_code == "PATCH_INVALID"

    ir.reconcile_proposals = [
        ReconcileProposal(
            proposal_id="prop_001",
            source_segment_ids=["seg_0001"],
            mapping_type="1:1",
            match_score=1.0,
            proposed_lines=[{"ref_line_id": "ref_001", "text": "abc"}],
        )
    ]
    with pytest.raises(SubhueError) as frz_exc:
        apply_patch(
            ir,
            PatchRequest(
                mode="reconcile_resolve",
                base_revision=0,
                operations=[PatchOperation(op="adopt_proposal", proposal_id="prop_001")],
            ),
            structure_frozen=True,
        )
    assert frz_exc.value.error_code == "STRUCTURE_FROZEN"

    new_ir, _ = apply_patch(
        ir,
        PatchRequest(
            mode="proofread",
            base_revision=0,
            operations=[PatchOperation(op="set_text", seg_id="seg_0001", text="ab")],
        ),
    )
    assert new_ir.segments[0].color_spans[0].end_grapheme == 2
    assert new_ir.segments[0].ext["color_spans_dirty"] is True


def test_audio_only_burn_range_and_hlg_preserve() -> None:
    cmd = build_burn_command(
        src_video="song.flac",
        out_file="out.mp4",
        ass_name="sub.ass",
        fonts_name="fonts",
        media={"has_video": False, "audio_codec": "flac"},
        has_video=False,
        cover_image="cover.jpg",
        range_ms=(5000, 15000),
    )
    args = cmd["args"]
    ss_idx = args.index("-ss")
    audio_idx = args.index("song.flac")
    cover_idx = args.index("cover.jpg")
    assert cover_idx < ss_idx < audio_idx
    meta_idx = args.index("-map_metadata")
    assert args[meta_idx + 1] == "1"

    hlg_cmd = build_burn_command(
        src_video="hlg.mp4",
        out_file="out.mp4",
        ass_name="sub.ass",
        fonts_name="fonts",
        media={"has_video": True, "color_transfer": "arib-std-b67", "color_primaries": "bt2020"},
        hdr_mode="preserve",
        encoders={"libx265": True},
    )
    joined = " ".join(hlg_cmd["args"])
    assert "arib-std-b67" in joined
    assert "smpte2084" not in joined


def test_bt2020_sdr_not_flagged_hdr() -> None:
    info = parse_probe(
        {
            "format": {"duration": "5"},
            "streams": [
                {
                    "codec_type": "video",
                    "width": 1920,
                    "height": 1080,
                    "color_primaries": "bt2020",
                    "color_transfer": "bt709",
                }
            ],
        },
        Path("sdr_bt2020.mp4"),
    )
    assert info["is_hdr"] is False


def test_timing_lock_singing_and_shift_clamp() -> None:
    sing = Segment(
        id="seg_0001",
        start_ms=1000,
        end_ms=3000,
        text="歌う",
        kind="singing",
        words=[Word(text="歌", start_ms=1000, end_ms=2000), Word(text="う", start_ms=2000, end_ms=3000)],
    )
    ir = _make_ir([sing])
    refine_timing(ir, speech_intervals=[(1050, 2950)], shots=[1100, 2900], lock_singing=True)
    assert ir.segments[0].start_ms == 1000
    assert ir.segments[0].end_ms == 3000

    # Shift with an originally out-of-range word must keep start_ms <= end_ms.
    bad_word_seg = Segment(
        id="seg_0002",
        start_ms=1000,
        end_ms=1500,
        text="x",
        words=[Word(text="x", start_ms=1600, end_ms=1700)],
    )
    ir2 = _make_ir([bad_word_seg])
    shift_timeline(ir2, offset_ms=100)
    w = ir2.segments[0].words[0]
    assert w.start_ms <= w.end_ms <= ir2.segments[0].end_ms


def test_align_helpers_and_reconcile_and_phonetic() -> None:
    words = normalize_backend_words([{"text": "a", "start_ms": 500.0, "end_ms": 1200.0}])
    assert words[0]["start_ms"] == 500
    assert words[0]["end_ms"] == 1200

    segs = [
        Segment(id="seg_0001", start_ms=0, end_ms=50, text="a" * 10),
        Segment(id="seg_0002", start_ms=50, end_ms=100, text="b"),
        Segment(id="seg_0003", start_ms=100, end_ms=150, text="c"),
        Segment(id="seg_0004", start_ms=150, end_ms=200, text="d"),
    ]
    repair_collapsed_segments(segs, [0, 1, 2, 3], media_duration_ms=800)
    assert segs[-1].end_ms <= 800

    ir = _make_ir(
        [
            Segment(id="seg_0001", start_ms=0, end_ms=1000, text="a", track=0, ext={"overlapping_tracks": True}),
            Segment(id="seg_0002", start_ms=2000, end_ms=3000, text="b", track=1, ext={"overlapping_tracks": True}),
        ]
    )
    assert mark_overlapping_tracks(ir) == 0
    assert "overlapping_tracks" not in ir.segments[0].ext

    assert strip_punctuation("a!b,c") == "abc"
    assert _similarity("abc", "a") < 0.8
    ph = [t.phonetic for t in phonetic_tokens("テキスト", language="ja")]
    assert "kiss" not in ph


def test_sanitize_and_gemini_prompts_and_valley_center() -> None:
    assert "secret123" not in redact_text("Authorization: Token secret123")
    assert "secret456" not in redact_text('{"api_key": "secret456"}')
    assert parse_timestamp_ms("01:02:03.500") == 3_723_500
    assert extract_response_payload({"candidates": [{"finishReason": "STOP", "content": {"parts": []}}]}) == {
        "segments": []
    }
    const_audio = [0.1] * 16000
    valley = _find_energy_valley_ms(const_audio, 16000, 0, 1000, 500)
    assert valley >= 0


def test_multilingual_phonetic_hangul_cyrillic_and_accented_latin() -> None:
    ko = [t.phonetic for t in phonetic_tokens("안녕하세요", language="ko")]
    assert ko == ["an", "nyeong", "ha", "se", "yo"]
    ru = [t.phonetic for t in phonetic_tokens("Привет мир", language="ru")]
    assert ru == ["privet", "mir"]
    fr = [t.phonetic for t in phonetic_tokens("café résumé", language="fr")]
    assert fr == ["cafe", "resume"]
    ar = [t.phonetic for t in phonetic_tokens("مرحبا سلام", language="ar")]
    assert ar == ["mrhba", "slam"]


def test_chunk_encoders_pass_audio_sync_and_center_params(tmp_path: Path, monkeypatch) -> None:
    from subhue.media import chunker

    seen_cmds: list[list[str]] = []

    def fake_run(_cfg, _bin, args, **_kwargs):
        seen_cmds.append(list(args))

    monkeypatch.setattr(chunker, "run_binary", fake_run)
    chunker.encode_proxy_chunk_capped(
        tmp_path / "in.mkv",
        tmp_path / "out.mp4",
        {},
        start_ms=1000,
        end_ms=5000,
        center=True,
        offset_ms=250,
        audio_stream_index=1,
    )
    assert "-map" in seen_cmds[0] and "0:a:1?" in seen_cmds[0]
    af_idx = seen_cmds[0].index("-af")
    assert "pan=mono|c0=c2" in seen_cmds[0][af_idx + 1]
    assert "adelay=250:all=1" in seen_cmds[0][af_idx + 1]

    chunker.encode_audio_chunk_capped(
        tmp_path / "in.mkv",
        tmp_path / "out.m4a",
        {},
        start_ms=1000,
        end_ms=5000,
        center=True,
        offset_ms=500,
        audio_stream_index=2,
    )
    assert "0:a:2" in seen_cmds[1]
    ss_idx = seen_cmds[1].index("-ss")
    assert seen_cmds[1][ss_idx + 1] == "1.500"
    af_idx2 = seen_cmds[1].index("-af")
    assert "pan=mono|c0=c2" in seen_cmds[1][af_idx2 + 1]


def test_find_silero_onnx_model_prefers_hf_onnx_model(tmp_path: Path) -> None:
    from subhue.media.chunker import _find_silero_onnx_model

    snap = tmp_path / "models--onnx-community--silero-vad" / "snapshots" / "abc123" / "onnx"
    snap.mkdir(parents=True)
    model_fp32 = snap / "model.onnx"
    model_bnb4 = snap / "model_bnb4.onnx"
    model_fp32.write_bytes(b"fp32")
    model_bnb4.write_bytes(b"bnb4")
    assert _find_silero_onnx_model(tmp_path) == model_fp32


def test_safe_zone_detects_blurred_poster_bottom_seam() -> None:
    from PIL import Image, ImageDraw

    from subhue.media.safe_zone import detect_safe_zones_from_images

    frames: list[Image.Image] = []
    for base_color in ((120, 80, 100), (60, 20, 40), (150, 90, 95)):
        img = Image.new("RGB", (180, 320), base_color)
        draw = ImageDraw.Draw(img)
        # Mildly textured interior between 22% (y=70) and 72.5% (y=232)
        draw.rectangle([0, 70, 180, 232], fill=(160, 155, 148))
        for y in range(74, 230, 8):
            draw.line([(0, y), (180, y)], fill=(150, 145, 138), width=2)
        frames.append(img)
    res = detect_safe_zones_from_images(frames, 1080, 1920)
    assert res["detected"] is True
    assert 0.25 <= res["bottom_band_ratio"] <= 0.30
    assert res["recommended_safe_zones"]["bottom"] >= 500


def test_parse_dotenv_export_inline_comments_and_global_fallback(tmp_path: Path, monkeypatch) -> None:
    from subhue.core.config import get_secret, parse_dotenv

    env_file = tmp_path / ".env"
    env_file.write_text(
        'export FOO=bar # trailing comment\nQUOTED="has # hash"\nEMPTY=\n',
        encoding="utf-8",
    )
    parsed = parse_dotenv(env_file)
    assert parsed["FOO"] == "bar"
    assert parsed["QUOTED"] == "has # hash"

    global_dir = tmp_path / "global"
    global_dir.mkdir()
    (global_dir / ".env").write_text("TEST_SUBHUE_KEY=from-global\n", encoding="utf-8")
    proj_dir = tmp_path / "proj"
    proj_dir.mkdir()
    monkeypatch.delenv("TEST_SUBHUE_KEY", raising=False)
    monkeypatch.setattr("subhue.core.config.global_config_path", lambda: global_dir / "config.toml")
    assert get_secret("TEST_SUBHUE_KEY", proj_dir) == "from-global"
    (proj_dir / ".env").write_text("TEST_SUBHUE_KEY=from-project\n", encoding="utf-8")
    assert get_secret("TEST_SUBHUE_KEY", proj_dir) == "from-project"
    monkeypatch.setenv("TEST_SUBHUE_KEY", "from-env")
    assert get_secret("TEST_SUBHUE_KEY", proj_dir) == "from-env"


def test_monolingual_display_mode_consistency_and_cli_override(tmp_path: Path) -> None:
    from subhue.cli.common import load_fx_plan
    from subhue.export.srt_vtt import render_srt, render_vtt
    from subhue.postprocess.linter import lint_ir

    segs = [
        Segment(id="seg_0001", start_ms=0, end_ms=1500, text="Hello", translations={"zh-CN": "你好"}),
        Segment(id="seg_0002", start_ms=2000, end_ms=3500, text="World", translations={}),
    ]
    ir = _make_ir(segs)
    plan = FxPlan(font="JPFont", translation_font="CNFont", display_mode="translated_only")
    ass_text = render_ass(ir, plan)["ass_text"]
    tr_lines = [ln for ln in ass_text.splitlines() if "seg_0001#tr:zh-CN" in ln]
    assert len(tr_lines) == 1
    assert ",Trans," in tr_lines[0]
    assert "seg_0002#tr:" not in ass_text
    assert "World" not in render_srt(ir, plan)
    assert "World" not in render_vtt(ir, plan)
    assert "你好" in render_srt(ir, plan)

    lint_orig = lint_ir(ir, display_mode="original_only")
    assert all(i["code"] != "MISSING_TRANSLATION" for i in lint_orig["issues"])
    lint_bi = lint_ir(ir, display_mode="bilingual")
    assert any(i["code"] == "MISSING_TRANSLATION" for i in lint_bi["issues"])

    fx_path = tmp_path / "fx.json"
    fx_path.write_text('{"display_mode": "bilingual"}', encoding="utf-8")
    assert load_fx_plan(str(fx_path), display_mode="original_only").display_mode == "original_only"
    with pytest.raises(SubhueError) as bad_exc:
        load_fx_plan(str(fx_path), display_mode="invalid_mode")
    assert bad_exc.value.error_code == "BAD_DISPLAY_MODE"


def test_refresh_stale_propagates_transitively_and_patch_skips_stale_translated(tmp_path: Path, monkeypatch) -> None:
    import json

    from subhue.cli.edit_cmd import _find_seg_stage, _impl_patch
    from subhue.core.workspace import Workspace

    video = tmp_path / "clip.mp4"
    video.write_bytes(b"CLIP" + b"0" * 32)
    ws = Workspace.create(tmp_path, video)
    ir_timed = _make_ir([Segment(id="seg_0001", start_ms=500, end_ms=1500, text="Hello")])
    ws.write_stage("05_timed", ir_timed)
    ir_tr = ir_timed.model_copy(deep=True)
    ir_tr.segments[0].translations = {"zh-CN": "旧译文"}
    ws.write_stage("06_translated", ir_tr)
    ws.write_stage("07_formatted", ir_tr)

    # Re-writing 05_timed must transitively mark BOTH 06_translated and 07_formatted stale.
    ir_timed_v2 = _make_ir([Segment(id="seg_0001", start_ms=800, end_ms=1800, text="Hello")])
    ws.write_stage("05_timed", ir_timed_v2)
    stages = ws.refresh_stale()
    assert stages["05_timed"]["stale"] is False
    assert stages["06_translated"]["stale"] is True
    assert stages["07_formatted"]["stale"] is True

    # view --compact and patch(translate_only) should fall back to fresh 05_timed.
    monkeypatch.setattr("subhue.cli.edit_cmd.workspace_required", lambda *a, **k: ws)
    assert _find_seg_stage(ws, compact=True) == "05_timed"
    patch_file = tmp_path / "tr.json"
    patch_file.write_text(
        json.dumps(
            {
                "base_revision": 0,
                "mode": "translate_only",
                "operations": [{"op": "set_translation", "seg_id": "seg_0001", "lang": "zh-CN", "text": "新译文"}],
            }
        ),
        encoding="utf-8",
    )
    res = _impl_patch(None, str(ws.run_dir), str(patch_file), dry_run=True)
    assert res["ok"] is True
    assert res["base_stage"] == "05_timed"
    res_apply = _impl_patch(None, str(ws.run_dir), str(patch_file), dry_run=False)
    assert res_apply["base_stage"] == "05_timed"
    assert res_apply["target_stage"] == "06_translated"
    reloaded = ws.load_stage("06_translated")
    assert reloaded.segments[0].start_ms == 800
    assert reloaded.segments[0].translations["zh-CN"] == "新译文"


def test_style_presets_three_tier_save_palette_and_karaoke_heuristic(tmp_path: Path, monkeypatch) -> None:
    from subhue.export.fx_suggest import (
        _karaoke_recommendation,
        analyze_palette,
        list_style_presets,
        load_style_preset,
        save_style_preset,
    )

    proj = tmp_path / "proj"
    proj.mkdir()
    glob_cfg = tmp_path / "global" / "config.toml"
    monkeypatch.setattr("subhue.export.fx_suggest.global_config_path", lambda: glob_cfg)

    base_plan = {
        "version": "1.0.0",
        "font": "Source Han Sans JP",
        "translation_font": "Source Han Sans CN",
        "karaoke": False,
        "title_card": {"start_ms": 500, "end_ms": 4000, "title": "Song"},
        "calls": [{"start_ms": 1000, "end_ms": 2000, "text": "Hey!"}],
        "segment_roles": {"seg_0001": "chorus"},
    }
    g_path = save_style_preset("custom_stage", {**base_plan, "glow_blur": 4.0}, scope="global", project_dir=proj)
    assert g_path.is_file()
    loaded_g, _ = load_style_preset("custom_stage", project_dir=proj)
    assert "title_card" not in loaded_g and "calls" not in loaded_g and "segment_roles" not in loaded_g
    assert loaded_g["glow_blur"] == 4.0

    # Project scope overrides global scope.
    p_path = save_style_preset("custom_stage", {**base_plan, "glow_blur": 7.0}, scope="project", project_dir=proj)
    assert p_path.is_file()
    loaded_p, resolved_p = load_style_preset("custom_stage", project_dir=proj)
    assert loaded_p["glow_blur"] == 7.0
    assert resolved_p == p_path.resolve()
    entries = {e["name"]: e["scope"] for e in list_style_presets(proj)}
    assert entries["custom_stage"] == "project"

    # Palette analysis reports cyan/crimson ratios and dominant hex colors.
    pal = analyze_palette([(20, 180, 210)] * 4 + [(160, 20, 30)] * 2)
    assert pal["cyan_ratio"] > 0.6
    assert pal["crimson_ratio"] > 0.25
    assert len(pal["dominant_colors"]) >= 2

    # Karaoke auto-disabled when singing segments lack word timestamps.
    ir_no_words = _make_ir([Segment(id="seg_0001", start_ms=0, end_ms=3000, text="歌う", kind="singing")])
    want_k, reason = _karaoke_recommendation(ir_no_words)
    assert want_k is False
    assert reason and "word timing" in reason


def test_import_events_inherits_parent_metadata_on_split_id() -> None:
    from subhue.export.importer import import_events

    ir = _make_ir(
        [
            Segment(
                id="seg_0002",
                start_ms=1000,
                end_ms=4000,
                text="長いようで一瞬 それなりには成長しました",
                kind="singing",
                language="ja",
                speaker_ids=["spk_1"],
                track=1,
            )
        ]
    )
    events = [
        {"seg_id": "seg_0002", "kind": "orig", "start_ms": 1000, "end_ms": 2400, "text": "長いようで一瞬"},
        {
            "seg_id": "seg_0002b",
            "kind": "orig",
            "start_ms": 2400,
            "end_ms": 4000,
            "text": "それなりには成長しました",
        },
    ]
    new_ir, report = import_events(ir, events)
    assert report["new_segments"] == ["seg_0002b"]
    split_seg = next(s for s in new_ir.segments if s.id == "seg_0002b")
    assert split_seg.kind == "singing"
    assert split_seg.language == "ja"
    assert split_seg.speaker_ids == ["spk_1"]
    assert split_seg.track == 1


def test_align_auto_routes_reference_to_qwen3_and_pads_chunks(monkeypatch) -> None:
    from subhue.align import qwen3

    s1 = Segment(id="seg_0001", start_ms=0, end_ms=10000, text="line one", kind="singing", language="en")
    s2 = Segment(id="seg_0002", start_ms=10000, end_ms=20000, text="line two", kind="singing", language="en")
    s3 = Segment(id="seg_0003", start_ms=20000, end_ms=30000, text="line three", kind="singing", language="en")
    ir = _make_ir([s1, s2, s3], duration_ms=40_000)
    ir.source.provider = "reference"
    ir.media.duration_ms = 40000

    captured: dict[str, object] = {}

    def fake_worker(extra, task, payload, cfg, timeout=3600):
        if task == "transcribe_qwen_asr_chunks":
            return {
                "chunks": [
                    {"start_ms": 5000, "end_ms": 20000, "text": "line one line two"},
                    {"start_ms": 20000, "end_ms": 35000, "text": "line three"},
                ]
            }
        captured.update(payload)
        return {"results": [{"segment_id": s.id, "words": []} for s in [s1, s2, s3]]}

    monkeypatch.setattr(qwen3, "run_worker", fake_worker)
    qwen3.align_with_qwen(ir, {}, audio_path="fake.wav")
    multi = captured.get("multi_windows")
    assert isinstance(multi, list) and len(multi) == 2
    assert multi[0]["start_ms"] == 2000  # 5000 - 3000
    assert multi[0]["end_ms"] == 23000  # 20000 + 3000


def test_patch_monotonic_seg_id_and_manifest_counts(tmp_path: Path, monkeypatch) -> None:
    import json

    from subhue.cli.edit_cmd import _impl_patch
    from subhue.core.workspace import Workspace

    video = tmp_path / "ids.mp4"
    video.write_bytes(b"IDS0" + b"0" * 32)
    ws = Workspace.create(tmp_path, video)
    ir = _make_ir(
        [
            Segment(id="seg_0001", start_ms=0, end_ms=2000, text="one two", translations={"zh-CN": "一二"}),
            Segment(id="seg_0002", start_ms=2100, end_ms=3000, text="three"),
            Segment(id="seg_0003", start_ms=3100, end_ms=4000, text="four"),
        ]
    )
    entry = ws.write_stage("03_resolved", ir)
    assert entry["translated_count"] == 1
    assert entry["total_count"] == 3
    assert ws.next_seg_num() == 4

    monkeypatch.setattr("subhue.cli.edit_cmd.workspace_required", lambda *a, **k: ws)
    p1 = tmp_path / "p1.json"
    p1.write_text(
        json.dumps(
            {
                "base_revision": 0,
                "mode": "proofread",
                "operations": [{"op": "merge_segments", "seg_ids": ["seg_0002", "seg_0003"]}],
            }
        ),
        encoding="utf-8",
    )
    _impl_patch(None, str(ws.run_dir), str(p1))
    assert ws.next_seg_num() == 4
    after_merge = ws.load_stage("03_resolved")
    assert [s.id for s in after_merge.segments] == ["seg_0001", "seg_0002"]

    p2 = tmp_path / "p2.json"
    p2.write_text(
        json.dumps(
            {
                "base_revision": 1,
                "mode": "proofread",
                "operations": [{"op": "split_segment", "seg_id": "seg_0001", "split_grapheme": 4}],
            }
        ),
        encoding="utf-8",
    )
    _impl_patch(None, str(ws.run_dir), str(p2))
    after_split = ws.load_stage("03_resolved")
    assert "seg_0003" not in [s.id for s in after_split.segments]
    assert "seg_0004" in [s.id for s in after_split.segments]
    assert ws.next_seg_num() == 5


def test_shift_diarize_and_strict_lint_reject_stale(tmp_path: Path, monkeypatch) -> None:
    from subhue.cli.edit_cmd import _impl_lint
    from subhue.cli.pipeline_stages import impl_diarize, impl_shift
    from subhue.core.workspace import Workspace
    from subhue.schema.response import SubhueError

    video = tmp_path / "stale.mp4"
    video.write_bytes(b"STAL" + b"0" * 32)
    ws = Workspace.create(tmp_path, video)
    ir = _make_ir([Segment(id="seg_0001", start_ms=500, end_ms=2000, text="Hello")])
    ws.write_stage("06_translated", ir)
    ws.write_stage("07_formatted", ir)
    ir_updated = ir.model_copy(deep=True)
    ir_updated.revision = 1
    ws.write_stage("06_translated", ir_updated)

    monkeypatch.setattr("subhue.cli.pipeline_stages.workspace_required", lambda *a, **k: ws)
    monkeypatch.setattr("subhue.cli.edit_cmd.workspace_required", lambda *a, **k: ws)

    with pytest.raises(SubhueError) as shift_exc:
        impl_shift(None, str(ws.run_dir), offset_ms=500)
    assert shift_exc.value.error_code == "STALE_SNAPSHOT"
    assert shift_exc.value.details["stale_stages"] == ["07_formatted"]
    assert "format-layout" in (shift_exc.value.hint or "")

    with pytest.raises(SubhueError) as diar_exc:
        impl_diarize(None, str(ws.run_dir))
    assert diar_exc.value.error_code == "STALE_SNAPSHOT"

    # Confirm 07_formatted remained stale instead of being silently cleared.
    ws.refresh_stale()
    assert ws.manifest["stages"]["07_formatted"]["stale"] is True

    with pytest.raises(SubhueError) as lint_exc:
        _impl_lint(None, str(ws.run_dir), strict=True)
    assert lint_exc.value.error_code == "STALE_SNAPSHOT"


def test_import_events_updates_tr_breaks_and_color_spans() -> None:
    from subhue.export.importer import import_events
    from subhue.schema.ir import ColorSpan

    ir = _make_ir(
        [
            Segment(
                id="seg_0001",
                start_ms=0,
                end_ms=3000,
                text="キラキラ",
                translations={"zh-CN": "闪闪发光闪闪发光"},
                translation_color_spans={"zh-CN": [ColorSpan(start_grapheme=0, end_grapheme=8, colors=["#FFEE22"])]},
                layout={"orig_breaks": [], "tr_breaks": {"zh-CN": [4]}},
            )
        ]
    )
    new_ir, report = import_events(
        ir,
        [
            {"seg_id": "seg_0001", "kind": "orig", "start_ms": 0, "end_ms": 3000, "text": "キラキラ"},
            {"seg_id": "seg_0001", "kind": "tr:zh-CN", "start_ms": 0, "end_ms": 3000, "text": "闪闪"},
        ],
    )
    seg = new_ir.segments[0]
    assert seg.translations["zh-CN"] == "闪闪"
    assert "zh-CN" not in seg.layout.tr_breaks
    assert seg.translation_color_spans["zh-CN"][0].end_grapheme == 2
    assert seg.ext["color_spans_dirty"] is True
    assert "seg_0001" in report["color_spans_dirty"]
    assert "seg_0001:zh-CN" in report["translations_updated"]


def test_clean_render_text_is_index_preserving_and_mirror_uses_orig_spans() -> None:
    from subhue.export.ass_renderer import _clean_render_text, render_ass
    from subhue.export.color_math import ass_bgr, gradient_color
    from subhue.postprocess.linter import lint_ir
    from subhue.schema.fx_plan import FxPlan
    from subhue.schema.ir import ColorSpan, Speaker, SpeakerStyle

    raw = "你好 ，世界"
    cleaned = _clean_render_text(raw, is_cjk_target=True, strip_trailing=False, replace_inner_cjk=True)
    assert len(cleaned) == len(raw)
    assert cleaned == "你好  世界"

    seg = Segment(
        id="seg_0001",
        start_ms=0,
        end_ms=3000,
        text="前半后半",
        speaker_ids=["spk_0"],
        color_spans=[
            ColorSpan(start_grapheme=0, end_grapheme=2, colors=["#FF0000"]),
            ColorSpan(start_grapheme=2, end_grapheme=4, colors=["#0000FF"]),
        ],
        translations={"zh-CN": "译文四字"},
    )
    ir = TranscriptIR(
        media=MediaInfo(
            file_name="test.mp4",
            fingerprint="fp",
            duration_ms=10_000,
            display_width=1920,
            display_height=1080,
        ),
        speakers={"spk_0": Speaker(name="Default", style=SpeakerStyle(color="#FFFFFF"))},
        segments=[seg],
    )
    out = render_ass(
        ir,
        FxPlan(
            display_mode="bilingual",
            bilingual_gradient_align=False,
            translation_style={"color_mode": "mirror"},
        ),
    )
    tr_line = next(ln for ln in out["ass_text"].splitlines() if "#tr:zh-CN" in ln)
    expected_first = gradient_color(["#FF0000", "#0000FF"], 0.5 / 4)
    assert f"&H{ass_bgr(expected_first)}&" in tr_line.upper()

    lint = lint_ir(ir)
    assert any(i["code"] == "RELAY_COLOR_NO_TR_SPANS" and i["severity"] == "info" for i in lint["issues"])


def test_ws_brief_counts_and_chained_flags(tmp_path: Path, monkeypatch) -> None:
    from subhue.cli.pipeline_cmd import _impl_align
    from subhue.cli.pipeline_stages import impl_format_layout
    from subhue.cli.workspace_cmd import _ws_brief
    from subhue.core.workspace import Workspace

    video = tmp_path / "chain.mp4"
    video.write_bytes(b"CHN0" + b"0" * 32)
    ws = Workspace.create(tmp_path, video)
    ir = _make_ir(
        [
            Segment(id="seg_0001", start_ms=0, end_ms=2000, text="Hello world", translations={"zh-CN": "你好世界"}),
            Segment(id="seg_0002", start_ms=2200, end_ms=4000, text="Second line"),
        ]
    )
    ws.write_stage("03_resolved", ir)

    brief = _ws_brief(ws)
    assert brief["translated_count"] == 1
    assert brief["total_count"] == 2
    assert brief["stages"]["03_resolved"]["translated_count"] == 1
    assert brief["stages"]["03_resolved"]["total_count"] == 2

    monkeypatch.setattr("subhue.cli.pipeline_cmd.workspace_required", lambda *a, **k: ws)
    monkeypatch.setattr("subhue.cli.pipeline_stages.workspace_required", lambda *a, **k: ws)
    monkeypatch.setattr(
        "subhue.cli.pipeline_cmd._ensure_media",
        lambda *a, **k: {"has_video": False, "audio_stream_index": None, "duration_ms": 10_000},
    )
    monkeypatch.setattr(
        "subhue.cli.pipeline_stages.ensure_media",
        lambda *a, **k: {"has_video": False, "audio_stream_index": None, "duration_ms": 10_000},
    )
    monkeypatch.setattr(
        "subhue.cli.pipeline_cmd.run_alignment",
        lambda *a, **k: {"aligner": "mock", "aligned": 2, "interpolated": 0, "tracks": 1, "windows": 1},
    )

    aligned = _impl_align(None, str(ws.run_dir), refine_timing=True)
    assert aligned["stage"] == "04_aligned"
    assert aligned["refine_timing"]["stage"] == "05_timed"
    assert ws.has_stage("05_timed")

    formatted = impl_format_layout(None, str(ws.run_dir), run_lint=True)
    assert formatted["stage"] == "07_formatted"
    assert "lint" in formatted
    assert formatted["lint"]["ok"] is True
