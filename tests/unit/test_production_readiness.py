from __future__ import annotations

import copy
import json
import shutil
import subprocess
from pathlib import Path

import pytest
from conftest import make_ir, make_segment

from subhue.cli import common, edit_cmd, import_cmd, io_cmd, pipeline_cmd, workspace_cmd
from subhue.core import config as cfg_mod
from subhue.core.workspace import Workspace, write_json_atomic
from subhue.export.srt_vtt import render_vtt
from subhue.media.ffmpeg import probe_media
from subhue.postprocess.layout import format_layout
from subhue.postprocess.linter import lint_ir
from subhue.schema.fx_plan import FxPlan
from subhue.schema.ir import MediaInfo
from subhue.schema.response import EXIT_POLICY, SubhueError


def _make_cfg(tmp_path: Path) -> dict:
    cfg = copy.deepcopy(cfg_mod.DEFAULTS)
    cfg["models"]["env_root"] = str(tmp_path / "envs")
    cfg["binaries"] = {"ffmpeg_path": "", "ffprobe_path": ""}
    return cfg


def _setup_video_project(tmp_path: Path, monkeypatch, video_path: Path, system_font, ir):
    project = tmp_path / "proj"
    project.mkdir()
    font_path, family = system_font
    (project / "fonts").mkdir()
    shutil.copy2(font_path, project / "fonts" / font_path.name)
    monkeypatch.chdir(project)
    ws = Workspace.create(project, video_path)
    media = probe_media(video_path, _make_cfg(tmp_path))
    media["fingerprint"] = ws.manifest["video"]["fingerprint"]
    media["video_path"] = str(video_path)
    ws.set_media(media)
    ir.media = MediaInfo.model_validate(media)
    format_layout(ir)
    ws.write_stage("07_formatted", ir)
    fx_path = project / "fx.json"
    fx_path.write_text(
        json.dumps(
            {
                "font": family,
                "render_mode": "char",
                "display_mode": "bilingual",
                "glow_fx": False,
                "safe_zones": {"top": 20, "bottom": 30, "left": 20, "right": 20},
                "orig_style": {"font_size": 32, "margin_v": 60, "margin_h": 20, "max_lines": 2},
                "translation_style": {"font_size": 24, "margin_v": 25, "gap": 6},
            }
        ),
        encoding="utf-8",
    )
    return project, ws, fx_path, family


# --- 01: translated_only completeness checks ---


def test_lint_translated_only_coverage_and_exclusions():
    # Zero translations -> error for both segments
    ir_empty = make_ir(
        segments=[
            make_segment("seg_0001", 0, 1500, "Hello", language="en", translations={}),
            make_segment("seg_0002", 2000, 3500, "World", language="en", translations={}),
            make_segment("seg_0003", 3600, 4600, "[applause]", kind="sound_event", translations={}),
            make_segment("seg_0004", 4700, 5500, "ignored", translations={}, ext={"exclude_from_delivery": True}),
        ]
    )
    res_empty = lint_ir(ir_empty, display_mode="translated_only", target_language="zh-CN")
    assert res_empty["ok"] is False
    assert res_empty["counts"]["error"] == 2
    assert res_empty["coverage"]["missing_seg_ids"] == ["seg_0001", "seg_0002"]
    assert res_empty["coverage"]["coverage_ratio"] == 0.0

    # Partial translation (1 of 2) -> error on missing segment
    ir_partial = make_ir(
        segments=[
            make_segment("seg_0001", 0, 1500, "Hello", language="en", translations={"zh-CN": "你好"}),
            make_segment("seg_0002", 2000, 3500, "World", language="en", translations={}),
        ]
    )
    res_partial = lint_ir(ir_partial, display_mode="translated_only", target_language="zh-CN")
    assert res_partial["ok"] is False
    assert res_partial["coverage"]["translated_segments"] == 1
    assert res_partial["coverage"]["missing_seg_ids"] == ["seg_0002"]

    # Wrong language only -> error for target zh-CN
    ir_other = make_ir(
        segments=[
            make_segment("seg_0001", 0, 1500, "Bonjour", language="fr", translations={"en": "Hello"}),
        ]
    )
    res_other = lint_ir(ir_other, display_mode="translated_only", target_language="zh-CN")
    assert res_other["ok"] is False
    assert res_other["coverage"]["missing_seg_ids"] == ["seg_0001"]

    # original_only does not report missing translation
    res_orig = lint_ir(ir_empty, display_mode="original_only")
    assert res_orig["ok"] is True
    assert all(i["code"] != "MISSING_TRANSLATION" for i in res_orig["issues"])


def test_export_preview_burn_block_incomplete_translated_only(tmp_path, monkeypatch, sample_video, system_font):
    ir = make_ir(
        segments=[
            make_segment("seg_0001", 500, 2000, "Hello world", language="en", translations={}),
            make_segment("seg_0002", 2200, 3500, "Second line", language="en", translations={}),
        ]
    )
    _project, _ws, fx_path, _family = _setup_video_project(tmp_path, monkeypatch, sample_video, system_font, ir)

    with pytest.raises(SubhueError) as exc_exp:
        io_cmd._impl_export(str(sample_video), None, "all", str(fx_path), False, None, "translated_only")
    assert exc_exp.value.error_code == "INCOMPLETE_TRANSLATION"

    # Explicit --allow-incomplete allows draft export with warning & coverage
    draft = io_cmd._impl_export(
        str(sample_video), None, "all", str(fx_path), False, None, "translated_only", allow_incomplete=True
    )
    assert draft["ok"] is True
    assert draft["coverage"]["missing_segments"] == 2
    assert any("incomplete translated_only draft" in w for w in draft["warnings"])

    # Burn also blocks missing translations by default
    with pytest.raises(SubhueError) as exc_burn:
        io_cmd._impl_burn(
            str(sample_video),
            None,
            str(fx_path),
            "web",
            "cpu",
            None,
            False,
            False,
            False,
            None,
            None,
            "mp4",
            False,
            None,
            False,
            "translated_only",
        )
    assert exc_burn.value.error_code == "INCOMPLETE_TRANSLATION"

    # Preview detects missing expected subtitle in active segment and sets telemetry_ok=False
    preview = io_cmd._impl_preview_frame(
        str(sample_video), None, str(fx_path), "00:01", None, "360", None, None, None, "translated_only"
    )
    assert preview["frames"][0]["telemetry"]["subtitle_present"] is False
    assert preview["frames"][0]["telemetry"]["expected_present"] is True
    assert preview["telemetry_summary"]["expected_frames"] == 1
    assert preview["telemetry_summary"]["missing_frames"] == 1
    assert preview["telemetry_ok"] is False


# --- 02: trial burn vs formal burn paths & overwrite protection ---


def test_trial_burn_does_not_overwrite_formal_output(tmp_path, monkeypatch, sample_video, system_font):
    ir = make_ir(
        segments=[
            make_segment("seg_0001", 500, 3500, "Hello world", language="en", translations={"zh-CN": "Hello world"})
        ]
    )
    _project, _ws, fx_path, _family = _setup_video_project(tmp_path, monkeypatch, sample_video, system_font, ir)

    formal = io_cmd._impl_burn(
        str(sample_video),
        None,
        str(fx_path),
        "web",
        "cpu",
        None,
        False,
        False,
        False,
        None,
        None,
        "mp4",
        False,
        None,
        False,
    )
    formal_path = Path(formal["output"])
    formal_bytes_before = formal_path.read_bytes()
    formal_dur_before = formal["duration_ms"]
    assert formal_path.is_file()
    assert formal["is_trial_range"] is False

    trial = io_cmd._impl_burn(
        str(sample_video),
        None,
        str(fx_path),
        "web",
        "cpu",
        "00:01-00:02",
        False,
        False,
        False,
        None,
        None,
        "mp4",
        False,
        None,
        False,
    )
    trial_path = Path(trial["output"])
    assert trial["is_trial_range"] is True
    assert trial_path != formal_path
    assert "preview" in trial_path.name
    assert formal_path.read_bytes() == formal_bytes_before
    assert formal["duration_ms"] == formal_dur_before

    # Repeating formal burn without --overwrite is blocked
    with pytest.raises(SubhueError) as exc_exists:
        io_cmd._impl_burn(
            str(sample_video),
            None,
            str(fx_path),
            "web",
            "cpu",
            None,
            False,
            False,
            False,
            None,
            None,
            "mp4",
            False,
            None,
            False,
        )
    assert exc_exists.value.error_code == "OUTPUT_EXISTS"

    # Explicit --overwrite succeeds
    replaced = io_cmd._impl_burn(
        str(sample_video),
        None,
        str(fx_path),
        "web",
        "cpu",
        None,
        False,
        False,
        False,
        None,
        None,
        "mp4",
        False,
        None,
        False,
        None,
        False,
        True,
    )
    assert Path(replaced["output"]) == formal_path


# --- 03: offline routing & unknown profile validation ---


def test_offline_and_cloud_policy_never_return_skipped_cloud_provider(tmp_path, monkeypatch):
    cfg = _make_cfg(tmp_path)
    monkeypatch.setattr(
        cfg_mod, "get_secret", lambda name, _dir=None: "sk-test" if name == "DEEPGRAM_API_KEY" else None
    )

    # Custom cloud-only chain + --offline must fail with NO_ELIGIBLE_PROVIDER
    with pytest.raises(SubhueError) as exc_off:
        cfg_mod.select_provider_from_chain(cfg, {"provider_chain": ["gemini"]}, project_dir=tmp_path, offline=True)
    assert exc_off.value.error_code == "NO_ELIGIBLE_PROVIDER"
    assert exc_off.value.exit_code == EXIT_POLICY

    # allow_cloud_upload=false must also block cloud-only chain
    cfg_no_cloud = copy.deepcopy(cfg)
    cfg_no_cloud["policies"]["allow_cloud_upload"] = False
    with pytest.raises(SubhueError) as exc_pol:
        cfg_mod.select_provider_from_chain(cfg_no_cloud, {"provider_chain": ["gemini"]}, project_dir=tmp_path)
    assert exc_pol.value.error_code == "NO_ELIGIBLE_PROVIDER"

    # podcast profile is pure local per README: must NOT pick deepgram when local envs are missing
    _, podcast = cfg_mod.resolve_profile(cfg, "podcast")
    chosen, _ = cfg_mod.select_provider_from_chain(cfg, podcast, project_dir=tmp_path)
    assert chosen == "qwen3-asr"

    # Typo profile name must raise UNKNOWN_PROFILE instead of silently using live_concert
    with pytest.raises(SubhueError) as exc_prof:
        pipeline_cmd._resolve_profile_cfg(cfg, "podcats", None, None)
    assert exc_prof.value.error_code == "UNKNOWN_PROFILE"


# --- 04: WebVTT multi-cue blank line separator & strict target language ---


def test_webvtt_multi_cue_ffprobe_and_ffmpeg_roundtrip(tmp_path):
    ir = make_ir(
        segments=[
            make_segment("seg_0001", 1000, 2500, "First & <line>", language="en", translations={"zh-CN": "第一句"}),
            make_segment(
                "seg_0002",
                2500,
                4000,
                "Second line\ncontinued",
                language="en",
                translations={"zh-CN": "第二句"},
            ),
        ]
    )
    vtt_text = render_vtt(ir, FxPlan(display_mode="original_only"))
    assert "\n\nseg_0001\n" in vtt_text
    assert "\n\nseg_0002\n" in vtt_text

    vtt_path = tmp_path / "sample.vtt"
    vtt_path.write_text(vtt_text, encoding="utf-8")
    probe = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-count_packets",
            "-show_entries",
            "stream=codec_name,nb_read_packets",
            "-of",
            "json",
            str(vtt_path),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    stream = json.loads(probe.stdout)["streams"][0]
    assert int(stream["nb_read_packets"]) == 2

    conv = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(vtt_path), "-f", "srt", "-"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "00:00:01,000 --> 00:00:02,500" in conv.stdout
    assert "00:00:02,500 --> 00:00:04,000" in conv.stdout
    assert "First & <line>" in conv.stdout
    assert "seg_0002" not in conv.stdout

    # translated_only must NOT leak another language into VTT
    ir_other = make_ir(segments=[make_segment("seg_0001", 0, 1000, "Bonjour", translations={"en": "Hello"})])
    vtt_other = render_vtt(ir_other, FxPlan(display_mode="translated_only", translation_language="zh-CN"))
    assert "Hello" not in vtt_other


# --- 05: wait vs wait --check ---


def test_wait_check_propagates_job_failure_and_timeout(tmp_path, monkeypatch):
    project = tmp_path / "proj"
    jobs = project / ".subwork" / "jobs"
    jobs.mkdir(parents=True)
    monkeypatch.chdir(project)

    write_json_atomic(
        jobs / "job_fail01.json",
        {
            "job_id": "job_fail01",
            "status": "failed",
            "exit_code": 2,
            "pid": 0,
            "result": {"ok": False, "error": {"code": "BAD_QUALITY"}},
        },
    )
    res_q = workspace_cmd._impl_wait("job_fail01", timeout=0.0, check=False)
    assert res_q["ok"] is True
    assert res_q["job_ok"] is False
    assert res_q["job_status"] == "failed"
    assert res_q["job_exit_code"] == 2

    with pytest.raises(SubhueError) as exc_fail:
        workspace_cmd._impl_wait("job_fail01", timeout=0.0, check=True)
    assert exc_fail.value.error_code == "JOB_FAILED"
    assert exc_fail.value.exit_code == 2

    write_json_atomic(
        jobs / "job_ok01.json",
        {"job_id": "job_ok01", "status": "succeeded", "exit_code": 0, "pid": 0},
    )
    res_ok = workspace_cmd._impl_wait("job_ok01", timeout=0.0, check=True)
    assert res_ok["ok"] is True
    assert res_ok["job_ok"] is True


# --- 06: MKV mux preserves existing subtitle tracks ---


def test_mux_preserves_existing_srt_track_and_metadata(tmp_path, monkeypatch, sample_video, system_font):
    srt = tmp_path / "existing.srt"
    srt.write_text("1\n00:00:00,500 --> 00:00:02,000\nExisting English line\n", encoding="utf-8")
    src_mkv = tmp_path / "with_eng.mkv"
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-i",
            str(sample_video),
            "-i",
            str(srt),
            "-map",
            "0",
            "-map",
            "1:0",
            "-c",
            "copy",
            "-c:s",
            "srt",
            "-metadata:s:s:0",
            "language=eng",
            str(src_mkv),
        ],
        check=True,
    )
    ir = make_ir(
        segments=[make_segment("seg_0001", 500, 2000, "New line", language="en", translations={"zh-CN": "New line"})]
    )
    _project, _ws, fx_path, _family = _setup_video_project(tmp_path, monkeypatch, src_mkv, system_font, ir)

    res = io_cmd._impl_mux(str(src_mkv), None, str(fx_path), False, None)
    assert res["existing_subtitle_streams"] == 1
    assert res["added_subtitle_streams"] == 1
    assert res["subtitle_streams"] == 2
    sub_tracks = [t for t in res["tracks"] if t["codec_type"] == "subtitle"]
    assert len(sub_tracks) == 2
    assert sub_tracks[0]["codec_name"] == "subrip"
    assert sub_tracks[0]["language"] == "eng"
    assert sub_tracks[1]["codec_name"] == "ass"

    # Second mux to same default path without --overwrite fails
    with pytest.raises(SubhueError) as exc_exists:
        io_cmd._impl_mux(str(src_mkv), None, str(fx_path), False, None)
    assert exc_exists.value.error_code == "OUTPUT_EXISTS"


# --- 07: resume hints use valid `patch --file` syntax ---


def test_resume_and_stage_hints_never_emit_invalid_patch_mode(tmp_path, monkeypatch):
    project = tmp_path / "proj"
    project.mkdir()
    video = project / "clip.mp4"
    video.write_bytes(b"V" * 64)
    monkeypatch.chdir(project)
    ws = Workspace.create(project, video)
    ws.set_media(
        {
            "file_name": video.name,
            "coded_width": 1280,
            "coded_height": 720,
            "display_width": 1280,
            "display_height": 720,
            "duration_ms": 5000,
            "has_video": True,
            "fingerprint": ws.manifest["video"]["fingerprint"],
        }
    )
    ir = make_ir(segments=[make_segment("seg_0001", 0, 2000, "Hello")])
    ws.write_stage("05_timed", ir)

    brief = workspace_cmd._impl_resume_brief(str(video))
    assert all("patch --mode" not in h for h in brief["next"])
    assert any("patch --for <video> --file" in h for h in brief["next"])

    view_res = edit_cmd._impl_view(str(video), None, compact=True)
    assert "patch --mode" not in view_res["next"]
    assert "patch --file" in view_res["next"]

    for hint in common._STAGE_RERUN_HINTS.values():
        assert "--mode" not in hint


# --- 08: standalone external subtitle init ---


def test_import_sub_init_creates_workspace_without_asr(tmp_path, monkeypatch, sample_video, system_font):
    project = tmp_path / "proj"
    project.mkdir()
    font_path, family = system_font
    (project / "fonts").mkdir()
    shutil.copy2(font_path, project / "fonts" / font_path.name)
    monkeypatch.chdir(project)

    cfg = _make_cfg(tmp_path)
    ws = Workspace.create(project, sample_video)
    media = probe_media(sample_video, cfg)
    media["fingerprint"] = ws.manifest["video"]["fingerprint"]
    media["video_path"] = str(sample_video)
    ws.set_media(media)

    srt = project / "external.srt"
    srt.write_text(
        "1\n00:00:00,400 --> 00:00:01,800\nImported first\n\n2\n00:00:02,000 --> 00:00:03,400\nImported second\n",
        encoding="utf-8",
    )

    # Without --init, empty workspace reports STAGE_MISSING with --init hint
    with pytest.raises(SubhueError) as exc_missing:
        import_cmd._impl_import_sub(str(sample_video), None, str(srt), init=False)
    assert exc_missing.value.error_code == "STAGE_MISSING"
    assert "--init" in (exc_missing.value.hint or "")

    # With --init, initializes 05_timed directly and preserves exact timings
    init_res = import_cmd._impl_import_sub(str(sample_video), None, str(srt), init=True, language="en")
    assert init_res["ok"] is True
    assert init_res["initialized"] is True
    assert init_res["stage"] == "05_timed"
    assert init_res["report"]["segments_imported"] == 2
    ir = ws.load_stage("05_timed")
    assert ir.segments[0].start_ms == 400
    assert ir.segments[0].end_ms == 1800
    assert ir.segments[0].text == "Imported first"

    # Can immediately export without running ASR
    fx_path = project / "fx.json"
    fx_path.write_text(json.dumps({"font": family, "display_mode": "original_only"}), encoding="utf-8")
    exp = io_cmd._impl_export(str(sample_video), None, "srt", str(fx_path), False, None, "original_only")
    assert exp["ok"] is True
    assert "Imported second" in Path(exp["files"]["srt"]).read_text(encoding="utf-8")
