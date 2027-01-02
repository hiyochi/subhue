from __future__ import annotations

import copy
import json
import shutil
from pathlib import Path

import pytest
from conftest import make_ir, make_segment

from subhue.cli import edit_cmd, import_cmd, io_cmd, plan_cmd, workspace_cmd
from subhue.core import config as cfg_mod
from subhue.core.workspace import Workspace
from subhue.export.importer import read_subhue_metadata
from subhue.media.ffmpeg import probe_media
from subhue.postprocess.layout import format_layout
from subhue.schema.ir import MediaInfo
from subhue.schema.response import EXIT_POLICY, SubhueError


def _setup_ws(tmp_path: Path, monkeypatch, video_path: Path, system_font, ir):
    project = tmp_path / "proj"
    project.mkdir()
    font_path, family = system_font
    (project / "fonts").mkdir()
    shutil.copy2(font_path, project / "fonts" / font_path.name)
    monkeypatch.chdir(project)
    cfg = copy.deepcopy(cfg_mod.DEFAULTS)
    cfg["models"]["env_root"] = str(tmp_path / "envs")
    cfg["binaries"] = {"ffmpeg_path": "", "ffprobe_path": ""}
    ws = Workspace.create(project, video_path)
    media = probe_media(video_path, cfg)
    media["fingerprint"] = ws.manifest["video"]["fingerprint"]
    media["video_path"] = str(video_path)
    ws.set_media(media)
    ir.media = MediaInfo.model_validate(media)
    format_layout(ir)
    ws.write_stage("06_translated", ir)
    fx_path = project / "fx.json"
    fx_path.write_text(json.dumps({"font": family, "display_mode": "bilingual"}), encoding="utf-8")
    return project, ws, fx_path


def test_editable_export_metadata_and_import_conflict_detection(tmp_path, monkeypatch, sample_video, system_font):
    ir = make_ir(
        revision=1,
        segments=[
            make_segment("seg_0001", 500, 1800, "Original one", language="en", translations={"zh-CN": "第一句"}),
            make_segment("seg_0002", 2000, 3400, "Original two", language="en", translations={"zh-CN": "第二句"}),
        ],
    )
    project, ws, fx_path = _setup_ws(tmp_path, monkeypatch, sample_video, system_font, ir)

    exp = io_cmd._impl_export(str(sample_video), None, "ass", str(fx_path), editable=True)
    ass_path = Path(exp["files"]["ass"])
    meta_path = Path(exp["files"]["meta"])
    assert meta_path.is_file()
    assert exp["editable_meta"]["base_revision"] == 1
    parsed_meta = read_subhue_metadata(ass_path)
    assert parsed_meta["base_revision"] == 1
    assert parsed_meta["source_fingerprint"] == ws.manifest["video"]["fingerprint"]

    # Simulate an agent edit on seg_0001 (rev 1 -> rev 2) recorded in patch history
    ir_rev2 = ws.load_stage("06_translated")
    ir_rev2_after = ir_rev2.model_copy(deep=True)
    ir_rev2_after.segments[0].text = "Agent edited one"
    ir_rev2_after.revision = 2
    ws.record_patch(
        1,
        {"mode": "proofread", "base_revision": 1, "operations": []},
        ir_rev2,
        ir_rev2_after,
        target_stage="06_translated",
    )
    ws.write_stage("06_translated", ir_rev2_after)

    # Case A: external edit touches seg_0002 only -> no conflict with agent's edit on seg_0001
    non_conflict = project / "edit_seg2.ass"
    non_conflict.write_text(
        ass_path.read_text(encoding="utf-8-sig").replace("Original two", "User edited two"),
        encoding="utf-8-sig",
    )
    dry = import_cmd._impl_import_sub(str(sample_video), None, str(non_conflict), dry_run=True)
    assert dry["ok"] is True
    assert dry["dry_run"] is True
    assert dry["report"]["diff_summary"]["text_changed"] == 1
    assert dry["report"]["preserved_concurrent"] == ["seg_0001"]
    assert dry["report"]["conflicts"] == []
    assert ws.load_stage("06_translated").revision == 2  # unchanged by dry-run

    # Actually importing non-conflict file preserves agent's edit on seg_0001 and applies user's edit on seg_0002
    merged_res = import_cmd._impl_import_sub(str(sample_video), None, str(non_conflict))
    assert merged_res["ok"] is True
    merged_ir = ws.load_stage("06_translated")
    assert merged_ir.segments[0].text == "Agent edited one"
    assert merged_ir.segments[1].text == "User edited two"

    # Case B: external edit touches seg_0001 (same as agent) -> IMPORT_CONFLICT
    conflict = project / "edit_seg1.ass"
    conflict.write_text(
        ass_path.read_text(encoding="utf-8-sig").replace("Original one", "User edited one"),
        encoding="utf-8-sig",
    )
    with pytest.raises(SubhueError) as exc_conf:
        import_cmd._impl_import_sub(str(sample_video), None, str(conflict))
    assert exc_conf.value.error_code == "IMPORT_CONFLICT"
    assert exc_conf.value.details["report"]["conflicts"][0]["seg_id"] == "seg_0001"
    assert "text" in exc_conf.value.details["report"]["conflicts"][0]["fields"]

    # Case C: mismatched source fingerprint -> IMPORT_SOURCE_MISMATCH
    wrong_fp = project / "wrong_fp.ass"
    wrong_fp.write_text(
        ass_path.read_text(encoding="utf-8-sig").replace(ws.manifest["video"]["fingerprint"], "deadbeefdeadbeef"),
        encoding="utf-8-sig",
    )
    wrong_fp_meta = wrong_fp.with_name(wrong_fp.name + ".subhue.meta.json")
    wrong_fp_meta.write_text(json.dumps({"base_revision": 2, "source_fingerprint": "deadbeefdeadbeef"}))
    with pytest.raises(SubhueError) as exc_fp:
        import_cmd._impl_import_sub(str(sample_video), None, str(wrong_fp))
    assert exc_fp.value.error_code == "IMPORT_SOURCE_MISMATCH"


def test_plan_command_exposes_routing_policy_and_licenses(tmp_path, monkeypatch, sample_video):
    project = tmp_path / "proj"
    project.mkdir()
    monkeypatch.chdir(project)
    monkeypatch.setattr(cfg_mod, "get_secret", lambda _name, _dir=None: None)

    res = plan_cmd._impl_plan(video=str(sample_video), profile_arg="live_concert", offline=True)
    assert res["ok"] is True
    assert res["provider"] == "qwen3-asr"
    assert res["provider_tier"] == "stable"
    assert res["data_policy"]["will_upload_media"] is False
    assert res["recommendations"] == []
    assert any("CC BY-NC 4.0" in lic["license"] for lic in res["licenses"])
    assert res["policy_thresholds"]["advisory_only"] is True
    assert res["media_summary"]["has_video"] is True

    # Online plan with missing keys emits restrained recommendations for skipped gemini and singing moss upgrade
    res_online = plan_cmd._impl_plan(video=str(sample_video), profile_arg="live_concert")
    rec_vars = {r["env_var"] for r in res_online["recommendations"]}
    assert rec_vars == {"GEMINI_API_KEY", "MOSS_API_KEY"}
    assert any(
        r["provider"] == "gemini" and r["reason"] == "skipped_missing_key" for r in res_online["recommendations"]
    )
    assert any(
        r["provider"] == "moss" and r["reason"] == "optional_accuracy_upgrade" for r in res_online["recommendations"]
    )
    ha_est = res_online["host_agent_estimate"]
    assert ha_est["modality"] == "video"
    assert ha_est["estimated_chunks"] >= 1
    assert ha_est["estimated_video_frames"] >= 1
    assert {opt["modality"] for opt in ha_est["modality_options"]} == {"audio", "audio+keyframes", "video"}
    assert "host_agent_estimate" not in res

    # studio_mv suggests optional MOSS_API_KEY without nagging about GEMINI_API_KEY
    res_mv = plan_cmd._impl_plan(video=str(sample_video), profile_arg="studio_mv")
    assert [r["env_var"] for r in res_mv["recommendations"]] == ["MOSS_API_KEY"]

    # speech does not nag about cloud keys when none were skipped
    res_speech = plan_cmd._impl_plan(video=str(sample_video), profile_arg="speech")
    assert res_speech["recommendations"] == []

    # allow_cloud_upload = false suppresses all cloud API key recommendations
    (project / "config.toml").write_text("[policies]\nallow_cloud_upload = false\n", encoding="utf-8")
    res_no_cloud = plan_cmd._impl_plan(video=str(sample_video), profile_arg="live_concert")
    assert res_no_cloud["recommendations"] == []
    (project / "config.toml").unlink()

    # doctor context recommends unset GEMINI_API_KEY / MOSS_API_KEY and skips set ones
    cfg = copy.deepcopy(cfg_mod.DEFAULTS)
    doctor_recs = cfg_mod.build_cloud_asr_recommendations(cfg, project_dir=project)
    assert {r["env_var"] for r in doctor_recs} == {"GEMINI_API_KEY", "MOSS_API_KEY"}
    monkeypatch.setattr(cfg_mod, "get_secret", lambda name, _dir=None: "k" if name == "GEMINI_API_KEY" else None)
    doctor_recs_partial = cfg_mod.build_cloud_asr_recommendations(cfg, project_dir=project)
    assert [r["env_var"] for r in doctor_recs_partial] == ["MOSS_API_KEY"]
    cfg_no_cloud = copy.deepcopy(cfg_mod.DEFAULTS)
    cfg_no_cloud["policies"]["allow_cloud_upload"] = False
    assert cfg_mod.build_cloud_asr_recommendations(cfg_no_cloud, project_dir=project) == []

    with pytest.raises(SubhueError) as exc_unknown:
        plan_cmd._impl_plan(profile_arg="no_such_profile")
    assert exc_unknown.value.error_code == "UNKNOWN_PROFILE"

    with pytest.raises(SubhueError) as exc_off:
        plan_cmd._impl_plan(profile_arg="live_concert", provider="gemini", offline=True)
    assert exc_off.value.error_code in {"OFFLINE_CONFLICT", "NO_ELIGIBLE_PROVIDER"}
    if exc_off.value.error_code == "NO_ELIGIBLE_PROVIDER":
        assert exc_off.value.exit_code == EXIT_POLICY


def test_verify_command_and_enriched_inspect_resume_brief(tmp_path, monkeypatch, sample_video, system_font):
    ir = make_ir(
        segments=[
            make_segment(
                "seg_0001",
                500,
                1900,
                "Hello world",
                language="en",
                translations={"zh-CN": "你好"},
                ext={"align_note": "collapsed_span"},
            ),
            make_segment("seg_0002", 2100, 3400, "Second line", language="en", translations={"zh-CN": "第二句"}),
        ]
    )
    project, _ws, fx_path = _setup_ws(tmp_path, monkeypatch, sample_video, system_font, ir)

    # Enriched inspect flags collapsed_span for user review with timecode and neighbor context
    insp = edit_cmd._impl_inspect(str(sample_video), None)
    assert insp["user_review_count"] == 1
    item = next(it for it in insp["items"] if it["seg_id"] == "seg_0001")
    assert item["needs_user_review"] is True
    assert item["suggested_action"] == "confirm_with_user"
    assert item["timecode"] == "00:00.500–00:01.900"
    assert item["context"]["next"]["id"] == "seg_0002"

    # Enriched resume-brief exposes stale_stages, missing_inputs, can_retry_safely
    brief = workspace_cmd._impl_resume_brief(str(sample_video))
    assert brief["stale_stages"] == []
    assert brief["can_retry_safely"] is True

    # Verify with valid VTT -> needs_review (due to ALIGN_COLLAPSED warning), not blocked
    exp = io_cmd._impl_export(str(sample_video), None, "vtt", str(fx_path), False, None, "original_only")
    ver_ok = plan_cmd._impl_verify(
        video=str(sample_video),
        file=exp["files"]["vtt"],
        display_mode="original_only",
        strict=True,
    )
    assert ver_ok["delivery_status"] == "needs_review"
    assert ver_ok["deliverable"] is True
    assert ver_ok["artifact"]["packets"] == 2
    assert ver_ok["blockers"] == []

    # Verify with empty ASS -> blocked
    bad_ass = project / "empty.ass"
    bad_ass.write_text("[Script Info]\nScriptType: v4.00+\n[Events]\n", encoding="utf-8")
    with pytest.raises(SubhueError) as exc_bad:
        plan_cmd._impl_verify(
            video=str(sample_video),
            file=str(bad_ass),
            display_mode="original_only",
            strict=True,
        )
    assert exc_bad.value.error_code == "VERIFY_FAILED"
    assert any("0 Dialogue events" in b for b in exc_bad.value.details["blockers"])
