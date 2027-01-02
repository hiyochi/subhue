from __future__ import annotations

import copy
import json
import shutil
from pathlib import Path

import pytest
from conftest import make_ir, make_segment

from subhue.cli import import_cmd, io_cmd, pipeline_cmd, workspace_cmd
from subhue.core import config as cfg_mod
from subhue.core.jobs import refresh_job
from subhue.core.workspace import Workspace, write_json_atomic
from subhue.media.ffmpeg import probe_media
from subhue.postprocess.layout import format_layout
from subhue.providers.base import ProviderOutput
from subhue.schema.ir import MediaInfo
from subhue.schema.response import SubhueError


def _setup_project(tmp_path: Path, monkeypatch, video_path: Path, system_font, ir):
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


def test_import_sub_idempotent_split_delete_and_force_conflict(tmp_path, monkeypatch, sample_video, system_font):
    ir = make_ir(
        revision=1,
        segments=[
            make_segment("seg_0001", 500, 1800, "First line", language="en", translations={"zh-CN": "第一句"}),
            make_segment("seg_0002", 2000, 3400, "Second line", language="en", translations={"zh-CN": "第二句"}),
        ],
    )
    project, ws, fx_path = _setup_project(tmp_path, monkeypatch, sample_video, system_font, ir)

    exp = io_cmd._impl_export(str(sample_video), None, "ass", str(fx_path), editable=True)
    ass_path = Path(exp["files"]["ass"])

    # Re-importing the untouched file reports zero edits and zero conflicts
    idem = import_cmd._impl_import_sub(str(sample_video), None, str(ass_path), dry_run=True)
    assert idem["report"]["diff_summary"]["text_changed"] == 0
    assert idem["report"]["diff_summary"]["time_only"] == 0
    assert idem["report"]["diff_summary"]["deleted_segments"] == 0
    assert idem["report"]["conflicts"] == []

    # Deleting seg_0002 is reported in dry-run preview without mutating workspace
    deleted_ass = project / "deleted_seg2.ass"
    deleted_lines = [ln for ln in ass_path.read_text(encoding="utf-8-sig").splitlines() if "seg_0002" not in ln]
    deleted_ass.write_text("\n".join(deleted_lines) + "\n", encoding="utf-8-sig")
    del_dry = import_cmd._impl_import_sub(str(sample_video), None, str(deleted_ass), dry_run=True)
    assert del_dry["report"]["deleted_segments"] == ["seg_0002"]
    assert len(ws.load_stage("06_translated").segments) == 2

    # Unknown base revision (no snapshot in patches/) conservatively flags conflict
    with pytest.raises(SubhueError) as exc_stale:
        import_cmd._impl_import_sub(str(sample_video), None, str(deleted_ass), base_revision=99)
    assert exc_stale.value.error_code == "IMPORT_CONFLICT"
    assert exc_stale.value.details["report"]["revision_mismatch"] is True

    # Explicit --allow-conflicts overrides and applies the deletion
    forced = import_cmd._impl_import_sub(
        str(sample_video), None, str(deleted_ass), base_revision=99, allow_conflicts=True
    )
    assert forced["ok"] is True
    assert len(ws.load_stage("06_translated").segments) == 1

    # Splitting seg_0001 into two Dialogue lines creates a new segment
    orig_text = ass_path.read_text(encoding="utf-8-sig")
    orig_line = next(ln for ln in orig_text.splitlines() if "seg_0001#orig" in ln)
    part_a = orig_line.replace("0:00:01.80", "0:00:01.10").replace("First line", "First part")
    part_b = orig_line.replace("0:00:00.50", "0:00:01.15").replace("First line", "Second part")
    split_ass = project / "split.ass"
    split_ass.write_text(
        "\n".join(
            line
            for ln in orig_text.splitlines()
            for line in ([part_a, part_b] if ln == orig_line else [ln])
            if "seg_0002" not in line
        )
        + "\n",
        encoding="utf-8-sig",
    )
    split_res = import_cmd._impl_import_sub(
        str(sample_video), None, str(split_ass), base_revision=None, allow_conflicts=True
    )
    assert len(split_res["report"]["split_created"]) == 1


def test_crashed_job_flipped_and_blocked_by_wait_check(tmp_path, monkeypatch):
    project = tmp_path / "proj"
    jobs = project / ".subwork" / "jobs"
    jobs.mkdir(parents=True)
    monkeypatch.chdir(project)

    write_json_atomic(
        jobs / "job_dead01.json",
        {
            "job_id": "job_dead01",
            "status": "running",
            "pid": 99999999,
            "exit_code": None,
        },
    )
    monkeypatch.setattr("subhue.core.jobs.pid_alive", lambda _pid: False)
    refreshed = refresh_job(project, "job_dead01")
    assert refreshed["status"] == "crashed"

    with pytest.raises(SubhueError) as exc:
        workspace_cmd._impl_wait("job_dead01", timeout=0.0, check=True)
    assert exc.value.error_code == "JOB_FAILED"


def test_transcribe_payload_exposes_data_policy(tmp_path, monkeypatch, sample_video):
    project = tmp_path / "proj"
    project.mkdir()
    monkeypatch.chdir(project)
    cfg = copy.deepcopy(cfg_mod.DEFAULTS)
    cfg["models"]["env_root"] = str(tmp_path / "envs")
    cfg["binaries"] = {"ffmpeg_path": "", "ffprobe_path": ""}
    ws = Workspace.create(project, sample_video)
    media = probe_media(sample_video, cfg)
    media["fingerprint"] = ws.manifest["video"]["fingerprint"]
    media["video_path"] = str(sample_video)
    ws.set_media(media)

    class FakeLocalProvider:
        def __init__(self) -> None:
            self.capabilities = {"has_word_timestamps": True}

        def transcribe(self, _ctx):
            return ProviderOutput(
                provider="qwen3-asr",
                model="qwen3-asr-0.6b",
                modality="audio",
                segments=[{"id": "seg_0001", "start_ms": 200, "end_ms": 1500, "text": "hello", "kind": "speech"}],
                report={},
            )

    monkeypatch.setattr(pipeline_cmd, "_provider_for", lambda _name, _cfg: FakeLocalProvider())
    monkeypatch.setattr(pipeline_cmd, "separate_vocals", lambda *_a, **_kw: {"path": str(sample_video)})
    res = pipeline_cmd._impl_transcribe(
        str(sample_video),
        None,
        profile_arg="podcast",
        provider="qwen3-asr",
        vocal_sep=False,
        offline=True,
    )
    assert res["ok"] is True
    assert res["data_policy"]["offline"] is True
    assert res["data_policy"]["will_upload_media"] is False
    assert "local" in res["data_policy"]["recipient"]
