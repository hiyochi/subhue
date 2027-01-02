from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from subhue.cli import align_cmd, batch_cmd, io_cmd, pipeline_cmd, pipeline_stages, plan_cmd
from subhue.core import config as cfg_mod
from subhue.schema.response import EXIT_POLICY, EXIT_USAGE, SubhueError


def test_batch_input_validation(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SubhueError) as exc_none:
        batch_cmd._impl_batch()
    assert exc_none.value.error_code == "BATCH_INPUT_REQUIRED"
    assert exc_none.value.exit_code == EXIT_USAGE

    with pytest.raises(SubhueError) as exc_missing:
        batch_cmd._impl_batch(manifest=str(tmp_path / "missing.json"))
    assert exc_missing.value.error_code == "BATCH_MANIFEST_NOT_FOUND"

    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"not_jobs": []}), encoding="utf-8")
    with pytest.raises(SubhueError) as exc_bad:
        batch_cmd._impl_batch(manifest=str(bad))
    assert exc_bad.value.error_code == "BATCH_MANIFEST_INVALID"

    with pytest.raises(SubhueError) as exc_act:
        batch_cmd._impl_batch(videos=["a.mp4"], action="invalid")
    assert exc_act.value.error_code == "BAD_BATCH_ACTION"


def _seed_fake_qwen_env(tmp_path: Path) -> tuple[Path, Path]:
    envs = tmp_path / "envs"
    py = envs / "align-qwen" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    py.parent.mkdir(parents=True, exist_ok=True)
    py.write_bytes(b"")
    cache_dir = tmp_path / "cache"
    snap = cache_dir / "models--Qwen--Qwen3-ASR-0.6B" / "snapshots" / "abc123"
    snap.mkdir(parents=True, exist_ok=True)
    (snap / "config.json").write_text("{}", encoding="utf-8")
    return envs, cache_dir


def test_batch_check_only_persists_report_and_blocks(tmp_path, monkeypatch, sample_video):
    project = tmp_path / "proj"
    project.mkdir()
    monkeypatch.chdir(project)
    monkeypatch.setattr(cfg_mod, "get_secret", lambda _name, _dir=None: None)
    envs, cache_dir = _seed_fake_qwen_env(tmp_path)
    (project / "config.toml").write_text(
        f"""
[policies]
allow_noncommercial_models = false

[models]
env_root = "{envs.as_posix()}"
cache_dir = "{cache_dir.as_posix()}"
""".strip(),
        encoding="utf-8",
    )
    manifest = project / "jobs.json"
    manifest.write_text(
        json.dumps(
            {
                "defaults": {"profile": "podcast", "offline": True, "display_mode": "original_only"},
                "jobs": [
                    {"id": "ok_job", "video": str(sample_video)},
                    {"id": "skip_job", "video": str(sample_video), "skip": True},
                    {"id": "blocked_job", "video": str(sample_video), "profile": "live_concert_local"},
                ],
            }
        ),
        encoding="utf-8",
    )
    state_path = project / "report.json"
    with pytest.raises(SubhueError) as exc:
        batch_cmd._impl_batch(manifest=str(manifest), check_only=True, state=str(state_path))
    assert exc.value.error_code == "BATCH_PARTIAL_FAILURE"
    assert exc.value.exit_code == EXIT_POLICY
    assert state_path.is_file()
    saved = json.loads(state_path.read_text(encoding="utf-8"))
    assert saved["summary"] == {"total": 3, "ready": 1, "needs_review": 0, "draft": 0, "blocked": 1, "skipped": 1}
    by_id = {j["id"]: j for j in saved["jobs"]}
    assert by_id["ok_job"]["status"] == "ready"
    assert by_id["skip_job"]["status"] == "skipped"
    assert by_id["blocked_job"]["status"] == "blocked"
    assert any(b["gate"] == "noncommercial_model" for b in by_id["blocked_job"]["blockers"])


def test_batch_isolation_resume_and_env_restore(tmp_path, monkeypatch):
    project = tmp_path / "proj"
    project.mkdir()
    monkeypatch.chdir(project)
    monkeypatch.delenv("SUBHUE_NON_INTERACTIVE", raising=False)

    calls: list[str] = []
    fail_first = {"active": True}

    def _fake_plan(**kwargs):
        assert os.environ.get("SUBHUE_NON_INTERACTIVE") == "1"
        return {"provider": "qwen3-asr", "display_mode": "original_only"}

    def _fake_transcribe(**kwargs):
        v = Path(kwargs["video"]).name
        calls.append(f"tr:{v}")
        if v == "ep1.mp4" and fail_first["active"]:
            raise SubhueError("DURATION_THRESHOLD_EXCEEDED", "too long", exit_code=EXIT_POLICY)
        ws_dir = str(project / f"ws_{v}")
        return {"workspace": ws_dir, "segments": 3}

    def _fake_align(**kwargs):
        calls.append(f"al:{Path(kwargs['video']).name}")
        return {"aligner": "qwen3"}

    def _fake_refine(video, work_dir):
        calls.append(f"rf:{Path(video).name}")
        return {}

    def _fake_layout(video, work_dir, fx_plan=None):
        calls.append(f"ly:{Path(video).name}")
        return {}

    def _fake_export(video, work_dir, format="ass", fx_plan=None, out=None, display_mode=None):
        name = Path(video).name
        calls.append(f"ex:{name}")
        return {"files": {"ass": str(project / f"{name}.ass")}}

    def _fake_verify(**kwargs):
        return {
            "delivery_status": "ready",
            "blockers": [],
            "review_items": [],
        }

    monkeypatch.setattr(plan_cmd, "_impl_plan", _fake_plan)
    monkeypatch.setattr(pipeline_cmd, "_impl_transcribe", _fake_transcribe)
    monkeypatch.setattr(align_cmd, "_impl_align", _fake_align)
    monkeypatch.setattr(pipeline_stages, "impl_refine_timing", _fake_refine)
    monkeypatch.setattr(pipeline_stages, "impl_format_layout", _fake_layout)
    monkeypatch.setattr(io_cmd, "_impl_export", _fake_export)
    monkeypatch.setattr(plan_cmd, "_impl_verify", _fake_verify)

    state_path = project / "batch_state.json"

    # First run with --continue-on-error: ep1 fails, ep2 succeeds
    with pytest.raises(SubhueError) as exc_partial:
        batch_cmd._impl_batch(
            videos=["ep1.mp4", "ep2.mp4"],
            action="export_only",
            display_mode="original_only",
            state=str(state_path),
        )
    assert exc_partial.value.error_code == "BATCH_PARTIAL_FAILURE"
    assert "SUBHUE_NON_INTERACTIVE" not in os.environ
    assert "tr:ep1.mp4" in calls
    assert "ex:ep2.mp4" in calls
    first_report = json.loads(state_path.read_text(encoding="utf-8"))
    assert first_report["summary"]["ready"] == 1
    assert first_report["summary"]["blocked"] == 1

    # Resume after fixing ep1: ep2 is skipped from state, ep1 completes
    calls.clear()
    fail_first["active"] = False
    resumed = batch_cmd._impl_batch(
        videos=["ep1.mp4", "ep2.mp4"],
        action="export_only",
        display_mode="original_only",
        resume=True,
        state=str(state_path),
    )
    assert resumed["ok"] is True
    assert resumed["summary"]["ready"] == 2
    assert resumed["summary"]["blocked"] == 0
    assert "ex:ep1.mp4" in calls
    assert "tr:ep2.mp4" not in calls
    assert "SUBHUE_NON_INTERACTIVE" not in os.environ

    # --fail-fast stops after first error
    calls.clear()
    fail_first["active"] = True
    with pytest.raises(SubhueError) as exc_ff:
        batch_cmd._impl_batch(
            videos=["ep1.mp4", "ep2.mp4"],
            action="export_only",
            continue_on_error=False,
            state=str(project / "ff_state.json"),
        )
    assert exc_ff.value.error_code == "BATCH_PARTIAL_FAILURE"
    assert calls == ["tr:ep1.mp4"]


def test_batch_default_state_isolated_per_input_and_no_legacy_write(tmp_path, monkeypatch):
    project = tmp_path / "proj"
    project.mkdir()
    monkeypatch.chdir(project)
    monkeypatch.setattr(
        plan_cmd, "_impl_plan", lambda **_kw: {"provider": "qwen3-asr", "display_mode": "original_only"}
    )

    res_a = batch_cmd._impl_batch(videos=["a.mp4"], check_only=True)
    res_b = batch_cmd._impl_batch(videos=["b.mp4"], check_only=True)
    res_a_again = batch_cmd._impl_batch(videos=["a.mp4"], check_only=True)

    state_a = Path(res_a["state_file"])
    state_b = Path(res_b["state_file"])
    assert state_a.parent == project / ".subwork" / "batches"
    assert state_a.name.startswith("batch_")
    assert state_a != state_b
    assert Path(res_a_again["state_file"]) == state_a
    assert state_a.is_file() and state_b.is_file()
    assert not (project / ".subwork" / "batch_report.json").exists()


def test_batch_default_resume_falls_back_to_legacy_report(tmp_path, monkeypatch):
    project = tmp_path / "proj"
    project.mkdir()
    monkeypatch.chdir(project)
    legacy = project / ".subwork" / "batch_report.json"
    legacy.parent.mkdir(parents=True, exist_ok=True)
    legacy.write_text(
        json.dumps(
            {
                "summary": {"total": 1, "ready": 1, "needs_review": 0, "draft": 0, "blocked": 0, "skipped": 0},
                "jobs": [{"id": "000:ep1.mp4", "video": "ep1.mp4", "status": "ready"}],
            }
        ),
        encoding="utf-8",
    )
    called = {"plan": 0}

    def _fake_plan(**_kw):
        called["plan"] += 1
        return {"provider": "qwen3-asr", "display_mode": "original_only"}

    monkeypatch.setattr(plan_cmd, "_impl_plan", _fake_plan)

    res = batch_cmd._impl_batch(videos=["ep1.mp4"], action="none", resume=True)
    assert res["ok"] is True
    assert called["plan"] == 0
    assert res["jobs"][0]["resumed"] is True
    assert Path(res["state_file"]).parent == project / ".subwork" / "batches"
    assert Path(res["state_file"]).is_file()


def test_batch_run_lock_rejects_concurrent_same_state(tmp_path, monkeypatch):
    from filelock import FileLock

    project = tmp_path / "proj"
    project.mkdir()
    monkeypatch.chdir(project)
    state_path = project / "shared.json"
    lock = FileLock(str(state_path.with_name(f".{state_path.name}.run.lock")))
    with lock, pytest.raises(SubhueError) as exc:
        batch_cmd._impl_batch(videos=["ep1.mp4"], check_only=True, state=str(state_path))
    assert exc.value.error_code == "BATCH_BUSY"
    assert exc.value.exit_code == EXIT_USAGE
