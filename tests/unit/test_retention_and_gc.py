from __future__ import annotations

import json
import os
import time
from pathlib import Path

from conftest import make_ir, make_segment
from typer.testing import CliRunner

from subhue.cli.main import app
from subhue.cli.output import format_payload
from subhue.core.cache import (
    cache_dir,
    find_gemini_state_path,
    gemini_state_path,
    get_cached,
    media_chunks_dir,
    put_cached,
)
from subhue.core.config import retention_policy, runs_dir, workspace_root
from subhue.core.jobs import job_path
from subhue.core.workspace import Workspace, write_json_atomic
from subhue.providers.host_agent_schema import host_agent_dir, host_agent_meta_dir, plan_path

runner = CliRunner()


def _json(result) -> dict:
    assert result.exit_code == 0, result.output
    return json.loads(result.output)


def _seed_workspace(project: Path, name: str = "song.mp4", *, age_days: float = 0.0) -> Workspace:
    video = project / name
    video.write_bytes(f"VIDEO:{name}".encode())
    ws = Workspace.create(project, video)
    ir = make_ir(segments=[make_segment("seg_0001", 0, 2000, "hello", language="en")])
    ws.write_stage("01_raw", ir)
    ws.write_stage("06_translated", ir)
    (ws.run_dir / "patches").mkdir(parents=True, exist_ok=True)
    (ws.run_dir / "patches" / "rev_0001.json").write_text("{}", encoding="utf-8")

    # L0 scratch
    (ws.run_dir / "burn_stage").mkdir(parents=True, exist_ok=True)
    (ws.run_dir / "burn_stage" / "sub.ass").write_bytes(b"A" * 128)
    (ws.run_dir / "burn_stage_preview").mkdir(parents=True, exist_ok=True)
    (ws.run_dir / "burn_stage_preview" / "p.png").write_bytes(b"P" * 64)
    (ws.run_dir / "tmp.part").write_bytes(b"T" * 32)

    # L1 media slices (new + legacy + review_clips)
    mdir = media_chunks_dir(ws.run_dir)
    (mdir / "clip_000.mp4").write_bytes(b"M" * 4096)
    (ws.run_dir / "review_clips").mkdir(parents=True, exist_ok=True)
    (ws.run_dir / "review_clips" / "r0.mp4").write_bytes(b"R" * 1024)
    (ws.run_dir / "chunks" / "legacy_slice.wav").write_bytes(b"W" * 512)
    (ws.run_dir / "chunks" / "legacy_slice.wav.sig.json").write_text("{}", encoding="utf-8")

    # L2 reusable JSON cache + gemini state + host_agent draft
    put_cached(ws.run_dir, "k1", {"chunk_index": 0, "text": "cached"})
    write_json_atomic(gemini_state_path(ws.run_dir), {"completed_chunks": [0], "blocked_chunks": []})
    write_json_atomic(host_agent_meta_dir(ws.run_dir) / "plan.json", {"chunks": []})
    (host_agent_dir(ws.run_dir) / "chunk_000.mp4").write_bytes(b"H" * 1024)

    # L2 stems
    stems = ws.run_dir / "stems"
    stems.mkdir(parents=True, exist_ok=True)
    (stems / "vocals_stereo.wav").write_bytes(b"S" * 8192)

    if age_days > 0:
        old_ts = time.time() - age_days * 86400.0
        for p in ws.run_dir.rglob("*"):
            os.utime(p, (old_ts, old_ts))
    return ws


def test_workspace_root_config_isolates_runs(tmp_path, monkeypatch):
    project = tmp_path / "videos"
    project.mkdir()
    external_root = tmp_path / "cache_root"
    (project / "config.toml").write_text(
        f'[workspace]\nroot = "{external_root.as_posix()}"\n',
        encoding="utf-8",
    )
    monkeypatch.chdir(project)
    assert workspace_root(project) == external_root.resolve()
    assert runs_dir(project) == external_root.resolve() / "runs"

    ws = _seed_workspace(project, "demo.mp4")
    assert ws.run_dir.is_relative_to(external_root.resolve())
    assert not (project / ".subwork").exists()

    brief = _json(runner.invoke(app, ["resume-brief", "--json"]))
    assert brief["count"] == 1
    assert brief["workspaces"][0]["storage"]["stems_bytes"] == 8192


def test_legacy_chunk_cache_fallbacks(tmp_path):
    project = tmp_path / "proj"
    project.mkdir()
    video = project / "v.mp4"
    video.write_bytes(b"V")
    ws = Workspace.create(project, video)

    # Legacy cache index + file directly under chunks/
    legacy_dir = ws.run_dir / "chunks"
    legacy_dir.mkdir(parents=True, exist_ok=True)
    write_json_atomic(legacy_dir / "abc.json", {"ok": True, "source": "legacy"})
    write_json_atomic(legacy_dir / "index.json", {"legacy_key": {"file": "abc.json"}})
    assert get_cached(ws.run_dir, "legacy_key") == {"ok": True, "source": "legacy"}

    # Legacy gemini_state.json
    legacy_state = legacy_dir / "gemini_state.json"
    write_json_atomic(legacy_state, {"completed_chunks": [1]})
    assert find_gemini_state_path(ws.run_dir) == legacy_state

    # Legacy host_agent plan.json
    legacy_ha = legacy_dir / "host_agent"
    legacy_ha.mkdir(parents=True, exist_ok=True)
    write_json_atomic(legacy_ha / "plan.json", {"modality": "audio"})
    assert plan_path(ws.run_dir) == legacy_ha / "plan.json"


def test_tiered_cleanup_and_dry_run(tmp_path, monkeypatch):
    project = tmp_path / "proj"
    project.mkdir()
    monkeypatch.chdir(project)
    ws = _seed_workspace(project, "live.mp4")
    video = project / "live.mp4"

    # Dry-run scratch reports would_free_bytes and deletes nothing
    dry = _json(runner.invoke(app, ["cleanup", "--for", str(video), "--level", "scratch", "--dry-run", "--json"]))
    assert dry["dry_run"] is True
    assert dry["would_free_bytes"] == 128 + 64 + 32
    assert dry["freed_bytes"] == 0
    assert (ws.run_dir / "burn_stage").exists()
    assert "cleanup [scratch] (DRY-RUN)" in format_payload(dry, "human")

    # Actual scratch cleanup removes L0 only
    res_s = _json(runner.invoke(app, ["cleanup", "--for", str(video), "--level", "scratch", "--json"]))
    assert res_s["freed_bytes"] == 128 + 64 + 32
    assert not (ws.run_dir / "burn_stage").exists()
    assert not (ws.run_dir / "burn_stage_preview").exists()
    assert not (ws.run_dir / "tmp.part").exists()
    assert (media_chunks_dir(ws.run_dir) / "clip_000.mp4").is_file()
    assert (cache_dir(ws.run_dir) / "index.json").is_file()
    assert (ws.run_dir / "stems" / "vocals_stereo.wav").is_file()
    assert "realign_with_cached_vocal_stem" in res_s["preserved_capabilities"]

    # Media cleanup removes L1 (including legacy media slices) but preserves L2 JSON cache & stems & L3 IR
    res_m = _json(runner.invoke(app, ["cleanup", "--for", str(video), "--level", "media", "--json"]))
    assert res_m["freed_bytes"] > 0
    assert not (ws.run_dir / "chunks" / "media").exists()
    assert not (ws.run_dir / "review_clips").exists()
    assert not (ws.run_dir / "chunks" / "legacy_slice.wav").exists()
    assert (cache_dir(ws.run_dir) / "index.json").is_file()
    assert find_gemini_state_path(ws.run_dir) is not None
    assert (ws.run_dir / "stems" / "vocals_stereo.wav").is_file()
    assert ws.has_stage("01_raw")
    assert "resume_cached_asr_chunks" in res_m["preserved_capabilities"]

    # Stems cleanup removes stems/ while keeping IR + JSON caches
    res_st = _json(runner.invoke(app, ["cleanup", "--for", str(video), "--level", "stems", "--json"]))
    assert res_st["freed_bytes"] == 8192
    assert not (ws.run_dir / "stems").exists()
    assert "realign_with_cached_vocal_stem" not in res_st["preserved_capabilities"]
    assert "retranslate_and_restyle_without_asr" in res_st["preserved_capabilities"]

    # All cleanup refuses when a running job exists
    jp = job_path(project, "job_deadbeef")
    write_json_atomic(
        jp,
        {
            "job_id": "job_deadbeef",
            "pid": os.getpid(),
            "status": "running",
            "workspace": str(ws.run_dir),
        },
    )
    blocked = runner.invoke(app, ["cleanup", "--for", str(video), "--level", "all", "--json"])
    assert blocked.exit_code == 2
    assert json.loads(blocked.output)["error"]["code"] == "WORKSPACE_BUSY"
    jp.unlink()

    res_all = _json(runner.invoke(app, ["cleanup", "--for", str(video), "--level", "all", "--json"]))
    assert res_all["remaining_bytes"] == 0
    assert not ws.run_dir.exists()


def test_gc_ttl_lru_and_active_skip(tmp_path, monkeypatch):
    project = tmp_path / "proj"
    project.mkdir()
    monkeypatch.chdir(project)

    old_ws = _seed_workspace(project, "old.mp4", age_days=40)
    mid_ws = _seed_workspace(project, "mid.mp4", age_days=10)
    new_ws = _seed_workspace(project, "new.mp4", age_days=0.1)
    active_ws = _seed_workspace(project, "active.mp4", age_days=40)

    jp = job_path(project, "job_12345678")
    write_json_atomic(
        jp,
        {
            "job_id": "job_12345678",
            "pid": os.getpid(),
            "status": "running",
            "workspace": str(active_ws.run_dir),
        },
    )

    # Dry run first
    dry = _json(
        runner.invoke(
            app,
            ["gc", "--media-ttl-days", "7", "--stems-ttl-days", "30", "--dry-run", "--json"],
        )
    )
    assert dry["dry_run"] is True
    assert dry["runs_scanned"] == 4
    assert str(active_ws.run_dir) in dry["skipped_active"]
    assert dry["would_free_bytes"] > 0
    assert (old_ws.run_dir / "stems").exists()
    assert "gc (DRY-RUN)" in format_payload(dry, "human")

    # Apply TTL GC
    applied = _json(runner.invoke(app, ["gc", "--media-ttl-days", "7", "--stems-ttl-days", "30", "--json"]))
    assert applied["freed_bytes"] == dry["would_free_bytes"]
    # old_ws: L0 + L1 + L2 stems removed; L3 & chunks/meta preserved
    assert not (old_ws.run_dir / "stems").exists()
    assert not (old_ws.run_dir / "chunks" / "media").exists()
    assert old_ws.has_stage("01_raw")
    assert (cache_dir(old_ws.run_dir) / "index.json").is_file()
    # mid_ws: L0 + L1 removed; L2 stems kept (10d < 30d)
    assert not (mid_ws.run_dir / "chunks" / "media").exists()
    assert (mid_ws.run_dir / "stems" / "vocals_stereo.wav").is_file()
    # new_ws: L0 removed; L1 + L2 stems kept
    assert not (new_ws.run_dir / "burn_stage").exists()
    assert (new_ws.run_dir / "chunks" / "media" / "clip_000.mp4").is_file()
    assert (new_ws.run_dir / "stems" / "vocals_stereo.wav").is_file()
    # active_ws: completely untouched
    assert (active_ws.run_dir / "burn_stage").exists()
    assert (active_ws.run_dir / "stems" / "vocals_stereo.wav").is_file()

    # Budget LRU eviction (tiny cap forces eviction of media first, then stems, while keeping L3 + meta)
    lru = _json(runner.invoke(app, ["gc", "--max-cache-gb", "0.000005", "--json"]))
    assert "media_lru" in lru["by_tier"]
    assert not (new_ws.run_dir / "chunks" / "media").exists()
    assert new_ws.has_stage("06_translated")
    assert (cache_dir(new_ws.run_dir) / "index.json").is_file()
    jp.unlink()


def test_retention_policy_validation():
    policy = retention_policy(
        {"retention": {"auto_clean_scratch": False, "media_ttl_days": -2, "stems_ttl_days": "bad", "max_cache_gb": 5}}
    )
    assert policy == {
        "auto_clean_scratch": False,
        "media_ttl_days": 0.0,
        "stems_ttl_days": 30.0,
        "max_cache_gb": 5.0,
    }
