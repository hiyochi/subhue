from __future__ import annotations

import json
from pathlib import Path

import pytest
from conftest import make_ir

from subhue.core.workspace import (
    Workspace,
    file_fingerprint,
    safe_slug,
    write_json_atomic,
)
from subhue.schema.response import SubhueError


def _fake_video(path: Path, marker: bytes) -> Path:
    path.write_bytes(b"VIDEO" + marker * 100)
    return path


def test_safe_slug_and_fingerprint(tmp_path):
    assert safe_slug("我的 Song!! 01") == "song_01"
    a = _fake_video(tmp_path / "a.mp4", b"A")
    b = _fake_video(tmp_path / "b.mp4", b"B")
    assert file_fingerprint(a) != file_fingerprint(b)
    assert file_fingerprint(a) == file_fingerprint(a)


def test_two_videos_isolated(tmp_path):
    v1 = _fake_video(tmp_path / "song01.mp4", b"1")
    v2 = _fake_video(tmp_path / "song02.mp4", b"2")
    ws1 = Workspace.create(tmp_path, v1)
    ws2 = Workspace.create(tmp_path, v2)
    assert ws1.run_dir != ws2.run_dir
    assert ws1.run_dir.parent == tmp_path / ".subwork" / "runs"
    ws1.write_stage("01_raw", make_ir())
    assert ws1.has_stage("01_raw")
    assert not ws2.has_stage("01_raw")
    found = Workspace.find(tmp_path, video_path=v1)
    assert found.run_dir == ws1.run_dir
    # same content fingerprint reuses workspace unless run-name differs
    v1b = _fake_video(tmp_path / "copy.mp4", b"1")
    ws1b = Workspace.create(tmp_path, v1b)
    assert ws1b.run_dir == ws1.run_dir
    ws3 = Workspace.create(tmp_path, v1b, run_name="alt")
    assert ws3.run_dir != ws1.run_dir


def test_write_json_atomic_retries_windows_permission_error(tmp_path, monkeypatch):
    target = tmp_path / "manifest.json"
    calls = {"n": 0}
    real_replace = __import__("os").replace

    def flaky_replace(src, dst):
        calls["n"] += 1
        if calls["n"] <= 2:
            raise PermissionError("sharing violation")
        return real_replace(src, dst)

    monkeypatch.setattr("subhue.core.workspace.os.replace", flaky_replace)
    monkeypatch.setattr("subhue.core.workspace.time.sleep", lambda _s: None)
    write_json_atomic(target, {"ok": True})
    assert calls["n"] == 3
    assert json.loads(target.read_text(encoding="utf-8")) == {"ok": True}


def test_write_json_atomic_thread_safe(tmp_path):
    import threading

    target = tmp_path / "shared.json"
    errors: list[Exception] = []

    def writer(idx: int) -> None:
        try:
            for n in range(10):
                write_json_atomic(target, {"thread": idx, "n": n})
        except Exception as exc:
            errors.append(exc)

    threads = [threading.Thread(target=writer, args=(i,)) for i in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors
    assert isinstance(json.loads(target.read_text(encoding="utf-8")), dict)
    assert not list(tmp_path.glob("*.tmp*"))


def test_manifest_stale_propagation(tmp_path):
    video = _fake_video(tmp_path / "v.mp4", b"x")
    ws = Workspace.create(tmp_path, video)
    ir = make_ir()
    ws.write_stage("01_raw", ir)
    ws.write_stage("02_proposed", ir)
    ws.write_stage("03_resolved", ir)
    ws.refresh_stale()
    assert not ws.manifest["stages"]["03_resolved"]["stale"]
    # rewrite upstream 02_proposed -> 03_resolved stale
    ir2 = ir.model_copy(deep=True)
    ir2.revision = 5
    ws.write_stage("02_proposed", ir2)
    ws.refresh_stale()
    assert ws.manifest["stages"]["01_raw"]["stale"] is False
    assert ws.manifest["stages"]["02_proposed"]["stale"] is False
    assert ws.manifest["stages"]["03_resolved"]["stale"] is True
    with pytest.raises(SubhueError) as exc:
        ws.check_not_stale(["03_resolved"])
    assert exc.value.error_code == "STALE_SNAPSHOT"
    # regenerate 03 -> fresh
    ws.write_stage("03_resolved", ir2)
    ws.refresh_stale()
    assert ws.manifest["stages"]["03_resolved"]["stale"] is False


def test_patch_log_and_rollback(tmp_path):
    video = _fake_video(tmp_path / "v.mp4", b"x")
    ws = Workspace.create(tmp_path, video)
    ir0 = make_ir()
    ws.write_stage("06_translated", ir0)
    ir1 = ir0.model_copy(deep=True)
    ir1.revision = 1
    ir1.segments[0].translations["zh-CN"] = "一"
    ws.record_patch(
        1, {"mode": "translate_only", "base_revision": 0, "operations": []}, ir0, ir1, target_stage="06_translated"
    )
    ws.write_stage("06_translated", ir1)
    ir2 = ir1.model_copy(deep=True)
    ir2.revision = 2
    ir2.segments[0].translations["zh-CN"] = "二"
    ws.record_patch(
        2, {"mode": "translate_only", "base_revision": 1, "operations": []}, ir1, ir2, target_stage="06_translated"
    )
    ws.write_stage("06_translated", ir2)
    assert ws.list_patch_revs() == [1, 2]
    restored = ws.rollback("06_translated", 1)
    assert restored.revision == 1
    assert restored.segments[0].translations["zh-CN"] == "一"
    assert ws.list_patch_revs() == [1]
    ws.write_stage("06_translated", restored)
    base = ws.rollback("06_translated", 0)
    assert base.revision == 0
    assert base.segments[0].translations == {}
    assert ws.list_patch_revs() == []


def test_refresh_stale_detects_manual_file_edit(tmp_path):
    video = _fake_video(tmp_path / "v.mp4", b"y")
    ws = Workspace.create(tmp_path, video)
    ir = make_ir()
    ws.write_stage("01_raw", ir)
    ws.write_stage("02_proposed", ir)
    path = ws.stage_path("01_raw")
    data = json.loads(path.read_text(encoding="utf-8"))
    data["revision"] = 42
    write_json_atomic(path, data)
    ws.refresh_stale()
    assert ws.manifest["stages"]["01_raw"]["stale"] is True
    assert ws.manifest["stages"]["02_proposed"]["stale"] is True


def test_lock_is_reentrant(tmp_path):
    video = _fake_video(tmp_path / "v.mp4", b"z")
    ws = Workspace.create(tmp_path, video)
    with ws.lock():
        with ws.lock():
            pass
        ws.write_stage("01_raw", make_ir())
    assert ws.has_stage("01_raw")


def test_read_json_accepts_utf8_bom(tmp_path):
    from subhue.core.workspace import read_json

    bom_json = tmp_path / "fx.json"
    bom_json.write_bytes(b'\xef\xbb\xbf{"font": "Microsoft YaHei"}')
    assert read_json(bom_json) == {"font": "Microsoft YaHei"}


def test_read_json_retries_windows_permission_error(tmp_path, monkeypatch):
    from subhue.core.workspace import read_json

    target = tmp_path / "job.json"
    target.write_text('{"status": "succeeded"}', encoding="utf-8")
    calls = {"n": 0}
    orig_read_text = Path.read_text

    def flaky_read_text(self, *args, **kwargs):
        if self == target and calls["n"] < 2:
            calls["n"] += 1
            raise PermissionError("sharing violation")
        return orig_read_text(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", flaky_read_text)
    monkeypatch.setattr("subhue.core.workspace.time.sleep", lambda _s: None)
    assert read_json(target) == {"status": "succeeded"}
    assert calls["n"] == 2


def test_relink_source_media_checks_fingerprint(tmp_path, monkeypatch):
    from subhue.cli.workspace_cmd import _impl_relink

    proj = tmp_path / "proj"
    proj.mkdir()
    src = _fake_video(proj / "orig.mp4", b"M")
    moved = _fake_video(proj / "moved.mp4", b"M")
    other = _fake_video(proj / "other.mp4", b"Z")
    ws = Workspace.create(proj, src)
    monkeypatch.chdir(proj)

    res = _impl_relink(str(ws.run_dir), str(moved))
    assert res["ok"] is True
    assert res["fingerprint_matched"] is True
    assert Path(ws.load_manifest()["video"]["path"]) == moved.resolve()

    with pytest.raises(SubhueError) as exc:
        _impl_relink(str(ws.run_dir), str(other))
    assert exc.value.error_code == "FINGERPRINT_MISMATCH"

    forced = _impl_relink(str(ws.run_dir), str(other), force=True)
    assert forced["ok"] is True
    assert forced["forced"] is True
    assert Path(ws.load_manifest()["video"]["path"]) == other.resolve()


def test_workspace_fx_plan_isolation_and_autoload(tmp_path, monkeypatch):
    from subhue.cli import edit_cmd, fx_cmd, io_cmd, pipeline_stages, plan_cmd
    from subhue.cli.common import load_fx_plan_with_source, resolve_fx_plan_path
    from subhue.cli.workspace_cmd import _ws_brief
    from subhue.schema.fx_plan import FxPlan

    proj = tmp_path / "proj"
    proj.mkdir()
    v1 = _fake_video(proj / "video_a.mp4", b"A")
    v2 = _fake_video(proj / "video_b.mp4", b"B")
    ws1 = Workspace.create(proj, v1)
    ws2 = Workspace.create(proj, v2)
    ws1.write_stage("06_translated", make_ir())
    ws2.write_stage("06_translated", make_ir())
    monkeypatch.chdir(proj)

    # Default resolution falls back to FxPlan() before any workspace file exists.
    assert resolve_fx_plan_path(None, ws=ws1) == (None, "default")
    assert _ws_brief(ws1)["fx_plan"]["exists"] is False

    # suggest-fx writes to each video's own <run_dir>/fx_plan.json without polluting cwd.
    monkeypatch.setattr(
        fx_cmd,
        "_check_plan_fonts",
        lambda *_a, **_kw: {"resolved": {}, "missing_fonts": [], "missing_glyphs": []},
    )
    monkeypatch.setattr(fx_cmd, "font_search_dirs", lambda *_a, **_kw: [])
    res1 = fx_cmd._impl_suggest_fx(str(v1), None, sample_frames=False, title="Video A")
    res2 = fx_cmd._impl_suggest_fx(str(v2), None, sample_frames=False, title="Video B")

    assert res1["fx_plan_source"] == "workspace"
    assert res2["fx_plan_source"] == "workspace"
    assert Path(res1["output"]) == ws1.fx_plan_path
    assert Path(res2["output"]) == ws2.fx_plan_path
    assert ws1.fx_plan_path.is_file()
    assert ws2.fx_plan_path.is_file()
    assert not (proj / "fx_plan.json").exists()
    assert json.loads(ws1.fx_plan_path.read_text(encoding="utf-8"))["title_card"]["title"] == "Video A"
    assert json.loads(ws2.fx_plan_path.read_text(encoding="utf-8"))["title_card"]["title"] == "Video B"

    # Precedence: explicit > workspace > default.
    explicit = proj / "override.json"
    explicit.write_text(FxPlan(display_mode="translated_only").model_dump_json(), encoding="utf-8")
    _, ws_path, ws_src = load_fx_plan_with_source(None, ws=ws1)
    assert ws_src == "workspace"
    assert Path(ws_path) == ws1.fx_plan_path
    exp_plan, exp_path, exp_src = load_fx_plan_with_source(str(explicit), ws=ws1)
    assert exp_src == "explicit"
    assert exp_path == str(explicit)
    assert exp_plan.display_mode == "translated_only"

    # resume-brief exposes workspace fx_plan metadata.
    brief = _ws_brief(ws1)
    assert brief["fx_plan"]["exists"] is True
    assert Path(brief["fx_plan"]["path"]) == ws1.fx_plan_path

    # fx_plan.json lives in L3 state, never scratch or disposable media caches.
    assert ws1.fx_plan_path not in ws1.scratch_targets()
    assert ws1.fx_plan_path not in ws1.media_cache_targets()
    assert ws1.storage_breakdown()["state_bytes"] >= ws1.fx_plan_path.stat().st_size

    # Downstream commands auto-load workspace fx_plan.json when --fx-plan is omitted.
    fmt_res = pipeline_stages.impl_format_layout(str(v1), None)
    assert fmt_res["fx_plan_source"] == "workspace"
    assert Path(fmt_res["fx_plan"]) == ws1.fx_plan_path
    assert fmt_res["limit_source"] == "fx_plan"

    # Drift in workspace fx_plan.json is surfaced by lint and verify without passing --fx-plan.
    drifted = json.loads(ws1.fx_plan_path.read_text(encoding="utf-8"))
    drifted["orig_style"]["margin_v"] = 210
    ws1.fx_plan_path.write_text(json.dumps(drifted), encoding="utf-8")

    lint_res = edit_cmd._impl_lint(str(v1), None)
    assert lint_res["fx_plan_source"] == "workspace"
    assert any(i["code"] == "FX_BASELINE_DRIFT" for i in lint_res["issues"])

    ver_res = plan_cmd._impl_verify(str(v1), None)
    assert ver_res["fx_plan_source"] == "workspace"
    assert any(i["code"] == "FX_BASELINE_DRIFT" for i in ver_res["review_items"])

    exp_res = io_cmd._impl_export(str(v1), None, format="json")
    assert exp_res["fx_plan_source"] == "workspace"
    assert Path(exp_res["fx_plan"]) == ws1.fx_plan_path
