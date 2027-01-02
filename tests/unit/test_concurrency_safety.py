from __future__ import annotations

import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from subhue.cli import workspace_cmd
from subhue.core import font_manager, jobs
from subhue.core.cache import append_json_list_locked, merge_json_locked
from subhue.core.workspace import Workspace, read_json, write_json_atomic, write_text_atomic
from subhue.media import vocal_sep
from subhue.schema.response import SubhueError


def test_workspace_create_concurrent_is_safe(tmp_path: Path) -> None:
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"fake-video-content-for-concurrency")

    def _create(_: int) -> Path:
        return Workspace.create(tmp_path, video).run_dir

    with ThreadPoolExecutor(max_workers=6) as pool:
        dirs = list(pool.map(_create, range(6)))

    assert len({d.resolve() for d in dirs}) == 1
    manifest = read_json(dirs[0] / "manifest.json")
    assert manifest["video"]["name"] == "clip.mp4"


def test_write_text_atomic_exclusive_allows_only_one_winner(tmp_path: Path) -> None:
    target = tmp_path / "out.ass"
    barrier = threading.Barrier(4)
    wins: list[int] = []
    conflicts: list[int] = []
    guard = threading.Lock()

    def _worker(idx: int) -> None:
        barrier.wait()
        try:
            write_text_atomic(target, f"winner-{idx}", encoding="utf-8-sig", overwrite=False)
            with guard:
                wins.append(idx)
        except FileExistsError:
            with guard:
                conflicts.append(idx)

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(_worker, range(4)))

    assert len(wins) == 1
    assert len(conflicts) == 3
    assert target.read_text(encoding="utf-8-sig") == f"winner-{wins[0]}"


def test_locked_json_helpers_preserve_all_concurrent_writes(tmp_path: Path) -> None:
    dict_path = tmp_path / "refine_cache.json"
    list_path = tmp_path / "remote_files.json"

    with ThreadPoolExecutor(max_workers=8) as pool:
        dict_futs = [pool.submit(merge_json_locked, dict_path, {f"k{i}": i}) for i in range(16)]
        list_futs = [pool.submit(append_json_list_locked, list_path, {"idx": i}) for i in range(16)]
        for df in dict_futs:
            df.result()
        for lf in list_futs:
            lf.result()

    assert read_json(dict_path) == {f"k{i}": i for i in range(16)}
    entries = read_json(list_path)
    assert sorted(item["idx"] for item in entries) == list(range(16))


def test_cleanup_and_gc_respect_workspace_file_lock(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    video = tmp_path / "demo.mp4"
    video.write_bytes(b"video-data")
    ws = Workspace.create(tmp_path, video)
    scratch = ws.run_dir / "burn_stage" / "abc"
    scratch.mkdir(parents=True)
    (scratch / "sub.ass").write_text("dummy", encoding="utf-8")

    monkeypatch.chdir(tmp_path)
    with ws.lock():
        with pytest.raises(SubhueError) as exc_info:
            workspace_cmd._impl_cleanup(str(video), None, level="scratch", dry_run=False)
        assert exc_info.value.error_code == "WORKSPACE_BUSY"

        gc_res = workspace_cmd._impl_gc(dry_run=False)
        assert str(ws.run_dir) in gc_res["skipped_active"]
        assert scratch.exists()

    cleanup_res = workspace_cmd._impl_cleanup(str(video), None, level="scratch", dry_run=False)
    assert cleanup_res["ok"] is True
    assert not scratch.exists()


def test_jobs_locked_updates_preserve_terminal_status(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    job_id = "job_test1234"
    jpath = jobs.job_path(tmp_path, job_id)
    write_json_atomic(
        jpath,
        {
            "job_id": job_id,
            "pid": 12345,
            "status": "running",
            "exit_code": None,
        },
    )
    monkeypatch.setenv("SUBHUE_JOB_ID", job_id)
    monkeypatch.setenv("SUBHUE_PROJECT_ROOT", str(tmp_path))

    jobs.update_job_progress_from_env({"phase": "transcribe", "percent": 50})
    jobs.finish_job_from_env(0, {"ok": True})
    jobs.update_job_progress_from_env({"phase": "late_update", "percent": 99})

    saved = read_json(jpath)
    assert saved["status"] == "succeeded"
    assert saved["exit_code"] == 0
    assert saved["last_phase"] == "transcribe"


def test_vocal_sep_serializes_and_reuses_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ws_dir = tmp_path / "run"
    ws_dir.mkdir()
    media = tmp_path / "song.wav"
    media.write_bytes(b"RIFF" + b"0" * 64)

    calls = 0
    call_guard = threading.Lock()
    seen_inputs: list[Path] = []

    def fake_extract(_media, out_wav: Path, _cfg, **_kw):
        out_wav.parent.mkdir(parents=True, exist_ok=True)
        out_wav.write_bytes(b"stereo-input")
        with call_guard:
            seen_inputs.append(out_wav)
        return out_wav

    def fake_worker(_extra, _task, payload, _cfg, **_kw):
        nonlocal calls
        time.sleep(0.05)
        with call_guard:
            calls += 1
        out_path = Path(payload["output_path"])
        out_path.write_bytes(b"vocals-output")
        return {"engine": "demucs"}

    monkeypatch.setattr(vocal_sep, "extract_stereo_source", fake_extract)
    monkeypatch.setattr(vocal_sep, "run_worker", fake_worker)

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(lambda _: vocal_sep.separate_vocals(ws_dir, media, {}), range(2)))

    assert calls == 1
    assert sorted(r["cached"] for r in results) == [False, True]
    assert seen_inputs and seen_inputs[0].parent.name.startswith(".sep_in_")
    assert not seen_inputs[0].exists()
    assert (ws_dir / "stems" / "vocals_stereo.wav").read_bytes() == b"vocals-output"
    assert json.loads((ws_dir / "stems" / "vocals_stereo.meta.json").read_text(encoding="utf-8"))["engine"] == "demucs"


def test_pull_fonts_concurrent_preserves_manifest_entries(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    catalog = {
        "schema_version": 1,
        "packs": {"test": "test pack"},
        "fonts": [
            {
                "id": f"font-{i}",
                "display_name": f"Font {i}",
                "license": "OFL-1.1",
                "source_mode": "direct",
                "packs": ["test"],
                "family_names": [f"Font{i}"],
                "files": [{"filename": f"font-{i}.ttf", "url": f"https://example.com/font-{i}.ttf", "size_mb": 0.1}],
            }
            for i in range(4)
        ],
    }

    def fake_fetch(entry, dest_dir: Path, **_kw):
        dest_dir.mkdir(parents=True, exist_ok=True)
        fp = dest_dir / f"{entry['id']}.ttf"
        time.sleep(0.03)
        fp.write_bytes(b"FONT")
        return {
            "files": [fp],
            "meta": [{"filename": fp.name, "path": str(fp), "sha256": "abc", "url": "https://example.com"}],
            "bytes": 4,
            "version": "1.0",
        }

    monkeypatch.setattr(font_manager, "_fetch_entry_into_dir", fake_fetch)
    cfg = {"fonts": {"dir": str(tmp_path / "managed_fonts")}, "defaults": {"fonts_dir": str(tmp_path / "proj_fonts")}}

    with ThreadPoolExecutor(max_workers=4) as pool:
        futs = [
            pool.submit(font_manager.pull_fonts, [f"font-{i}"], None, cfg, tmp_path, dest="global", catalog=catalog)
            for i in range(4)
        ]
        for f in futs:
            assert f.result()["ok"] is True

    manifest = font_manager.read_font_manifest(tmp_path / "managed_fonts")
    assert set(manifest["fonts"].keys()) == {f"font-{i}" for i in range(4)}
