from __future__ import annotations

import json
import zipfile
from pathlib import Path

import pytest
from conftest import make_ir, make_segment
from typer.testing import CliRunner

from subhue.cli.main import app
from subhue.core import font_manager as fm
from subhue.core.config import load_config
from subhue.export.fonts import font_search_dirs
from subhue.postprocess.linter import lint_ir
from subhue.schema.response import SubhueError

runner = CliRunner()


def test_catalog_integrity_and_no_personal_url_params():
    cat = fm.load_catalog()
    fonts = cat["fonts"]
    assert len(fonts) >= 40
    ids = [f["id"] for f in fonts]
    assert len(ids) == len(set(ids)), "duplicate font ids in catalog"
    known_packs = set(cat["packs"].keys())
    for entry in fonts:
        assert entry.get("license"), f"{entry['id']} missing license"
        assert entry.get("family_names"), f"{entry['id']} missing family_names"
        assert entry["source_mode"] in {"direct", "manual"}
        for p in entry.get("packs") or []:
            assert p in known_packs, f"{entry['id']} references unknown pack {p}"
        hp = entry.get("homepage_url") or ""
        assert "authuser=" not in hp, f"{entry['id']} homepage contains authuser param"
        if entry["source_mode"] == "direct":
            assert entry.get("files"), f"{entry['id']} direct font missing files"
            for spec in entry["files"]:
                assert spec["url"].startswith("https://")
                assert "authuser=" not in spec["url"]
        else:
            assert not entry.get("files"), f"{entry['id']} manual font should not have direct files"


def test_lxgw_neo_xihei_license_corrected():
    cat = fm.load_catalog()
    items = [f for f in cat["fonts"] if f["id"] == "lxgw-neo-xihei"]
    assert len(items) == 1
    assert "IPA" in items[0]["license"]


def test_font_search_dirs_includes_managed_dir(tmp_path, monkeypatch):
    managed = tmp_path / "managed_fonts"
    managed.mkdir()
    monkeypatch.setenv("SUBHUE_FONTS_DIR", str(managed))
    cfg = load_config(tmp_path)
    dirs = font_search_dirs(cfg, tmp_path)
    assert managed in dirs


def test_cli_fonts_list_status_and_dry_run(tmp_path, monkeypatch):
    managed = tmp_path / "managed_fonts"
    monkeypatch.setenv("SUBHUE_FONTS_DIR", str(managed))
    monkeypatch.chdir(tmp_path)

    res_list = runner.invoke(app, ["fonts", "list", "--pack", "starter"])
    assert res_list.exit_code == 0, res_list.output
    data = json.loads(res_list.stdout)
    assert data["ok"] is True
    assert data["count"] >= 3
    ids = {item["id"] for item in data["fonts"]}
    assert {
        "source-han-sans-cn",
        "source-han-sans-jp",
        "poppins",
        "wenyuan-rounded",
        "m-plus-rounded-1c",
        "nunito",
        "smiley-sans",
    }.issubset(ids)
    nunito = next(item for item in data["fonts"] if item["id"] == "nunito")
    assert nunito["variable"] is False
    from subhue.core.font_manager import load_catalog

    nunito_raw = next(f for f in load_catalog()["fonts"] if f["id"] == "nunito")
    assert len(nunito_raw["files"]) == 3

    res_human = runner.invoke(app, ["fonts", "list", "--pack", "starter", "-H"])
    assert res_human.exit_code == 0
    assert "Catalog fonts:" in res_human.stdout

    res_dry = runner.invoke(app, ["fonts", "pull", "--pack", "starter", "--dry-run"])
    assert res_dry.exit_code == 0, res_dry.output
    dry = json.loads(res_dry.stdout)
    assert dry["dry_run"] is True
    assert dry["estimated_mb"] > 0
    assert dry["system_install_available"] is True

    res_status = runner.invoke(app, ["fonts", "status"])
    assert res_status.exit_code == 0
    status = json.loads(res_status.stdout)
    assert status["ok"] is True
    assert status["counts"]["total"] >= 40


def test_pull_direct_and_manual_and_system_install_remove(tmp_path, monkeypatch):
    managed = tmp_path / "managed_fonts"
    sys_dir = tmp_path / "sys_fonts"
    monkeypatch.setenv("SUBHUE_FONTS_DIR", str(managed))

    # Avoid mutating real HKCU / invoking fc-cache in tests.
    registered: dict[str, str] = {}
    monkeypatch.setattr(fm, "_register_windows_font", lambda label, path: registered.__setitem__(label, str(path)))
    monkeypatch.setattr(fm, "_unregister_windows_font", lambda label: registered.pop(label, None) is not None)
    monkeypatch.setattr(fm, "_notify_windows_font_change", lambda: None)
    monkeypatch.setattr(fm, "_refresh_linux_font_cache", lambda: False)
    monkeypatch.setattr(fm, "system_user_font_dir", lambda: sys_dir)

    fake_font_bytes = b"\x00\x01\x00\x00fake-ttf-content"

    def fake_download(url: str, target: Path, *, timeout: float = 120.0) -> int:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(fake_font_bytes)
        return len(fake_font_bytes)

    monkeypatch.setattr(fm, "_download_file", fake_download)

    catalog = {
        "schema_version": 1,
        "packs": {"test": {"label": "Test", "description": "Test pack"}},
        "fonts": [
            {
                "id": "demo-direct",
                "display_name": "Demo Direct",
                "lang": "en",
                "category": "sans",
                "license": "SIL OFL 1.1",
                "family_names": ["Demo Direct"],
                "packs": ["test"],
                "source_mode": "direct",
                "files": [
                    {
                        "filename": "DemoDirect-Regular.ttf",
                        "url": "https://example.com/DemoDirect-Regular.ttf",
                        "size_mb": 0.1,
                    }
                ],
            },
            {
                "id": "demo-manual",
                "display_name": "Demo Manual",
                "lang": "zh",
                "category": "sans",
                "license": "免费商用",
                "family_names": ["Demo Manual"],
                "packs": ["test"],
                "source_mode": "manual",
                "homepage_url": "https://example.com/manual",
                "files": [],
            },
        ],
    }

    cfg = load_config(tmp_path)
    out = fm.pull_fonts(None, "test", cfg, tmp_path, dest="global", install_system=True, catalog=catalog)
    assert out["ok"] is True
    assert len(out["installed"]) == 1
    assert out["installed"][0]["installed_to_system"] is True
    assert len(out["manual_only"]) == 1
    assert (managed / "demo-direct" / "DemoDirect-Regular.ttf").is_file()
    assert (sys_dir / "DemoDirect-Regular.ttf").is_file()

    # Conflict guard: existing different file owned by user must NOT be overwritten.
    sys_other = sys_dir / "UserOwned.ttf"
    sys_other.write_bytes(b"user-owned")
    src_same_name = tmp_path / "UserOwned.ttf"
    src_same_name.write_bytes(b"subhue-different")
    conflict_res = fm.install_font_files_to_system([src_same_name], existing_system_files=[], sys_dir=sys_dir)
    assert len(conflict_res["skipped_conflicts"]) == 1
    assert sys_other.read_bytes() == b"user-owned"

    # Remove cleans up managed dir and system copy.
    rem = fm.remove_managed_fonts(["demo-direct"], cfg)
    assert rem["ok"] is True
    assert not (managed / "demo-direct").exists()
    assert not (sys_dir / "DemoDirect-Regular.ttf").exists()


def test_extract_zip_safe_rejects_zip_slip(tmp_path):
    zip_path = tmp_path / "bad.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr("../escape.ttf", b"nope")
    with pytest.raises(SubhueError) as exc_info:
        fm._extract_zip_safe(zip_path, tmp_path / "out")
    assert exc_info.value.error_code == "FONT_ARCHIVE_UNSAFE"


def test_linter_missing_font_includes_catalog_hint():
    ir = make_ir([make_segment("s0", 0, 1500, "Hello world", kind="speech")])
    res = lint_ir(ir, font_check={"ok": False, "missing_fonts": ["Source Han Sans CN"], "missing_glyphs": []})
    issues = [i for i in res["issues"] if i["code"] == "MISSING_FONT"]
    assert len(issues) == 1
    assert "subhue fonts pull source-han-sans-cn" in issues[0]["hint"]


def test_pull_force_updates_and_replaces_stale_files(tmp_path, monkeypatch):
    managed = tmp_path / "managed_fonts"
    sys_dir = tmp_path / "sys_fonts"
    monkeypatch.setenv("SUBHUE_FONTS_DIR", str(managed))
    monkeypatch.setattr(fm, "_register_windows_font", lambda label, path: None)
    monkeypatch.setattr(fm, "_unregister_windows_font", lambda label: True)
    monkeypatch.setattr(fm, "_notify_windows_font_change", lambda: None)
    monkeypatch.setattr(fm, "_refresh_linux_font_cache", lambda: False)
    monkeypatch.setattr(fm, "system_user_font_dir", lambda: sys_dir)

    version_state: dict[str, str] = {"ver": "v1.0", "name": "Demo-1.0.ttf"}
    version_bytes = {"data": b"v1"}

    def fake_resolve(spec):
        return (
            [
                {
                    "filename": version_state["name"],
                    "url": f"https://example.com/{version_state['name']}",
                    "size_mb": 0.1,
                }
            ],
            version_state["ver"],
        )

    def fake_download(url: str, target: Path, *, timeout: float = 120.0) -> int:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(version_bytes["data"])
        return len(version_bytes["data"])

    monkeypatch.setattr(fm, "_resolve_github_latest_release", fake_resolve)
    monkeypatch.setattr(fm, "_download_file", fake_download)

    catalog = {
        "schema_version": 1,
        "packs": {"test": {"label": "Test", "description": "Test pack"}},
        "fonts": [
            {
                "id": "demo-gh",
                "display_name": "Demo GH",
                "lang": "zh",
                "category": "rounded",
                "license": "SIL OFL 1.1",
                "family_names": ["Demo GH"],
                "packs": ["test"],
                "source_mode": "direct",
                "github_release": {"repo": "example/demo-gh", "asset_pattern": "Demo-*.ttf"},
                "files": [{"filename": "Demo-1.0.ttf", "url": "https://example.com/Demo-1.0.ttf", "size_mb": 0.1}],
            }
        ],
    }

    cfg = load_config(tmp_path)
    out1 = fm.pull_fonts(["demo-gh"], None, cfg, tmp_path, install_system=True, catalog=catalog)
    assert out1["installed"][0]["version"] == "v1.0"
    assert (managed / "demo-gh" / "Demo-1.0.ttf").is_file()
    assert (sys_dir / "Demo-1.0.ttf").is_file()

    # Without --force, existing entry is skipped even if upstream has v2.0.
    version_state.update({"ver": "v2.0", "name": "Demo-2.0.ttf"})
    version_bytes["data"] = b"v2"
    out2 = fm.pull_fonts(["demo-gh"], None, cfg, tmp_path, catalog=catalog)
    assert len(out2["skipped"]) == 1
    assert len(out2["installed"]) == 0

    # With --force, downloads v2.0, cleans stale v1.0 managed & system copies.
    out3 = fm.pull_fonts(["demo-gh"], None, cfg, tmp_path, force=True, catalog=catalog)
    assert len(out3["installed"]) == 1
    assert out3["installed"][0]["version"] == "v2.0"
    assert out3["installed"][0]["replaced"] is True
    assert out3["installed"][0]["installed_to_system"] is True
    assert (managed / "demo-gh" / "Demo-2.0.ttf").is_file()
    assert not (managed / "demo-gh" / "Demo-1.0.ttf").exists()
    assert (sys_dir / "Demo-2.0.ttf").is_file()
    assert not (sys_dir / "Demo-1.0.ttf").exists()


def test_resolve_github_latest_release_api_and_redirect_fallback(monkeypatch):
    class FakeResp:
        def __init__(self, status_code: int, payload=None, headers=None):
            self.status_code = status_code
            self._payload = payload or {}
            self.headers = headers or {}

        def json(self):
            return self._payload

    # API 200 path with sha256 digest.
    digest_hex = "a" * 64
    monkeypatch.setattr(
        fm.httpx,
        "get",
        lambda *a, **kw: FakeResp(
            200,
            {
                "tag_name": "v2.2",
                "assets": [
                    {
                        "name": "jf-openhuninn-2.2.ttf",
                        "browser_download_url": "https://github.com/justfont/open-huninn-font/releases/download/v2.2/jf-openhuninn-2.2.ttf",
                        "size": 5 * 1024 * 1024,
                        "digest": f"sha256:{digest_hex}",
                    }
                ],
            },
        ),
    )
    resolved = fm._resolve_github_latest_release(
        {"repo": "justfont/open-huninn-font", "asset_pattern": "jf-openhuninn-*.ttf"}
    )
    assert resolved is not None
    files, tag = resolved
    assert tag == "v2.2"
    assert files[0]["filename"] == "jf-openhuninn-2.2.ttf"
    assert files[0]["sha256"] == digest_hex

    # API 403 -> HEAD redirect fallback path.
    monkeypatch.setattr(fm.httpx, "get", lambda *a, **kw: FakeResp(403))
    monkeypatch.setattr(
        fm.httpx,
        "head",
        lambda *a, **kw: FakeResp(
            302, headers={"location": "https://github.com/justfont/open-huninn-font/releases/tag/v2.3"}
        ),
    )
    resolved2 = fm._resolve_github_latest_release(
        {
            "repo": "justfont/open-huninn-font",
            "asset_pattern": "jf-openhuninn-*.ttf",
            "asset_template": "jf-openhuninn-{tag_no_v}.ttf",
        }
    )
    assert resolved2 is not None
    files2, tag2 = resolved2
    assert tag2 == "v2.3"
    assert files2[0]["filename"] == "jf-openhuninn-2.3.ttf"
    assert files2[0]["url"].endswith("/releases/download/v2.3/jf-openhuninn-2.3.ttf")


def test_catalog_github_release_entries_present():
    cat = fm.load_catalog()
    by_id = {f["id"]: f for f in cat["fonts"]}
    assert by_id["open-huninn"]["github_release"]["repo"] == "justfont/open-huninn-font"
    assert by_id["smiley-sans"]["github_release"]["repo"] == "atelier-anchor/smiley-sans"
    assert by_id["resource-han-rounded"]["github_release"]["repo"] == "CyanoHao/Resource-Han-Rounded"
    assert by_id["wenyuan-rounded"]["github_release"]["repo"] == "takushun-wu/WenYuanFonts"
    assert "文渊圆体" in by_id["wenyuan-rounded"]["display_name"]
    assert "glow-sans-rounded" not in by_id
    for fid in ("resource-han-rounded", "wenyuan-rounded", "maruko-round", "genjyuu-gothic", "rounded-mgenplus"):
        assert by_id[fid]["source_mode"] == "direct", f"{fid} should be direct"


def test_extract_7z_safe_extracts_matching_and_rejects_traversal(tmp_path):
    import py7zr

    good_7z = tmp_path / "good.7z"
    src_dir = tmp_path / "src"
    src_dir.mkdir()
    (src_dir / "Demo-Regular.ttf").write_bytes(b"reg-ttf")
    (src_dir / "Demo-Thin.ttf").write_bytes(b"thin-ttf")
    (src_dir / "OFL.txt").write_text("SIL OFL 1.1", encoding="utf-8")
    with py7zr.SevenZipFile(good_7z, "w") as zf:
        zf.write(src_dir / "Demo-Regular.ttf", arcname="sub/Demo-Regular.ttf")
        zf.write(src_dir / "Demo-Thin.ttf", arcname="sub/Demo-Thin.ttf")
        zf.write(src_dir / "OFL.txt", arcname="sub/OFL.txt")

    out_dir = tmp_path / "out"
    extracted = fm._extract_7z_safe(good_7z, out_dir, include_patterns=["*Regular*.ttf"])
    names = {p.name for p in extracted}
    assert "Demo-Regular.ttf" in names
    assert "OFL.txt" in names
    assert "Demo-Thin.ttf" not in names

    bad_7z = tmp_path / "bad.7z"
    with py7zr.SevenZipFile(bad_7z, "w") as zf:
        zf.write(src_dir / "Demo-Regular.ttf", arcname="../escape.ttf")
    with pytest.raises(SubhueError) as exc_info:
        fm._extract_7z_safe(bad_7z, tmp_path / "out_bad")
    assert exc_info.value.error_code == "FONT_ARCHIVE_UNSAFE"


def test_human_font_progress_tty_and_non_tty():
    import io

    from subhue.cli.fonts_cmd import _HumanFontProgress

    class Utf8Buf(io.StringIO):
        encoding = "utf-8"

    tty_buf = Utf8Buf()
    rep = _HumanFontProgress(stream=tty_buf, is_tty=True, bar_width=10)
    rep({"event": "font_start", "font_id": "poppins", "index": 1, "total_fonts": 1})
    rep({"event": "file_start", "font_id": "poppins", "filename": "Poppins-Regular.ttf", "total_bytes": 1000})
    rep(
        {
            "event": "file_progress",
            "font_id": "poppins",
            "filename": "Poppins-Regular.ttf",
            "downloaded_bytes": 500,
            "total_bytes": 1000,
        }
    )
    rep(
        {
            "event": "file_done",
            "font_id": "poppins",
            "filename": "Poppins-Regular.ttf",
            "downloaded_bytes": 1000,
            "total_bytes": 1000,
        }
    )
    out_tty = tty_buf.getvalue()
    assert "[1/1] poppins" in out_tty
    assert "\r" in out_tty
    assert "100%" in out_tty
    assert "█" * 10 in out_tty
    assert out_tty.endswith("\n")

    # Unknown total size still prints bytes without crashing.
    unknown_buf = Utf8Buf()
    rep_unk = _HumanFontProgress(stream=unknown_buf, is_tty=True, bar_width=10)
    rep_unk({"event": "file_start", "font_id": "x", "filename": "x.ttf", "total_bytes": 0})
    rep_unk({"event": "file_done", "font_id": "x", "filename": "x.ttf", "downloaded_bytes": 2048, "total_bytes": 0})
    assert "2.0 KB" in unknown_buf.getvalue()

    # Non-TTY emits clean newline logs without carriage returns.
    pipe_buf = Utf8Buf()
    rep_pipe = _HumanFontProgress(stream=pipe_buf, is_tty=False)
    rep_pipe({"event": "font_start", "font_id": "poppins", "index": 1, "total_fonts": 1})
    rep_pipe({"event": "file_start", "font_id": "poppins", "filename": "Poppins-Regular.ttf", "total_bytes": 1000})
    rep_pipe(
        {
            "event": "file_progress",
            "font_id": "poppins",
            "filename": "Poppins-Regular.ttf",
            "downloaded_bytes": 500,
            "total_bytes": 1000,
        }
    )
    rep_pipe(
        {
            "event": "file_done",
            "font_id": "poppins",
            "filename": "Poppins-Regular.ttf",
            "downloaded_bytes": 1000,
            "total_bytes": 1000,
        }
    )
    out_pipe = pipe_buf.getvalue()
    assert "\r" not in out_pipe
    assert "downloading Poppins-Regular.ttf" in out_pipe
    assert "50%" in out_pipe
    assert "done Poppins-Regular.ttf" in out_pipe


def test_pull_fonts_emits_progress_events(tmp_path, monkeypatch):
    managed = tmp_path / "managed_fonts"
    monkeypatch.setenv("SUBHUE_FONTS_DIR", str(managed))

    def fake_download(url: str, target: Path, *, timeout: float = 120.0, on_bytes=None) -> int:
        target.parent.mkdir(parents=True, exist_ok=True)
        if on_bytes is not None:
            on_bytes(0, 10)
            on_bytes(10, 10)
        target.write_bytes(b"0123456789")
        return 10

    monkeypatch.setattr(fm, "_download_file", fake_download)
    catalog = {
        "schema_version": 1,
        "packs": {"p": {"label": "P", "description": "P"}},
        "fonts": [
            {
                "id": "demo",
                "display_name": "Demo",
                "lang": "en",
                "category": "sans",
                "license": "SIL OFL 1.1",
                "family_names": ["Demo"],
                "packs": ["p"],
                "source_mode": "direct",
                "files": [{"filename": "Demo.ttf", "url": "https://example.com/Demo.ttf", "size_mb": 0.01}],
            }
        ],
    }
    events: list[dict[str, object]] = []
    cfg = load_config(tmp_path)
    out = fm.pull_fonts(["demo"], None, cfg, tmp_path, catalog=catalog, on_progress=events.append)
    assert out["ok"] is True
    kinds = [e["event"] for e in events]
    assert "font_start" in kinds
    assert "file_start" in kinds
    assert "file_progress" in kinds
    assert "file_done" in kinds


def test_job_font_progress_updates_job_json_and_human_status(tmp_path, monkeypatch):
    from subhue.cli.fonts_cmd import _JobFontProgress
    from subhue.cli.output import format_payload
    from subhue.core.jobs import job_path
    from subhue.core.workspace import read_json, write_json_atomic

    job_id = "job_fonttest"
    monkeypatch.setenv("SUBHUE_JOB_ID", job_id)
    monkeypatch.setenv("SUBHUE_PROJECT_ROOT", str(tmp_path))
    jpath = job_path(tmp_path, job_id)
    write_json_atomic(
        jpath,
        {
            "job_id": job_id,
            "pid": 123,
            "status": "running",
            "description": "fonts pull starter",
        },
    )

    rep = _JobFontProgress(min_interval_s=0.0)
    rep({"event": "font_start", "font_id": "source-han-sans-cn", "index": 1, "total_fonts": 3})
    rep(
        {
            "event": "file_start",
            "font_id": "source-han-sans-cn",
            "filename": "SourceHanSansCN-Regular.otf",
            "total_bytes": 1000,
        }
    )
    rep(
        {
            "event": "file_progress",
            "font_id": "source-han-sans-cn",
            "filename": "SourceHanSansCN-Regular.otf",
            "downloaded_bytes": 500,
            "total_bytes": 1000,
        }
    )

    job = read_json(jpath)
    assert job["progress"]["font_id"] == "source-han-sans-cn"
    assert job["progress"]["filename"] == "SourceHanSansCN-Regular.otf"
    assert job["progress"]["percent"] == 50
    assert job["progress"]["phase"] == "downloading"

    human = format_payload({"ok": True, "job": job}, fmt="human")
    assert "[1/3] source-han-sans-cn downloading SourceHanSansCN-Regular.otf 50%" in human


def test_all_builtin_presets_reference_direct_catalog_fonts():
    cat = fm.load_catalog()
    direct_families = {
        str(name).lower()
        for entry in cat["fonts"]
        if entry.get("source_mode") == "direct"
        for name in (entry.get("family_names") or [])
    }
    styles_dir = Path(__file__).resolve().parents[2] / "skill" / "templates" / "styles"
    presets = sorted(styles_dir.glob("*.json"))
    assert len(presets) >= 11
    for preset_path in presets:
        data = json.loads(preset_path.read_text(encoding="utf-8"))
        for field in ("font", "translation_font", "accent_font"):
            val = data.get(field)
            if val:
                assert str(val).lower() in direct_families, f"{preset_path.name}.{field}={val!r} not in direct catalog"

    complete_ids = {f["id"] for f in fm.list_catalog_fonts(pack="complete", catalog=cat)}
    for sub_pack in ("starter", "rounded", "lyric", "variety"):
        sub_ids = {f["id"] for f in fm.list_catalog_fonts(pack=sub_pack, catalog=cat)}
        assert sub_ids.issubset(complete_ids), f"pack {sub_pack} not fully included in complete"
