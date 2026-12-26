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
    assert {"source-han-sans-cn", "source-han-sans-jp", "poppins"}.issubset(ids)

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
