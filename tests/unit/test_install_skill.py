from __future__ import annotations

from pathlib import Path

from subhue.cli import env_cmd


def test_detect_skill_targets_read_only(tmp_path: Path, monkeypatch):
    fake_home = tmp_path / "home"
    fake_proj = tmp_path / "proj"
    (fake_home / ".claude" / "skills").mkdir(parents=True)
    (fake_home / ".gemini" / "config").mkdir(parents=True)
    (fake_proj / ".agents" / "skills" / "subhue").mkdir(parents=True)
    (fake_proj / ".agents" / "skills" / "subhue" / "SKILL.md").write_text("# subhue", encoding="utf-8")

    monkeypatch.setattr(Path, "home", classmethod(lambda _cls: fake_home))
    monkeypatch.setattr(env_cmd, "project_dir", lambda: fake_proj)

    res = env_cmd._impl_install_skill(detect=True)
    assert res["ok"] is True
    assert res["detect_only"] is True
    assert res["default_dest"] == str(fake_home / ".agents" / "skills" / "subhue")
    # Read-only guarantee: default dir was not created.
    assert not (fake_home / ".agents").exists()

    detected_ids = {t["id"] for t in res["detected"]}
    assert "claude" in detected_ids
    assert "gemini" in detected_ids
    assert "agents_project" in detected_ids
    assert "codex" not in detected_ids

    by_id = {t["id"]: t for t in res["candidates"]}
    assert by_id["claude"]["parent_exists"] is True
    assert by_id["gemini"]["root_exists"] is True
    assert by_id["gemini"]["parent_exists"] is False
    assert by_id["agents_project"]["already_installed"] is True


def test_install_skill_default_destination(tmp_path: Path, monkeypatch):
    fake_home = tmp_path / "home"
    fake_home.mkdir()
    monkeypatch.setattr(Path, "home", classmethod(lambda _cls: fake_home))

    res = env_cmd._impl_install_skill()
    assert res["ok"] is True
    dest = Path(res["dest"])
    assert dest == fake_home / ".agents" / "skills" / "subhue"
    assert (dest / "SKILL.md").is_file()
    assert (dest / "templates" / "styles" / "live_concert_starry.json").is_file()
