from __future__ import annotations

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from subhue.cli import env_cmd
from subhue.cli.main import app
from subhue.schema.response import SubhueError

runner = CliRunner()


def test_detect_skill_targets_read_only(tmp_path: Path, monkeypatch):
    fake_home = tmp_path / "home"
    fake_proj = tmp_path / "proj"
    (fake_home / ".claude" / "skills").mkdir(parents=True)
    (fake_home / ".gemini" / "config").mkdir(parents=True)
    (fake_home / ".config" / "opencode").mkdir(parents=True)
    (fake_home / ".workbuddy" / "skills").mkdir(parents=True)
    (fake_proj / ".github" / "workflows").mkdir(parents=True)
    (fake_proj / ".agents" / "skills" / "subhue").mkdir(parents=True)
    (fake_proj / ".agents" / "skills" / "subhue" / "SKILL.md").write_text("# subhue", encoding="utf-8")

    monkeypatch.setattr(Path, "home", classmethod(lambda _cls: fake_home))
    monkeypatch.setattr(env_cmd, "project_dir", lambda: fake_proj)

    res = env_cmd._impl_install_skill(detect=True, all_candidates=True)
    assert res["ok"] is True
    assert res["detect_only"] is True
    assert res["default_dest"] == str(fake_home / ".agents" / "skills" / "subhue")
    # Read-only guarantee: default dir was not created.
    assert not (fake_home / ".agents").exists()

    detected_ids = {t["id"] for t in res["detected"]}
    assert "claude" in detected_ids
    assert "gemini" in detected_ids
    assert "opencode" in detected_ids
    assert "workbuddy" in detected_ids
    assert "agents_project" in detected_ids
    assert "codex" not in detected_ids
    assert "workbuddy_project" not in detected_ids
    # `.github/workflows` alone must not trigger GitHub Copilot skill detection.
    assert "github_project" not in detected_ids

    by_id = {t["id"]: t for t in res["candidates"]}
    assert by_id["claude"]["parent_exists"] is True
    assert by_id["gemini"]["root_exists"] is True
    assert by_id["gemini"]["parent_exists"] is False
    assert by_id["opencode"]["dest"] == str(fake_home / ".config" / "opencode" / "skills" / "subhue")
    assert by_id["windsurf"]["dest"] == str(fake_home / ".codeium" / "windsurf" / "skills" / "subhue")
    assert by_id["copilot"]["dest"] == str(fake_home / ".copilot" / "skills" / "subhue")
    assert by_id["workbuddy"]["parent_exists"] is True
    assert by_id["workbuddy"]["dest"] == str(fake_home / ".workbuddy" / "skills" / "subhue")
    assert by_id["workbuddy_project"]["scope"] == "project"
    assert by_id["workbuddy_project"]["dest"] == str(fake_proj / ".workbuddy" / "skills" / "subhue")
    assert by_id["github_project"]["dest"] == str(fake_proj / ".github" / "skills" / "subhue")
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

    manifest = json.loads((dest / env_cmd.SKILL_MANIFEST_NAME).read_text(encoding="utf-8"))
    assert manifest["name"] == "subhue"
    assert manifest["version"] == res["version"]
    assert "SKILL.md" in manifest["files"]

    registry = json.loads(env_cmd._skill_registry_path(fake_home).read_text(encoding="utf-8"))
    assert str(dest.resolve()) in registry


def test_update_skill_discovers_registry_and_prunes_stale_files(tmp_path: Path, monkeypatch):
    fake_home = tmp_path / "home"
    fake_proj = tmp_path / "proj"
    fake_home.mkdir()
    fake_proj.mkdir()
    monkeypatch.setattr(Path, "home", classmethod(lambda _cls: fake_home))
    monkeypatch.setattr(env_cmd, "project_dir", lambda: fake_proj)

    # Install to a detected host path and a custom path.
    workbuddy_dest = fake_home / ".workbuddy" / "skills" / "subhue"
    custom_dest = tmp_path / "custom_skills" / "subhue"
    env_cmd._impl_install_skill(dest=str(workbuddy_dest))
    env_cmd._impl_install_skill(dest=str(custom_dest))

    # Simulate an older manifest that tracked a file removed in the new release, plus a user note.
    stale_file = custom_dest / "references" / "obsolete" / "old.md"
    stale_file.parent.mkdir(parents=True)
    stale_file.write_text("old", encoding="utf-8")
    user_note = custom_dest / "my-notes.md"
    user_note.write_text("keep me", encoding="utf-8")

    manifest_path = custom_dest / env_cmd.SKILL_MANIFEST_NAME
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["version"] = "0.1.0"
    manifest["files"].append("references/obsolete/old.md")
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    # Modify SKILL.md body (keep frontmatter) so update detects a modified file.
    skill_md = workbuddy_dest / "SKILL.md"
    skill_md.write_text(skill_md.read_text(encoding="utf-8") + "\n<!-- outdated -->\n", encoding="utf-8")

    # Dry-run previews without changing disk.
    preview = env_cmd._impl_install_skill(update=True, dry_run=True)
    assert preview["ok"] is True
    assert preview["dry_run"] is True
    assert preview["updated_count"] == 2
    assert stale_file.is_file()
    by_dest = {t["dest"]: t for t in preview["targets"]}
    assert by_dest[str(custom_dest.resolve())]["removed"] == ["references/obsolete/old.md"]
    assert by_dest[str(custom_dest.resolve())]["previous_version"] == "0.1.0"
    assert "SKILL.md" in by_dest[str(workbuddy_dest.resolve())]["updated"]

    # Real update removes stale tracked file & empty dir, preserves user file, updates SKILL.md.
    updated = env_cmd._impl_install_skill(update=True)
    assert updated["ok"] is True
    assert updated["dry_run"] is False
    assert updated["updated_count"] == 2
    assert not stale_file.exists()
    assert not stale_file.parent.exists()
    assert user_note.read_text(encoding="utf-8") == "keep me"
    assert "<!-- outdated -->" not in skill_md.read_text(encoding="utf-8")


def test_update_skill_legacy_install_preserves_untracked_files(tmp_path: Path, monkeypatch):
    fake_home = tmp_path / "home"
    fake_proj = tmp_path / "proj"
    fake_proj.mkdir(parents=True)
    legacy_dir = fake_home / ".claude" / "skills" / "subhue"
    legacy_dir.mkdir(parents=True)
    (legacy_dir / "SKILL.md").write_text("---\nname: subhue\ndescription: old\n---\nold\n", encoding="utf-8")
    extra_file = legacy_dir / "extra.txt"
    extra_file.write_text("keep", encoding="utf-8")

    monkeypatch.setattr(Path, "home", classmethod(lambda _cls: fake_home))
    monkeypatch.setattr(env_cmd, "project_dir", lambda: fake_proj)

    res = env_cmd._impl_install_skill(update=True)
    assert res["ok"] is True
    target = res["targets"][0]
    assert target["legacy_install"] is True
    assert target["removed"] == []
    assert extra_file.is_file()
    assert (legacy_dir / env_cmd.SKILL_MANIFEST_NAME).is_file()


def test_update_skill_errors_and_cli_alias(tmp_path: Path, monkeypatch):
    fake_home = tmp_path / "home"
    fake_proj = tmp_path / "proj"
    fake_home.mkdir()
    fake_proj.mkdir()
    monkeypatch.setattr(Path, "home", classmethod(lambda _cls: fake_home))
    monkeypatch.setattr(env_cmd, "project_dir", lambda: fake_proj)

    with pytest.raises(SubhueError) as exc_none:
        env_cmd._impl_install_skill(update=True)
    assert exc_none.value.error_code == "SKILL_NOT_INSTALLED"
    assert not (fake_home / ".agents").exists()

    other_skill = tmp_path / "other_skill"
    other_skill.mkdir()
    (other_skill / "SKILL.md").write_text("---\nname: other\n---\n", encoding="utf-8")
    with pytest.raises(SubhueError) as exc_other:
        env_cmd._impl_install_skill(dest=str(other_skill), update=True)
    assert exc_other.value.error_code == "INVALID_SKILL_TARGET"

    with pytest.raises(SubhueError) as exc_flags:
        env_cmd._impl_install_skill(detect=True, update=True)
    assert exc_flags.value.error_code == "INVALID_OPTIONS"

    with pytest.raises(SubhueError) as exc_dry:
        env_cmd._impl_install_skill(dry_run=True)
    assert exc_dry.value.error_code == "INVALID_OPTIONS"

    # CLI alias `update-skill` and flag `install-skill --update`.
    dest = tmp_path / "alias_dest"
    res_install = runner.invoke(app, ["install-skill", "--dest", str(dest)])
    assert res_install.exit_code == 0

    res_dry = runner.invoke(app, ["update-skill", "--dry-run"])
    assert res_dry.exit_code == 0
    dry_data = json.loads(res_dry.stdout)
    assert dry_data["update"] is True
    assert dry_data["dry_run"] is True
    assert dry_data["updated_count"] == 0

    res_flag = runner.invoke(app, ["install-skill", "--update", "--dest", str(dest)])
    assert res_flag.exit_code == 0
    flag_data = json.loads(res_flag.stdout)
    assert flag_data["ok"] is True
    assert flag_data["targets"][0]["dest"] == str(dest)


def test_detect_short_host_option_and_doctor_skill_status(tmp_path: Path, monkeypatch):
    fake_home = tmp_path / "home"
    fake_proj = tmp_path / "proj"
    (fake_home / ".workbuddy" / "skills").mkdir(parents=True)
    fake_proj.mkdir()
    monkeypatch.setattr(Path, "home", classmethod(lambda _cls: fake_home))
    monkeypatch.setattr(env_cmd, "project_dir", lambda: fake_proj)

    # Default --detect (and legacy --short) omits full candidates array.
    short_res = env_cmd._impl_install_skill(detect=True)
    assert short_res["ok"] is True
    assert "candidates" not in short_res
    assert short_res["candidate_count"] >= len(short_res["detected"])
    assert {t["id"] for t in short_res["detected"]} == {"workbuddy"}

    legacy_short = env_cmd._impl_install_skill(detect=True, short=True)
    assert "candidates" not in legacy_short

    # Version-only bump (no file content change) still reports changed=True & version_bumped=True.
    bumped_dest = fake_home / ".workbuddy" / "skills" / "subhue"
    env_cmd._impl_install_skill(host="workbuddy")
    manifest_path = bumped_dest / env_cmd.SKILL_MANIFEST_NAME
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["version"] = "0.0.1"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    bump_res = env_cmd._impl_install_skill(update=True, host="workbuddy")
    assert bump_res["updated_count"] == 1
    assert bump_res["content_updated_count"] == 0
    assert bump_res["version_bumped_count"] == 1
    target_info = bump_res["targets"][0]
    assert target_info["content_changed"] is False
    assert target_info["version_bumped"] is True
    assert target_info["changed"] is True

    # --host resolves known host id without manual --dest.
    installed = env_cmd._impl_install_skill(host="workbuddy")
    assert installed["ok"] is True
    assert Path(installed["dest"]) == fake_home / ".workbuddy" / "skills" / "subhue"

    # doctor reports installed skill copies & version match.
    monkeypatch.chdir(fake_proj)
    doc = env_cmd._impl_doctor()
    assert doc["skill"]["installed"] is True
    assert doc["skill"]["all_up_to_date"] is True
    assert doc["skill"]["copies"][0]["dest"] == str(fake_home / ".workbuddy" / "skills" / "subhue")

    # --host and --dest are mutually exclusive; unknown host fails with list.
    with pytest.raises(SubhueError) as exc_both:
        env_cmd._impl_install_skill(dest=str(tmp_path), host="workbuddy")
    assert exc_both.value.error_code == "INVALID_OPTIONS"

    with pytest.raises(SubhueError) as exc_unknown:
        env_cmd._impl_install_skill(host="nonexistent_agent")
    assert exc_unknown.value.error_code == "UNKNOWN_SKILL_HOST"
    assert "workbuddy" in exc_unknown.value.details["available_hosts"]


def test_cli_version_and_usage_error_emit_json():
    ver = runner.invoke(app, ["--version"])
    assert ver.exit_code == 0
    ver_data = json.loads(ver.stdout)
    assert ver_data["ok"] is True
    assert ver_data["version"]
    assert ver_data["schema_version"]

    bad = runner.invoke(app, ["--unknown-flag"])
    assert bad.exit_code == 2
    bad_data = json.loads(bad.stdout)
    assert bad_data["ok"] is False
    assert bad_data["error"]["code"] == "CLI_USAGE_ERROR"


def test_doctor_detects_same_version_content_drift_and_brief_reports_skill(tmp_path: Path, monkeypatch):
    fake_home = tmp_path / "home"
    fake_proj = tmp_path / "proj"
    fake_home.mkdir()
    fake_proj.mkdir()
    monkeypatch.setattr(Path, "home", classmethod(lambda _cls: fake_home))
    monkeypatch.setattr(env_cmd, "project_dir", lambda: fake_proj)
    monkeypatch.chdir(fake_proj)

    env_cmd._impl_install_skill(host="codebuddy")
    brief_ok = env_cmd._impl_doctor(brief=True)
    assert brief_ok["skill_installed"] is True
    assert brief_ok["skill_all_up_to_date"] is True
    assert brief_ok["skill_copies"] == 1

    # Simulate same-version content drift (manifest version matches __version__, SKILL.md differs).
    skill_md = fake_home / ".codebuddy" / "skills" / "subhue" / "SKILL.md"
    skill_md.write_text(skill_md.read_text(encoding="utf-8") + "\n<!-- drift -->\n", encoding="utf-8")

    doc = env_cmd._impl_doctor()
    copy_info = doc["skill"]["copies"][0]
    assert copy_info["version_bumped"] is False
    assert copy_info["content_changed"] is True
    assert copy_info["up_to_date"] is False
    assert doc["skill"]["all_up_to_date"] is False

    brief_drift = env_cmd._impl_doctor(brief=True)
    assert brief_drift["skill_installed"] is True
    assert brief_drift["skill_all_up_to_date"] is False

    from subhue.cli.output import _format_doctor

    human = _format_doctor(doc)
    assert "[content drift]" in human
    assert "OUTDATED" in human


def test_install_skill_multi_host_and_detect_uninstalled_hint(tmp_path: Path, monkeypatch):
    fake_home = tmp_path / "home"
    fake_proj = tmp_path / "proj"
    (fake_home / ".workbuddy" / "skills").mkdir(parents=True)
    (fake_home / ".codebuddy" / "skills").mkdir(parents=True)
    fake_proj.mkdir()
    monkeypatch.setattr(Path, "home", classmethod(lambda _cls: fake_home))
    monkeypatch.setattr(env_cmd, "project_dir", lambda: fake_proj)

    det = env_cmd._impl_install_skill(detect=True)
    assert set(det["uninstalled_hosts"]) == {"workbuddy", "codebuddy"}
    assert "hint" in det

    # Comma-separated multi-host install deduplicates preserving order.
    multi = env_cmd._impl_install_skill(host="workbuddy, codebuddy, workbuddy")
    assert multi["ok"] is True
    assert multi["installed_count"] == 2
    dests = [Path(t["dest"]) for t in multi["targets"]]
    assert dests == [
        fake_home / ".workbuddy" / "skills" / "subhue",
        fake_home / ".codebuddy" / "skills" / "subhue",
    ]
    for d in dests:
        assert (d / "SKILL.md").is_file()

    det_after = env_cmd._impl_install_skill(detect=True)
    assert det_after["uninstalled_hosts"] == []
    assert "hint" not in det_after

    # Human formatter renders multi-host installs cleanly.
    from subhue.cli.output import _format_install_skill

    assert "2 target(s)" in _format_install_skill(multi)

    # Empty host list errors cleanly.
    with pytest.raises(SubhueError) as exc_empty:
        env_cmd._impl_install_skill(host=" , ")
    assert exc_empty.value.error_code == "INVALID_OPTIONS"
