from __future__ import annotations

import json
import re
import tomllib
from pathlib import Path

from subhue.cli.main import app
from subhue.schema.fx_plan import FxPlan

REPO_ROOT = Path(__file__).resolve().parents[2]
SKILL_DIR = REPO_ROOT / "skill"
STYLES_DIR = SKILL_DIR / "templates" / "styles"


def _cli_top_level_commands() -> set[str]:
    names: set[str] = set()
    for cmd in app.registered_commands:
        if cmd.name:
            names.add(cmd.name)
        elif cmd.callback is not None:
            cb_name = getattr(cmd.callback, "__name__", "")
            if cb_name:
                names.add(cb_name.replace("_", "-"))
    for grp in app.registered_groups:
        if grp.name:
            names.add(grp.name)
    return names


def test_style_presets_match_pyproject_data_files_and_docs():
    pyproject = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    data_files = pyproject["tool"]["setuptools"]["data-files"]
    registered_styles = {Path(p).name for p in data_files["share/subhue/skill/templates/styles"]}
    actual_styles = {p.name for p in STYLES_DIR.glob("*.json")}
    assert actual_styles == registered_styles

    registered_refs = {Path(p).name for p in data_files["share/subhue/skill/references"]}
    actual_refs = {p.name for p in (SKILL_DIR / "references").glob("*.md")}
    assert actual_refs == registered_refs

    skill_text = (SKILL_DIR / "SKILL.md").read_text(encoding="utf-8")
    fx_doc = (SKILL_DIR / "references" / "fx-and-burn.md").read_text(encoding="utf-8")
    for ref_name in actual_refs:
        assert f"references/{ref_name}" in skill_text
    for style_name in actual_styles:
        assert style_name in skill_text
        assert style_name in fx_doc


def test_all_style_presets_validate_and_declare_core_fields():
    for path in sorted(STYLES_DIR.glob("*.json")):
        raw = path.read_text(encoding="utf-8")
        data = json.loads(raw)
        plan = FxPlan.model_validate_json(raw)
        assert plan.version == "1.0.0"
        for key in ("bilingual_order", "bold", "translation_bold", "text_blur"):
            assert key in data, f"{path.name} missing {key}"
        assert "shadow" in data.get("translation_style", {}), f"{path.name} missing translation_style.shadow"


def test_non_singing_presets_are_restrained():
    for name in ("landscape.json", "portrait.json", "square.json"):
        data = json.loads((STYLES_DIR / name).read_text(encoding="utf-8"))
        assert data["glow_fx"] is False, f"{name} should keep glow_fx false"
        assert data["karaoke"] is False, f"{name} should keep karaoke false"
        assert data["translation_style"]["color_mode"] == "solid", f"{name} should use solid white translation"
        assert data["bilingual_order"] == "tr_top", f"{name} should use tr_top"


def test_skill_md_commands_exist_and_protocol_is_consistent():
    skill_text = (SKILL_DIR / "SKILL.md").read_text(encoding="utf-8")
    assert "Keep default JSON output" not in skill_text
    assert "Always pass `--json`" in skill_text

    body = re.sub(r"^---\n.*?\n---\n", "", skill_text, count=1, flags=re.DOTALL)
    valid_cmds = _cli_top_level_commands()
    referenced_cmds = set(re.findall(r"\bsubhue[ \t]+([a-z][a-z0-9-]*)", body))
    assert referenced_cmds, "Expected SKILL.md to reference CLI commands"
    unknown = sorted(cmd for cmd in referenced_cmds if cmd not in valid_cmds)
    assert not unknown, f"Unknown commands referenced in SKILL.md: {unknown}"


def test_config_example_profiles_match_defaults():
    from subhue.core.config import DEFAULTS

    example = tomllib.loads((REPO_ROOT / "config.example.toml").read_text(encoding="utf-8"))
    assert set(example["profiles"].keys()) == set(DEFAULTS["profiles"].keys())


def test_provider_registry_matches_config_dispatch_and_docs():
    from subhue.cli.pipeline_cmd import _provider_for
    from subhue.core.config import CLOUD_PROVIDERS, LOCAL_PROVIDER_ENVS, MULTIMODAL_PROVIDERS
    from subhue.core.worker import TASKS
    from subhue.providers.registry import (
        PROVIDER_SPECS,
        all_provider_names,
        canonical_provider_name,
    )
    from subhue.schema.response import SubhueError

    # Registry uniquely derives config maps.
    canonical_names = all_provider_names(include_host=True)
    assert len(canonical_names) == len(set(canonical_names))
    assert set(CLOUD_PROVIDERS.keys()) == {s.name for s in PROVIDER_SPECS if s.tier == "cloud"}
    assert MULTIMODAL_PROVIDERS == {s.name for s in PROVIDER_SPECS if s.multimodal}
    for spec in PROVIDER_SPECS:
        if spec.tier == "local":
            for key in (spec.name, *spec.aliases):
                assert LOCAL_PROVIDER_ENVS[key] == spec.local_env
                assert canonical_provider_name(key) == spec.name

    # Dispatch covers every non-host provider and surfaces all canonical options on unknown input.
    for spec in PROVIDER_SPECS:
        if spec.tier == "host":
            try:
                _provider_for(spec.name, {})
            except SubhueError as exc:
                assert exc.error_code == "HOST_AGENT_REQUIRES_SUBCOMMANDS"
            else:
                raise AssertionError("expected HOST_AGENT_REQUIRES_SUBCOMMANDS for host_agent")
        else:
            prov = _provider_for(spec.name, {})
            assert prov is not None
            for alias in spec.aliases:
                assert type(_provider_for(alias, {})) is type(prov)

    try:
        _provider_for("nonexistent-provider", {})
    except SubhueError as exc:
        assert exc.error_code == "UNKNOWN_PROVIDER"
        assert set(exc.details["options"]) == set(all_provider_names(include_host=False))
    else:
        raise AssertionError("expected UNKNOWN_PROVIDER")

    # Docs list every canonical provider so implementation and docs never drift.
    providers_doc = (SKILL_DIR / "references" / "providers-and-profiles.md").read_text(encoding="utf-8")
    roadmap_doc = (REPO_ROOT / "ROADMAP.md").read_text(encoding="utf-8")
    for name in canonical_names:
        assert name in providers_doc, f"provider {name!r} missing from providers-and-profiles.md"
        assert name in roadmap_doc, f"provider {name!r} missing from ROADMAP.md"

    # Newly added worker tasks stay registered.
    assert "extract_speaker_embeddings" in TASKS
    assert "align_whisper_dtw" in TASKS


def test_readme_and_docs_stay_in_sync_with_cli_and_presets():
    valid_cmds = _cli_top_level_commands()
    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    missing_in_readme = sorted(cmd for cmd in valid_cmds if f"`{cmd}" not in readme)
    assert not missing_in_readme, f"CLI commands missing from README.md: {missing_in_readme}"

    skill_text = (SKILL_DIR / "SKILL.md").read_text(encoding="utf-8")
    agent_install = (REPO_ROOT / "AGENT_INSTALL.md").read_text(encoding="utf-8")
    assert "7 套预设" not in readme
    assert "7 套样式预设" not in agent_install
    assert "8 scene profiles" not in skill_text
