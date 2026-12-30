from __future__ import annotations

import copy
import json
import shutil
from pathlib import Path

import pytest
from conftest import make_ir, make_segment

from subhue.cli import common, io_cmd, pipeline_cmd, plan_cmd
from subhue.core import config as cfg_mod
from subhue.core.workspace import Workspace
from subhue.media.ffmpeg import probe_media
from subhue.postprocess.layout import format_layout
from subhue.providers.base import ProviderOutput, ProviderSegment
from subhue.schema.ir import MediaInfo
from subhue.schema.response import EXIT_POLICY, SubhueError


def _setup_workspace(tmp_path: Path, monkeypatch, video_path: Path, system_font, *, is_hdr: bool = False):
    project = tmp_path / "proj"
    project.mkdir(exist_ok=True)
    font_path, family = system_font
    (project / "fonts").mkdir(exist_ok=True)
    shutil.copy2(font_path, project / "fonts" / font_path.name)
    monkeypatch.chdir(project)
    cfg = copy.deepcopy(cfg_mod.DEFAULTS)
    cfg["models"]["env_root"] = str(tmp_path / "envs")
    cfg["binaries"] = {"ffmpeg_path": "", "ffprobe_path": ""}
    ws = Workspace.create(project, video_path)
    media = probe_media(video_path, cfg)
    media["fingerprint"] = ws.manifest["video"]["fingerprint"]
    media["video_path"] = str(video_path)
    if is_hdr:
        media["is_hdr"] = True
    ws.set_media(media)
    ir = make_ir(
        revision=1,
        segments=[
            make_segment("seg_0001", 500, 1800, "Hello world", language="en", translations={"zh-CN": "Hello"}),
        ],
    )
    ir.media = MediaInfo.model_validate(media)
    format_layout(ir)
    ws.write_stage("06_translated", ir)
    return project, ws, family


def test_unattended_config_helpers(monkeypatch):
    cfg = copy.deepcopy(cfg_mod.DEFAULTS)
    monkeypatch.delenv("SUBHUE_NON_INTERACTIVE", raising=False)
    assert cfg_mod.is_unattended(cfg) == (False, "default")
    assert cfg_mod.effective_auto_install_policy(cfg, unattended=False) == "ask"
    assert cfg_mod.effective_auto_install_policy(cfg, unattended=True) == "never"

    assert cfg_mod.is_unattended(cfg, cli_flag=True) == (True, "cli")

    monkeypatch.setenv("SUBHUE_NON_INTERACTIVE", "1")
    assert cfg_mod.is_unattended(cfg) == (True, "env")
    monkeypatch.delenv("SUBHUE_NON_INTERACTIVE", raising=False)

    cfg["policies"]["interaction_mode"] = "unattended"
    assert cfg_mod.is_unattended(cfg) == (True, "config")
    cfg["policies"]["auto_install_policy"] = "light_only"
    assert cfg_mod.effective_auto_install_policy(cfg, unattended=True) == "light_only"


def test_load_fx_plan_precedence(tmp_path):
    cfg = copy.deepcopy(cfg_mod.DEFAULTS)
    cfg["defaults"]["display_mode"] = "original_only"
    cfg["defaults"]["translation_language"] = "ja"

    # Without cfg -> unchanged FxPlan default
    assert common.load_fx_plan(None).display_mode == "bilingual"

    # With cfg, no fx_plan file, no CLI flag -> config defaults win
    from_cfg = common.load_fx_plan(None, cfg=cfg)
    assert from_cfg.display_mode == "original_only"
    assert from_cfg.translation_language == "ja"

    # fx_plan.json wins over config.toml
    fx_path = tmp_path / "fx.json"
    fx_path.write_text(json.dumps({"display_mode": "translated_only"}), encoding="utf-8")
    assert common.load_fx_plan(str(fx_path), cfg=cfg).display_mode == "translated_only"

    # CLI --display-mode wins over fx_plan.json and config.toml
    assert common.load_fx_plan(str(fx_path), display_mode="bilingual", cfg=cfg).display_mode == "bilingual"


def _seed_fake_qwen_env(tmp_path: Path) -> tuple[Path, Path]:
    envs = tmp_path / "envs"
    py = envs / "align-qwen" / ("Scripts/python.exe" if cfg_mod.os.name == "nt" else "bin/python")
    py.parent.mkdir(parents=True, exist_ok=True)
    py.write_bytes(b"")
    cache_dir = tmp_path / "cache"
    snap = cache_dir / "models--Qwen--Qwen3-ASR-0.6B" / "snapshots" / "abc123"
    snap.mkdir(parents=True, exist_ok=True)
    (snap / "config.json").write_text("{}", encoding="utf-8")
    return envs, cache_dir


def test_plan_check_blocks_unattended_gates_and_passes_when_authorized(tmp_path, monkeypatch, sample_video):
    project = tmp_path / "proj"
    project.mkdir()
    monkeypatch.chdir(project)
    monkeypatch.setattr(cfg_mod, "get_secret", lambda _name, _dir=None: None)
    envs, cache_dir = _seed_fake_qwen_env(tmp_path)
    (project / "config.toml").write_text(
        f"""
[policies]
interaction_mode = "unattended"
allow_noncommercial_models = false
confirm_cloud_over_minutes = 0.001

[defaults]
display_mode = "original_only"
profile_fallback = "podcast"

[models]
env_root = "{envs.as_posix()}"
cache_dir = "{cache_dir.as_posix()}"
""".strip(),
        encoding="utf-8",
    )

    # profile=auto resolves to profile_fallback=podcast in unattended mode
    res = plan_cmd._impl_plan(video=str(sample_video), profile_arg="auto", offline=True)
    assert res["unattended"] is True
    assert res["profile"] == "podcast"
    assert res["display_mode"] == "original_only"
    assert res["resolved_defaults"]["display_mode_source"] == "config"
    assert res["resolved_defaults"]["auto_install_policy"] == "never"
    assert res["policy_thresholds"]["advisory_only"] is False

    # Non-commercial MMS_FA gate blocks live_concert_local when allow_noncommercial_models = false
    with pytest.raises(SubhueError) as exc_nc:
        plan_cmd._impl_plan(video=str(sample_video), profile_arg="live_concert_local", offline=True, check=True)
    assert exc_nc.value.error_code == "UNATTENDED_GATE_BLOCKED"
    assert exc_nc.value.exit_code == EXIT_POLICY
    assert any(b["gate"] == "noncommercial_model" for b in exc_nc.value.details["blockers"])

    # Cloud duration threshold + host_agent gate block check
    with pytest.raises(SubhueError) as exc_ha:
        plan_cmd._impl_plan(video=str(sample_video), profile_arg="live_concert_agent", check=True)
    assert exc_ha.value.error_code == "UNATTENDED_GATE_BLOCKED"
    assert any(b["gate"] == "host_agent_protocol" for b in exc_ha.value.details["blockers"])

    # HDR gate blocks when burn.hdr_mode is empty, passes when set
    monkeypatch.setattr(
        plan_cmd,
        "probe_media",
        lambda path, cfg: {
            "duration_ms": 10000,
            "has_video": True,
            "display_width": 1920,
            "display_height": 1080,
            "aspect_profile": "landscape",
            "is_hdr": True,
            "is_vfr": False,
            "audio_channels": 2,
            "audio_codec": "aac",
        },
    )
    with pytest.raises(SubhueError) as exc_hdr:
        plan_cmd._impl_plan(video=str(sample_video), profile_arg="podcast", offline=True, check=True)
    assert any(b["gate"] == "hdr_mode" for b in exc_hdr.value.details["blockers"])

    (project / "config.toml").write_text(
        f"""
[policies]
interaction_mode = "unattended"
allow_noncommercial_models = false

[defaults]
display_mode = "original_only"

[burn]
hdr_mode = "tonemap"

[models]
env_root = "{envs.as_posix()}"
cache_dir = "{cache_dir.as_posix()}"
""".strip(),
        encoding="utf-8",
    )
    ok_res = plan_cmd._impl_plan(video=str(sample_video), profile_arg="podcast", offline=True, check=True)
    assert ok_res["ready"] is True
    assert ok_res["blockers"] == []
    assert any(g["gate"] == "hdr_mode" and g["status"] == "ok" for g in ok_res["gate_checks"])


def test_burn_reads_hdr_mode_and_records_decision(tmp_path, monkeypatch, sample_video, system_font):
    project, ws, family = _setup_workspace(tmp_path, monkeypatch, sample_video, system_font, is_hdr=True)
    fx_path = project / "fx.json"
    fx_path.write_text(json.dumps({"font": family, "display_mode": "original_only"}), encoding="utf-8")

    # burn.hdr_mode = "fail" -> HDR_DECISION_REQUIRED with EXIT_POLICY
    (project / "config.toml").write_text('[burn]\nhdr_mode = "fail"\n', encoding="utf-8")
    with pytest.raises(SubhueError) as exc_fail:
        io_cmd._impl_burn(str(sample_video), None, str(fx_path))
    assert exc_fail.value.error_code == "HDR_DECISION_REQUIRED"
    assert exc_fail.value.exit_code == EXIT_POLICY

    # burn.hdr_mode = "tonemap" + policies.allow_overwrite = true -> passed to run_burn and logged
    captured: dict = {}

    def _fake_burn(**kwargs):
        captured.update(kwargs)
        return {"output": str(kwargs["out_file"]), "encoder": "libx264"}

    monkeypatch.setattr(io_cmd, "run_burn", _fake_burn)
    (project / "config.toml").write_text(
        '[policies]\nallow_overwrite = true\n[burn]\nhdr_mode = "tonemap"\n',
        encoding="utf-8",
    )
    res = io_cmd._impl_burn(str(sample_video), None, str(fx_path))
    assert captured["hdr_mode"] == "tonemap"
    assert captured["overwrite"] is True
    assert res["ok"] is True
    assert any(d["kind"] == "hdr_mode" and d["value"] == "tonemap" for d in res["auto_decisions"])
    decisions = ws.load_manifest()["decisions"]
    assert any(d["stage"] == "burn" and d["kind"] == "hdr_mode" for d in decisions)
    assert any(d["stage"] == "burn" and d["kind"] == "allow_overwrite" for d in decisions)


def test_transcribe_unattended_duration_and_keyterms_policy(tmp_path, monkeypatch, sample_video, system_font):
    project, ws, _family = _setup_workspace(tmp_path, monkeypatch, sample_video, system_font)
    monkeypatch.setattr(cfg_mod, "get_secret", lambda name, _dir=None: "fake-key" if name == "GEMINI_API_KEY" else None)

    # Duration threshold enforced in unattended mode
    (project / "config.toml").write_text(
        """
[policies]
interaction_mode = "unattended"
confirm_cloud_over_minutes = 0.001
""".strip(),
        encoding="utf-8",
    )
    with pytest.raises(SubhueError) as exc_dur:
        pipeline_cmd._impl_transcribe(str(sample_video), None, profile_arg="live_concert", provider="gemini")
    assert exc_dur.value.error_code == "DURATION_THRESHOLD_EXCEEDED"
    assert exc_dur.value.exit_code == EXIT_POLICY

    # allow_policy_local_fallback = false blocks --fill-blocked-chunks
    (project / "config.toml").write_text(
        """
[policies]
allow_policy_local_fallback = false
""".strip(),
        encoding="utf-8",
    )
    with pytest.raises(SubhueError) as exc_fb:
        pipeline_cmd._impl_transcribe(
            str(sample_video), None, profile_arg="live_concert", provider="gemini", fill_blocked_chunks=True
        )
    assert exc_fb.value.error_code == "POLICY_LOCAL_FALLBACK_DISABLED"
    assert exc_fb.value.exit_code == EXIT_POLICY

    # allow_keyterms_upload = false strips keyterms for cloud providers and records decision
    seen_extra: dict = {}

    class _FakeCloud:
        def __init__(self) -> None:
            self.capabilities = {"has_word_timestamps": False}

        def transcribe(self, ctx):
            seen_extra.update(ctx.extra)
            return ProviderOutput(
                provider="gemini",
                model="fake",
                primary_language="en",
                speakers={},
                segments=[ProviderSegment(start_ms=500, end_ms=1500, text="hi", speaker_ids=["spk_0"], track=0)],
                report={},
                capabilities={"has_word_timestamps": False},
            )

    monkeypatch.setattr(pipeline_cmd, "_provider_for", lambda _name, _cfg: _FakeCloud())
    (project / "config.toml").write_text(
        """
[policies]
interaction_mode = "unattended"
allow_keyterms_upload = false
confirm_cloud_over_minutes = 60
""".strip(),
        encoding="utf-8",
    )
    res = pipeline_cmd._impl_transcribe(
        str(sample_video), None, profile_arg="live_concert", provider="gemini", keyterms="Alpha,Beta"
    )
    assert "keyterms" not in seen_extra
    assert res["keyterms_used"] == 0
    assert any(d["kind"] == "keyterms_upload" and d["value"] == "stripped" for d in res["auto_decisions"])
    assert any(d["kind"] == "keyterms_upload" for d in ws.load_manifest()["decisions"])


def test_align_respects_allow_noncommercial_models(tmp_path, monkeypatch, sample_video, system_font):
    project, ws, _family = _setup_workspace(tmp_path, monkeypatch, sample_video, system_font)
    (project / "config.toml").write_text(
        """
[policies]
allow_noncommercial_models = false

[defaults]
aligner = "auto"
""".strip(),
        encoding="utf-8",
    )
    ws.manifest["profile"] = "studio_mv"
    ws.write_stage("01_raw", ws.load_stage("06_translated"))
    ws.save_manifest()

    # Explicit --aligner ctc is blocked
    with pytest.raises(SubhueError) as exc_ctc:
        pipeline_cmd._impl_align(str(sample_video), None, aligner="ctc")
    assert exc_ctc.value.error_code == "NONCOMMERCIAL_MODEL_BLOCKED"
    assert exc_ctc.value.exit_code == EXIT_POLICY

    # Profile default ctc auto-switches to qwen3 and logs decision
    seen_aligner: dict = {}

    def _fake_align(ir, cfg, *, aligner, **kwargs):
        seen_aligner["aligner"] = aligner
        return {"aligner": aligner, "aligned": len(ir.segments), "interpolated": 0}

    monkeypatch.setattr(pipeline_cmd, "run_alignment", _fake_align)
    monkeypatch.setattr(
        pipeline_cmd,
        "_prepare_align_audio",
        lambda *a, **kw: {"wav": None, "intervals": [], "stems": None, "center_channel": False},
    )
    res = pipeline_cmd._impl_align(str(sample_video), None, aligner="auto", vocal_sep=False)
    assert seen_aligner["aligner"] == "qwen3"
    assert res["aligner"] == "qwen3"
    assert any(d["kind"] == "aligner_license_switch" and d["value"] == "qwen3" for d in res["auto_decisions"])
    assert any(d["kind"] == "aligner_license_switch" for d in ws.load_manifest()["decisions"])
