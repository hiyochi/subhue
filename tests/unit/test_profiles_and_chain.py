from __future__ import annotations

import copy

import pytest

from subhue.cli import pipeline_cmd
from subhue.core import config as cfg_mod
from subhue.core.workspace import Workspace
from subhue.schema.response import SubhueError


def test_seven_orthogonal_profiles_and_extends_resolve():
    expected = {
        "live_concert",
        "studio_mv",
        "variety_drama",
        "anime",
        "commentary",
        "speech",
        "podcast",
        "screencast",
        "short_clip",
        "fast_draft",
        "live_concert_agent",
        "live_concert_local",
    }
    assert expected.issubset(cfg_mod.DEFAULTS["profiles"].keys())

    _, agent = cfg_mod.resolve_profile(cfg_mod.DEFAULTS, "live_concert_agent")
    assert agent["provider"] == "host_agent"
    assert agent["vocal_sep"] is True
    assert agent["lock_singing_boundaries"] is True
    assert agent["burn_quality"] == "high"

    _, local = cfg_mod.resolve_profile(cfg_mod.DEFAULTS, "live_concert_local")
    assert local["provider"] == "qwen3-asr"
    assert local["modality"] == "audio"
    assert local["vocal_sep_stage"] == "pre_transcribe"
    assert local["lock_singing_boundaries"] is True

    _, drama = cfg_mod.resolve_profile(cfg_mod.DEFAULTS, "variety_drama")
    assert drama["center_channel"] == "auto"
    assert drama["dynaudnorm"] is True

    _, anime = cfg_mod.resolve_profile(cfg_mod.DEFAULTS, "anime")
    assert anime["vocal_sep"] is False
    assert anime["center_channel"] == "auto"
    assert anime["aligner"] == "auto"

    _, clip = cfg_mod.resolve_profile(cfg_mod.DEFAULTS, "short_clip")
    assert clip["burn_quality"] == "web"

    _, speech = cfg_mod.resolve_profile(cfg_mod.DEFAULTS, "speech")
    _, podcast = cfg_mod.resolve_profile(cfg_mod.DEFAULTS, "podcast")
    assert speech["modality"] == "audio"
    assert speech["vocal_sep"] is False
    assert speech["align_mode"] == "direct"
    assert podcast == speech

    _, commentary = cfg_mod.resolve_profile(cfg_mod.DEFAULTS, "commentary")
    assert commentary["modality"] == "video"
    assert commentary["fps"] == 0.5
    assert commentary["vocal_sep"] is False
    assert commentary["align_mode"] == "auto"
    assert commentary["aligner"] == "qwen3"
    assert "font_style" not in commentary
    assert "burn_quality" not in commentary


def test_extends_multilevel_cycle_and_missing_base():
    profiles = {
        "base": {"provider_chain": ["qwen3-asr"], "modality": "audio", "fps": 1},
        "mid": {"extends": "base", "vocal_sep": True},
        "leaf": {"extends": "mid", "provider": "funasr"},
    }
    leaf = cfg_mod.resolve_profile_dict(profiles, "leaf")
    assert leaf["modality"] == "audio"
    assert leaf["vocal_sep"] is True
    assert leaf["provider"] == "funasr"
    assert leaf["provider_chain"] == ["funasr"]

    with pytest.raises(SubhueError) as exc_cycle:
        cfg_mod.resolve_profile_dict(
            {"a": {"extends": "b"}, "b": {"extends": "a"}},
            "a",
        )
    assert exc_cycle.value.error_code == "PROFILE_CYCLE"

    with pytest.raises(SubhueError) as exc_missing:
        cfg_mod.resolve_profile_dict({"a": {"extends": "ghost"}}, "a")
    assert exc_missing.value.error_code == "PROFILE_NOT_FOUND"


def test_provider_chain_selection_and_offline_mode(tmp_path, monkeypatch):
    cfg = copy.deepcopy(cfg_mod.DEFAULTS)
    cfg["models"]["env_root"] = str(tmp_path / "envs")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("DEEPGRAM_API_KEY", raising=False)
    monkeypatch.setattr(cfg_mod, "get_secret", lambda _name, _dir=None: None)

    _, concert = cfg_mod.resolve_profile(cfg, "live_concert")
    # Missing GEMINI_API_KEY -> falls through to host_agent
    chosen, skipped = cfg_mod.select_provider_from_chain(cfg, concert, project_dir=tmp_path)
    assert chosen == "host_agent"
    assert skipped[0]["provider"] == "gemini"

    # --offline skips both cloud APIs and host_agent -> selects qwen3-asr
    chosen_off, skipped_off = cfg_mod.select_provider_from_chain(cfg, concert, project_dir=tmp_path, offline=True)
    assert chosen_off == "qwen3-asr"
    assert [s["provider"] for s in skipped_off[:2]] == ["gemini", "host_agent"]

    # Explicit provider always wins
    chosen_exp, skipped_exp = cfg_mod.select_provider_from_chain(
        cfg, concert, project_dir=tmp_path, explicit_provider="funasr"
    )
    assert chosen_exp == "funasr"
    assert skipped_exp == []

    # With GEMINI_API_KEY present -> selects gemini
    monkeypatch.setattr(cfg_mod, "get_secret", lambda name, _dir=None: "key" if name == "GEMINI_API_KEY" else None)
    chosen_cloud, _ = cfg_mod.select_provider_from_chain(cfg, concert, project_dir=tmp_path)
    assert chosen_cloud == "gemini"


def test_auto_vocal_sep_stage_align_mode_and_center_channel():
    _, concert = cfg_mod.resolve_profile(cfg_mod.DEFAULTS, "live_concert")
    assert cfg_mod.resolve_vocal_sep_stage(concert, "gemini") == "pre_align"
    assert cfg_mod.resolve_vocal_sep_stage(concert, "host_agent") == "pre_align"
    assert cfg_mod.resolve_vocal_sep_stage(concert, "qwen3-asr") == "pre_transcribe"
    assert cfg_mod.resolve_align_mode(concert, "gemini") == "anchor"
    assert cfg_mod.resolve_align_mode(concert, "host_agent") == "anchor"
    assert cfg_mod.resolve_align_mode(concert, "qwen3-asr") == "direct"

    _, drama = cfg_mod.resolve_profile(cfg_mod.DEFAULTS, "variety_drama")
    assert pipeline_cmd._resolve_center_channel({"audio_channels": 6}, drama, None) is True
    assert pipeline_cmd._resolve_center_channel({"audio_channels": 2}, drama, None) is False
    assert pipeline_cmd._resolve_center_channel({"audio_channels": 6}, drama, False) is False


def test_skip_transcribe_with_reference_lyrics(tmp_path, monkeypatch):
    project = tmp_path / "proj"
    project.mkdir()
    video = project / "mv.mp4"
    video.write_bytes(b"MV" + b"0" * 64)
    ws = Workspace.create(project, video)
    media = {
        "file_name": video.name,
        "coded_width": 1920,
        "coded_height": 1080,
        "display_width": 1920,
        "display_height": 1080,
        "duration_ms": 10_000,
        "has_video": True,
        "fingerprint": ws.manifest["video"]["fingerprint"],
    }
    ws.set_media(media)
    ref_file = project / "lyrics.txt"
    ref_file.write_text(
        "[color=#FFEE22]君の声が聞こえる[/color] || 听见你的声音\n[color=#44DDFF]夜空に響いて[/color] || 回响在夜空\n",
        encoding="utf-8",
    )
    monkeypatch.chdir(project)

    with pytest.raises(SubhueError) as exc_req:
        pipeline_cmd._impl_transcribe(str(video), None, profile_arg="studio_mv", skip_transcribe=True)
    assert exc_req.value.error_code == "REFERENCE_REQUIRED"

    res = pipeline_cmd._impl_transcribe(
        str(video),
        None,
        profile_arg="studio_mv",
        skip_transcribe=True,
        ref=str(ref_file),
    )
    assert res["ok"] is True
    assert res["skipped_transcribe"] is True
    assert res["provider"] == "reference"
    assert res["segments"] == 2
    ir = ws.load_stage("01_raw")
    assert ir.segments[0].text_source == "reference"
    assert ir.segments[0].color_spans[0].colors == ["#FFEE22"]
    assert ir.segments[0].translations["zh-CN"] == "听见你的声音"
    assert ir.segments[0].end_ms <= ir.segments[1].start_ms
    assert ir.segments[0].ext["alignment_status"] == "coarse"


def test_offline_conflicts_with_explicit_cloud_provider(tmp_path, monkeypatch):
    project = tmp_path / "proj"
    project.mkdir()
    video = project / "v.mp4"
    video.write_bytes(b"V" + b"0" * 64)
    ws = Workspace.create(project, video)
    ws.set_media(
        {
            "file_name": video.name,
            "coded_width": 1280,
            "coded_height": 720,
            "display_width": 1280,
            "display_height": 720,
            "duration_ms": 5000,
            "has_video": True,
            "fingerprint": ws.manifest["video"]["fingerprint"],
        }
    )
    monkeypatch.chdir(project)
    with pytest.raises(SubhueError) as exc:
        pipeline_cmd._impl_transcribe(str(video), None, provider="gemini", offline=True)
    assert exc.value.error_code == "OFFLINE_CONFLICT"


def test_align_honors_manifest_profile_defaults(tmp_path, monkeypatch):
    project = tmp_path / "proj"
    project.mkdir()
    video = project / "clip.mp4"
    video.write_bytes(b"C" + b"0" * 64)
    ws = Workspace.create(project, video)
    ws.set_media(
        {
            "file_name": video.name,
            "coded_width": 1280,
            "coded_height": 720,
            "display_width": 1280,
            "display_height": 720,
            "duration_ms": 5000,
            "has_video": True,
            "audio_channels": 6,
            "fingerprint": ws.manifest["video"]["fingerprint"],
        }
    )
    ref_file = project / "lyrics.txt"
    ref_file.write_text("Hello world\n", encoding="utf-8")
    monkeypatch.chdir(project)

    # Non-studio profile emits a non-blocking warning on --skip-transcribe
    warn_res = pipeline_cmd._impl_transcribe(
        str(video), None, profile_arg="live_concert", skip_transcribe=True, ref=str(ref_file)
    )
    assert warn_res.get("warnings")

    # Manifest profile fast_draft -> align defaults to dtw
    ws.manifest["profile"] = "fast_draft"
    ws.save_manifest()
    captured: dict[str, object] = {}

    def fake_run_alignment(ir, cfg, **kwargs):
        captured["aligner"] = kwargs["aligner"]
        captured["model"] = kwargs.get("model")
        captured["qwen_asr_model"] = kwargs.get("qwen_asr_model")
        return {"aligner": kwargs["aligner"], "aligned": 1, "interpolated": 0}

    def fake_prepare_align_audio(ws, media, cfg, **kwargs):
        captured["center"] = kwargs.get("center")
        captured["dynaudnorm"] = kwargs.get("dynaudnorm")
        return {"wav": None, "intervals": [], "stems": None, "center_channel": kwargs.get("center")}

    monkeypatch.setattr(pipeline_cmd, "run_alignment", fake_run_alignment)
    monkeypatch.setattr(pipeline_cmd, "_prepare_align_audio", fake_prepare_align_audio)
    res = pipeline_cmd._impl_align(str(video), None)
    assert res["ok"] is True
    assert captured["aligner"] == "dtw"
    assert captured["model"] == "small"
    assert captured["qwen_asr_model"] == "Qwen/Qwen3-ASR-0.6B"

    # Manifest profile variety_drama -> center_channel=True (6ch) and dynaudnorm=True
    ws.manifest["profile"] = "variety_drama"
    ws.save_manifest()
    pipeline_cmd._impl_align(str(video), None)
    assert captured["aligner"] == "qwen3"
    assert captured["center"] is True
    assert captured["dynaudnorm"] is True

    # Custom profile with align_mode="anchor" and no explicit aligner -> routes to anchor
    monkeypatch.setitem(
        cfg_mod.DEFAULTS["profiles"],
        "_tmp_anchor_only",
        {"provider_chain": ["host_agent"], "align_mode": "anchor", "model": "large-v3"},
    )
    ws.manifest["profile"] = "_tmp_anchor_only"
    ws.manifest["align_mode"] = "anchor"
    ws.save_manifest()
    res_anchor = pipeline_cmd._impl_align(str(video), None)
    assert captured["aligner"] == "anchor"
    assert captured["model"] == "large-v3"
    assert captured["qwen_asr_model"] == "Qwen/Qwen3-ASR-0.6B"
    assert res_anchor["align_mode"] == "anchor"

    monkeypatch.setitem(
        cfg_mod.DEFAULTS["profiles"],
        "_tmp_anchor_only",
        {
            "provider_chain": ["host_agent"],
            "align_mode": "anchor",
            "model": "large-v3",
            "qwen_asr_model": "qwen3-asr-1.7b",
        },
    )
    pipeline_cmd._impl_align(str(video), None)
    assert captured["qwen_asr_model"] == "Qwen/Qwen3-ASR-1.7B"


def test_auto_aligner_and_singing_profile_defaults():
    from conftest import make_ir, make_segment

    from subhue.align import resolve_aligner

    for singing_prof in ("live_concert", "studio_mv", "live_concert_agent", "live_concert_local"):
        _, prof = cfg_mod.resolve_profile(cfg_mod.DEFAULTS, singing_prof)
        assert prof["aligner"] == "ctc"

    for speech_prof in ("speech", "podcast", "commentary", "variety_drama", "screencast", "short_clip"):
        _, prof = cfg_mod.resolve_profile(cfg_mod.DEFAULTS, speech_prof)
        assert prof["aligner"] == "qwen3"

    singing_ja = make_ir(segments=[make_segment("seg_0001", 0, 1000, "せーの", language="ja", kind="singing")])
    speech_ja = make_ir(segments=[make_segment("seg_0001", 0, 1000, "こんにちは", language="ja", kind="speech")])
    speech_other = make_ir(segments=[make_segment("seg_0001", 0, 1000, "sawubona", language="zu", kind="speech")])
    mixed_singing = make_ir(
        segments=[
            make_segment("seg_0001", 0, 1000, "a", language="ja", kind="singing"),
            make_segment("seg_0002", 1000, 2000, "b", language="ja", kind="speech"),
        ]
    )
    mixed_speech = make_ir(
        segments=[
            make_segment("seg_0001", 0, 1000, "a", language="ja", kind="singing"),
            make_segment("seg_0002", 1000, 2000, "b", language="ja", kind="speech"),
            make_segment("seg_0003", 2000, 3000, "c", language="ja", kind="speech"),
        ]
    )
    assert resolve_aligner(singing_ja, "auto") == "ctc"
    assert resolve_aligner(speech_ja, "auto") == "qwen3"
    assert resolve_aligner(speech_other, "auto") == "ctc"
    assert resolve_aligner(mixed_singing, "auto") == "ctc"
    assert resolve_aligner(mixed_speech, "auto") == "qwen3"
