from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from conftest import make_ir, make_media, make_segment

from subhue.align import cohere as cohere_align
from subhue.align import qwen3, run_alignment
from subhue.align import sofa as sofa_align
from subhue.cli.pipeline_cmd import _provider_for
from subhue.core import worker
from subhue.core.config import DEFAULTS, LOCAL_PROVIDER_ENVS
from subhue.core.runner import MODEL_REGISTRY
from subhue.core.workers import align_media
from subhue.core.workers import diarize as diarize_worker
from subhue.core.workers.diarize import (
    count_overlapping_turns,
    map_turns_to_segments,
    normalize_diarize_model,
    smooth_turns,
)
from subhue.media.vocal_sep import resolve_audio_separator_model
from subhue.providers import diarize as diarize_provider
from subhue.providers.base import ProviderContext, ProviderOutput, ProviderSegment
from subhue.providers.funasr_nano import FunAsrNanoProvider
from subhue.providers.moss_local import MossLocalProvider
from subhue.schema.response import EXIT_DEPENDENCY, SubhueError


def test_faster_whisper_turbo_and_no_condition_on_previous_text(monkeypatch):
    assert MODEL_REGISTRY["faster-whisper-large-v3-turbo"]["repo_id"] == "mobiuslabsgmbh/faster-whisper-large-v3-turbo"
    assert worker._FASTER_WHISPER_REPOS["large-v3-turbo"] == "mobiuslabsgmbh/faster-whisper-large-v3-turbo"
    assert worker._MODEL_PULL_NAMES["mobiuslabsgmbh/faster-whisper-large-v3-turbo"] == "faster-whisper-large-v3-turbo"

    captured_kwargs: dict[str, Any] = {}

    class FakeModel:
        def __init__(self, *args, **kwargs):
            pass

        def transcribe(self, audio, **kwargs):
            captured_kwargs.update(kwargs)
            return [], type("Info", (), {"language": "ja"})()

    import sys
    import types

    fake_fw = types.SimpleNamespace(WhisperModel=FakeModel)
    monkeypatch.setitem(sys.modules, "faster_whisper", fake_fw)
    monkeypatch.setattr("subhue.core.workers.asr._resolve_faster_whisper_model", lambda name: "fake-path")
    monkeypatch.setattr("subhue.core.workers.asr._load_wav_mono16", lambda path: [0.0] * 160)

    res = worker._task_transcribe_faster_whisper(
        {"audio_path": "fake.wav", "model": "large-v3-turbo", "language": "ja"}
    )
    assert res["model"] == "large-v3-turbo"
    assert captured_kwargs["condition_on_previous_text"] is False
    assert captured_kwargs["vad_filter"] is True

    worker._task_transcribe_faster_whisper(
        {"audio_path": "fake.wav", "model": "large-v3-turbo", "condition_on_previous_text": True}
    )
    assert captured_kwargs["condition_on_previous_text"] is True


def test_qwen3_default_window_tightened_for_timed_and_reference(monkeypatch):
    s1 = make_segment("seg_0001", 0, 10_000, "first", language="en")
    s2 = make_segment("seg_0002", 20_000, 30_000, "second", language="en")
    ir = make_ir(segments=[s1, s2], media=make_media(duration_ms=60_000))

    captured: dict[str, Any] = {}

    def fake_run_worker(extra, task, payload, cfg, timeout=3600):
        captured["payload"] = payload
        return {
            "results": [
                {"segment_id": "seg_0001", "words": [{"text": "first", "start_ms": 0, "end_ms": 1000}]},
                {"segment_id": "seg_0002", "words": [{"text": "second", "start_ms": 20_000, "end_ms": 21_000}]},
            ]
        }

    monkeypatch.setattr(qwen3, "run_worker", fake_run_worker)
    report = qwen3.align_with_qwen(ir, {}, audio_path="fake.wav")
    assert report["windows"] == 2
    assert "windows" in captured["payload"]

    # Coarse reference keeps 120s windowing instead of fragmenting placeholder equal-weight times.
    ref_ir = make_ir(segments=[s1, s2], media=make_media(duration_ms=60_000))
    ref_ir.source.provider = "reference"
    ref_report = qwen3.align_with_qwen(ref_ir, {}, audio_path="fake.wav")
    assert ref_report["windows"] == 1


def test_audio_separator_roformer_aliases():
    assert resolve_audio_separator_model("bs-roformer") == "model_bs_roformer_ep_317_sdr_12.9755.ckpt"
    assert resolve_audio_separator_model("mel-band-roformer") == "vocals_mel_band_roformer.ckpt"
    assert (
        resolve_audio_separator_model("melband-roformer-bleedless") == "mel_band_roformer_kim_ft2_bleedless_unwa.ckpt"
    )
    assert resolve_audio_separator_model("mdx") == "UVR-MDX-NET-Voc_FT.onnx"
    assert resolve_audio_separator_model("custom.ckpt") == "custom.ckpt"
    assert align_media._resolve_audio_separator_model("bs-roformer") == "model_bs_roformer_ep_317_sdr_12.9755.ckpt"


def test_cohere_standalone_forced_alignment(monkeypatch):
    assert "align_cohere" in worker.TASKS
    s1 = make_segment("seg_0001", 0, 2000, "Hello world", language="en")
    s1.ext["alignment_status"] = "coarse"
    ir = make_ir(segments=[s1])
    ir.source.provider = "reference"
    ir.media.duration_ms = 3000

    captured: dict[str, Any] = {}

    def fake_run_worker(extra, task, payload, cfg, timeout=3600):
        captured["extra"] = extra
        captured["task"] = task
        captured["payload"] = payload
        return {
            "results": [
                {
                    "segment_id": "seg_0001",
                    "words": [
                        {"text": "Hello", "start_ms": 200, "end_ms": 600},
                        {"text": "world", "start_ms": 620, "end_ms": 1100},
                    ],
                }
            ],
            "unaligned_words": [{"text": "ghost", "index": 2}],
            "alignment_errors": ["truncated tail"],
        }

    monkeypatch.setattr(cohere_align, "run_worker", fake_run_worker)
    report = run_alignment(ir, {}, aligner="cohere", audio_path="fake.wav")
    assert captured["extra"] == "local-asr"
    assert captured["task"] == "align_cohere"
    assert report["aligner"] == "cohere"
    assert report["aligned"] == 1
    assert report["unaligned_words"] == [{"text": "ghost", "index": 2}]
    assert report["warnings"] == ["truncated tail"]
    assert s1.ext["aligner"] == "cohere"
    assert (s1.start_ms, s1.end_ms) == (200, 1100)


def test_sofa_parsers_and_missing_config(tmp_path: Path):
    tg = """
    File type = "ooTextFile"
    Object class = "TextGrid"
    item [1]:
        class = "IntervalTier"
        name = "phones"
        intervals [1]:
            xmin = 0.0
            xmax = 0.1
            text = "sil"
        intervals [2]:
            xmin = 0.1
            xmax = 0.3
            text = "a"
    item [2]:
        class = "IntervalTier"
        name = "words"
        intervals [1]:
            xmin = 0.0
            xmax = 0.1
            text = "sp"
        intervals [2]:
            xmin = 0.1
            xmax = 0.55
            text = "la"
        intervals [3]:
            xmin = 0.55
            xmax = 1.2
            text = "la"
    """
    words = sofa_align.parse_textgrid(tg)
    assert words == [
        {"text": "la", "start_ms": 100, "end_ms": 550},
        {"text": "la", "start_ms": 550, "end_ms": 1200},
    ]

    htk = "0 1000000 sil\n1000000 5000000 ni\n5000000 9500000 hao\n"
    assert sofa_align.parse_htk_lab(htk) == [
        {"text": "ni", "start_ms": 100, "end_ms": 500},
        {"text": "hao", "start_ms": 500, "end_ms": 950},
    ]

    cmd_onnx = sofa_align._build_sofa_cmd("python", tmp_path, tmp_path / "m.onnx", tmp_path)
    assert "onnx_infer.py" in cmd_onnx[1]
    assert "--onnx" in cmd_onnx
    assert "--dictionary" not in cmd_onnx

    dict_file = tmp_path / "jp.txt"
    dict_file.write_text("a a\n", encoding="utf-8")
    cmd_onnx_dict = sofa_align._build_sofa_cmd("python", tmp_path, tmp_path / "m.onnx", tmp_path, dictionary=dict_file)
    assert "--dictionary" in cmd_onnx_dict
    assert cmd_onnx_dict[cmd_onnx_dict.index("--dictionary") + 1] == str(dict_file)

    cmd_ckpt = sofa_align._build_sofa_cmd("python", tmp_path, tmp_path / "m.ckpt", tmp_path, dictionary=dict_file)
    assert "infer.py" in cmd_ckpt[1]
    assert "--ckpt" in cmd_ckpt
    assert "--dictionary" in cmd_ckpt

    fake_model = tmp_path / "m.onnx"
    fake_model.write_bytes(b"ONNX")
    resolved_dir, resolved_model, _py, resolved_dict = sofa_align._resolve_sofa_config(
        {"models": {"sofa_dir": str(tmp_path), "sofa_model": str(fake_model), "sofa_dictionary": str(dict_file)}}
    )
    assert resolved_dir == tmp_path
    assert resolved_model == fake_model
    assert resolved_dict == dict_file

    with pytest.raises(SubhueError) as missing_dict_exc:
        sofa_align._resolve_sofa_config(
            {
                "models": {
                    "sofa_dir": str(tmp_path),
                    "sofa_model": str(fake_model),
                    "sofa_dictionary": str(tmp_path / "missing.txt"),
                }
            }
        )
    assert missing_dict_exc.value.error_code == "DEPENDENCY_MISSING"

    ir = make_ir(segments=[make_segment("seg_0001", 0, 1000, "la la", kind="singing")])
    with pytest.raises(SubhueError) as exc:
        run_alignment(ir, {}, aligner="sofa", audio_path=None)
    assert exc.value.error_code == "DEPENDENCY_MISSING"
    assert exc.value.exit_code == EXIT_DEPENDENCY

    degraded = run_alignment(ir, {}, aligner="sofa", audio_path=None, degrade=True)
    assert degraded["degraded"] is True


def test_nemotron_diarize_helpers_and_dispatch(tmp_path: Path, monkeypatch):
    assert MODEL_REGISTRY["nemotron-3-diarization"]["repo_id"] == "nvidia/Nemotron-3-Diarization"
    assert "diarize_nemotron" in worker.TASKS
    assert normalize_diarize_model("sortformer") == "nemotron-3-diarization"
    assert normalize_diarize_model("nemotron") == "nemotron-3-diarization"

    turns = [
        {"start_ms": 0, "end_ms": 3000, "speaker_id": "spk_0"},
        {"start_ms": 2000, "end_ms": 5000, "speaker_id": "spk_1"},
        {"start_ms": 5500, "end_ms": 7000, "speaker_id": "spk_0"},
    ]
    assert count_overlapping_turns(turns) == 1
    noisy = [
        {"start_ms": 100, "end_ms": 140, "speaker_id": "spk_0"},
        {"start_ms": 500, "end_ms": 600, "speaker_id": "spk_0"},
        {"start_ms": 680, "end_ms": 900, "speaker_id": "spk_0"},
    ]
    assert smooth_turns(noisy) == [{"start_ms": 500, "end_ms": 900, "speaker_id": "spk_0"}]
    seg_spks, speakers = map_turns_to_segments([(0, 1500), (2500, 4800)], turns)
    assert [s["speaker_id"] for s in seg_spks] == ["spk_0", "spk_1"]
    assert set(speakers) == {"spk_0", "spk_1"}

    captured: dict[str, Any] = {}

    def fake_run_worker(extra, task, payload, cfg, timeout=3600):
        captured["task"] = task
        captured["payload"] = payload
        return {"segment_speakers": seg_spks, "turns": turns, "speakers": speakers, "overlapping_turns": 1}

    monkeypatch.setattr(diarize_provider, "run_worker", fake_run_worker)
    res = diarize_provider.diarize_segments(
        tmp_path / "a.wav",
        [{"start_ms": 0, "end_ms": 1500}],
        DEFAULTS,
        model="sortformer",
    )
    assert captured["task"] == "diarize_nemotron"
    assert res["overlapping_turns"] == 1

    out = ProviderOutput(
        provider="cohere-asr",
        segments=[ProviderSegment(start_ms=0, end_ms=1500, text="hi")],
    )
    applied = diarize_provider.apply_diarization_to_output(
        out, {**res, "engine": "nemotron", "model": "nemotron-3-diarization"}
    )
    assert applied.report["diarization"]["overlapping_turns"] == 1
    assert hasattr(diarize_worker, "_task_diarize_nemotron")


def test_moss_local_and_funasr_nano_providers(tmp_path: Path, monkeypatch):
    audio = tmp_path / "sample.wav"
    audio.write_bytes(b"RIFF")

    assert MODEL_REGISTRY["moss-transcribe-diarize"]["repo_id"] == "OpenMOSS-Team/MOSS-Transcribe-Diarize"
    assert MODEL_REGISTRY["fun-asr-nano-2512"]["repo_id"] == "FunAudioLLM/Fun-ASR-Nano-2512-hf"
    assert LOCAL_PROVIDER_ENVS["moss-local"] == "local-asr"
    assert LOCAL_PROVIDER_ENVS["funasr-nano"] == "local-asr"
    assert "transcribe_moss_local" in worker.TASKS
    assert "transcribe_funasr_nano" in worker.TASKS

    moss_prov = _provider_for("moss-local", DEFAULTS)
    assert isinstance(moss_prov, MossLocalProvider)
    monkeypatch.setattr("subhue.providers.moss_local.prepare_analysis_audio", lambda ctx: (audio, False))
    monkeypatch.setattr(
        "subhue.providers.moss_local.run_worker",
        lambda extra, task, payload, cfg, timeout=0: {
            "segments": [
                {"start_ms": 0, "end_ms": 1500, "speaker_id": "spk_0", "text": "hello"},
                {"start_ms": 1600, "end_ms": 3000, "speaker_id": "spk_1", "text": "world"},
            ],
            "model": "OpenMOSS-Team/MOSS-Transcribe-Diarize",
        },
    )
    ctx = ProviderContext(
        cfg=DEFAULTS,
        profile={},
        workspace_dir=tmp_path,
        media_path=audio,
        media={"duration_ms": 3000},
        profile_name="podcast",
        project_dir=tmp_path,
        extra={"language": "en", "keyterms": ["Subhue"], "auto_color": True},
    )
    moss_out = moss_prov.transcribe(ctx)
    assert moss_out.provider == "moss-local"
    assert moss_out.capabilities["has_diarization"] is True
    assert len(moss_out.segments) == 2
    assert set(moss_out.speakers) == {"spk_0", "spk_1"}
    assert moss_out.speakers["spk_0"]["style"]["color"] != "#FFFFFF"

    nano_prov = _provider_for("funasr-nano", DEFAULTS)
    assert isinstance(nano_prov, FunAsrNanoProvider)
    monkeypatch.setattr("subhue.providers.funasr_nano.prepare_analysis_audio", lambda ctx: (audio, False))
    monkeypatch.setattr("subhue.providers.funasr_nano.diarize_provider_output", lambda ctx, a, out: out)
    monkeypatch.setattr(
        "subhue.providers.funasr_nano.run_worker",
        lambda extra, task, payload, cfg, timeout=0: {
            "segments": [{"start_ms": 0, "end_ms": 2000, "text": "こんにちは"}],
            "model": "FunAudioLLM/Fun-ASR-Nano-2512-hf",
        },
    )
    nano_out = nano_prov.transcribe(ctx)
    assert nano_out.provider == "funasr-nano"
    assert nano_out.segments[0].text == "こんにちは"


def test_align_pipeline_fixes_policy_diagnostics_and_stem_reuse(tmp_path: Path, monkeypatch):
    import copy

    from subhue.align import anchor as anchor_mod
    from subhue.align.helpers import window_segments
    from subhue.cli import align_cmd
    from subhue.core.config import DEFAULTS as CFG_DEFAULTS
    from subhue.core.workspace import Workspace
    from subhue.providers.base import prepare_analysis_audio
    from subhue.providers.qwen_asr import QwenAsrProvider

    # 1. window_segments splits on base language change when requested
    s_ja = make_segment("seg_0001", 0, 1000, "こんにちは", language="ja")
    s_en = make_segment("seg_0002", 1100, 2100, "hello world", language="en")
    wins = window_segments([s_ja, s_en], max_window_ms=60_000, split_by_language=True)
    assert [[s.id for s in w] for w in wins] == [["seg_0001"], ["seg_0002"]]

    # 2. qwen3 align sets ext["aligner"] = "qwen3"
    ir_q = make_ir(segments=[make_segment("seg_0001", 0, 1000, "hello", language="en")])
    monkeypatch.setattr(
        qwen3,
        "run_worker",
        lambda *_a, **_kw: {
            "results": [{"segment_id": "seg_0001", "words": [{"text": "hello", "start_ms": 0, "end_ms": 800}]}]
        },
    )
    qwen3.align_with_qwen(ir_q, {}, audio_path="fake.wav")
    assert ir_q.segments[0].ext["aligner"] == "qwen3"

    # 3. cohere emits warning for unsupported language (ru)
    ir_ru = make_ir(segments=[make_segment("seg_0001", 0, 1000, "привет", language="ru")])
    monkeypatch.setattr(
        cohere_align,
        "run_worker",
        lambda *_a, **_kw: {
            "results": [{"segment_id": "seg_0001", "words": [{"text": "привет", "start_ms": 0, "end_ms": 800}]}]
        },
    )
    rep_ru = cohere_align.align_with_cohere(ir_ru, {}, audio_path="fake.wav")
    assert any("ru" in w for w in rep_ru.get("warnings") or [])

    # 4. anchor & dtw accurately report interpolated when no anchor words match
    ir_a = make_ir(segments=[make_segment("seg_0001", 0, 1000, "unmatched", language="en")])
    monkeypatch.setattr(anchor_mod, "_run_local_asr", lambda *_a, **_kw: [])
    rep_a = anchor_mod.align_with_anchor(ir_a, {}, audio_path="fake.wav")
    assert rep_a["aligned"] == 0 and rep_a["interpolated"] == 1
    assert ir_a.segments[0].ext["alignment_status"] == "interpolated"
    rep_d = anchor_mod.align_with_dtw(ir_a, {}, audio_path="fake.wav")
    assert rep_d["aligned"] == 0 and rep_d["interpolated"] == 1
    assert ir_a.segments[0].ext["alignment_status"] == "interpolated"

    # 5. short-audio qwen3-asr warns when --language is omitted
    short_wav = tmp_path / "short.wav"
    short_wav.write_bytes(b"RIFF")
    monkeypatch.setattr("subhue.providers.qwen_asr.prepare_analysis_audio", lambda ctx: (short_wav, False))
    monkeypatch.setattr(
        "subhue.providers.qwen_asr.run_worker",
        lambda *_a, **_kw: {"raw": {"segments": [{"start_ms": 0, "end_ms": 1000, "text": "hi"}]}},
    )
    q_ctx = ProviderContext(
        cfg=copy.deepcopy(CFG_DEFAULTS),
        profile={},
        workspace_dir=tmp_path,
        media_path=short_wav,
        media={"duration_ms": 5000},
        profile_name="speech",
        project_dir=tmp_path,
        extra={},
    )
    q_out = QwenAsrProvider().transcribe(q_ctx)
    assert any("without explicit --language" in w for w in q_out.report.get("warnings") or [])

    # 6. prepare_analysis_audio invalidates cache when audio_stream_index changes
    proj = tmp_path / "proj"
    proj.mkdir()
    vid = proj / "multi.mp4"
    vid.write_bytes(b"VIDEO")
    extract_calls: list[int | None] = []

    def fake_extract(_src, dst, _cfg, **kw):
        extract_calls.append(kw.get("audio_stream_index"))
        Path(dst).parent.mkdir(parents=True, exist_ok=True)
        Path(dst).write_bytes(b"WAVDATA")
        return Path(dst)

    monkeypatch.setattr("subhue.providers.base.extract_audio", fake_extract)
    p_ctx = ProviderContext(
        cfg=copy.deepcopy(CFG_DEFAULTS),
        profile={},
        workspace_dir=proj,
        media_path=vid,
        media={"audio_stream_index": 0, "audio_start_offset_ms": 0},
        profile_name="speech",
        project_dir=proj,
    )
    prepare_analysis_audio(p_ctx)
    prepare_analysis_audio(p_ctx)
    p_ctx.media["audio_stream_index"] = 1
    prepare_analysis_audio(p_ctx)
    assert extract_calls == [0, 1]

    # 7. _impl_align: blocks auto->ctc under allow_noncommercial_models=false, reuses stem on audio-only,
    #    forwards unaligned_words, and does not pass Whisper 'small' to cohere
    monkeypatch.chdir(proj)
    (proj / "config.toml").write_text("[policies]\nallow_noncommercial_models = false\n", encoding="utf-8")
    ws = Workspace.create(proj, vid)
    ws.set_media(
        {
            "file_name": vid.name,
            "duration_ms": 5000,
            "has_video": False,
            "audio_stream_index": 0,
            "fingerprint": ws.manifest["video"]["fingerprint"],
        }
    )
    ir_sing = make_ir(segments=[make_segment("seg_0001", 0, 1000, "la", language="ja", kind="singing")])
    ws.write_stage("01_raw", ir_sing)
    ws.manifest["profile"] = "anime"  # aligner = "auto"
    ws.save_manifest()
    stem = ws.run_dir / "stems" / "vocals_stereo.wav"
    stem.parent.mkdir(parents=True, exist_ok=True)
    stem.write_bytes(b"STEM")

    seen: dict[str, Any] = {}

    def fake_prep_align(ws_arg, media_arg, cfg_arg, **kw):
        seen["want_vocal_sep"] = kw.get("want_vocal_sep")
        return {"wav": None, "intervals": [], "stems": {"reused": True}, "center_channel": False}

    def fake_run_align(ir_arg, cfg_arg, **kw):
        seen["aligner"] = kw.get("aligner")
        seen["model"] = kw.get("model")
        return {
            "aligner": kw.get("aligner"),
            "aligned": 1,
            "interpolated": 0,
            "unaligned_words": [{"text": "x"}],
            "bridged_singing_gaps": 2,
            "trimmed_tail_ms": 300,
        }

    monkeypatch.setattr(align_cmd, "_prepare_align_audio", fake_prep_align)
    monkeypatch.setattr(align_cmd, "run_alignment", fake_run_align)
    res_auto = align_cmd._impl_align(str(vid), None, aligner="auto")
    assert seen["want_vocal_sep"] is True  # reused stem even though has_video is False
    assert seen["aligner"] == "qwen3"  # auto->ctc intercepted and switched to qwen3
    assert res_auto["unaligned_word_count"] == 1
    assert res_auto["bridged_singing_gaps"] == 2
    assert res_auto["trimmed_tail_ms"] == 300

    # fast_draft has profile.model="small", which must not leak into cohere aligner
    ws.manifest["profile"] = "fast_draft"
    ws.save_manifest()
    align_cmd._impl_align(str(vid), None, aligner="cohere")
    assert seen["model"] is None
