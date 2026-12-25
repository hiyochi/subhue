from __future__ import annotations

from types import SimpleNamespace

import pytest
from conftest import make_ir, make_segment

from subhue.align import qwen3
from subhue.core import runner, worker


def test_runner_sets_hf_hub_cache_and_respects_endpoint(tmp_path, monkeypatch):
    fake_py = tmp_path / "envs" / "align-qwen" / ("Scripts/python.exe" if runner.os.name == "nt" else "bin/python")
    fake_py.parent.mkdir(parents=True)
    fake_py.write_text("", encoding="utf-8")
    captured_env: dict[str, str] = {}

    def fake_run(cmd, input, capture_output, env, timeout, **_kwargs):
        captured_env.update(env)
        return SimpleNamespace(returncode=0, stdout=b'{"ok": true}\n', stderr=b"")

    monkeypatch.setattr(runner.subprocess, "run", fake_run)
    monkeypatch.setenv("HF_ENDPOINT", "https://huggingface.co")
    cache_dir = tmp_path / "cache"
    cfg = {
        "models": {
            "env_root": str(tmp_path / "envs"),
            "cache_dir": str(cache_dir),
            "hf_endpoint": "https://hf-mirror.com",
        }
    }
    res = runner.run_worker("align-qwen", "align_qwen", {}, cfg)
    assert res == {"ok": True}
    assert captured_env["HF_ENDPOINT"] == "https://huggingface.co"
    assert captured_env["HF_HUB_CACHE"] == str(cache_dir)
    assert captured_env["HF_HOME"] == str(cache_dir)


def test_worker_qwen_helpers():
    assert worker._qwen_language_name("ja") == "Japanese"
    assert worker._qwen_language_name("zh-CN") == "Chinese"
    assert worker._qwen_language_name(None) is None
    items = [SimpleNamespace(text="せー", start_time=0.5, end_time=1.2)]
    res = SimpleNamespace(items=items)
    assert worker._align_items_to_dicts(res, offset_ms=1000) == [{"text": "せー", "start_ms": 1500, "end_ms": 2200}]


def test_align_with_qwen_joint_window_and_collapsed_guard(monkeypatch):
    s1 = make_segment("seg_0001", 0, 2000, "Hello world", language="en")
    s1.ext["alignment_status"] = "coarse"
    s2 = make_segment("seg_0002", 2000, 4000, "Second line", language="en")
    s2.ext["alignment_status"] = "coarse"
    ir = make_ir(segments=[s1, s2])
    ir.source.provider = "reference"
    ir.media.duration_ms = 5000

    captured_payload: dict[str, object] = {}

    def fake_run_worker(extra, task, payload, cfg, timeout=3600):
        captured_payload.update(payload)
        return {
            "results": [
                {
                    "segment_id": "seg_0001",
                    "words": [
                        {"text": "Hello", "start_ms": 400, "end_ms": 900},
                        {"text": "world", "start_ms": 900, "end_ms": 1500},
                    ],
                },
                {
                    "segment_id": "seg_0002",
                    "words": [
                        {"text": "Second", "start_ms": 4000, "end_ms": 4000},
                        {"text": "line", "start_ms": 4000, "end_ms": 4000},
                    ],
                },
            ]
        }

    monkeypatch.setattr(qwen3, "run_worker", fake_run_worker)
    report = qwen3.align_with_qwen(ir, {}, audio_path="fake.wav")
    assert captured_payload["joint_window"] is True
    assert captured_payload["window_start_ms"] == 0
    assert captured_payload["window_end_ms"] == 5000
    assert report["aligned"] == 1
    assert report["interpolated"] == 1
    # s1 bounds updated from real aligned words
    assert (s1.start_ms, s1.end_ms) == (400, 1500)
    assert s1.ext["alignment_status"] == "aligned"
    # s2 collapsed span flagged interpolated instead of invisible 0ms subtitle
    assert s2.ext["alignment_status"] == "interpolated"
    assert s2.ext["align_note"] == "collapsed_span"


def test_assign_segments_to_chunks_and_repair_collapsed():
    segs = [
        make_segment("seg_0001", 0, 1000, "せーのでできた", language="ja"),
        make_segment("seg_0002", 1000, 2000, "キラキラ", language="ja"),
        make_segment("seg_0003", 2000, 3000, "世界はひとつになる", language="ja"),
        make_segment("seg_0004", 3000, 4000, "フェスティバルだ", language="ja"),
    ]
    chunks = [
        {"start_ms": 0, "end_ms": 12000, "text": "せーのでできたキラキラ"},
        {"start_ms": 12000, "end_ms": 24000, "text": "世界は一つになるフェスティバル"},
    ]
    assert qwen3.assign_segments_to_chunks(segs, chunks, language="ja") == [0, 0, 1, 1]

    # Repair a contiguous collapsed run [1, 2] between reliable neighbors [0..1000] and [4000..5000]
    segs[0].start_ms, segs[0].end_ms = 0, 1000
    segs[3].start_ms, segs[3].end_ms = 4000, 5000
    qwen3.repair_collapsed_segments(segs, [1, 2], media_duration_ms=5000)
    assert segs[1].start_ms == 1000
    assert segs[1].end_ms > segs[1].start_ms
    assert segs[2].start_ms == segs[1].end_ms
    assert segs[2].end_ms == 4000
    assert segs[1].ext["align_note"] == "collapsed_span"
    assert segs[2].ext["align_note"] == "collapsed_span"

    # Zero-gap collapsed segment borrows a modest slice from long immediate neighbors
    z_segs = [
        make_segment("seg_0001", 0, 5000, "long previous line", language="en"),
        make_segment("seg_0002", 5000, 5000, "collapsed", language="en"),
        make_segment("seg_0003", 5000, 10000, "long next line", language="en"),
    ]
    qwen3.repair_collapsed_segments(z_segs, [1], media_duration_ms=10000)
    assert z_segs[1].end_ms - z_segs[1].start_ms >= 600
    assert z_segs[0].end_ms == z_segs[1].start_ms
    assert z_segs[1].end_ms == z_segs[2].start_ms
    assert z_segs[0].end_ms - z_segs[0].start_ms >= 1500
    assert z_segs[2].end_ms - z_segs[2].start_ms >= 1500
    assert z_segs[1].ext["align_note"] == "collapsed_span"


def test_prepare_align_audio_separates_vocal_stem_cache(tmp_path, monkeypatch):
    import os

    from subhue.cli import pipeline_cmd
    from subhue.core.workspace import Workspace

    video = tmp_path / "song.mp4"
    video.write_bytes(b"SONG" + b"0" * 32)
    ws = Workspace.create(tmp_path, video)
    media = {"audio_stream_index": 0, "audio_start_offset_ms": 0}
    chunks = ws.run_dir / "chunks"
    chunks.mkdir(parents=True, exist_ok=True)
    mixed_wav = chunks / "align_16k.wav"
    mixed_wav.write_bytes(b"MIXED")

    stems_wav = ws.run_dir / "stems" / "vocals_stereo.wav"
    stems_wav.parent.mkdir(parents=True, exist_ok=True)
    stems_wav.write_bytes(b"VOCALS")

    extracted: list[tuple[str, str]] = []

    def fake_sep(run_dir, vid, cfg, offset_ms=0, audio_stream_index=None):
        return {"path": str(stems_wav), "cached": True}

    def fake_extract(source, out, cfg, **kwargs):
        out.write_bytes(b"EXTRACTED")
        extracted.append((str(source), out.name))
        return out

    monkeypatch.setattr(pipeline_cmd, "separate_vocals", fake_sep)
    monkeypatch.setattr(pipeline_cmd, "extract_audio", fake_extract)
    monkeypatch.setattr(pipeline_cmd, "detect_speech_intervals_auto", lambda p, c: [])

    res = pipeline_cmd._prepare_align_audio(ws, media, {}, want_vocal_sep=True)
    assert res["wav"].name == "align_16k_vocals.wav"
    assert extracted == [(str(stems_wav), "align_16k_vocals.wav")]

    # Updating the stem file invalidates the cached align_16k_vocals.wav
    future = stems_wav.stat().st_mtime + 10
    os.utime(stems_wav, (future, future))
    extracted.clear()
    pipeline_cmd._prepare_align_audio(ws, media, {}, want_vocal_sep=True)
    assert extracted == [(str(stems_wav), "align_16k_vocals.wav")]


def test_bridge_singing_gaps_preserves_rest_and_bridges_active(tmp_path):
    import math
    import struct
    import wave

    wav_path = tmp_path / "vocals.wav"
    sr = 16000
    # 0..1s loud, 1.0..1.35s silence (rest), 1.35..2.5s loud (continuous through 2.0-2.4s gap)
    samples = []
    for i in range(int(sr * 3.0)):
        t = i / sr
        amp = 0.0 if (1.0 <= t < 1.35) else 0.18
        samples.append(int(amp * 32767 * math.sin(2 * math.pi * 440 * t)))
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(struct.pack("<" + "h" * len(samples), *samples))

    s1 = make_segment("seg_0001", 0, 1000, "A", kind="singing")
    s2 = make_segment("seg_0002", 1350, 2000, "B", kind="singing")
    s3 = make_segment("seg_0003", 2400, 3000, "C", kind="singing")
    bridged = qwen3.bridge_singing_gaps([s1, s2, s3], wav_path)
    assert bridged == 1
    assert s1.end_ms == 1000  # true rest preserved
    assert s2.end_ms == 2400  # active singing gap bridged


def test_trim_singing_tail_and_ctc_romanization(tmp_path):
    import math
    import struct
    import wave

    from subhue.align.ctc import _romanize_for_mms
    from subhue.postprocess.linter import lint_ir

    wav_path = tmp_path / "tail.wav"
    sr = 16000
    # 0..3.0s singing, 3.0..8.0s quiet cheer/silence tail
    samples = []
    for i in range(int(sr * 8.0)):
        t = i / sr
        amp = 0.20 if t < 3.0 else 0.005
        samples.append(int(amp * 32767 * math.sin(2 * math.pi * 440 * t)))
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(struct.pack("<" + "h" * len(samples), *samples))

    seg = make_segment(
        "seg_0001",
        0,
        8000,
        "フェスティバルだ！",
        kind="singing",
        words=[{"text": "a", "start_ms": 0, "end_ms": 8000}],
    )
    saved = qwen3.trim_singing_tail([seg], wav_path)
    assert saved >= 4000
    assert 3000 <= seg.end_ms <= 3600
    assert seg.words[0].end_ms == seg.end_ms

    # Romanization produces lowercase ASCII accepted by MMS_FA
    rom_ja = _romanize_for_mms("手を鳴らして", "ja")
    assert rom_ja and all("a" <= ch <= "z" or ch == "'" for ch in rom_ja)
    rom_zh = _romanize_for_mms("你好世界", "zh")
    assert rom_zh and all("a" <= ch <= "z" or ch == "'" for ch in rom_zh)

    # Linter flags ALIGN_COLLAPSED, ALIGN_LONG_CUE, and LOW_CPS
    s_col = make_segment("seg_0001", 0, 1000, "test", kind="singing")
    s_col.ext["align_note"] = "collapsed_span"
    s_long = make_segment("seg_0002", 1000, 9000, "long line", kind="singing")
    s_slow = make_segment("seg_0003", 9000, 13000, "hi", kind="speech")
    res = lint_ir(make_ir(segments=[s_col, s_long, s_slow]))
    codes = {i["code"] for i in res["issues"]}
    assert {"ALIGN_COLLAPSED", "ALIGN_LONG_CUE", "LOW_CPS"}.issubset(codes)


def test_align_with_qwen_snaps_coarse_multimodal_bounds(monkeypatch):
    # host_agent / gemini / moss drafts carry rough segment bounds without alignment_status="coarse".
    s1 = make_segment("seg_0001", 26700, 28500, "渡瀬からは、ズバリ", language="ja")
    s2 = make_segment("seg_0002", 28500, 30800, "「序章」です。", language="ja")
    ir = make_ir(segments=[s1, s2])
    ir.source.provider = "host_agent"
    ir.media.duration_ms = 35000

    def fake_run_worker(extra, task, payload, cfg, timeout=3600):
        return {
            "results": [
                {
                    "segment_id": "seg_0001",
                    "words": [
                        {"text": "渡瀬からは", "start_ms": 27200, "end_ms": 27968},
                        {"text": "ズバリ", "start_ms": 28608, "end_ms": 28960},
                    ],
                },
                {
                    "segment_id": "seg_0002",
                    "words": [
                        {"text": "序章", "start_ms": 30144, "end_ms": 30560},
                        {"text": "です", "start_ms": 30560, "end_ms": 30800},
                    ],
                },
            ]
        }

    monkeypatch.setattr(qwen3, "run_worker", fake_run_worker)
    # Speech intervals cover the actual spoken words (not the rough draft gap).
    report = qwen3.align_with_qwen(
        ir,
        {},
        audio_path="fake.wav",
        speech_intervals=[(27200, 28000), (28600, 28980), (30140, 30820)],
    )
    assert report["aligned"] == 2
    assert (s1.start_ms, s1.end_ms) == (27200, 28960)
    assert (s2.start_ms, s2.end_ms) == (30144, 30800)
    # Word past rough draft end_ms (28500) must not be crushed back.
    assert (s1.words[-1].start_ms, s1.words[-1].end_ms) == (28608, 28960)


def test_align_with_ctc_snaps_coarse_bounds_and_splits_overlaps(monkeypatch):
    from subhue.align import ctc

    s1 = make_segment("seg_0001", 0, 2000, "abc", language="en")
    s2 = make_segment("seg_0002", 2000, 4000, "def", language="en")
    ir = make_ir(segments=[s1, s2])
    ir.source.provider = "moss"
    ir.media.duration_ms = 5000

    def fake_run_worker(extra, task, payload, cfg, timeout=3600):
        return {
            "results": [
                {"segment_id": "seg_0001", "words": [{"text": "abc", "start_ms": 400, "end_ms": 2200}]},
                {"segment_id": "seg_0002", "words": [{"text": "def", "start_ms": 1800, "end_ms": 3400}]},
            ]
        }

    monkeypatch.setattr(ctc, "run_worker", fake_run_worker)
    report = ctc.align_with_ctc(ir, {}, audio_path="fake.wav")
    assert report["aligned"] == 2
    assert (s1.start_ms, s1.end_ms) == (400, 2000)
    assert (s2.start_ms, s2.end_ms) == (2000, 3400)


@pytest.mark.parametrize("backend", ["qwen", "ctc"])
def test_alignment_worker_loads_backend_once_for_multiple_windows(monkeypatch, backend):
    from subhue.core.workers import align_media

    calls = []
    loads = []

    def align(window):
        calls.append(window)
        return {"results": [{"segment_id": window["items"][0]["segment_id"], "words": []}]}

    def load(*args):
        loads.append(args)
        return align

    monkeypatch.setattr(align_media, f"_load_{backend}_aligner", load)
    task = align_media._task_align_qwen if backend == "qwen" else align_media._task_ctc_align
    windows = [{"items": [{"segment_id": segment_id}]} for segment_id in ("s0", "s1", "s2")]
    assert task({"windows": windows})["results"] == [
        {"segment_id": segment_id, "words": []} for segment_id in ("s0", "s1", "s2")
    ]
    assert len(loads) == 1
    assert calls == windows
