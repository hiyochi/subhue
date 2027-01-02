from __future__ import annotations

import array
import io
import json
import math
import wave
from pathlib import Path
from typing import Any

import pytest

from subhue.cli import edit_cmd, pipeline_stages, plan_cmd, workspace_cmd
from subhue.cli.main import app
from subhue.cli.serve_cmd import run_serve_loop
from subhue.core.workspace import Workspace
from subhue.postprocess.prosody import extract_boundary_prosody_with_meta
from subhue.postprocess.resegment import (
    _score_word_boundaries,
    merge_short_segments,
    resegment_ir,
)
from subhue.postprocess.sbd import resolve_boundary_model_dir
from subhue.schema.ir import MediaInfo, Segment, SourceInfo, TranscriptIR, Word


def _write_wav(path: Path, samples: list[float], sr: int = 16000) -> None:
    arr = array.array("h", (max(-32767, min(32767, round(x * 32767.0))) for x in samples))
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(arr.tobytes())


def _make_ir(segments: list[Segment], *, language: str = "en", duration_ms: int = 20_000) -> TranscriptIR:
    return TranscriptIR(
        media=MediaInfo(
            path="demo.webm",
            file_name="demo.webm",
            duration_ms=duration_ms,
            display_width=1920,
            display_height=1080,
        ),
        source=SourceInfo(primary_language=language),
        segments=segments,
    )


def test_test_env_isolates_model_cache_by_default() -> None:
    assert resolve_boundary_model_dir() is None


def test_prosody_snr_attenuates_under_loud_bgm(tmp_path: Path) -> None:
    sr = 16000
    dur_s = 4
    n = sr * dur_s
    # Clean signal: quiet silence + clear speech tone.
    clean = [
        (0.45 * math.sin(2 * math.pi * 180 * i / sr))
        if (i // 8000) % 2 == 0
        else 0.002 * math.sin(2 * math.pi * 90 * i / sr)
        for i in range(n)
    ]
    clean_wav = tmp_path / "clean.wav"
    _write_wav(clean_wav, clean, sr)

    # Loud BGM signal: constant high noise floor + slightly louder tone.
    noisy = [
        0.35 * math.sin(2 * math.pi * 180 * i / sr) + (0.28 * math.sin(2 * math.pi * 310 * i / sr)) for i in range(n)
    ]
    noisy_wav = tmp_path / "noisy.wav"
    _write_wav(noisy_wav, noisy, sr)

    words = [Word(text=f"w{i}", start_ms=i * 500, end_ms=(i + 1) * 500) for i in range(8)]
    _f_clean, mode_c, meta_c = extract_boundary_prosody_with_meta(clean_wav, [words])
    _f_noisy, mode_n, meta_n = extract_boundary_prosody_with_meta(noisy_wav, [words])
    assert mode_c == "wav_rms_f0" and mode_n == "wav_rms_f0"
    assert meta_c["confidence"] > meta_n["confidence"]
    assert meta_n["confidence"] < 0.6

    # Confidence smoothly scales the energy_valley score in _score_word_boundaries.
    pair = [Word(text="aa", start_ms=0, end_ms=400), Word(text="bb", start_ms=400, end_ms=800)]
    s_full, _ = _score_word_boundaries(
        pair, ["aa", "bb"], pause_ms=450, prosody_features=[(0.0, 0.0), (1.0, 0.0)], prosody_confidence=1.0
    )
    s_low, _ = _score_word_boundaries(
        pair, ["aa", "bb"], pause_ms=450, prosody_features=[(0.0, 0.0), (1.0, 0.0)], prosody_confidence=0.2
    )
    assert s_full[1] > s_low[1] * 3.0


def test_shot_cut_fusion_steers_dp_boundary() -> None:
    words = [Word(text=f"tok{i}", start_ms=i * 450, end_ms=(i + 1) * 450) for i in range(6)]
    ir = _make_ir([Segment(id="seg_0001", start_ms=0, end_ms=2700, text=" ".join(w.text for w in words), words=words)])
    rep = resegment_ir(
        ir,
        max_duration_ms=1400,
        pause_ms=450,
        min_duration_ms=400,
        max_chars=40,
        use_boundary_model=False,
        use_prosody=False,
        shot_cuts=[1350],
    )
    assert rep["shot_cuts_used"] == 1
    assert [s.text for s in ir.segments] == ["tok0 tok1 tok2", "tok3 tok4 tok5"]

    scores, reasons = _score_word_boundaries(words, [w.text for w in words], pause_ms=450, shot_cuts=[1350])
    assert scores[3] >= 3.0
    assert reasons[3] == "shot_cut"


def test_wordless_neural_text_split_and_neural_merge_direction() -> None:
    long_text = "alpha beta gamma delta epsilon zeta eta theta iota kappa"
    seg = Segment(id="seg_0001", start_ms=0, end_ms=5000, text=long_text, words=[])
    ir = _make_ir([seg])

    def fake_scorer(tokens: list[str], _cjk: bool) -> list[tuple[float, float]]:
        return [(0.0, 0.9) if t == "epsilon" else (0.0, 0.0) for t in tokens]

    rep = resegment_ir(ir, max_chars=35, use_prosody=False, boundary_scorer=fake_scorer)
    assert rep["after_segments"] == 2
    assert ir.segments[0].text == "alpha beta gamma delta epsilon"
    assert ir.segments[0].ext.get("resegment_source") == "neural_text"
    assert ir.segments[1].text == "zeta eta theta iota kappa"

    # merge_short_segments prefers weaker neural boundary side when gaps are tied.
    s_prev = Segment(id="seg_1", start_ms=0, end_ms=1500, text="for Japanese")
    s_cur = Segment(id="seg_2", start_ms=1600, end_ms=1900, text="beginners")
    s_next = Segment(id="seg_3", start_ms=2000, end_ms=3500, text="because it works")
    merged, count = merge_short_segments(
        [s_prev, s_cur, s_next],
        min_duration_ms=650,
        min_words=2,
        boundary_probs_by_seg_end={
            "seg_1": (0.0, 0.01),  # tight bond -> merge here!
            "seg_2": (0.0, 0.80),  # strong clause break -> do NOT merge with s_next
            "seg_3": (0.95, 0.0),
        },
    )
    assert count == 1
    assert merged[0].text == "for Japanese beginners"
    assert merged[1].text == "because it works"


def test_metrics_instrumentation_drop_echoes_and_realign_stale(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    video = tmp_path / "essay.webm"
    video.write_bytes(b"fake video bytes")
    ws = Workspace.create(tmp_path, video)
    segs = [
        Segment(
            id="seg_0001",
            start_ms=0,
            end_ms=2000,
            text="Hello world",
            words=[Word(text="Hello", start_ms=0, end_ms=900), Word(text="world", start_ms=1000, end_ms=2000)],
        ),
        Segment(
            id="seg_0002",
            start_ms=2200,
            end_ms=4200,
            text="Second line here",
            words=[
                Word(text="Second", start_ms=2200, end_ms=2700),
                Word(text="line", start_ms=2800, end_ms=3400),
                Word(text="here", start_ms=3500, end_ms=4200),
            ],
        ),
        Segment(id="seg_0003", start_ms=4500, end_ms=6000, text="Bad echo token"),
        Segment(id="seg_0004", start_ms=6200, end_ms=8000, text="Elden Ring, FromSoftware, Hidetaka Miyazaki."),
    ]
    ws.write_stage("04_aligned", _make_ir(segs))
    ws.manifest["frozen"] = True
    ws.manifest["transcribe_report"] = {"keyterms_echoes": [{"seg_id": "seg_0003"}]}
    ws.save_manifest()

    # Granular resegment-prepare + resegment metrics
    pipeline_stages.impl_resegment(
        str(video), None, strategy="agent", prepare=True, use_boundary_model=False, use_prosody=False
    )
    edit_cmd._impl_view(str(video), None, compact=True)
    edit_cmd._impl_lint(str(video), None)
    plan_cmd._impl_verify(str(video), None)
    workspace_cmd._impl_cleanup(str(video), None, dry_run=True)

    events = ws.load_manifest().get("metrics", {}).get("events", [])
    stages = {e["stage"] for e in events}
    assert {"resegment-prepare", "view", "lint", "verify", "cleanup"}.issubset(stages)

    # drop-keyterm-echoes dry-run + real delete (works while frozen!)
    dry = edit_cmd._impl_drop_keyterm_echoes(str(video), None, dry_run=True)
    assert dry["deleted_count"] == 2
    assert {t["seg_id"] for t in dry["targets"]} == {"seg_0003", "seg_0004"}
    real = edit_cmd._impl_drop_keyterm_echoes(str(video), None, dry_run=False)
    assert real["deleted_count"] == 2
    after_ids = [s.id for s in ws.load_stage("04_aligned").segments]
    assert after_ids == ["seg_0001", "seg_0002"]

    # patch --realign-stale invokes scoped _impl_align in-process
    realign_calls: list[dict[str, Any]] = []

    def fake_align(*_args: Any, **kwargs: Any) -> dict[str, Any]:
        realign_calls.append(kwargs)
        return {"ok": True, "scoped": True, "realigned": 1}

    monkeypatch.setattr("subhue.cli.pipeline_cmd._impl_align", fake_align)
    ir_cur = ws.load_stage("04_aligned")
    patch_file = tmp_path / "p.json"
    patch_file.write_text(
        json.dumps(
            {
                "base_revision": ir_cur.revision,
                "mode": "proofread",
                "operations": [{"op": "set_text", "seg_id": "seg_0001", "text": "Completely replaced sentence here"}],
            }
        ),
        encoding="utf-8",
    )
    res = edit_cmd._impl_patch(str(video), None, str(patch_file), realign_stale=True)
    assert res["realign"]["ok"] is True
    assert realign_calls and realign_calls[0]["scoped"] is True and realign_calls[0]["only_stale"] is True


def test_serve_ndjson_loop_handles_commands_and_quit() -> None:
    inp = io.StringIO(
        json.dumps({"id": "1", "argv": ["--version"]}) + "\n" + json.dumps({"id": "2", "cmd": "quit"}) + "\n"
    )
    out = io.StringIO()
    handled = run_serve_loop(app, in_stream=inp, out_stream=out, keepalive=False)
    assert handled == 1
    lines = [json.loads(ln) for ln in out.getvalue().splitlines() if ln.strip()]
    assert lines[0]["ready"] is True
    assert lines[1]["id"] == "1" and lines[1]["ok"] is True and lines[1]["result"]["ok"] is True
    assert lines[2]["id"] == "2" and lines[2]["bye"] is True


def test_aux_score_cap_and_fast_cut_shot_attenuation() -> None:
    # Co-occurring comma + full valley + full reset + shot cut must cap aux bonus at <= 1.5.
    words_punct = [Word(text="Overall,", start_ms=0, end_ms=640), Word(text="next", start_ms=660, end_ms=980)]
    s_base, _ = _score_word_boundaries(words_punct, ["Overall,", "next"], pause_ms=450)
    s_stacked, _ = _score_word_boundaries(
        words_punct,
        ["Overall,", "next"],
        pause_ms=450,
        prosody_features=[(0.0, 0.0), (1.0, 1.0)],
        shot_cuts=[650],
    )
    assert s_stacked[1] - s_base[1] <= 1.51

    # Without punctuation, full valley + full reset + shot cut caps at <= 4.0.
    words_plain = [Word(text="aa", start_ms=0, end_ms=400), Word(text="bb", start_ms=420, end_ms=820)]
    p_base, _ = _score_word_boundaries(words_plain, ["aa", "bb"], pause_ms=450)
    p_stacked, _ = _score_word_boundaries(
        words_plain,
        ["aa", "bb"],
        pause_ms=450,
        prosody_features=[(0.0, 0.0), (1.0, 1.0)],
        shot_cuts=[410],
    )
    assert p_stacked[1] - p_base[1] <= 4.01

    # Fast-cut density (> 1.2 cuts/sec) attenuates shot bonus down to ~20% of slow-cut value.
    words_stream = [Word(text=f"w{i}", start_ms=i * 500, end_ms=(i + 1) * 500) for i in range(6)]
    toks = [w.text for w in words_stream]
    slow_scores, _ = _score_word_boundaries(words_stream, toks, pause_ms=450, shot_cuts=[1500])
    fast_cuts = [i * 250 for i in range(1, 12)]  # ~3.7 cuts/sec over 3.0s
    fast_scores, _ = _score_word_boundaries(words_stream, toks, pause_ms=450, shot_cuts=fast_cuts)
    assert slow_scores[3] >= 3.0
    assert fast_scores[3] < slow_scores[3] * 0.35
