from __future__ import annotations

from pathlib import Path

import pytest

from subhue.cli.common import record_stage_metric
from subhue.cli.edit_cmd import _impl_waive
from subhue.cli.pipeline_cmd import _prepare_align_audio
from subhue.cli.pipeline_stages import impl_prefetch_shots, impl_refine_timing, resolve_shots_cached
from subhue.cli.workspace_cmd import _impl_stats
from subhue.core.cache import load_shared_shots, save_shared_shots
from subhue.core.workspace import Workspace
from subhue.media.ffmpeg import detect_shots
from subhue.postprocess.linter import lint_ir
from subhue.providers.base import _write_audio_cache_sig
from subhue.schema.ir import MediaInfo, Segment, SourceInfo, TranscriptIR, Word


def _make_ir(segments: list[Segment], *, duration_ms: int = 120_000) -> TranscriptIR:
    return TranscriptIR(
        media=MediaInfo(
            file_name="essay.webm",
            has_video=True,
            duration_ms=duration_ms,
            display_width=1920,
            display_height=1080,
            aspect_profile="landscape",
        ),
        source=SourceInfo(provider="qwen3-asr", model="qwen3-asr-1.7b", primary_language="en"),
        segments=segments,
    )


def test_detect_shots_fps_param_and_full_fps_option(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: list[list[str]] = []

    class _Proc:
        stderr = "lavfi.scd.time=2.0\n"

    def _fake_run(_cfg, _tool, args, timeout=0):
        captured.append(list(args))
        return _Proc()

    monkeypatch.setattr("subhue.media.ffmpeg.run_binary", _fake_run)
    assert detect_shots("a.mp4", {}) == [2000]
    vf_default = captured[-1][captured[-1].index("-vf") + 1]
    assert vf_default == "fps=10,scale=320:-2,scdet=threshold=5.0,metadata=print"
    assert "-threads" in captured[-1]

    assert detect_shots("a.mp4", {}, fps=0) == [2000]
    vf_full = captured[-1][captured[-1].index("-vf") + 1]
    assert vf_full == "scale=320:-2,scdet=threshold=5.0,metadata=print"


def test_shared_shots_cache_reused_across_runs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    video = tmp_path / "essay.webm"
    video.write_bytes(b"video-content-bytes-123456")
    ws1 = Workspace.create(tmp_path, video, run_name="run1")
    ws2 = Workspace.create(tmp_path, video, run_name="run2")

    calls = 0

    def _fake_detect(_path, _cfg, **_kwargs):
        nonlocal calls
        calls += 1
        return [1500, 4200, 9800]

    monkeypatch.setattr("subhue.cli.pipeline_stages.detect_shots", _fake_detect)

    pts1, cached1, scope1, _ms1, dirty1 = resolve_shots_cached(ws1, {}, video, cache_data={})
    assert pts1 == [1500, 4200, 9800]
    assert cached1 is False
    assert scope1 == "computed"
    assert dirty1 is True
    assert calls == 1

    # A brand new run for the same video hits the cross-run shared shots cache without re-running ffmpeg.
    pts2, cached2, scope2, _ms2, dirty2 = resolve_shots_cached(ws2, {}, video, cache_data={})
    assert pts2 == [1500, 4200, 9800]
    assert cached2 is True
    assert scope2 == "shared"
    assert dirty2 is True
    assert calls == 1


def test_shared_shots_save_and_load_roundtrip(tmp_path: Path) -> None:
    assert load_shared_shots(tmp_path, fingerprint="abc12345", size=100, mtime_ns=999) is None
    saved = save_shared_shots(tmp_path, [100, 500], fingerprint="abc12345", size=100, mtime_ns=999)
    assert saved is not None and saved.is_file()
    assert load_shared_shots(tmp_path, fingerprint="abc12345", size=100, mtime_ns=999) == [100, 500]
    # Different fps parameter produces a distinct cache key.
    assert load_shared_shots(tmp_path, fingerprint="abc12345", size=100, mtime_ns=999, fps=0) is None


def test_prefetch_shots_and_refine_timing_record_breakdown(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    video = tmp_path / "essay.webm"
    video.write_bytes(b"fake-video-bytes")
    ws = Workspace.create(tmp_path, video)
    ws.set_media({"has_video": True, "is_vfr": False, "duration_ms": 60_000, "video_path": str(video)})
    ir = _make_ir([Segment(id="seg_0001", start_ms=1000, end_ms=3000, text="Hello world.")])
    ws.write_stage("04_aligned", ir)

    calls = 0

    def _fake_detect(_path, _cfg, **_kwargs):
        nonlocal calls
        calls += 1
        return [1020, 3050]

    monkeypatch.setattr("subhue.cli.pipeline_stages.detect_shots", _fake_detect)

    pref = impl_prefetch_shots(str(video), None)
    assert pref["ok"] is True
    assert pref["shot_cuts"] == 2
    assert pref["shots_cached"] is False
    assert pref["shots_cache_scope"] == "computed"

    ref = impl_refine_timing(str(video), None)
    assert ref["ok"] is True
    assert ref["shots_cached"] is True
    assert ref["shots_cache_scope"] == "run"
    assert "shots_ms" in ref
    assert "vad_ms" in ref
    assert "refine_ms" in ref
    assert calls == 1

    stats = _impl_stats(str(video), None)
    assert stats["stages"]["refine-timing"]["shots_cached"] is True
    assert stats["stages"]["refine-timing"]["shots_cache_scope"] == "run"


def test_prepare_align_audio_reuses_matching_analysis_wav(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    video = tmp_path / "essay.webm"
    video.write_bytes(b"fake-video-bytes")
    ws = Workspace.create(tmp_path, video)
    media_dir = ws.run_dir / "chunks" / "media"
    media_dir.mkdir(parents=True, exist_ok=True)
    analysis_wav = media_dir / "analysis_16k.wav"
    analysis_wav.write_bytes(b"RIFFfakewavbytes")
    st = video.stat()
    _write_audio_cache_sig(
        analysis_wav,
        {
            "source": str(video.resolve()),
            "size": st.st_size,
            "mtime_ns": st.st_mtime_ns,
            "audio_stream_index": None,
            "offset_ms": 0,
            "center": False,
            "dynaudnorm": True,
        },
    )

    extracted = 0

    def _fail_extract(*_args, **_kwargs):
        nonlocal extracted
        extracted += 1
        raise AssertionError("extract_audio should not be called when analysis_16k.wav matches")

    monkeypatch.setattr("subhue.cli.pipeline_cmd.extract_audio", _fail_extract)
    monkeypatch.setattr("subhue.cli.pipeline_cmd.detect_speech_intervals_auto", lambda *_a, **_k: [(0, 2000)])

    prep = _prepare_align_audio(
        ws,
        {"audio_start_offset_ms": 0, "audio_stream_index": None},
        {},
        want_vocal_sep=False,
    )
    assert extracted == 0
    assert prep["audio_reused"] is True
    assert prep["audio_extract_ms"] == 0
    assert prep["wav"] == analysis_wav


def test_waive_command_waives_and_clears_warnings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    video = tmp_path / "essay.webm"
    video.write_bytes(b"fake-video-bytes")
    ws = Workspace.create(tmp_path, video)
    seg = Segment(
        id="seg_0010",
        start_ms=1000,
        end_ms=5000,
        text="and I paused",
        words=[
            Word(text="and", start_ms=1000, end_ms=1200),
            Word(text="I", start_ms=4200, end_ms=4400),
            Word(text="paused", start_ms=4500, end_ms=5000),
        ],
    )
    ws.write_stage("06_translated", _make_ir([seg]))

    res = _impl_waive(
        str(video),
        None,
        seg_ids=["seg_0010"],
        codes=["INTERNAL_WORD_GAP"],
        reason="natural dramatic pause",
    )
    assert res["ok"] is True
    assert res["accepted_reviews"] == 1
    assert res["counts"]["warning"] == 0

    cleared = _impl_waive(
        str(video),
        None,
        seg_ids=["seg_0010"],
        codes=["INTERNAL_WORD_GAP"],
        clear=True,
    )
    assert cleared["ok"] is True
    assert cleared["counts"]["warning"] >= 1


def test_stats_diagnose_and_all_runs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    v1 = tmp_path / "one.webm"
    v2 = tmp_path / "two.webm"
    v1.write_bytes(b"video-one-data")
    v2.write_bytes(b"video-two-data")
    ws1 = Workspace.create(tmp_path, v1)
    ws2 = Workspace.create(tmp_path, v2)

    record_stage_metric(
        ws1,
        "refine-timing",
        duration_ms=200_000,
        media_duration_ms=600_000,
        extra={"shots_ms": 195_000, "shots_cached": False, "vad_ms": 4_000, "refine_ms": 1_000},
    )
    record_stage_metric(
        ws1,
        "align",
        duration_ms=15_000,
        media_duration_ms=600_000,
        extra={"model_load_ms": 8_000, "inference_ms": 4_000, "audio_extract_ms": 3_000, "audio_reused": False},
    )
    record_stage_metric(
        ws2,
        "transcribe",
        duration_ms=100_000,
        media_duration_ms=600_000,
        extra={"inference_ms": 60_000, "model_load_ms": 5_000, "worker_ms": 85_000},
    )

    diag1 = _impl_stats(str(v1), None, diagnose=True)
    codes1 = {d["code"] for d in diag1["diagnostics"]}
    assert "REFINE_SHOTS_BOTTLENECK" in codes1
    assert "ALIGN_MODEL_LOAD_OVERHEAD" in codes1
    assert "ALIGN_AUDIO_REEXTRACTED" in codes1

    all_res = _impl_stats(all_runs=True, diagnose=True)
    assert all_res["run_count"] == 2
    assert all_res["totals"]["cli_total_ms"] == 315_000
    assert all_res["totals"]["by_stage_ms"]["refine-timing"] == 200_000
    assert all_res["totals"]["by_stage_ms"]["transcribe"] == 100_000


def test_lint_keyterms_echo_explicit_and_tail_heuristic() -> None:
    segs = [
        Segment(id="seg_0001", start_ms=0, end_ms=3000, text="Welcome back to the essay about game design."),
        Segment(id="seg_0002", start_ms=3100, end_ms=6000, text="Thanks for watching, subscribing, and sharing."),
        Segment(id="seg_0003", start_ms=6100, end_ms=9000, text="This really changed how I view difficulty curves."),
        Segment(
            id="seg_0004",
            start_ms=9500,
            end_ms=12000,
            text="Elden Ring, FromSoftware, Hidetaka Miyazaki, Dark Souls.",
        ),
    ]
    res = lint_ir(_make_ir(segs))
    echo_ids = [i["seg_id"] for i in res["issues"] if i["code"] == "KEYTERMS_ECHO"]
    assert echo_ids == ["seg_0004"]

    res_explicit = lint_ir(_make_ir(segs), echo_seg_ids={"seg_0002"})
    explicit_ids = {i["seg_id"] for i in res_explicit["issues"] if i["code"] == "KEYTERMS_ECHO"}
    assert explicit_ids == {"seg_0002", "seg_0004"}


def test_worker_serve_model_cache_lifecycle() -> None:
    from subhue.core.workers.common import clear_model_cache, get_cached_model, put_cached_model, set_serve_mode

    clear_model_cache()
    set_serve_mode(False)
    obj1 = object()
    put_cached_model("align_qwen", ("m1", "cpu", "fp32"), obj1)
    assert get_cached_model("align_qwen", ("m1", "cpu", "fp32")) is None

    set_serve_mode(True)
    try:
        put_cached_model("align_qwen", ("m1", "cpu", "fp32"), obj1)
        assert get_cached_model("align_qwen", ("m1", "cpu", "fp32")) is obj1
        obj2 = object()
        put_cached_model("align_qwen", ("m2", "cpu", "fp32"), obj2)
        assert get_cached_model("align_qwen", ("m1", "cpu", "fp32")) is None
        assert get_cached_model("align_qwen", ("m2", "cpu", "fp32")) is obj2
    finally:
        set_serve_mode(False)
    set_serve_mode(True)
    try:
        assert get_cached_model("align_qwen", ("m2", "cpu", "fp32")) is None
    finally:
        set_serve_mode(False)


def test_apply_cps_relief_extends_into_silence_without_overlap() -> None:
    from subhue.postprocess.layout import apply_cps_relief

    s1 = Segment(
        id="seg_0001",
        start_ms=1000,
        end_ms=1500,
        text="Non Non Biyori",
        translations={"zh-CN": "悠哉日常大王"},  # 6 CJK chars in 0.5s = 12 CPS > 10 CPS -> needs 0.6s (end=1600)
    )
    s2 = Segment(
        id="seg_0002",
        start_ms=2500,
        end_ms=2900,
        text="Duskbloods",
        translations={
            "zh-CN": "黄昏血族新作预告"
        },  # 8 chars in 0.4s = 20 CPS -> needs 0.8s, capped by s3.start_ms - 40
    )
    s3 = Segment(
        id="seg_0003",
        start_ms=3050,
        end_ms=5000,
        text="Next line.",
        translations={"zh-CN": "下一句"},
    )
    ir = _make_ir([s1, s2, s3], duration_ms=10_000)
    rep = apply_cps_relief(ir, target_language="zh-CN", max_extend_ms=1000, min_gap_ms=40)
    assert rep["extended_segments"] == 2
    assert s1.end_ms == 1600
    assert s2.end_ms == 3010
    assert s1.translations["zh-CN"] == "悠哉日常大王"
    assert s3.start_ms == 3050


def test_gc_reports_shared_shots_cache_and_cleanup_minimal_retention(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from subhue.cli.workspace_cmd import _impl_cleanup, _impl_gc

    monkeypatch.chdir(tmp_path)
    video = tmp_path / "essay.webm"
    video.write_bytes(b"fake-video-bytes")
    ws = Workspace.create(tmp_path, video)
    save_shared_shots(tmp_path, [500, 1200], fingerprint="deadbeef", size=16, mtime_ns=1234)

    gc_res = _impl_gc(dry_run=True)
    assert gc_res["shared_cache"]["shots_files"] == 1
    assert gc_res["shared_cache"]["shots_bytes"] > 0

    cl_res = _impl_cleanup(None, str(ws.run_dir), level="scratch", dry_run=True)
    assert "minimal_retention" in cl_res
    assert "rerun_refine_without_video_decode" in cl_res["minimal_retention"]


def test_select_bright_sample_times_picks_brightest(monkeypatch: pytest.MonkeyPatch) -> None:
    from PIL import Image

    from subhue.cli.io_preview import _select_bright_sample_times

    segs = [Segment(id=f"seg_{i:04d}", start_ms=i * 2000, end_ms=i * 2000 + 1000, text=f"Line {i}") for i in range(6)]
    ir = _make_ir(segs, duration_ms=15_000)
    luma_by_sec = {"0.500": 30, "2.500": 240, "4.500": 50, "6.500": 210, "8.500": 40, "10.500": 20}

    def _fake_run(_cfg, _tool, args, timeout=0):
        ss = args[args.index("-ss") + 1]
        out_png = Path(args[-1])
        val = luma_by_sec.get(ss, 10)
        Image.new("RGB", (40, 20), (val, val, val)).save(out_png)

    monkeypatch.setattr("subhue.cli.io_preview.run_binary", _fake_run)
    picked = _select_bright_sample_times(ir, {}, "dummy.mp4", 2, pool_size=6)
    assert picked == [2500, 6500]


def test_narrow_terminal_help_sets_min_width(monkeypatch: pytest.MonkeyPatch) -> None:
    import os

    import typer.rich_utils as ru

    from subhue.cli.main import _configure

    monkeypatch.setattr(ru, "_TERMINAL_WIDTH", None)
    monkeypatch.setattr(ru, "MAX_WIDTH", None)
    monkeypatch.setattr(
        "shutil.get_terminal_size",
        lambda fallback=(80, 24): os.terminal_size((80, 24)),
    )
    _configure()
    assert ru.MAX_WIDTH == 120


def test_variable_font_detection_and_find_font_prefers_static(tmp_path: Path) -> None:
    from subhue.export.ass_qa import _suggest_legacy_names
    from subhue.export.fonts import find_font, is_variable_font_entry, is_variable_font_path

    assert is_variable_font_path("Nunito[wght].ttf") is True
    assert is_variable_font_path("Nunito-Regular.ttf") is False
    assert is_variable_font_path("Roboto-VF.ttf") is True

    var_entry = {
        "path": str(tmp_path / "Nunito[wght].ttf"),
        "font_number": 0,
        "families": ["Nunito", "Nunito ExtraLight"],
        "legacy_families": ["Nunito ExtraLight"],
        "typographic_families": ["Nunito"],
        "full_names": ["Nunito"],
        "postscript_names": ["Nunito-ExtraLight"],
        "styles": ["Regular"],
        "is_variable": True,
    }
    static_entry = {
        "path": str(tmp_path / "Nunito-Regular.ttf"),
        "font_number": 0,
        "families": ["Nunito"],
        "legacy_families": ["Nunito"],
        "typographic_families": ["Nunito"],
        "full_names": ["Nunito Regular"],
        "postscript_names": ["Nunito-Regular"],
        "styles": ["Regular"],
        "is_variable": False,
    }
    assert is_variable_font_entry(var_entry) is True
    assert is_variable_font_entry(static_entry) is False
    chosen = find_font("Nunito", [tmp_path], index=[var_entry, static_entry])
    assert chosen is not None and chosen["path"].endswith("Nunito-Regular.ttf")

    sug = _suggest_legacy_names(var_entry, requested="Nunito", bold=False)
    assert sug is not None
    assert sug["suggested_action"] == "pull_static"
    assert sug["command"] == "subhue fonts pull nunito --force"


def test_repair_zero_duration_words_uses_gap_then_neighbor() -> None:
    from subhue.align.helpers import repair_zero_duration_words

    words_gap = [
        Word(text="go", start_ms=100, end_ms=200),
        Word(text="to", start_ms=210, end_ms=210),
        Word(text="sleep", start_ms=260, end_ms=400),
    ]
    assert repair_zero_duration_words(words_gap, min_word_ms=20, seg_start_ms=100, seg_end_ms=400) == 1
    assert words_gap[1].end_ms > words_gap[1].start_ms
    assert words_gap[1].end_ms - words_gap[1].start_ms == 20
    assert words_gap[0].end_ms == 200
    assert words_gap[2].start_ms == 260

    words_tight = [
        Word(text="go", start_ms=100, end_ms=200),
        Word(text="to", start_ms=200, end_ms=200),
        Word(text="sleep", start_ms=200, end_ms=320),
    ]
    assert (
        repair_zero_duration_words(words_tight, min_word_ms=20, min_neighbor_ms=60, seg_start_ms=100, seg_end_ms=320)
        == 1
    )
    assert words_tight[1].end_ms - words_tight[1].start_ms == 20
    assert words_tight[2].end_ms - words_tight[2].start_ms >= 60


def test_lint_dangling_period_info_issue() -> None:
    segs = [
        Segment(id="seg_0001", start_ms=0, end_ms=2000, text="in Oblivion, and."),
        Segment(id="seg_0002", start_ms=2100, end_ms=4000, text="It's not just a."),
        Segment(id="seg_0003", start_ms=4100, end_ms=6000, text="I think I get it now."),
    ]
    res = lint_ir(_make_ir(segs))
    dp_ids = [i["seg_id"] for i in res["issues"] if i["code"] == "DANGLING_PERIOD"]
    assert dp_ids == ["seg_0001", "seg_0002"]
