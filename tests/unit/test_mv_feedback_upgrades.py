from __future__ import annotations

import array
import math
import sys
import wave
from pathlib import Path
from typing import Any, ClassVar

from typer.testing import CliRunner

from subhue.align.energy_qa import (
    analyze_energy_qa,
    compare_aligner_boundaries,
    compute_rms_envelope,
    filter_regions_with_vad,
    find_active_vocal_regions,
    find_unmatched_vocal_regions,
    is_likely_asr_hallucination,
    slice_wav_range,
    snap_segments_to_energy,
)
from subhue.cli import env_cmd, pipeline_cmd, plan_cmd
from subhue.cli.main import app
from subhue.export.ass_qa import (
    check_ass_fonts,
    is_font_fallback,
    lint_ass_file,
    parse_ass_document,
    parse_fontselect_stderr,
)
from subhue.postprocess.linter import lint_ir
from subhue.providers.base import ProviderOutput, ProviderSegment
from subhue.schema.ir import MediaInfo, Segment, SourceInfo, TranscriptIR, Word


def _write_tone_wav(path: Path, segments_ms: list[tuple[int, int]], *, duration_ms: int, rate: int = 16000) -> None:
    """Create a 16-bit mono PCM WAV with sine tone inside segments_ms and silence elsewhere."""
    total = int(rate * duration_ms / 1000)
    samples = array.array("h", [0] * total)
    for s_ms, e_ms in segments_ms:
        i0 = max(0, int(rate * s_ms / 1000))
        i1 = min(total, int(rate * e_ms / 1000))
        for i in range(i0, i1):
            samples[i] = int(12000 * math.sin(2.0 * math.pi * 440.0 * i / rate))
    if sys.byteorder != "little":
        samples.byteswap()
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(rate)
        wf.writeframes(samples.tobytes())


def _sample_ir(segments: list[Segment], *, duration_ms: int = 6000) -> TranscriptIR:
    return TranscriptIR(
        media=MediaInfo(
            file_name="mv.webm",
            duration_ms=duration_ms,
            coded_width=1920,
            coded_height=1080,
            display_width=1920,
            display_height=1080,
            aspect_profile="landscape",
        ),
        source=SourceInfo(provider="reference", model="test", modality="text", primary_language="ja"),
        segments=segments,
    )


def test_energy_qa_detects_silence_tail_zero_word_and_adlib(tmp_path: Path):
    wav = tmp_path / "vocals.wav"
    # Active vocal at 1000-2800ms and an unmatched ad-lib at 4000-4900ms; intro/outro are silent.
    _write_tone_wav(wav, [(1000, 2800), (4000, 4900)], duration_ms=6000)

    env = compute_rms_envelope(wav, frame_ms=25)
    regions = find_active_vocal_regions(env)
    assert len(regions) == 2
    assert 950 <= regions[0][0] <= 1050
    assert 2750 <= regions[0][1] <= 2850

    segs = [
        Segment(
            id="seg_0001",
            start_ms=600,  # starts inside silence
            end_ms=2300,  # cuts off 500ms before vocal tail decays at 2800ms
            text="忘れないよ",
            kind="singing",
            words=[
                Word(text="想い出", start_ms=1100, end_ms=1100),  # zero-duration word
                Word(text="忘れないよ", start_ms=1100, end_ms=2300),
            ],
        )
    ]
    qa = analyze_energy_qa(segs, wav, include_timeline=True)
    codes = {i["code"] for i in qa["issues"]}
    assert "START_IN_SILENCE" in codes
    assert "TAIL_TRUNCATED" in codes
    assert "ZERO_DURATION_WORD" in codes
    assert len(qa["unmatched_vocal_regions"]) == 1
    assert qa["leading_silence_ms"] >= 900
    assert qa["trailing_silence_ms"] >= 1000
    assert "RMS timeline" in qa["timeline_report"]
    assert "<! vocal energy with no subtitle !>" in qa["timeline_report"]

    unmatched = find_unmatched_vocal_regions(regions, segs)
    assert unmatched and unmatched[0]["start_ms"] >= 3900

    # Snap repairs the silent start and extends the truncated tail.
    snap = snap_segments_to_energy(segs, env, max_start_shift_ms=600, max_tail_extend_ms=900)
    assert snap["adjusted"] == 1
    assert segs[0].start_ms >= 950
    assert segs[0].end_ms >= 2750


def test_compare_aligner_boundaries_flags_drift():
    a = [Segment(id="seg_0001", start_ms=1000, end_ms=3000, text="line one", kind="singing")]
    b = [Segment(id="seg_0001", start_ms=1450, end_ms=3050, text="line one", kind="singing")]
    issues = compare_aligner_boundaries(a, b, diff_threshold_ms=300)
    assert len(issues) == 1
    assert issues[0]["code"] == "ALIGNER_DISAGREEMENT"
    assert issues[0]["start_delta_ms"] == -450


def test_linter_flags_zero_duration_word():
    ir = _sample_ir(
        [
            Segment(
                id="seg_0001",
                start_ms=1000,
                end_ms=2500,
                text="想い出は消えない",
                kind="singing",
                words=[
                    Word(text="想い出", start_ms=1000, end_ms=1000),
                    Word(text="は消えない", start_ms=1000, end_ms=2500),
                ],
            )
        ]
    )
    res = lint_ir(ir)
    assert any(i["code"] == "ZERO_DURATION_WORD" and i["seg_id"] == "seg_0001" for i in res["issues"])


def test_font_fallback_detection_and_stderr_parser(tmp_path: Path, monkeypatch):
    assert is_font_fallback("A-OTF Futo Go B101 Pr6N", "Arial-BoldMT", "Arial-BoldMT") is True
    assert is_font_fallback("FOT-DotGothic16 Std", "ArialMT", "ArialMT") is True
    assert is_font_fallback("Noto Sans CJK SC", "NotoSansCJKsc-Regular", "NotoSansCJKsc-Regular") is False
    assert is_font_fallback("FOT-DotGothic16 Std M", "FOT-DotGothic16Std-M", "FOT-DotGothic16Std-M") is False

    sample_stderr = (
        "[Parsed_ass_0 @ 000001] fontselect: (A-OTF Futo Go B101 Pr6N, 700, 0) -> Arial-BoldMT, 0, Arial-BoldMT\n"
        "[Parsed_ass_0 @ 000001] fontselect: (FOT-DotGothic16 Std, 400, 0) -> ArialMT, 0, ArialMT\n"
        "[Parsed_ass_0 @ 000001] fontselect: (Noto Sans CJK SC, 400, 0) -> NotoSansCJKsc-Regular, 0, NotoSansCJKsc-Regular\n"
    )
    parsed = parse_fontselect_stderr(sample_stderr)
    assert len(parsed) == 3
    assert parsed[0]["is_fallback"] is True
    assert parsed[1]["is_fallback"] is True
    assert parsed[2]["is_fallback"] is False

    ass_file = tmp_path / "custom.ass"
    ass_file.write_text(
        "[Script Info]\nScriptType: v4.00+\nPlayResX: 1920\nPlayResY: 1080\n\n"
        "[V4+ Styles]\n"
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, "
        "Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, "
        "Alignment, MarginL, MarginR, MarginV, Encoding\n"
        "Style: Main,A-OTF Futo Go B101 Pr6N,64,&H00FFFFFF,&H000000FF,&H00000000,&H00000000,-1,0,0,0,100,100,0,0,1,2,0,2,20,20,40,1\n\n"
        "[Events]\nFormat: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
        "Dialogue: 0,0:00:01.00,0:00:03.00,Main,,0,0,0,,{\\fnFOT-DotGothic16 Std}ULTRA FLASH\n",
        encoding="utf-8-sig",
    )
    doc = parse_ass_document(ass_file.read_text(encoding="utf-8-sig"))
    assert "Main" in doc["styles"]
    assert any(f["fontname"] == "FOT-DotGothic16 Std" for f in doc["inline_fonts"])

    monkeypatch.setattr(
        "subhue.export.ass_qa.build_font_index",
        lambda _dirs: [
            {
                "path": "C:/Fonts/FutoGo.otf",
                "font_number": 0,
                "families": ["A-OTF Futo Go B101 Pr6N", "A-OTF Futo Go B101 Pr6N Bold"],
                "legacy_families": ["A-OTF Futo Go B101 Pr6N Bold"],
                "typographic_families": ["A-OTF Futo Go B101 Pr6N"],
                "full_names": ["A-OTF Futo Go B101 Pr6N Bold"],
                "postscript_names": ["FutoGoB101Pr6N-Bold"],
                "styles": ["Bold"],
            }
        ],
    )
    monkeypatch.setattr(
        "subhue.export.ass_qa.probe_libass_fontselect",
        lambda _cfg, _reqs, **_kw: {
            "available": True,
            "matches": [
                {
                    "requested": "A-OTF Futo Go B101 Pr6N",
                    "weight": 700,
                    "italic": False,
                    "selected_font": "Arial-BoldMT",
                    "selected_index": 0,
                    "selected_postscript": "Arial-BoldMT",
                    "is_fallback": True,
                }
            ],
            "error": None,
        },
    )
    res = check_ass_fonts(ass_file, {}, tmp_path, use_libass=True)
    assert res["ok"] is False
    assert res["fallbacks"]
    assert "A-OTF Futo Go B101 Pr6N Bold" in res["warnings"][0]
    assert "Bold=0" in res["warnings"][0]


def test_lint_ass_file_catches_structure_and_energy_issues(tmp_path: Path):
    wav = tmp_path / "mv.wav"
    _write_tone_wav(wav, [(1000, 2600)], duration_ms=4000)

    ass_file = tmp_path / "bad.ass"
    ass_file.write_text(
        "[Script Info]\nScriptType: v4.00+\nPlayResX: 640\nPlayResY: 360\n\n"
        "[V4+ Styles]\n"
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, "
        "Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, "
        "Alignment, MarginL, MarginR, MarginV, Encoding\n"
        "Style: Default,Arial,48,&H00FFFFFF,&H000000FF,&H00000000,&H00000000,0,0,0,0,100,100,0,0,1,2,0,2,20,20,20,1\n\n"
        "[Events]\nFormat: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
        "Dialogue: 0,0:00:01.00,0:00:02.00,Default,,0,0,0,,{\\b1Hello world\n"
        "Dialogue: 0,0:00:02.00,0:00:02.00,MissingStyle,,0,0,0,,Zero\n"
        "Dialogue: 0,0:00:02.70,0:00:03.40,Default,,0,0,0,,This is an extremely long subtitle line that overflows width\n",
        encoding="utf-8-sig",
    )
    res = lint_ass_file(ass_file, audio_path=wav, energy_qa=True, include_timeline=True)
    codes = {i["code"] for i in res["issues"]}
    assert "ASS_UNBALANCED_BRACES" in codes
    assert "ASS_UNDEFINED_STYLE" in codes
    assert "ASS_NONPOSITIVE_DURATION" in codes
    assert "ASS_ESTIMATED_WIDTH_OVERFLOW" in codes
    assert "TAIL_TRUNCATED" in codes
    assert res["ok"] is False


def test_transcribe_ref_skips_auto_keyterms_for_qwen_asr(tmp_path: Path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    video = tmp_path / "mv.webm"
    video.write_bytes(b"fake")
    ref = tmp_path / "lyrics.txt"
    ref.write_text("ULTRA FLASH\nULTRA FLASH\nRUNNING FASTER\nULTRA FLASH\n", encoding="utf-8")

    monkeypatch.setattr(
        pipeline_cmd,
        "_ensure_media",
        lambda _ws, _cfg: {
            "file_name": "mv.webm",
            "duration_ms": 10000,
            "coded_width": 1920,
            "coded_height": 1080,
            "display_width": 1920,
            "display_height": 1080,
            "aspect_profile": "landscape",
            "has_video": True,
            "audio_channels": 2,
        },
    )
    monkeypatch.setattr(
        pipeline_cmd,
        "_resolve_profile_cfg",
        lambda _cfg, _p, _prov, _m, **_kw: ("live_concert_local", {"provider": "qwen3-asr", "vocal_sep": False}, []),
    )

    seen_keyterms: list[Any] = []

    class FakeProvider:
        capabilities: ClassVar[dict[str, bool]] = {"has_word_timestamps": False}

        def transcribe(self, ctx):
            seen_keyterms.append(ctx.extra.get("keyterms"))
            return ProviderOutput(
                provider="qwen3-asr",
                model="test",
                modality="audio",
                segments=[ProviderSegment(start_ms=1000, end_ms=3000, text="test line")],
                report={"keyterms_applied": 0},
            )

    monkeypatch.setattr(pipeline_cmd, "_provider_for", lambda _name, _cfg: FakeProvider())
    res = pipeline_cmd._impl_transcribe(str(video), None, provider="qwen3-asr", ref=str(ref), vocal_sep=False)
    assert seen_keyterms == [None]
    assert res["keyterms_used"] == 0
    assert any("align-lyrics" in w for w in res.get("warnings", []))


def test_align_lyrics_skips_silent_intro_and_outro(tmp_path: Path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    video = tmp_path / "mv.webm"
    video.write_bytes(b"fake")
    wav = tmp_path / "vocals.wav"
    _write_tone_wav(wav, [(2000, 5000)], duration_ms=7000)

    ref = tmp_path / "lyrics.txt"
    ref.write_text("一二三四\n五六七八\n", encoding="utf-8")

    monkeypatch.setattr(
        pipeline_cmd,
        "_ensure_media",
        lambda _ws, _cfg: {
            "file_name": "mv.webm",
            "duration_ms": 7000,
            "coded_width": 1920,
            "coded_height": 1080,
            "display_width": 1920,
            "display_height": 1080,
            "aspect_profile": "landscape",
            "has_video": True,
            "audio_channels": 2,
        },
    )
    monkeypatch.setattr(
        pipeline_cmd,
        "_prepare_align_audio",
        lambda _ws, _m, _c, **_kw: {"wav": wav, "intervals": [(2000, 5000)], "stems": None},
    )

    seen_starts: list[int] = []

    def fake_run_alignment(ir, _cfg, **_kw):
        seen_starts.extend(s.start_ms for s in ir.segments)
        for seg in ir.segments:
            seg.words = [Word(text=seg.text, start_ms=seg.start_ms, end_ms=seg.end_ms)]
            seg.ext["alignment_status"] = "aligned"
        return {"aligner": "qwen3", "aligned": len(ir.segments), "interpolated": 0}

    monkeypatch.setattr(pipeline_cmd, "run_alignment", fake_run_alignment)
    res = pipeline_cmd._impl_align_lyrics(str(video), None, ref=str(ref), language="ja", energy_report=True)
    assert res["ok"] is True
    assert res["mode"] == "lyrics_first"
    assert seen_starts[0] >= 1950
    assert res["skipped_intro_ms"] >= 1900
    assert res["skipped_outro_ms"] >= 1900
    assert "timeline_report" in res["energy_qa"]


def test_plan_and_doctor_brief_and_help_examples(tmp_path: Path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    p = plan_cmd._impl_plan(offline=True, brief=True)
    assert p["ok"] is True
    assert p["brief"] is True
    assert "tier_options" not in p
    assert "candidate_options" not in p
    assert "provider" in p and "aligner" in p

    d = env_cmd._impl_doctor(brief=True)
    assert d["brief"] is True
    assert "envs" not in d
    assert "models" not in d
    assert "installed_envs" in d and "cached_models" in d

    runner = CliRunner()
    rv = runner.invoke(app, ["--help"])
    assert rv.exit_code == 0
    assert "align-lyrics" in rv.output
    assert "preview-ass" in rv.output
    assert "check-ass" in rv.output


def test_slice_vad_filter_and_hallucination_guard(tmp_path: Path):
    wav = tmp_path / "full.wav"
    _write_tone_wav(wav, [(1000, 2000), (3500, 4500)], duration_ms=6000)

    clip = tmp_path / "clip.wav"
    s_ms, e_ms = slice_wav_range(wav, clip, 3500, 4500, pad_ms=250)
    assert s_ms == 3250
    assert e_ms == 4750
    assert clip.is_file()
    with wave.open(str(clip), "rb") as wf:
        dur_ms = round(wf.getnframes() / wf.getframerate() * 1000)
    assert 1480 <= dur_ms <= 1520

    raw_regions = [
        {"start_ms": 1000, "end_ms": 2000, "duration_ms": 1000},
        {"start_ms": 3500, "end_ms": 4500, "duration_ms": 1000},
    ]
    kept, rejected = filter_regions_with_vad(raw_regions, [(3400, 4600)], min_overlap_ms=200)
    assert len(kept) == 1 and kept[0]["start_ms"] == 3500
    assert len(rejected) == 1 and rejected[0]["start_ms"] == 1000

    assert is_likely_asr_hallucination("ご視聴ありがとうございました") is True
    assert is_likely_asr_hallucination("Thanks for watching!") is True
    assert is_likely_asr_hallucination("ああああああ") is True
    assert is_likely_asr_hallucination("!!!") is True
    assert is_likely_asr_hallucination("Are you ready?") is False
    assert is_likely_asr_hallucination("いくよ！") is False


def test_align_lyrics_scan_unmatched_proposes_without_mutating_ir(tmp_path: Path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    video = tmp_path / "mv.webm"
    video.write_bytes(b"fake")
    wav = tmp_path / "vocals.wav"
    # Lyric at 1000-2500ms; instrumental leak at 3500-4300ms (rejected by Silero VAD); real ad-lib at 5000-6000ms.
    _write_tone_wav(wav, [(1000, 2500), (3500, 4300), (5000, 6000)], duration_ms=7000)

    ref = tmp_path / "lyrics.txt"
    ref.write_text("一二三四\n", encoding="utf-8")

    monkeypatch.setattr(
        pipeline_cmd,
        "_ensure_media",
        lambda _ws, _cfg: {
            "file_name": "mv.webm",
            "duration_ms": 7000,
            "coded_width": 1920,
            "coded_height": 1080,
            "display_width": 1920,
            "display_height": 1080,
            "aspect_profile": "landscape",
            "has_video": True,
            "audio_channels": 2,
        },
    )
    monkeypatch.setattr(
        pipeline_cmd,
        "_prepare_align_audio",
        lambda _ws, _m, _c, **_kw: {"wav": wav, "intervals": [(1000, 2500), (5000, 6000)], "stems": None},
    )
    monkeypatch.setattr(
        "subhue.media.chunker.detect_speech_intervals_silero",
        lambda _wav, _cfg: [(950, 2550), (4950, 6050)],
    )

    def fake_run_alignment(ir, _cfg, **_kw):
        ir.segments[0].start_ms = 1000
        ir.segments[0].end_ms = 2500
        ir.segments[0].words = [Word(text=ir.segments[0].text, start_ms=1000, end_ms=2500)]
        ir.segments[0].ext["alignment_status"] = "aligned"
        return {"aligner": "qwen3", "aligned": 1, "interpolated": 0}

    monkeypatch.setattr(pipeline_cmd, "run_alignment", fake_run_alignment)

    seen_contexts: list[dict[str, Any]] = []

    class FakeScanProvider:
        capabilities: ClassVar[dict[str, bool]] = {"has_word_timestamps": False}

        def transcribe(self, ctx):
            seen_contexts.append({"keyterms": ctx.extra.get("keyterms"), "audio": ctx.extra.get("audio_path_override")})
            return ProviderOutput(
                provider="qwen3-asr",
                model="test",
                modality="audio",
                segments=[
                    ProviderSegment(start_ms=250, end_ms=1100, text="Are you ready?"),
                    ProviderSegment(start_ms=1100, end_ms=1250, text="ご視聴ありがとうございました"),
                ],
            )

    monkeypatch.setattr(pipeline_cmd, "_provider_for", lambda _name, _cfg: FakeScanProvider())

    res = pipeline_cmd._impl_align_lyrics(
        str(video),
        None,
        ref=str(ref),
        language="ja",
        scan_unmatched="qwen3-asr",
    )
    # Only the official lyric line lives in 04_aligned; ad-lib candidates are never silently inserted.
    assert res["segments"] == 1
    scan = res["unmatched_scan"]
    assert scan["vad_filter"] == "silero"
    assert scan["regions_vad_rejected"] == 1
    assert scan["regions_scanned"] == 1
    assert scan["keyterms_injected"] == 0
    assert seen_contexts and seen_contexts[0]["keyterms"] is None
    assert len(scan["dropped_hallucinations"]) == 1
    assert len(scan["candidates"]) == 1
    cand = scan["candidates"][0]
    assert cand["text"] == "Are you ready?"
    assert cand["suggested_kind"] == "speech"
    assert cand["suggested_track"] == 0
    assert 4950 <= cand["start_ms"] <= 5100
    assert Path(scan["output_path"]).is_file()


def test_lint_ass_catches_extreme_scale_flash_and_float_bloat(tmp_path: Path):
    lines = [
        "[Script Info]\nScriptType: v4.00+\nPlayResX: 1920\nPlayResY: 1080\n\n",
        "[V4+ Styles]\n",
        (
            "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, "
            "Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, "
            "Alignment, MarginL, MarginR, MarginV, Encoding\n"
        ),
        "Style: FX,Arial,20,&H00FFFFFF,&H000000FF,&H00000000,&H00000000,0,0,0,0,100,100,0,0,1,0,0,2,0,0,0,1\n\n",
        "[Events]\nFormat: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n",
        # Extreme scale + large blur (reproduces the fscx62000 dark-pool bug)
        "Dialogue: 0,0:00:01.00,0:00:05.00,FX,pool,0,0,0,,{\\an7\\pos(960,490)\\p1\\blur60\\fscx62000\\fscy22000}m 0 0 l 100 0 100 100 0 100{\\p0}\n",
        # Three rapid fullscreen white flashes < 1.5s apart
        "Dialogue: 1,0:00:10.00,0:00:10.25,FX,flash,0,0,0,,{\\an7\\pos(0,0)\\p1\\1c&HFFFFFF&}m 0 0 l 1920 0 1920 1080 0 1080{\\p0}\n",
        "Dialogue: 1,0:00:11.00,0:00:11.25,FX,flash,0,0,0,,{\\an7\\pos(0,0)\\p1\\1c&HFFFFFF&}m 0 0 l 1920 0 1920 1080 0 1080{\\p0}\n",
        "Dialogue: 1,0:00:12.00,0:00:12.25,FX,flash,0,0,0,,{\\an7\\pos(0,0)\\p1\\1c&HFFFFFF&}m 0 0 l 1920 0 1920 1080 0 1080{\\p0}\n",
    ]
    for i in range(12):
        lines.append(
            f"Dialogue: 2,0:00:20.00,0:00:21.00,FX,spark,0,0,0,,{{\\frz77.12563997849412\\fscx100\\fscy100}}*{i}\n"
        )
    ass_file = tmp_path / "fx_bugs.ass"
    ass_file.write_text("".join(lines), encoding="utf-8-sig")

    res = lint_ass_file(ass_file)
    codes = {i["code"] for i in res["issues"]}
    assert "ASS_EXTREME_SCALE" in codes
    assert "ASS_FLASH_DENSITY" in codes
    assert "ASS_FLOAT_BLOAT" in codes
    assert res["fx_budget"]["extreme_scale_events"] == 1
    assert res["fx_budget"]["rapid_flash_pairs"] == 2
    assert res["fx_budget"]["float_bloat_lines"] == 12


def test_neon_flash_fx_blocks_and_cropdetect_parser():
    from subhue.export.ass_renderer import render_ass
    from subhue.media.ffmpeg import parse_cropdetect_stderr
    from subhue.schema.fx_plan import FxPlan

    preset_path = Path(__file__).resolve().parents[2] / "skill" / "templates" / "styles" / "neon_flash.json"
    plan = FxPlan.model_validate_json(preset_path.read_text(encoding="utf-8"))
    assert plan.chromatic_ghost is not None and plan.chromatic_ghost.enabled is True
    assert plan.auto_latin_accent is True
    assert plan.accent_bar is True

    ir = _sample_ir(
        [
            Segment(
                id="seg_0001",
                start_ms=1000,
                end_ms=4000,
                text="UndoもRedoも付いてないThis game",
                kind="singing",
                translations={"zh-CN": "既无法 Undo 也无法 Redo"},
            )
        ]
    )
    plan.segment_roles = {"seg_0001": "chorus"}
    rendered = render_ass(ir, plan)
    ass_text = rendered["ass_text"]
    # Chromatic ghost left/right colors (BGR of #35E6FF = FFE635, #FF3D7F = 7F3DFF)
    assert "FFE635" in ass_text
    assert "7F3DFF" in ass_text
    # Accent bar expanding hairline diamond
    assert "\\fscx0\\fscy100\\t(0,260,\\fscx100\\fscy100)" in ass_text
    # Auto latin accent colors embedded English runs in CJK line (ass_color_tag emits \c)
    assert "{\\c&HFFE635&}" in ass_text
    assert "Undo" in ass_text

    crop_stderr = (
        "[Parsed_cropdetect_0 @ 0x1] x1:0 x2:1919 y1:132 y2:947 w:1920 h:816 x:0 y:132 pts:1 t:10.0 crop=1920:816:0:132\n"
        "[Parsed_cropdetect_0 @ 0x1] x1:0 x2:1919 y1:132 y2:947 w:1920 h:816 x:0 y:132 pts:2 t:10.1 crop=1920:816:0:132\n"
        "[Parsed_cropdetect_0 @ 0x1] x1:0 x2:1919 y1:0 y2:1079 w:1920 h:1080 x:0 y:0 pts:3 t:10.2 crop=1920:1080:0:0\n"
    )
    lb = parse_cropdetect_stderr(crop_stderr, 1920, 1080)
    assert lb is not None
    assert lb["is_letterboxed"] is True
    assert lb["top_px"] == 132
    assert lb["bottom_px"] == 132
    assert lb["content_bottom"] == 948


def test_fonts_check_ass_brief_and_slim_floats(tmp_path: Path, monkeypatch):
    from subhue.export.ass_qa import slim_ass_floats, summarize_font_check_brief

    raw = (
        "Dialogue: 0,0:00:01.00,0:00:02.00,FX,,0,0,0,,{\\frz77.12563997849412\\fscx72.700001\\fscy100.0000}3.14159265\n"
    )
    slimmed, count = slim_ass_floats(raw, decimals=2)
    assert count == 3
    assert "\\frz77.13" in slimmed
    assert "\\fscx72.7" in slimmed
    assert "\\fscy100}" in slimmed
    # Dialogue body text is never touched.
    assert "3.14159265" in slimmed

    ass_file = tmp_path / "ok.ass"
    ass_file.write_text(
        "[Script Info]\nScriptType: v4.00+\nPlayResX: 1920\nPlayResY: 1080\n\n"
        "[V4+ Styles]\n"
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, "
        "Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, "
        "Alignment, MarginL, MarginR, MarginV, Encoding\n"
        "Style: A,Source Han Sans JP,58,&H00FFFFFF,&H000000FF,&H00000000,&H00000000,-1,0,0,0,100,100,0,0,1,2,0,2,0,0,0,1\n"
        "Style: B,Source Han Sans JP,62,&H00FFFFFF,&H000000FF,&H00000000,&H00000000,-1,0,0,0,100,100,0,0,1,2,0,2,0,0,0,1\n\n"
        "[Events]\nFormat: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
        "Dialogue: 0,0:00:01.00,0:00:02.00,A,,0,0,0,,test\n"
        "Dialogue: 0,0:00:02.00,0:00:03.00,B,,0,0,0,,test\n",
        encoding="utf-8-sig",
    )
    monkeypatch.setattr(
        "subhue.export.ass_qa.build_font_index",
        lambda _dirs: [
            {
                "path": "C:/Fonts/SourceHanSansJP-Bold.otf",
                "font_number": 0,
                "families": ["Source Han Sans JP"],
                "legacy_families": ["Source Han Sans JP"],
                "typographic_families": ["Source Han Sans JP"],
                "full_names": ["Source Han Sans JP Bold"],
                "postscript_names": ["SourceHanSansJP-Bold"],
                "styles": ["Bold"],
            }
        ],
    )
    monkeypatch.setattr(
        "subhue.export.ass_qa.probe_libass_fontselect",
        lambda _cfg, _reqs, **_kw: {
            "available": True,
            "matches": [
                {
                    "requested": "Source Han Sans JP",
                    "weight": 700,
                    "italic": False,
                    "selected_font": "SourceHanSansJP-Bold",
                    "selected_index": 0,
                    "selected_postscript": "SourceHanSansJP-Bold",
                    "is_fallback": False,
                }
            ],
            "error": None,
        },
    )
    full = check_ass_fonts(ass_file, {}, tmp_path, use_libass=True)
    assert full["ok"] is True
    assert all(r["suggestion"] is None for r in full["checked"])
    brief = summarize_font_check_brief(full)
    assert brief["brief"] is True
    assert brief["styles_checked"] == 2
    assert len(brief["unique_fonts"]) == 1

    from subhue.cli import io_cmd

    lint_brief = io_cmd._impl_lint_ass(str(ass_file), fonts=True, no_libass=True)
    assert lint_brief["font_check"]["brief"] is True
    assert "unique_fonts" in lint_brief["font_check"]
    lint_verbose = io_cmd._impl_lint_ass(str(ass_file), fonts=True, no_libass=True, verbose_fonts=True)
    assert "checked" in lint_verbose["font_check"]


def test_add_segment_patch_and_inspect_unmatched_emitter(tmp_path: Path, monkeypatch):
    import json

    from subhue.cli import edit_cmd
    from subhue.core.workspace import Workspace
    from subhue.schema.patch import PatchRequest, apply_patch

    monkeypatch.chdir(tmp_path)
    video = tmp_path / "mv.webm"
    video.write_bytes(b"fake")
    ws = Workspace.create(tmp_path, video)
    ir = _sample_ir([Segment(id="seg_0001", start_ms=1000, end_ms=2500, text="一二三四", kind="singing")])
    ws.write_stage("04_aligned", ir)
    (ws.run_dir / "unmatched_candidates.json").write_text(
        json.dumps(
            {
                "candidates": [
                    {
                        "id": "unm_001",
                        "start_ms": 4000,
                        "end_ms": 4900,
                        "text": "Are you ready?",
                        "suggested_kind": "speech",
                        "suggested_track": 0,
                    },
                    {
                        "id": "unm_002",
                        "start_ms": 1500,
                        "end_ms": 2000,
                        "text": "Hey!",
                        "suggested_kind": "speech",
                        "suggested_track": 1,
                    },
                ]
            }
        ),
        encoding="utf-8",
    )
    out_patch = tmp_path / "add_unm.json"
    res = edit_cmd._impl_inspect(
        str(video), str(ws.run_dir), unmatched_emit_patch=str(out_patch), unmatched_ids="unm_001,unm_002"
    )
    assert res["unmatched_patch"]["operations"] == 2
    req = PatchRequest.model_validate_json(out_patch.read_text(encoding="utf-8"))
    new_ir, summary = apply_patch(ir, req, structure_frozen=True)
    assert len(new_ir.segments) == 3
    assert len(summary["summaries"]) == 2
    assert any(s.text == "Hey!" and s.track == 1 for s in new_ir.segments)
    assert any(s.text == "Are you ready?" and s.track == 0 for s in new_ir.segments)


def test_align_lyrics_cross_aligner_flags_disagreement(tmp_path: Path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    video = tmp_path / "mv.webm"
    video.write_bytes(b"fake")
    wav = tmp_path / "vocals.wav"
    _write_tone_wav(wav, [(1000, 3000)], duration_ms=5000)
    ref = tmp_path / "lyrics.txt"
    ref.write_text("一二三四\n", encoding="utf-8")

    monkeypatch.setattr(
        pipeline_cmd,
        "_ensure_media",
        lambda _ws, _cfg: {
            "file_name": "mv.webm",
            "duration_ms": 5000,
            "coded_width": 1920,
            "coded_height": 1080,
            "display_width": 1920,
            "display_height": 1080,
            "aspect_profile": "landscape",
            "has_video": True,
            "audio_channels": 2,
        },
    )
    monkeypatch.setattr(
        pipeline_cmd,
        "_prepare_align_audio",
        lambda _ws, _m, _c, **_kw: {"wav": wav, "intervals": [(1000, 3000)], "stems": None},
    )

    def fake_run_alignment(ir, _cfg, *, aligner="auto", **_kw):
        shift = 500 if aligner == "ctc" else 0
        ir.segments[0].start_ms = 1000 + shift
        ir.segments[0].end_ms = 3000 + shift
        ir.segments[0].words = [Word(text=ir.segments[0].text, start_ms=1000 + shift, end_ms=3000 + shift)]
        return {"aligner": aligner, "aligned": 1, "interpolated": 0}

    monkeypatch.setattr(pipeline_cmd, "run_alignment", fake_run_alignment)
    res = pipeline_cmd._impl_align_lyrics(
        str(video), None, ref=str(ref), aligner="qwen3", cross_aligner="ctc", energy_snap=False
    )
    assert res["cross_aligner"]["disagreement_count"] == 1
    assert any(i["code"] == "ALIGNER_DISAGREEMENT" for i in res["energy_qa"]["issues"])
