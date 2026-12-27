"""Reproducible synthetic smoke check for subhue's deterministic pipeline stages.

This is a smoke test (NOT a performance benchmark): it requires zero private or
copyrighted media and no network access, asserts basic invariants across
reconcile, Oklab/ASS export, and optional FFmpeg synthesis, and exits non-zero
on failure. It is executed in CI on both Ubuntu and Windows.

Usage:
    uv run python scripts/smoke_repro.py
    uv run python scripts/smoke_repro.py --with-ffmpeg
"""

from __future__ import annotations

import argparse
import json
import platform
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

from subhue import __version__
from subhue.align.reconcile import propose_matches
from subhue.export.ass_renderer import render_ass
from subhue.export.srt_vtt import render_vtt
from subhue.postprocess.linter import compute_translation_coverage
from subhue.schema.fx_plan import FxPlan
from subhue.schema.ir import ColorSpan, MediaInfo, Segment, SourceInfo, TranscriptIR, grapheme_len


def _synthetic_case() -> tuple[TranscriptIR, str]:
    ref_lines = [
        "[color=#FF6699]夜空に響く[/color] [color=#66CCFF]君の声[/color]",
        "Shine bright tonight across the sky",
        "별빛 아래 우리 노래해",
        "Сквозь ночь и свет мы идём",
        "走过漫长黑夜迎接黎明",
    ]
    segments = [
        Segment(id="seg_0001", start_ms=1000, end_ms=4200, text="夜空にひびく君のこえ", kind="singing", language="ja"),
        Segment(
            id="seg_0002",
            start_ms=4800,
            end_ms=7900,
            text="shine bright tonight across the sky",
            kind="singing",
            language="en",
        ),
        Segment(
            id="seg_0003", start_ms=8500, end_ms=11800, text="별빛 아래 우리 노래해", kind="singing", language="ko"
        ),
        Segment(
            id="seg_0004",
            start_ms=12400,
            end_ms=15600,
            text="сквозь ночь и свет мы идем",
            kind="singing",
            language="ru",
        ),
        # Spoken MC distractor line that must remain unmatched against lyrics.
        Segment(id="seg_0005", start_ms=16200, end_ms=18500, text="みなさんこんばんは", kind="speech", language="ja"),
        Segment(
            id="seg_0006",
            start_ms=19200,
            end_ms=22400,
            text="走过漫长黑夜迎接黎明",
            kind="singing",
            language="zh",
        ),
    ]
    ir = TranscriptIR(
        stage="01_raw",
        revision=1,
        source=SourceInfo(provider="synthetic", model="smoke_repro", modality="audio", primary_language="ja"),
        media=MediaInfo(
            file_name="synthetic_smoke.mp4",
            has_video=True,
            duration_ms=24_000,
            display_width=1920,
            display_height=1080,
            aspect_profile="landscape",
            fps=24.0,
        ),
        segments=segments,
    )
    return ir, "\n".join(ref_lines)


def _smoke_reconcile() -> dict[str, Any]:
    ir, ref_text = _synthetic_case()
    t0 = time.perf_counter()
    res = propose_matches(ir, ref_text, ref_format="inline")
    elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)
    ref_count = int(res.summary.get("ref_lines", 0))
    matched_count = int(res.summary.get("matched_ref_lines", 0))
    claimed_segs = {sid for prop in res.proposals for sid in prop.get("source_segment_ids", [])}
    mc_untouched = "seg_0005" not in claimed_segs
    ok = ref_count == 5 and matched_count == ref_count and mc_untouched
    return {
        "ok": ok,
        "ref_lines": ref_count,
        "matched_ref_lines": matched_count,
        "mc_distractor_untouched": mc_untouched,
        "unmatched_ref_lines": res.summary.get("unmatched_ref_lines", []),
        "elapsed_ms": elapsed_ms,
    }


def _smoke_ass_export() -> dict[str, Any]:
    ir, _ = _synthetic_case()
    first = ir.segments[0]
    first.color_spans = [
        ColorSpan(start_grapheme=0, end_grapheme=grapheme_len(first.text), colors=["#FF6699", "#66CCFF", "#FFE066"])
    ]
    plan = FxPlan(
        display_mode="original_only",
        render_mode="char",
        font="Noto Sans CJK SC",
        translation_font="Noto Sans CJK SC",
    )
    t0 = time.perf_counter()
    rendered = render_ass(ir, plan)
    elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)
    ass_text = str(rendered["ass_text"])
    dialogue_lines = sum(1 for line in ass_text.splitlines() if line.startswith("Dialogue:"))
    has_gradient_tags = r"\c&H" in ass_text
    ok = dialogue_lines >= len(ir.segments) and has_gradient_tags
    return {
        "ok": ok,
        "dialogue_lines": dialogue_lines,
        "has_gradient_tags": has_gradient_tags,
        "output_bytes": len(ass_text.encode("utf-8-sig")),
        "elapsed_ms": elapsed_ms,
    }


def _smoke_vtt_export() -> dict[str, Any]:
    ir, _ = _synthetic_case()
    plan = FxPlan(display_mode="original_only", render_mode="char")
    vtt_text = render_vtt(ir, plan)
    cue_count = sum(1 for block in vtt_text.strip().split("\n\n") if "-->" in block)
    ok = vtt_text.startswith("WEBVTT\n\n") and cue_count == len(ir.segments)
    out: dict[str, Any] = {"ok": ok, "cue_blocks": cue_count, "expected_cues": len(ir.segments)}
    ffprobe = shutil.which("ffprobe")
    if ffprobe and ok:
        with tempfile.TemporaryDirectory(prefix="subhue_smoke_vtt_") as tmp:
            vtt_path = Path(tmp) / "smoke.vtt"
            vtt_path.write_text(vtt_text, encoding="utf-8")
            proc = subprocess.run(
                [
                    ffprobe,
                    "-v",
                    "error",
                    "-count_packets",
                    "-show_entries",
                    "stream=nb_read_packets",
                    "-of",
                    "json",
                    str(vtt_path),
                ],
                capture_output=True,
                text=True,
                timeout=30,
            )
            if proc.returncode == 0:
                streams = json.loads(proc.stdout or "{}").get("streams", [])
                packets = int(streams[0].get("nb_read_packets") or 0) if streams else 0
                out["ffprobe_packets"] = packets
                out["ok"] = packets == len(ir.segments)
    return out


def _smoke_coverage() -> dict[str, Any]:
    ir, _ = _synthetic_case()
    cov = compute_translation_coverage(ir, display_mode="translated_only", target_language="zh-CN")
    ok = cov["missing_segments"] == len(ir.segments) and cov["coverage_ratio"] == 0.0
    return {"ok": ok, **cov}


def _smoke_ffmpeg() -> dict[str, Any]:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        return {"ok": False, "skipped": True, "reason": "ffmpeg not found on PATH"}
    with tempfile.TemporaryDirectory(prefix="subhue_smoke_") as tmp:
        out = Path(tmp) / "synth.mp4"
        t0 = time.perf_counter()
        proc = subprocess.run(
            [
                ffmpeg,
                "-y",
                "-f",
                "lavfi",
                "-i",
                "testsrc2=size=640x360:rate=24:duration=2",
                "-f",
                "lavfi",
                "-i",
                "sine=frequency=440:sample_rate=48000:duration=2",
                "-shortest",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-preset",
                "ultrafast",
                "-c:a",
                "aac",
                str(out),
            ],
            capture_output=True,
            text=True,
            timeout=60,
        )
        gen_ms = round((time.perf_counter() - t0) * 1000, 2)
        if proc.returncode != 0 or not out.exists() or out.stat().st_size == 0:
            return {
                "ok": False,
                "skipped": False,
                "returncode": proc.returncode,
                "stderr": proc.stderr[-300:],
            }
        return {
            "ok": True,
            "skipped": False,
            "generated_bytes": out.stat().st_size,
            "generate_elapsed_ms": gen_ms,
        }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run reproducible synthetic subhue smoke checks.")
    parser.add_argument("--with-ffmpeg", action="store_true", help="Also verify synthetic video generation via FFmpeg.")
    args = parser.parse_args(argv)

    reconcile = _smoke_reconcile()
    ass_export = _smoke_ass_export()
    vtt_export = _smoke_vtt_export()
    coverage = _smoke_coverage()
    checks: dict[str, Any] = {
        "kind": "smoke_check",
        "subhue_version": __version__,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "reconcile": reconcile,
        "ass_export": ass_export,
        "vtt_export": vtt_export,
        "coverage": coverage,
    }
    ok = bool(reconcile["ok"]) and bool(ass_export["ok"]) and bool(vtt_export["ok"]) and bool(coverage["ok"])
    if args.with_ffmpeg:
        ff = _smoke_ffmpeg()
        checks["ffmpeg"] = ff
        ok = ok and bool(ff["ok"])
    checks["ok"] = ok

    sys.stdout.write(json.dumps(checks, ensure_ascii=False, indent=2) + "\n")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
