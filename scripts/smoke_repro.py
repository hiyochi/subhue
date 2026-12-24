"""Reproducible synthetic benchmark for subhue's deterministic pipeline stages.

Requires zero private or copyrighted media and no network access. Outputs a single
JSON object on stdout containing host metadata, reconcile recall/timing on a
multilingual synthetic lyric set, and Oklab/ASS export + optional FFmpeg checks.

Usage:
    uv run python scripts/bench_repro.py
    uv run python scripts/bench_repro.py --with-ffmpeg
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
from subhue.schema.fx_plan import FxPlan
from subhue.schema.ir import ColorSpan, MediaInfo, Segment, SourceInfo, TranscriptIR, grapheme_len


def _synthetic_reconcile_case() -> tuple[TranscriptIR, str]:
    ref_lines = [
        "[color=#FF6699]夜空に響く[/color] [color=#66CCFF]君の声[/color]",
        "輝く星の向こう側へ",
        "Shine bright tonight across the sky",
        "별빛 아래 우리 노래해",
        "Сквозь ночь и свет мы идём",
        "輝く星の向こう側へ",
        "走过漫长黑夜迎接黎明",
        "Shine bright tonight across the sky",
    ]
    segments = [
        Segment(id="seg_0001", start_ms=1000, end_ms=4200, text="夜空にひびく君のこえ", kind="singing", language="ja"),
        Segment(id="seg_0002", start_ms=4800, end_ms=7900, text="輝く星のむこう側へ", kind="singing", language="ja"),
        Segment(
            id="seg_0003",
            start_ms=8500,
            end_ms=11800,
            text="shine bright tonight across the sky",
            kind="singing",
            language="en",
        ),
        Segment(
            id="seg_0004", start_ms=12500, end_ms=15800, text="별빛 아래 우리 노래해", kind="singing", language="ko"
        ),
        Segment(
            id="seg_0005",
            start_ms=16400,
            end_ms=19600,
            text="сквозь ночь и свет мы идем",
            kind="singing",
            language="ru",
        ),
        Segment(id="seg_0006", start_ms=20200, end_ms=22500, text="みなさんこんばんは", kind="speech", language="ja"),
        Segment(
            id="seg_0007",
            start_ms=23000,
            end_ms=26200,
            text="輝く星のむこう側へ",
            kind="singing",
            language="ja",
        ),
        Segment(
            id="seg_0008", start_ms=26900, end_ms=30100, text="走过漫长黑夜迎接黎明", kind="singing", language="zh"
        ),
        Segment(
            id="seg_0009",
            start_ms=30800,
            end_ms=34000,
            text="shine bright tonight across the sky",
            kind="singing",
            language="en",
        ),
    ]
    ir = TranscriptIR(
        stage="01_raw",
        revision=1,
        source=SourceInfo(provider="synthetic", model="bench_repro", modality="audio", primary_language="ja"),
        media=MediaInfo(
            file_name="synthetic_bench.mp4",
            has_video=True,
            duration_ms=36_000,
            display_width=1920,
            display_height=1080,
            aspect_profile="landscape",
            fps=24.0,
        ),
        segments=segments,
    )
    return ir, "\n".join(ref_lines)


def _bench_reconcile() -> dict[str, Any]:
    ir, ref_text = _synthetic_reconcile_case()
    t0 = time.perf_counter()
    res = propose_matches(ir, ref_text, ref_format="inline")
    elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)
    ref_count = int(res.summary.get("ref_lines", 0))
    matched_count = int(res.summary.get("matched_ref_lines", 0))
    return {
        "ref_lines": ref_count,
        "segments": len(ir.segments),
        "matched_ref_lines": matched_count,
        "recall": round(matched_count / ref_count, 4) if ref_count else 0.0,
        "unmatched_ref_lines": res.summary.get("unmatched_ref_lines", []),
        "elapsed_ms": elapsed_ms,
    }


def _bench_ass_export() -> dict[str, Any]:
    ir, _ = _synthetic_reconcile_case()
    # Attach multi-color gradient spans on the first segment to exercise Oklab rendering.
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
    return {
        "dialogue_lines": dialogue_lines,
        "output_bytes": len(ass_text.encode("utf-8-sig")),
        "elapsed_ms": elapsed_ms,
    }


def _bench_ffmpeg() -> dict[str, Any]:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        return {"skipped": True, "reason": "ffmpeg not found on PATH"}
    with tempfile.TemporaryDirectory(prefix="subhue_bench_") as tmp:
        out = Path(tmp) / "synth.mp4"
        t0 = time.perf_counter()
        proc = subprocess.run(
            [
                ffmpeg,
                "-y",
                "-f",
                "lavfi",
                "-i",
                "testsrc2=size=640x360:rate=24:duration=3",
                "-f",
                "lavfi",
                "-i",
                "sine=frequency=440:sample_rate=48000:duration=3",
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
        if proc.returncode != 0:
            return {"skipped": False, "ok": False, "returncode": proc.returncode, "stderr": proc.stderr[-300:]}
        return {
            "skipped": False,
            "ok": True,
            "generated_bytes": out.stat().st_size,
            "generate_elapsed_ms": gen_ms,
        }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run reproducible synthetic subhue benchmarks.")
    parser.add_argument("--with-ffmpeg", action="store_true", help="Also generate a 3s synthetic clip via FFmpeg.")
    args = parser.parse_args(argv)

    payload: dict[str, Any] = {
        "subhue_version": __version__,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "reconcile": _bench_reconcile(),
        "ass_export": _bench_ass_export(),
    }
    if args.with_ffmpeg:
        payload["ffmpeg"] = _bench_ffmpeg()

    sys.stdout.write(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
