from __future__ import annotations

import array
import math
import sys
import tempfile
import wave
from pathlib import Path
from typing import Any

from .ffmpeg import run_binary


def read_wav_mono16(path: str | Path) -> tuple[array.array, int]:
    mono = array.array("h")
    with wave.open(str(path), "rb") as wf:
        channels = wf.getnchannels()
        width = wf.getsampwidth()
        rate = wf.getframerate()
        if width != 2:
            return mono, rate
        chunk_frames = max(1, rate * 10)
        while True:
            frames = wf.readframes(chunk_frames)
            if not frames:
                break
            usable = (len(frames) // 2) * 2
            samples = array.array("h")
            samples.frombytes(frames[:usable])
            if sys.byteorder != "little":
                samples.byteswap()
            if channels > 1:
                mono.extend(samples[::channels])
            else:
                mono.extend(samples)
    return mono, rate


def detect_speech_intervals(
    wav_path: str | Path,
    *,
    frame_ms: int = 30,
    min_speech_ms: int = 200,
    min_silence_ms: int = 300,
    threshold_db: float | None = None,
) -> list[tuple[int, int]]:
    rms_values: list[float] = []
    total_mono = 0
    with wave.open(str(wav_path), "rb") as wf:
        channels = wf.getnchannels()
        width = wf.getsampwidth()
        rate = wf.getframerate()
        if width != 2 or rate <= 0:
            return []
        frame_len = max(1, int(rate * frame_ms / 1000))
        frames_per_read = frame_len * 200
        while True:
            raw = wf.readframes(frames_per_read)
            if not raw:
                break
            usable = (len(raw) // 2) * 2
            samples = array.array("h")
            samples.frombytes(raw[:usable])
            if sys.byteorder != "little":
                samples.byteswap()
            mono = samples[::channels] if channels > 1 else samples
            total_mono += len(mono)
            for start in range(0, len(mono), frame_len):
                block = mono[start : start + frame_len]
                if not block:
                    continue
                energy = sum(v * v for v in block) / len(block)
                rms_values.append(math.sqrt(energy))
    if not rms_values:
        return []
    peak = max(rms_values)
    if peak <= 0:
        return []
    if threshold_db is not None:
        threshold = peak * (10 ** (threshold_db / 20))
    else:
        sorted_rms = sorted(rms_values)
        floor = sorted_rms[int(len(sorted_rms) * 0.2)]
        threshold = max(floor * 3.0, peak * 0.05)
    active = [r > threshold for r in rms_values]
    raw_intervals: list[list[int]] = []
    in_speech = False
    start_frame = 0
    for idx, flag in enumerate(active):
        if flag and not in_speech:
            start_frame = idx
            in_speech = True
        elif not flag and in_speech:
            raw_intervals.append([start_frame, idx])
            in_speech = False
    if in_speech:
        raw_intervals.append([start_frame, len(active)])
    merged: list[list[int]] = []
    min_silence_frames = round(min_silence_ms / frame_ms)
    for start, end in raw_intervals:
        if merged and start - merged[-1][1] < min_silence_frames:
            merged[-1][1] = end
        else:
            merged.append([start, end])
    min_speech_frames = round(min_speech_ms / frame_ms)
    out: list[tuple[int, int]] = []
    for start, end in merged:
        if end - start >= min_speech_frames:
            out.append((start * frame_ms, end * frame_ms))
    if not out:
        total_ms = round(total_mono / rate * 1000)
        return [(0, total_ms)]
    return out


def _find_silero_onnx_model(cache: Path) -> Path | None:
    if not cache.is_dir():
        return None
    repo_snaps = cache / "models--onnx-community--silero-vad" / "snapshots"
    if repo_snaps.is_dir():
        exact = sorted(repo_snaps.glob("*/onnx/model.onnx"), key=lambda p: p.stat().st_mtime, reverse=True)
        if exact:
            return exact[0]
    named = sorted(
        (p for p in cache.rglob("model.onnx") if "silero" in str(p).lower()),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    if named:
        return named[0]
    for candidate in sorted(cache.rglob("*silero*.onnx")):
        return candidate
    return None


def detect_speech_intervals_silero(
    wav_path: str | Path,
    cfg: dict[str, Any],
    *,
    model_path: str | Path | None = None,
) -> list[tuple[int, int]] | None:
    """Attempt Silero VAD via isolated worker; return None if unavailable."""
    from ..core.runner import model_cache_dir, run_worker
    from ..schema.response import SubhueError

    resolved_model = Path(model_path) if model_path else _find_silero_onnx_model(model_cache_dir(cfg))
    if resolved_model is None or not resolved_model.is_file():
        return None
    try:
        res = run_worker(
            "align-qwen",
            "silero_vad",
            {"audio_path": str(wav_path), "model_path": str(resolved_model)},
            cfg,
            timeout=600.0,
        )
    except SubhueError:
        return None
    raw = res.get("intervals") or []
    intervals: list[tuple[int, int]] = []
    for item in raw:
        if isinstance(item, (list, tuple)) and len(item) >= 2:
            s, e = int(item[0]), int(item[1])
            if e > s:
                intervals.append((s, e))
    return intervals or None


def detect_speech_intervals_auto(
    wav_path: str | Path,
    cfg: dict[str, Any] | None = None,
    **kwargs: Any,
) -> list[tuple[int, int]]:
    """Prefer Silero VAD when available and cached; fall back cleanly to RMS VAD."""
    if cfg is not None:
        silero = detect_speech_intervals_silero(wav_path, cfg)
        if silero:
            return silero
    return detect_speech_intervals(wav_path, **kwargs)


def chunk_ranges(
    duration_ms: int,
    speech_intervals: list[tuple[int, int]],
    *,
    target_chunk_ms: int = 420_000,
    min_chunk_ms: int = 300_000,
    max_chunk_ms: int = 480_000,
    overlap_ms: int = 7_000,
    shot_cuts: list[int] | None = None,
    shot_bonus_ms: int = 30_000,
) -> list[dict[str, int]]:
    if duration_ms <= 0:
        return []
    if not 0 <= min_chunk_ms <= target_chunk_ms <= max_chunk_ms or target_chunk_ms == 0 or overlap_ms < 0:
        raise ValueError("expected 0 <= min_chunk_ms <= target_chunk_ms <= max_chunk_ms and non-negative overlap")
    overlap_ms = min(overlap_ms, max(0, (min_chunk_ms or target_chunk_ms) - 1))
    gaps: list[tuple[int, int]] = []
    prev_end = 0
    for start, end in speech_intervals:
        if start > prev_end:
            gaps.append((prev_end, start))
        prev_end = max(prev_end, end)
    if duration_ms > prev_end:
        gaps.append((prev_end, duration_ms))
    cuts = sorted(shot_cuts) if shot_cuts else []
    chunks: list[dict[str, int]] = []
    cursor = 0
    index = 0
    while cursor < duration_ms:
        target_end = min(cursor + target_chunk_ms, duration_ms)
        if duration_ms - cursor <= max_chunk_ms:
            chunks.append({"index": index, "start_ms": cursor, "end_ms": duration_ms})
            break
        best: int | None = None
        best_score: int | None = None
        for gap_start, gap_end in gaps:
            mid = (gap_start + gap_end) // 2
            candidate = mid
            has_shot = False
            if cuts:
                near = [c for c in cuts if gap_start - 500 <= c <= gap_end + 500]
                if near:
                    nearest = min(near, key=lambda c: abs(c - mid))
                    candidate = max(gap_start, min(gap_end, nearest))
                    has_shot = True
            if candidate <= cursor + min_chunk_ms or candidate >= cursor + max_chunk_ms:
                continue
            score = abs(candidate - target_end) - (shot_bonus_ms if has_shot else 0)
            if best_score is None or score < best_score:
                best_score = score
                best = candidate
        split_at = best if best is not None else target_end
        chunks.append({"index": index, "start_ms": cursor, "end_ms": split_at})
        next_start = max(split_at - overlap_ms, cursor + 1)
        if next_start >= duration_ms:
            break
        cursor = next_start
        index += 1
    return chunks


def make_proxy_video(
    src: str | Path,
    dst: str | Path,
    cfg: dict[str, Any],
    *,
    fps: float = 1.0,
    height: int = 480,
) -> Path:
    out = Path(dst)
    out.parent.mkdir(parents=True, exist_ok=True)
    vf = f"scale=-2:{height}:force_original_aspect_ratio=decrease:force_divisible_by=2,fps={fps}"
    try:
        run_binary(
            cfg,
            "ffmpeg",
            [
                "-y",
                "-v",
                "error",
                "-i",
                str(src),
                "-vf",
                vf,
                "-c:v",
                "libx264",
                "-preset",
                "veryfast",
                "-crf",
                "30",
                "-pix_fmt",
                "yuv420p",
                "-c:a",
                "aac",
                "-b:a",
                "64k",
                str(out),
            ],
            timeout=3600,
        )
    except Exception:
        if out.is_file() and out.stat().st_size == 0:
            out.unlink(missing_ok=True)
        raise
    return out


def extract_compressed_audio(
    src: str | Path,
    dst: str | Path,
    cfg: dict[str, Any],
    *,
    bitrate: str = "64k",
) -> Path:
    out = Path(dst)
    out.parent.mkdir(parents=True, exist_ok=True)
    run_binary(
        cfg,
        "ffmpeg",
        [
            "-y",
            "-v",
            "error",
            "-i",
            str(src),
            "-vn",
            "-ac",
            "1",
            "-ar",
            "16000",
            "-c:a",
            "aac",
            "-b:a",
            bitrate,
            str(out),
        ],
    )
    return out


def _target_bitrates(duration_ms: int, max_chunk_mb: float, *, include_video: bool) -> tuple[int, int]:
    duration_s = max(duration_ms / 1000.0, 1.0)
    target_bytes = max(max_chunk_mb, 0.5) * 1024 * 1024 * 0.90
    total_bps = int(target_bytes * 8 / duration_s)
    if not include_video:
        audio_bps = max(24_000, min(96_000, total_bps))
        return 0, audio_bps
    audio_bps = min(64_000, max(24_000, total_bps // 6))
    video_bps = max(80_000, min(1_500_000, total_bps - audio_bps))
    return video_bps, audio_bps


def encode_proxy_chunk_capped(
    src: str | Path,
    dst: str | Path,
    cfg: dict[str, Any],
    *,
    start_ms: int,
    end_ms: int,
    max_chunk_mb: float = 12.0,
    fps: float = 1.0,
    center: bool = False,
    offset_ms: int = 0,
    audio_stream_index: int | None = None,
    audio_src: str | Path | None = None,
) -> Path:
    from .ffmpeg import _audio_filters

    out = Path(dst)
    out.parent.mkdir(parents=True, exist_ok=True)
    duration_ms = max(end_ms - start_ms, 1)
    video_bps, audio_bps = _target_bitrates(duration_ms, max_chunk_mb, include_video=True)
    height = 360 if video_bps < 220_000 else 480
    v_kbps = max(64, video_bps // 1000)
    a_kbps = max(24, audio_bps // 1000)
    vf = f"scale=-2:{height}:force_original_aspect_ratio=decrease:force_divisible_by=2,fps={fps}"
    args = [
        "-y",
        "-v",
        "error",
        "-ss",
        f"{start_ms / 1000:.3f}",
        "-t",
        f"{duration_ms / 1000:.3f}",
        "-i",
        str(src),
    ]
    if audio_src is not None:
        args += [
            "-ss",
            f"{start_ms / 1000:.3f}",
            "-t",
            f"{duration_ms / 1000:.3f}",
            "-i",
            str(audio_src),
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
        ]
    else:
        args += ["-map", "0:v:0"]
        if audio_stream_index is not None:
            args += ["-map", f"0:a:{audio_stream_index}?"]
        else:
            args += ["-map", "0:a:0?"]
    args += ["-vf", vf]
    if audio_src is None and (center or offset_ms != 0):
        args += ["-af", _audio_filters(offset_ms=offset_ms, center=center, sample_rate=16000)]
    else:
        args += ["-ac", "1"]
    args += [
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-b:v",
        f"{v_kbps}k",
        "-maxrate",
        f"{int(v_kbps * 1.2)}k",
        "-bufsize",
        f"{v_kbps * 2}k",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-b:a",
        f"{a_kbps}k",
        "-movflags",
        "+faststart",
        str(out),
    ]
    try:
        run_binary(cfg, "ffmpeg", args, timeout=3600)
    except Exception:
        out.unlink(missing_ok=True)
        raise
    return out


def encode_audio_chunk_capped(
    src: str | Path,
    dst: str | Path,
    cfg: dict[str, Any],
    *,
    start_ms: int,
    end_ms: int,
    max_chunk_mb: float = 12.0,
    center: bool = False,
    offset_ms: int = 0,
    audio_stream_index: int | None = None,
) -> Path:
    from .ffmpeg import _audio_filters

    out = Path(dst)
    out.parent.mkdir(parents=True, exist_ok=True)
    duration_ms = max(end_ms - start_ms, 1)
    _, audio_bps = _target_bitrates(duration_ms, max_chunk_mb, include_video=False)
    a_kbps = max(24, audio_bps // 1000)
    eff_start_ms = max(0, start_ms + offset_ms)
    args = [
        "-y",
        "-v",
        "error",
        "-ss",
        f"{eff_start_ms / 1000:.3f}",
        "-t",
        f"{duration_ms / 1000:.3f}",
        "-i",
        str(src),
        "-vn",
    ]
    if audio_stream_index is not None:
        args += ["-map", f"0:a:{audio_stream_index}"]
    if center:
        args += ["-af", _audio_filters(center=True, sample_rate=16000)]
    else:
        args += ["-ac", "1", "-ar", "16000"]
    args += ["-c:a", "aac", "-b:a", f"{a_kbps}k", str(out)]
    run_binary(cfg, "ffmpeg", args, timeout=1800)
    return out


def _fmt_mmss(ms: int) -> str:
    total_s = max(0, ms // 1000)
    return f"{total_s // 60:02d}:{total_s % 60:02d}"


def make_keyframe_sheet(
    src: str | Path,
    dst: str | Path,
    cfg: dict[str, Any],
    *,
    start_ms: int,
    end_ms: int,
    cols: int = 4,
    rows: int = 2,
    tile_width: int = 320,
) -> Path:
    """Extract evenly spaced keyframes in [start_ms, end_ms] into a labeled contact sheet PNG."""
    from PIL import Image, ImageDraw

    out = Path(dst)
    out.parent.mkdir(parents=True, exist_ok=True)
    if cols <= 0 or rows <= 0 or end_ms <= start_ms:
        raise ValueError("keyframe sheet requires a positive grid and time range")
    count = cols * rows
    timestamps = [int((end_ms - start_ms) * (i + 0.5) / count) for i in range(count)]
    with tempfile.TemporaryDirectory(prefix=".kf_", dir=out.parent) as temp:
        tmp_dir = Path(temp)
        frames = [tmp_dir / f"f_{i:02d}.png" for i in range(count)]
        args = ["-y", "-v", "error", "-filter_threads", "1"]
        for rel_ms in timestamps:
            args += ["-ss", f"{(start_ms + rel_ms) / 1000:.3f}", "-threads", "1", "-i", str(src)]
        for i, frame_path in enumerate(frames):
            args += [
                "-map",
                f"{i}:V:0",
                "-frames:v",
                "1",
                "-vf",
                f"scale={tile_width}:-2",
                "-threads",
                "1",
                "-update",
                "1",
                str(frame_path),
            ]
        run_binary(cfg, "ffmpeg", args, timeout=120 * count)
        tiles: list[tuple[Image.Image, str]] = []
        for frame_path, rel_ms in zip(frames, timestamps, strict=True):
            if frame_path.is_file():
                with Image.open(frame_path) as im:
                    tiles.append((im.convert("RGB"), _fmt_mmss(rel_ms)))
        if not tiles:
            raise RuntimeError("no keyframes extracted")
        tile_w = max(im.width for im, _ in tiles)
        tile_h = max(im.height for im, _ in tiles)
        sheet = Image.new("RGB", (cols * tile_w, rows * tile_h), (16, 16, 16))
        draw = ImageDraw.Draw(sheet)
        for idx, (im, label) in enumerate(tiles):
            cx = (idx % cols) * tile_w
            cy = (idx // cols) * tile_h
            sheet.paste(im, (cx, cy))
            draw.rectangle([cx + 4, cy + 4, cx + 64, cy + 24], fill=(0, 0, 0))
            draw.text((cx + 8, cy + 8), label, fill=(255, 255, 255))
        sheet.save(out, format="PNG")
    return out
