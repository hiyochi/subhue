from __future__ import annotations

import math
import struct
import wave
from pathlib import Path
from typing import Any

from .ffmpeg import run_binary


def read_wav_mono16(path: str | Path) -> tuple[list[int], int]:
    with wave.open(str(path), "rb") as wf:
        channels = wf.getnchannels()
        width = wf.getsampwidth()
        rate = wf.getframerate()
        frames = wf.readframes(wf.getnframes())
    if width != 2:
        return [], rate
    total = len(frames) // 2
    samples = struct.unpack("<" + "h" * total, frames[: total * 2])
    if channels > 1:
        mono = list(samples[::channels])
    else:
        mono = list(samples)
    return mono, rate


def detect_speech_intervals(
    wav_path: str | Path,
    *,
    frame_ms: int = 30,
    min_speech_ms: int = 200,
    min_silence_ms: int = 300,
    threshold_db: float | None = None,
) -> list[tuple[int, int]]:
    samples, rate = read_wav_mono16(wav_path)
    if not samples or rate <= 0:
        return []
    frame_len = max(1, int(rate * frame_ms / 1000))
    rms_values: list[float] = []
    for start in range(0, len(samples), frame_len):
        block = samples[start : start + frame_len]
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
        total_ms = round(len(samples) / rate * 1000)
        return [(0, total_ms)]
    return out


def detect_speech_intervals_silero(
    wav_path: str | Path,
    cfg: dict[str, Any],
    *,
    model_path: str | Path | None = None,
) -> list[tuple[int, int]] | None:
    """Attempt Silero VAD via isolated worker; return None if unavailable."""
    from ..core.runner import model_cache_dir, run_worker
    from ..schema.response import SubcliError

    resolved_model = Path(model_path) if model_path else None
    if resolved_model is None:
        cache = model_cache_dir(cfg)
        for candidate in cache.rglob("*silero*.onnx"):
            resolved_model = candidate
            break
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
    except SubcliError:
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
    if duration_ms <= max_chunk_ms:
        return [{"index": 0, "start_ms": 0, "end_ms": duration_ms}]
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
        if duration_ms - target_end <= max_chunk_ms - overlap_ms:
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
    vf = f"scale=-2:{height}:force_original_aspect_ratio=decrease,fps={fps}"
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
