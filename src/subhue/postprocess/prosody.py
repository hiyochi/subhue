from __future__ import annotations

import array
import math
import statistics
import sys
import wave
from pathlib import Path
from typing import TYPE_CHECKING, Any, Self

if TYPE_CHECKING:
    from ..schema.ir import Word

ProsodyFeature = tuple[float, float]  # (energy_valley, pitch_reset) both in [0.0, 1.0]

_DEFAULT_MIN_F0_HZ = 65.0
_DEFAULT_MAX_F0_HZ = 380.0
_VOICED_CORR_THRESHOLD = 0.55
_MIN_LOCAL_REF_RMS = 0.004
_PREFETCH_PAD_MS = 2500
_MAX_CHUNK_MS = 90_000


def _try_import_numpy() -> Any | None:
    try:
        import numpy as np  # ty: ignore[import-not-found]
    except Exception:
        return None
    return np


def resolve_prosody_wav(run_dir: str | Path) -> Path | None:
    """Locate the best already-cached 16 kHz PCM16 WAV for acoustic prosody extraction."""
    from ..core.cache import find_media_chunk_file

    return find_media_chunk_file(
        Path(run_dir),
        "align_16k_vocals.wav",
        "analysis_16k_vocals.wav",
        "align_16k_center.wav",
        "analysis_16k_center.wav",
        "align_16k.wav",
        "analysis_16k.wav",
    )


def _rms(samples: list[float] | array.array[float]) -> float:
    if not samples:
        return 0.0
    total = sum(x * x for x in samples)
    return math.sqrt(total / len(samples))


def _estimate_f0_hz(
    samples: list[float],
    sample_rate: int,
    *,
    min_f0_hz: float = _DEFAULT_MIN_F0_HZ,
    max_f0_hz: float = _DEFAULT_MAX_F0_HZ,
    np_mod: Any | None = None,
) -> float | None:
    """Estimate voiced fundamental frequency via decimated normalized autocorrelation.

    Uses the first-strong-peak heuristic to suppress octave-halving errors.
    """
    if len(samples) < max(32, int(sample_rate * 0.04)):
        return None
    factor = max(1, round(sample_rate / 4000))
    decim_rate = sample_rate / factor
    if np_mod is not None:
        arr = np_mod.asarray(samples, dtype=np_mod.float32)
        if factor > 1:
            usable = (arr.size // factor) * factor
            if usable < factor * 64:
                return None
            dec = arr[:usable].reshape(-1, factor).mean(axis=1)
        else:
            dec = arr
        n = int(dec.size)
        if n < 64:
            return None
        centered = dec - float(dec.mean())
        if float(np_mod.dot(centered, centered)) <= 1e-8:
            return None
        min_lag = max(4, int(decim_rate / max_f0_hz))
        max_lag = min(n // 2 - 1, int(decim_rate / min_f0_hz))
        if max_lag <= min_lag:
            return None
        corrs: list[tuple[int, float]] = []
        max_corr = 0.0
        for lag in range(min_lag, max_lag + 1):
            a = centered[:-lag]
            b = centered[lag:]
            denom = float(np_mod.sqrt(np_mod.dot(a, a) * np_mod.dot(b, b)))
            if denom <= 1e-9:
                continue
            r = float(np_mod.dot(a, b)) / denom
            corrs.append((lag, r))
            max_corr = max(max_corr, r)
    else:
        if factor > 1:
            usable = (len(samples) // factor) * factor
            dec = [sum(samples[i : i + factor]) / factor for i in range(0, usable, factor)]
        else:
            dec = list(samples)
        n = len(dec)
        if n < 64:
            return None
        mean_val = sum(dec) / n
        centered_py = [x - mean_val for x in dec]
        if sum(x * x for x in centered_py) <= 1e-8:
            return None
        min_lag = max(4, int(decim_rate / max_f0_hz))
        max_lag = min(n // 2 - 1, int(decim_rate / min_f0_hz))
        if max_lag <= min_lag:
            return None
        corrs = []
        max_corr = 0.0
        for lag in range(min_lag, max_lag + 1):
            span = n - lag
            num = 0.0
            e1 = 0.0
            e2 = 0.0
            for i in range(0, span, 2):
                a = centered_py[i]
                b = centered_py[i + lag]
                num += a * b
                e1 += a * a
                e2 += b * b
            denom = math.sqrt(e1 * e2)
            if denom <= 1e-9:
                continue
            r = num / denom
            corrs.append((lag, r))
            max_corr = max(max_corr, r)

    if max_corr < _VOICED_CORR_THRESHOLD or not corrs:
        return None

    threshold = max(_VOICED_CORR_THRESHOLD, max_corr * 0.85)
    best_lag: int | None = None
    for idx, (lag, r) in enumerate(corrs):
        if r < threshold:
            continue
        left_r = corrs[idx - 1][1] if idx > 0 else -1.0
        right_r = corrs[idx + 1][1] if idx + 1 < len(corrs) else -1.0
        if r >= left_r and r >= right_r:
            best_lag = lag
            break
    if best_lag is None:
        best_lag = max(corrs, key=lambda pair: pair[1])[0]
    if best_lag <= 0:
        return None
    return decim_rate / best_lag


def _window_min_rms(
    samples: list[float],
    sample_rate: int,
    *,
    win_ms: int = 70,
    hop_ms: int = 10,
    np_mod: Any | None = None,
) -> float:
    """Return minimum RMS over a 70 ms sliding window so brief stop closures (/p/, /t/, /k/) don't look like pauses."""
    if not samples:
        return 0.0
    win = max(16, int(sample_rate * win_ms / 1000))
    hop = max(8, int(sample_rate * hop_ms / 1000))
    if len(samples) <= win:
        return _rms(samples)
    if np_mod is not None:
        arr = np_mod.asarray(samples, dtype=np_mod.float32)
        sq = arr * arr
        csum = np_mod.empty(sq.size + 1, dtype=np_mod.float64)
        csum[0] = 0.0
        np_mod.cumsum(sq, out=csum[1:])
        starts = np_mod.arange(0, sq.size - win + 1, hop)
        means = (csum[starts + win] - csum[starts]) / float(win)
        min_mean = float(means.min())
        return math.sqrt(max(0.0, min_mean))
    # O(N) prefix-sum sliding RMS avoids recomputing squares for overlapping windows.
    prefix = [0.0] * (len(samples) + 1)
    acc = 0.0
    for idx, x in enumerate(samples):
        acc += x * x
        prefix[idx + 1] = acc
    inv_win = 1.0 / win
    best = float("inf")
    for start in range(0, len(samples) - win + 1, hop):
        mean_sq = (prefix[start + win] - prefix[start]) * inv_win
        best = min(best, mean_sq)
    return 0.0 if best == float("inf") else math.sqrt(max(0.0, best))


def _estimate_snr_and_confidence(ref_rms_vals: list[float], floor_rms_vals: list[float]) -> tuple[float | None, float]:
    """Estimate speech-to-background SNR (dB) and prosody reliability multiplier [0.2, 1.0]."""
    if not ref_rms_vals or not floor_rms_vals:
        return None, 1.0
    p_hi = statistics.median(ref_rms_vals)
    sorted_floor = sorted(floor_rms_vals)
    # Use the 5th percentile across the stream so fast continuous speech (>85% voiced)
    # still reveals true inter-phrase silence floor rather than mistaking vowels for BGM.
    p_lo = sorted_floor[min(len(sorted_floor) - 1, max(0, int(len(sorted_floor) * 0.05)))]
    if p_hi < _MIN_LOCAL_REF_RMS:
        return None, 0.2
    snr_db = 20.0 * math.log10((p_hi + 1e-6) / (p_lo + 1e-6))
    confidence = max(0.2, min(1.0, (snr_db - 6.0) / 12.0))
    return round(snr_db, 2), round(confidence, 3)


class ProsodyAudio:
    """Lightweight sequential-buffered reader for PCM16 WAV files using Python stdlib (+ optional numpy)."""

    def __init__(self, wf: wave.Wave_read) -> None:
        self._wf = wf
        self.sample_rate: int = wf.getframerate()
        self.channels: int = wf.getnchannels()
        self.sample_width: int = wf.getsampwidth()
        self.total_frames: int = wf.getnframes()
        self.duration_ms: int = round(self.total_frames * 1000.0 / max(1, self.sample_rate))
        # Single cached contiguous block avoids tens of thousands of random wf.setpos() calls.
        self._buf_start_frame: int = 0
        self._buf_end_frame: int = 0
        self._buf_samples: list[float] = []

    @classmethod
    def open(cls, wav_path: str | Path) -> ProsodyAudio | None:
        path = Path(wav_path)
        if not path.is_file():
            return None
        try:
            wf = wave.open(str(path), "rb")  # noqa: SIM115 - owned by returned ProsodyAudio context manager
        except (OSError, wave.Error):
            return None
        if wf.getsampwidth() != 2 or wf.getframerate() < 8000 or wf.getnframes() <= 0:
            wf.close()
            return None
        return cls(wf)

    def close(self) -> None:
        try:
            self._wf.close()
        except Exception:
            pass

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def _load_block(self, start_frame: int, end_frame: int) -> None:
        s_f = max(0, min(self.total_frames, start_frame))
        e_f = max(s_f, min(self.total_frames, end_frame))
        count = e_f - s_f
        if count <= 0:
            self._buf_start_frame = s_f
            self._buf_end_frame = s_f
            self._buf_samples = []
            return
        try:
            self._wf.setpos(s_f)
            raw = self._wf.readframes(count)
        except (OSError, wave.Error):
            self._buf_start_frame = s_f
            self._buf_end_frame = s_f
            self._buf_samples = []
            return
        arr = array.array("h")
        arr.frombytes(raw)
        if sys.byteorder != "little":
            arr.byteswap()
        if self.channels == 1:
            samples = [x * (1.0 / 32768.0) for x in arr]
        else:
            ch = self.channels
            inv = 1.0 / (ch * 32768.0)
            n_frames = len(arr) // ch
            samples = [sum(arr[i * ch : (i + 1) * ch]) * inv for i in range(n_frames)]
        self._buf_start_frame = s_f
        self._buf_end_frame = s_f + len(samples)
        self._buf_samples = samples

    def read_ms(self, start_ms: int, end_ms: int) -> list[float]:
        if end_ms <= start_ms or self.total_frames <= 0:
            return []
        s_frame = max(0, min(self.total_frames, round(start_ms * self.sample_rate / 1000.0)))
        e_frame = max(s_frame, min(self.total_frames, round(end_ms * self.sample_rate / 1000.0)))
        if e_frame <= s_frame:
            return []
        if not (self._buf_start_frame <= s_frame and e_frame <= self._buf_end_frame):
            chunk_frames = round(_MAX_CHUNK_MS * self.sample_rate / 1000.0)
            pad_frames = round(_PREFETCH_PAD_MS * self.sample_rate / 1000.0)
            load_start = max(0, s_frame - pad_frames)
            load_end = min(self.total_frames, max(e_frame + pad_frames, load_start + chunk_frames))
            self._load_block(load_start, load_end)
        lo = max(0, s_frame - self._buf_start_frame)
        hi = min(len(self._buf_samples), e_frame - self._buf_start_frame)
        if hi <= lo:
            return []
        return self._buf_samples[lo:hi]


def _estimate_local_ref_and_floor(
    pa: ProsodyAudio,
    center_ms: int,
    *,
    half_span_ms: int = 2000,
) -> tuple[float, float]:
    """Sample sparse 25 ms chunks around center_ms to estimate active speaking RMS and background floor."""
    lo = max(0, center_ms - half_span_ms)
    hi = min(pa.duration_ms, center_ms + half_span_ms)
    if hi <= lo:
        return 0.0, 0.0
    step_ms = 120
    all_vals: list[float] = []
    pos = lo
    while pos < hi:
        chunk = pa.read_ms(pos, min(hi, pos + 25))
        if chunk:
            all_vals.append(_rms(chunk))
        pos += step_ms
    if not all_vals:
        return 0.0, 0.0
    all_vals.sort()
    floor_val = all_vals[0]
    active = [r for r in all_vals if r >= _MIN_LOCAL_REF_RMS * 0.5]
    if not active:
        return 0.0, floor_val
    ref_val = active[int(len(active) * 0.65)] if len(active) >= 4 else statistics.median(active)
    return ref_val, floor_val


def extract_boundary_prosody_from_audio(
    pa: ProsodyAudio,
    words: list[Word],
    *,
    np_mod: Any | None = None,
) -> tuple[list[ProsodyFeature], list[float], list[float]]:
    """Compute language-agnostic (energy_valley, pitch_reset) for each boundary i in 1..len(words)-1."""
    n = len(words)
    out: list[ProsodyFeature] = [(0.0, 0.0)] * n
    if n < 2:
        return out, [], []

    ref_cache: dict[int, tuple[float, float]] = {}
    observed_floors: list[float] = []

    def _ref_at(center_ms: int) -> tuple[float, float]:
        bucket = max(0, center_ms // 1000)
        if bucket not in ref_cache:
            ref_cache[bucket] = _estimate_local_ref_and_floor(pa, bucket * 1000 + 500)
        return ref_cache[bucket]

    for i in range(1, n):
        prev_w = words[i - 1]
        cur_w = words[i]
        gap = max(0, cur_w.start_ms - prev_w.end_ms)
        if gap > 1500:
            out[i] = (1.0, 0.0)
            continue

        mid_ms = (prev_w.end_ms + cur_w.start_ms) // 2
        ref_rms, _floor_rms = _ref_at(mid_ms)
        if ref_rms < _MIN_LOCAL_REF_RMS:
            continue

        # 1. Inter-word sustained energy valley (70 ms window rejects brief stop closures like /p/, /t/, /k/).
        seam_lo = max(0, min(prev_w.end_ms, cur_w.start_ms) - 80)
        seam_hi = min(pa.duration_ms, max(prev_w.end_ms, cur_w.start_ms) + 80)
        if seam_hi - seam_lo < 80:
            seam_lo = max(0, mid_ms - 60)
            seam_hi = min(pa.duration_ms, mid_ms + 60)
        seam_samples = pa.read_ms(seam_lo, seam_hi)
        seam_min = _window_min_rms(seam_samples, pa.sample_rate, np_mod=np_mod)
        observed_floors.append(seam_min)
        drop_db = 20.0 * math.log10((ref_rms + 1e-6) / (seam_min + 1e-6))
        energy_valley = 0.0 if drop_db <= 10.0 else min(1.0, (drop_db - 10.0) / 16.0)

        # 2. Voiced pitch reset across candidate boundaries (gated on subtle valley or gap for speed & precision).
        # Avoids bare falling-tone triggers so tonal languages (ZH/YUE/VI/TH) do not suffer false cuts.
        pitch_reset = 0.0
        left_dur = prev_w.end_ms - prev_w.start_ms
        right_dur = cur_w.end_ms - cur_w.start_ms
        if (energy_valley >= 0.15 or gap >= 40) and left_dur >= 55 and right_dur >= 55:
            left_lo = max(prev_w.start_ms, prev_w.end_ms - 180)
            left_samples = pa.read_ms(left_lo, prev_w.end_ms)
            right_hi = min(cur_w.end_ms, cur_w.start_ms + 180)
            right_samples = pa.read_ms(cur_w.start_ms, right_hi)
            if (
                left_samples
                and right_samples
                and _rms(left_samples) >= ref_rms * 0.15
                and _rms(right_samples) >= ref_rms * 0.15
            ):
                f0_left = _estimate_f0_hz(left_samples, pa.sample_rate, np_mod=np_mod)
                f0_right = _estimate_f0_hz(right_samples, pa.sample_rate, np_mod=np_mod)
                if f0_left is not None and f0_right is not None:
                    delta_st = 12.0 * math.log2(f0_right / f0_left)
                    abs_st = abs(delta_st)
                    if 2.0 < abs_st <= 14.0:
                        eff_st = abs_st if delta_st > 0 else abs_st * 0.7
                        if eff_st > 2.0:
                            pitch_reset = min(1.0, (eff_st - 2.0) / 5.0)

        out[i] = (round(energy_valley, 4), round(pitch_reset, 4))

    ref_vals = [r for r, _f in ref_cache.values() if r > 0]
    floor_vals = [*observed_floors, *(f for _r, f in ref_cache.values() if f >= 0)]
    return out, ref_vals, floor_vals


def extract_boundary_prosody_with_meta(
    wav_path: str | Path | None,
    word_streams: list[list[Word]],
) -> tuple[list[list[ProsodyFeature] | None], str, dict[str, Any]]:
    """Batch-extract prosody features plus SNR/BGM reliability metadata across word streams."""
    if not word_streams:
        return [], "none", {"confidence": 1.0, "snr_db": None, "engine": "none"}
    if not wav_path:
        return [None] * len(word_streams), "unavailable", {"confidence": 1.0, "snr_db": None, "engine": "none"}
    pa = ProsodyAudio.open(wav_path)
    if pa is None:
        return [None] * len(word_streams), "unavailable", {"confidence": 1.0, "snr_db": None, "engine": "none"}
    np_mod = _try_import_numpy()
    engine = "numpy" if np_mod is not None else "stdlib"
    all_refs: list[float] = []
    all_floors: list[float] = []
    with pa:
        results: list[list[ProsodyFeature] | None] = []
        for stream in word_streams:
            feats, refs, floors = extract_boundary_prosody_from_audio(pa, stream, np_mod=np_mod)
            results.append(feats)
            all_refs.extend(refs)
            all_floors.extend(floors)
    snr_db, confidence = _estimate_snr_and_confidence(all_refs, all_floors)
    return results, "wav_rms_f0", {"confidence": confidence, "snr_db": snr_db, "engine": engine}


def extract_boundary_prosody_streams(
    wav_path: str | Path | None,
    word_streams: list[list[Word]],
) -> tuple[list[list[ProsodyFeature] | None], str]:
    """Batch-extract (energy_valley, pitch_reset) across multiple word streams sharing one WAV."""
    results, mode, _meta = extract_boundary_prosody_with_meta(wav_path, word_streams)
    return results, mode
