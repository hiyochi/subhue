from __future__ import annotations

import array
import math
import statistics
import sys
import wave
from pathlib import Path
from typing import TYPE_CHECKING, Self

if TYPE_CHECKING:
    from ..schema.ir import Word

ProsodyFeature = tuple[float, float]  # (energy_valley, pitch_reset) both in [0.0, 1.0]

_DEFAULT_MIN_F0_HZ = 65.0
_DEFAULT_MAX_F0_HZ = 380.0
_VOICED_CORR_THRESHOLD = 0.55
_MIN_LOCAL_REF_RMS = 0.004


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


def _rms(samples: list[float]) -> float:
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
) -> float | None:
    """Estimate voiced fundamental frequency via decimated normalized autocorrelation.

    Uses the first-strong-peak heuristic to suppress octave-halving errors.
    """
    if len(samples) < max(32, int(sample_rate * 0.04)):
        return None
    # Decimate to ~4 kHz for fast, noise-tolerant autocorrelation in pure Python.
    factor = max(1, round(sample_rate / 4000))
    decim_rate = sample_rate / factor
    if factor > 1:
        usable = (len(samples) // factor) * factor
        dec = [sum(samples[i : i + factor]) / factor for i in range(0, usable, factor)]
    else:
        dec = list(samples)
    n = len(dec)
    if n < 64:
        return None
    mean_val = sum(dec) / n
    centered = [x - mean_val for x in dec]
    energy = sum(x * x for x in centered)
    if energy <= 1e-8:
        return None

    min_lag = max(4, int(decim_rate / max_f0_hz))
    max_lag = min(n // 2 - 1, int(decim_rate / min_f0_hz))
    if max_lag <= min_lag:
        return None

    corrs: list[tuple[int, float]] = []
    max_corr = 0.0
    for lag in range(min_lag, max_lag + 1):
        span = n - lag
        num = 0.0
        e1 = 0.0
        e2 = 0.0
        for i in range(0, span, 2):
            a = centered[i]
            b = centered[i + lag]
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

    # Pick the first local peak >= 85% of global max to reduce octave-doubling/halving artifacts.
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


def _window_min_rms(samples: list[float], sample_rate: int, *, win_ms: int = 70, hop_ms: int = 10) -> float:
    """Return minimum RMS over a 70 ms sliding window so brief stop closures (/p/, /t/, /k/) don't look like pauses."""
    if not samples:
        return 0.0
    win = max(16, int(sample_rate * win_ms / 1000))
    hop = max(8, int(sample_rate * hop_ms / 1000))
    if len(samples) <= win:
        return _rms(samples)
    best = float("inf")
    for start in range(0, len(samples) - win + 1, hop):
        val = _rms(samples[start : start + win])
        best = min(best, val)
    return 0.0 if best == float("inf") else best


def _estimate_local_ref_rms(pa: ProsodyAudio, center_ms: int, *, half_span_ms: int = 2000) -> float:
    """Sample sparse 20 ms chunks around center_ms to estimate active speaking RMS quickly."""
    lo = max(0, center_ms - half_span_ms)
    hi = min(pa.duration_ms, center_ms + half_span_ms)
    if hi <= lo:
        return 0.0
    step_ms = 120
    vals: list[float] = []
    pos = lo
    while pos < hi:
        chunk = pa.read_ms(pos, min(hi, pos + 25))
        if chunk:
            r = _rms(chunk)
            if r >= _MIN_LOCAL_REF_RMS * 0.5:
                vals.append(r)
        pos += step_ms
    if not vals:
        return 0.0
    if len(vals) >= 4:
        vals.sort()
        return vals[int(len(vals) * 0.65)]
    return statistics.median(vals)


class ProsodyAudio:
    """Lightweight streaming reader for PCM16 WAV files using only Python stdlib."""

    def __init__(self, wf: wave.Wave_read) -> None:
        self._wf = wf
        self.sample_rate: int = wf.getframerate()
        self.channels: int = wf.getnchannels()
        self.sample_width: int = wf.getsampwidth()
        self.total_frames: int = wf.getnframes()
        self.duration_ms: int = round(self.total_frames * 1000.0 / max(1, self.sample_rate))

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

    def read_ms(self, start_ms: int, end_ms: int) -> list[float]:
        if end_ms <= start_ms or self.total_frames <= 0:
            return []
        s_frame = max(0, min(self.total_frames, round(start_ms * self.sample_rate / 1000.0)))
        e_frame = max(s_frame, min(self.total_frames, round(end_ms * self.sample_rate / 1000.0)))
        count = e_frame - s_frame
        if count <= 0:
            return []
        try:
            self._wf.setpos(s_frame)
            raw = self._wf.readframes(count)
        except (OSError, wave.Error):
            return []
        if not raw:
            return []
        arr = array.array("h")
        arr.frombytes(raw)
        if sys.byteorder != "little":
            arr.byteswap()
        if self.channels == 1:
            return [x / 32768.0 for x in arr]
        ch = self.channels
        n_frames = len(arr) // ch
        return [sum(arr[i * ch : (i + 1) * ch]) / (ch * 32768.0) for i in range(n_frames)]


def extract_boundary_prosody_from_audio(
    pa: ProsodyAudio,
    words: list[Word],
) -> list[ProsodyFeature]:
    """Compute language-agnostic (energy_valley, pitch_reset) for each boundary i in 1..len(words)-1."""
    n = len(words)
    out: list[ProsodyFeature] = [(0.0, 0.0)] * n
    if n < 2:
        return out

    # Cache sparse local speaking-level RMS in 1-second buckets to avoid redundant WAV seeks.
    ref_cache: dict[int, float] = {}

    def _ref_rms_at(center_ms: int) -> float:
        bucket = max(0, center_ms // 1000)
        if bucket not in ref_cache:
            ref_cache[bucket] = _estimate_local_ref_rms(pa, bucket * 1000 + 500)
        return ref_cache[bucket]

    for i in range(1, n):
        prev_w = words[i - 1]
        cur_w = words[i]
        gap = max(0, cur_w.start_ms - prev_w.end_ms)
        if gap > 1500:
            # Large explicit silence is already dominated by the gap_ms term.
            out[i] = (1.0, 0.0)
            continue

        mid_ms = (prev_w.end_ms + cur_w.start_ms) // 2
        ref_rms = _ref_rms_at(mid_ms)
        if ref_rms < _MIN_LOCAL_REF_RMS:
            continue

        # 1. Inter-word sustained energy valley (70 ms window rejects brief stop closures like /t/, /k/).
        seam_lo = max(0, min(prev_w.end_ms, cur_w.start_ms) - 80)
        seam_hi = min(pa.duration_ms, max(prev_w.end_ms, cur_w.start_ms) + 80)
        if seam_hi - seam_lo < 80:
            seam_lo = max(0, mid_ms - 60)
            seam_hi = min(pa.duration_ms, mid_ms + 60)
        seam_samples = pa.read_ms(seam_lo, seam_hi)
        seam_min = _window_min_rms(seam_samples, pa.sample_rate)
        drop_db = 20.0 * math.log10((ref_rms + 1e-6) / (seam_min + 1e-6))
        if drop_db <= 10.0:
            energy_valley = 0.0
        else:
            energy_valley = min(1.0, (drop_db - 10.0) / 16.0)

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
                f0_left = _estimate_f0_hz(left_samples, pa.sample_rate)
                f0_right = _estimate_f0_hz(right_samples, pa.sample_rate)
                if f0_left is not None and f0_right is not None:
                    delta_st = 12.0 * math.log2(f0_right / f0_left)
                    abs_st = abs(delta_st)
                    # Reject likely octave-tracking glitches (> 14 semitones).
                    if 2.0 < abs_st <= 14.0:
                        eff_st = abs_st if delta_st > 0 else abs_st * 0.7
                        if eff_st > 2.0:
                            pitch_reset = min(1.0, (eff_st - 2.0) / 5.0)

        out[i] = (round(energy_valley, 4), round(pitch_reset, 4))
    return out


def extract_boundary_prosody_streams(
    wav_path: str | Path | None,
    word_streams: list[list[Word]],
) -> tuple[list[list[ProsodyFeature] | None], str]:
    """Batch-extract (energy_valley, pitch_reset) across multiple word streams sharing one WAV."""
    if not word_streams:
        return [], "none"
    if not wav_path:
        return [None] * len(word_streams), "unavailable"
    pa = ProsodyAudio.open(wav_path)
    if pa is None:
        return [None] * len(word_streams), "unavailable"
    with pa:
        results: list[list[ProsodyFeature] | None] = [
            extract_boundary_prosody_from_audio(pa, stream) for stream in word_streams
        ]
    return results, "wav_rms_f0"
