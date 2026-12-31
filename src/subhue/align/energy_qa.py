"""Vocal-track RMS energy envelope analysis, boundary snapping, and timeline QA."""

from __future__ import annotations

import array
import math
import re
import sys
import wave
from pathlib import Path
from typing import Any

from ..schema.ir import Segment, grapheme_len

_SPARK_CHARS = " .:-=+*#%@"
_HALLUCINATION_RE = re.compile(
    r"(ご視聴ありがとう|チャンネル登録|高評価|字幕制作|作詞・作曲|編曲|"
    r"请不吝点赞|谢谢观看|感谢观看|下集更精彩|字幕由.{0,10}(制作|提供|翻译)|"
    r"thanks?\s+for\s+watching|thank\s+you\s+for\s+watching|subtitles?\s+by|amara\.org)",
    re.IGNORECASE,
)


def is_likely_asr_hallucination(text: str) -> bool:
    """Return True for common outro/credits/noise ASR hallucinations or empty punctuation."""
    cleaned = (text or "").strip()
    if not cleaned:
        return True
    if not any(ch.isalnum() for ch in cleaned):
        return True
    if _HALLUCINATION_RE.search(cleaned):
        return True
    # Detect obvious short repetition loops (e.g. 'あああああ' or 'hey hey hey hey').
    compact = re.sub(r"\s+", "", cleaned)
    return bool(len(compact) >= 6 and re.search(r"(.{1,4})\1{3,}", compact))


def slice_wav_range(
    src_wav: str | Path,
    dst_wav: str | Path,
    start_ms: int,
    end_ms: int,
    *,
    pad_ms: int = 250,
) -> tuple[int, int]:
    """Slice a PCM WAV segment with padding using stdlib wave; returns actual (clip_start_ms, clip_end_ms)."""
    src = Path(src_wav)
    dst = Path(dst_wav)
    dst.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(src), "rb") as wf:
        params = wf.getparams()
        rate = params.framerate
        nframes = params.nframes
        duration_ms = round(nframes / rate * 1000) if rate > 0 else 0
        clip_start_ms = max(0, int(start_ms) - max(0, pad_ms))
        clip_end_ms = min(duration_ms, int(end_ms) + max(0, pad_ms))
        start_f = max(0, min(nframes, int(rate * clip_start_ms / 1000)))
        end_f = max(start_f, min(nframes, int(rate * clip_end_ms / 1000)))
        wf.setpos(start_f)
        data = wf.readframes(end_f - start_f)
    with wave.open(str(dst), "wb") as out_wf:
        out_wf.setparams(params)
        out_wf.writeframes(data)
    return clip_start_ms, clip_end_ms


def filter_regions_with_vad(
    regions: list[dict[str, Any]],
    vad_intervals: list[tuple[int, int]],
    *,
    min_overlap_ms: int = 200,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Split unmatched vocal energy regions into VAD-confirmed candidates and likely instrumental leaks."""
    kept: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    for reg in regions:
        r_start = int(reg.get("start_ms") or 0)
        r_end = int(reg.get("end_ms") or 0)
        overlap = 0
        for v_start, v_end in vad_intervals:
            lo = max(r_start, int(v_start))
            hi = min(r_end, int(v_end))
            if hi > lo:
                overlap += hi - lo
        enriched = {**reg, "vad_overlap_ms": overlap, "vad_passed": overlap >= min_overlap_ms}
        if overlap >= min_overlap_ms:
            kept.append(enriched)
        else:
            rejected.append(enriched)
    return kept, rejected


def _is_non_vocal_kind(seg: Segment) -> bool:
    return seg.kind in {"sound_event", "music"} or bool(seg.ext.get("exclude_from_delivery"))


def compute_rms_envelope(
    wav_path: str | Path,
    *,
    frame_ms: int = 25,
    threshold_db: float | None = None,
) -> dict[str, Any]:
    """Compute a normalized mono RMS energy envelope (0..1) from a 16-bit PCM WAV file."""
    path = Path(wav_path)
    if not path.is_file():
        return {
            "path": str(path),
            "frame_ms": frame_ms,
            "duration_ms": 0,
            "rms": [],
            "peak": 0.0,
            "noise_floor": 0.0,
            "active_threshold": 0.0,
        }
    rms_values: list[float] = []
    total_mono = 0
    rate = 0
    frame_len = 1
    with wave.open(str(path), "rb") as wf:
        channels = wf.getnchannels()
        width = wf.getsampwidth()
        rate = wf.getframerate()
        if width != 2 or rate <= 0:
            return {
                "path": str(path),
                "frame_ms": frame_ms,
                "duration_ms": 0,
                "rms": [],
                "peak": 0.0,
                "noise_floor": 0.0,
                "active_threshold": 0.0,
            }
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
                rms_values.append(math.sqrt(energy) / 32768.0)

    duration_ms = round(total_mono / rate * 1000) if rate > 0 else 0
    if not rms_values:
        return {
            "path": str(path),
            "frame_ms": frame_ms,
            "duration_ms": duration_ms,
            "rms": [],
            "peak": 0.0,
            "noise_floor": 0.0,
            "active_threshold": 0.0,
        }

    peak = max(rms_values)
    sorted_rms = sorted(rms_values)
    noise_floor = sorted_rms[min(len(sorted_rms) - 1, int(len(sorted_rms) * 0.2))]
    if peak <= 0.0:
        threshold = 1.0
    elif threshold_db is not None:
        threshold = peak * (10.0 ** (threshold_db / 20.0))
    else:
        threshold = max(noise_floor * 3.0, peak * 0.06, 0.008)

    return {
        "path": str(path),
        "frame_ms": frame_ms,
        "duration_ms": duration_ms,
        "rms": rms_values,
        "peak": peak,
        "noise_floor": noise_floor,
        "active_threshold": threshold,
    }


def _avg_rms_in_range(envelope: dict[str, Any], start_ms: int, end_ms: int) -> float:
    rms: list[float] = envelope.get("rms") or []
    frame_ms = max(1, int(envelope.get("frame_ms") or 25))
    if not rms or end_ms <= start_ms:
        return 0.0
    lo = max(0, min(len(rms) - 1, start_ms // frame_ms))
    hi = max(lo + 1, min(len(rms), math.ceil(end_ms / frame_ms)))
    window = rms[lo:hi]
    return sum(window) / len(window) if window else 0.0


def find_active_vocal_regions(
    envelope: dict[str, Any],
    *,
    min_active_ms: int = 200,
    min_silence_ms: int = 300,
) -> list[tuple[int, int]]:
    """Return merged (start_ms, end_ms) regions whose RMS exceeds the active threshold."""
    rms: list[float] = envelope.get("rms") or []
    frame_ms = max(1, int(envelope.get("frame_ms") or 25))
    threshold = float(envelope.get("active_threshold") or 0.0)
    duration_ms = int(envelope.get("duration_ms") or len(rms) * frame_ms)
    if not rms or float(envelope.get("peak") or 0.0) <= 0.0:
        return []

    raw_regions: list[list[int]] = []
    in_region = False
    start_idx = 0
    for idx, val in enumerate(rms):
        if val >= threshold and not in_region:
            start_idx = idx
            in_region = True
        elif val < threshold and in_region:
            raw_regions.append([start_idx, idx])
            in_region = False
    if in_region:
        raw_regions.append([start_idx, len(rms)])

    min_silence_frames = max(1, round(min_silence_ms / frame_ms))
    merged: list[list[int]] = []
    for s_idx, e_idx in raw_regions:
        if merged and s_idx - merged[-1][1] < min_silence_frames:
            merged[-1][1] = e_idx
        else:
            merged.append([s_idx, e_idx])

    min_active_frames = max(1, round(min_active_ms / frame_ms))
    out: list[tuple[int, int]] = []
    for s_idx, e_idx in merged:
        if e_idx - s_idx >= min_active_frames:
            out.append((s_idx * frame_ms, min(duration_ms, e_idx * frame_ms)))
    return out


def find_unmatched_vocal_regions(
    active_regions: list[tuple[int, int]],
    segments: list[Segment],
    *,
    min_duration_ms: int = 500,
    margin_ms: int = 150,
) -> list[dict[str, Any]]:
    """Return active vocal intervals that are not covered by any vocal segment (possible ad-libs / missed lines)."""
    if not active_regions:
        return []
    covered = sorted(
        (max(0, s.start_ms - margin_ms), s.end_ms + margin_ms)
        for s in segments
        if s.text.strip() and not _is_non_vocal_kind(s) and s.end_ms > s.start_ms
    )
    merged_cov: list[list[int]] = []
    for s_ms, e_ms in covered:
        if merged_cov and s_ms <= merged_cov[-1][1]:
            merged_cov[-1][1] = max(merged_cov[-1][1], e_ms)
        else:
            merged_cov.append([s_ms, e_ms])

    unmatched: list[dict[str, Any]] = []
    for act_s, act_e in active_regions:
        cursor = act_s
        for cov_s, cov_e in merged_cov:
            if cov_e <= cursor:
                continue
            if cov_s >= act_e:
                break
            if cov_s > cursor and (cov_s - cursor) >= min_duration_ms:
                unmatched.append({"start_ms": cursor, "end_ms": cov_s, "duration_ms": cov_s - cursor})
            cursor = max(cursor, cov_e)
        if act_e > cursor and (act_e - cursor) >= min_duration_ms:
            unmatched.append({"start_ms": cursor, "end_ms": act_e, "duration_ms": act_e - cursor})
    return unmatched


def snap_segments_to_energy(
    segments: list[Segment],
    envelope: dict[str, Any],
    *,
    max_start_shift_ms: int = 350,
    max_tail_extend_ms: int = 900,
    min_shift_ms: int = 60,
    tail_pad_ms: int = 80,
    silence_ratio: float = 0.65,
    tail_ratio: float = 0.85,
) -> dict[str, Any]:
    """Tighten starts that sit in silence and extend ends cut before vocal decay."""
    rms: list[float] = envelope.get("rms") or []
    frame_ms = max(1, int(envelope.get("frame_ms") or 25))
    threshold = float(envelope.get("active_threshold") or 0.0)
    duration_ms = int(envelope.get("duration_ms") or len(rms) * frame_ms)
    if not rms or float(envelope.get("peak") or 0.0) <= 0.0:
        return {"adjusted": 0, "start_adjusted": 0, "end_extended": 0, "changes": []}

    start_thresh = threshold * silence_ratio
    tail_thresh = threshold * tail_ratio
    changes: list[dict[str, Any]] = []
    start_adjusted = 0
    end_extended = 0

    by_track: dict[int, list[Segment]] = {}
    for seg in segments:
        if seg.text.strip() and not _is_non_vocal_kind(seg) and seg.end_ms > seg.start_ms:
            by_track.setdefault(seg.track, []).append(seg)

    for track_segs in by_track.values():
        track_segs.sort(key=lambda s: (s.start_ms, s.end_ms, s.id))
        for idx, seg in enumerate(track_segs):
            orig_start = seg.start_ms
            orig_end = seg.end_ms
            new_start = orig_start
            new_end = orig_end

            # 1) Advance start if opening is silent up to max_start_shift_ms.
            s_frame = max(0, min(len(rms) - 1, orig_start // frame_ms))
            e_frame = max(s_frame + 1, min(len(rms), math.ceil(orig_end / frame_ms)))
            if rms[s_frame] < start_thresh:
                limit_frame = min(e_frame - 1, s_frame + max(1, max_start_shift_ms // frame_ms))
                found_on: int | None = None
                for f_idx in range(s_frame, limit_frame + 1):
                    if rms[f_idx] >= start_thresh:
                        found_on = f_idx
                        break
                if found_on is not None:
                    cand_start = max(orig_start, found_on * frame_ms - frame_ms)
                    if cand_start - orig_start >= min_shift_ms and orig_end - cand_start >= 250:
                        new_start = cand_start

            # 2) Extend end if vocal energy remains sustained beyond orig_end without crossing next segment.
            next_start = track_segs[idx + 1].start_ms if idx + 1 < len(track_segs) else duration_ms
            hard_limit = min(duration_ms, next_start, orig_end + max_tail_extend_ms)
            end_frame = max(0, min(len(rms) - 1, orig_end // frame_ms))
            if hard_limit > orig_end + min_shift_ms and rms[end_frame] >= tail_thresh:
                max_f = min(len(rms), math.ceil(hard_limit / frame_ms))
                last_active = end_frame
                quiet_run = 0
                for f_idx in range(end_frame, max_f):
                    if rms[f_idx] >= tail_thresh:
                        last_active = f_idx
                        quiet_run = 0
                    else:
                        quiet_run += 1
                        if quiet_run >= 2:
                            break
                cand_end = min(hard_limit, (last_active + 1) * frame_ms + tail_pad_ms)
                if cand_end - orig_end >= min_shift_ms:
                    new_end = cand_end

            if new_start != orig_start or new_end != orig_end:
                if new_start != orig_start:
                    start_adjusted += 1
                if new_end != orig_end:
                    end_extended += 1
                seg.start_ms = new_start
                seg.end_ms = new_end
                if seg.words:
                    for w in seg.words:
                        w.start_ms = max(new_start, min(new_end, w.start_ms))
                        w.end_ms = max(w.start_ms, min(new_end, w.end_ms))
                    if seg.words[0].start_ms == orig_start:
                        seg.words[0].start_ms = new_start
                    if seg.words[-1].end_ms == orig_end:
                        seg.words[-1].end_ms = new_end
                changes.append(
                    {
                        "seg_id": seg.id,
                        "old_start_ms": orig_start,
                        "new_start_ms": new_start,
                        "old_end_ms": orig_end,
                        "new_end_ms": new_end,
                    }
                )

    return {
        "adjusted": len(changes),
        "start_adjusted": start_adjusted,
        "end_extended": end_extended,
        "changes": changes,
    }


def _find_tail_decay_end_ms(
    envelope: dict[str, Any],
    end_ms: int,
    *,
    hard_limit_ms: int,
    tail_thresh: float,
    min_sustained_frames: int = 3,
) -> int | None:
    rms: list[float] = envelope.get("rms") or []
    frame_ms = max(1, int(envelope.get("frame_ms") or 25))
    if not rms or hard_limit_ms <= end_ms:
        return None
    start_f = max(0, min(len(rms) - 1, end_ms // frame_ms))
    limit_f = min(len(rms), math.ceil(hard_limit_ms / frame_ms))
    if limit_f - start_f < min_sustained_frames:
        return None
    if any(rms[f_idx] < tail_thresh for f_idx in range(start_f, start_f + min_sustained_frames)):
        return None
    last_active = start_f + min_sustained_frames - 1
    quiet_run = 0
    for f_idx in range(last_active + 1, limit_f):
        if rms[f_idx] >= tail_thresh:
            last_active = f_idx
            quiet_run = 0
        else:
            quiet_run += 1
            if quiet_run >= 2:
                break
    return min(hard_limit_ms, (last_active + 1) * frame_ms)


def detect_alignment_word_anomalies(
    segments: list[Segment],
    *,
    compressed_cps_singing: float = 18.0,
    compressed_cps_speech: float = 28.0,
    compressed_min_chars: int = 4,
) -> list[dict[str, Any]]:
    """Detect zero-duration words and severely compressed cues."""
    issues: list[dict[str, Any]] = []
    for seg in segments:
        if not seg.text.strip() or _is_non_vocal_kind(seg):
            continue
        zero_words: list[str] = []
        for w in seg.words:
            if w.is_punctuation or not w.text.strip():
                continue
            if w.end_ms <= w.start_ms:
                zero_words.append(w.text)
        if zero_words:
            issues.append(
                {
                    "severity": "warning",
                    "code": "ZERO_DURATION_WORD",
                    "seg_id": seg.id,
                    "message": (
                        f"{len(zero_words)} zero-duration word(s) in {seg.id}: {', '.join(zero_words[:5])}; "
                        "re-align with an alternative aligner (e.g. ctc/cohere) or inspect waveform"
                    ),
                    "zero_words": zero_words[:10],
                    "zero_word_count": len(zero_words),
                }
            )
        dur = seg.end_ms - seg.start_ms
        chars = grapheme_len(seg.text.strip())
        if dur > 0 and chars >= compressed_min_chars:
            cps = chars / (dur / 1000.0)
            limit = compressed_cps_singing if seg.kind == "singing" else compressed_cps_speech
            if cps > limit or (seg.kind == "singing" and chars >= 5 and dur < 650):
                issues.append(
                    {
                        "severity": "warning",
                        "code": "COMPRESSED_SEGMENT",
                        "seg_id": seg.id,
                        "message": (
                            f"segment compressed to {dur}ms for {chars} chars ({cps:.1f} CPS); "
                            "possible forced-alignment collapse"
                        ),
                        "duration_ms": dur,
                        "chars": chars,
                        "cps": round(cps, 2),
                    }
                )
    return issues


def compare_aligner_boundaries(
    segments: list[Segment],
    reference_segments: list[Segment],
    *,
    diff_threshold_ms: int = 300,
) -> list[dict[str, Any]]:
    """Flag segments whose start or end differs from an alternative aligner by > diff_threshold_ms."""
    ref_by_id = {s.id: s for s in reference_segments if s.text.strip()}
    issues: list[dict[str, Any]] = []
    for seg in segments:
        if not seg.text.strip() or _is_non_vocal_kind(seg):
            continue
        ref = ref_by_id.get(seg.id)
        if ref is None:
            continue
        start_delta = seg.start_ms - ref.start_ms
        end_delta = seg.end_ms - ref.end_ms
        if abs(start_delta) > diff_threshold_ms or abs(end_delta) > diff_threshold_ms:
            issues.append(
                {
                    "severity": "warning",
                    "code": "ALIGNER_DISAGREEMENT",
                    "seg_id": seg.id,
                    "message": (
                        f"boundary differs from alternate aligner by start={start_delta:+d}ms, "
                        f"end={end_delta:+d}ms (threshold={diff_threshold_ms}ms)"
                    ),
                    "start_delta_ms": start_delta,
                    "end_delta_ms": end_delta,
                }
            )
    return issues


def format_timeline_report(
    envelope: dict[str, Any],
    segments: list[Segment],
    *,
    bucket_ms: int | None = None,
    width: int = 60,
) -> str:
    """Render a compact ASCII RMS energy vs subtitle-interval timeline report."""
    rms: list[float] = envelope.get("rms") or []
    frame_ms = max(1, int(envelope.get("frame_ms") or 25))
    duration_ms = int(envelope.get("duration_ms") or len(rms) * frame_ms)
    peak = float(envelope.get("peak") or 0.0)
    if duration_ms <= 0 or not rms:
        return "(no audio energy data)"

    if bucket_ms is None:
        # Target roughly 40-120 readable rows regardless of clip length.
        bucket_ms = max(500, int(math.ceil(duration_ms / max(20, min(100, width)) / 500.0) * 500))
    bucket_ms = max(100, bucket_ms)
    threshold = float(envelope.get("active_threshold") or 0.0)
    active_segs = [s for s in segments if s.text.strip() and not _is_non_vocal_kind(s) and s.end_ms > s.start_ms]

    lines: list[str] = [
        f"RMS timeline (duration={duration_ms / 1000:.2f}s, peak={peak:.3f}, thr={threshold:.3f}, bucket={bucket_ms}ms)"
    ]
    bar_width = 16
    for t0 in range(0, duration_ms, bucket_ms):
        t1 = min(duration_ms, t0 + bucket_ms)
        avg = _avg_rms_in_range(envelope, t0, t1)
        f0 = max(0, min(len(rms) - 1, t0 // frame_ms))
        f1 = max(f0 + 1, min(len(rms), math.ceil(t1 / frame_ms)))
        local_peak = max(rms[f0:f1])
        norm = min(1.0, local_peak / peak) if peak > 0 else 0.0
        filled = round(norm * bar_width)
        bar = "#" * filled + "." * (bar_width - filled)
        overlapping = [s for s in active_segs if s.start_ms < t1 and s.end_ms > t0]
        if overlapping:
            ids = ",".join(s.id for s in overlapping[:2])
            if len(overlapping) > 2:
                ids += f"+{len(overlapping) - 2}"
            preview = overlapping[0].text.replace("\n", " ")[:24]
            marker = f"[{ids}] {preview}"
        elif avg >= threshold:
            marker = "<! vocal energy with no subtitle !>"
        else:
            marker = "-"
        lines.append(f"  {t0 / 1000:6.2f}s |{bar}| {local_peak:.2f}  {marker}")
    return "\n".join(lines)


def analyze_energy_qa(
    segments: list[Segment],
    wav_path: str | Path,
    *,
    frame_ms: int = 25,
    silence_lead_ms: int = 200,
    tail_min_gap_ms: int = 200,
    tail_max_search_ms: int = 1200,
    unmatched_min_ms: int = 500,
    reference_segments: list[Segment] | None = None,
    diff_threshold_ms: int = 300,
    include_timeline: bool = False,
) -> dict[str, Any]:
    """Run RMS energy QA checks on segments against a WAV vocal/audio track."""
    envelope = compute_rms_envelope(wav_path, frame_ms=frame_ms)
    rms: list[float] = envelope.get("rms") or []
    duration_ms = int(envelope.get("duration_ms") or 0)
    peak = float(envelope.get("peak") or 0.0)
    threshold = float(envelope.get("active_threshold") or 0.0)

    active_regions = find_active_vocal_regions(envelope)
    leading_silence_ms = active_regions[0][0] if active_regions else duration_ms
    trailing_silence_ms = max(0, duration_ms - active_regions[-1][1]) if active_regions else duration_ms

    issues: list[dict[str, Any]] = []
    if rms and peak > 0.0:
        silence_thresh = threshold * 0.65
        tail_thresh = threshold * 0.85

        by_track: dict[int, list[Segment]] = {}
        for seg in segments:
            if seg.text.strip() and not _is_non_vocal_kind(seg) and seg.end_ms > seg.start_ms:
                by_track.setdefault(seg.track, []).append(seg)

        for track_segs in by_track.values():
            track_segs.sort(key=lambda s: (s.start_ms, s.end_ms, s.id))
            for idx, seg in enumerate(track_segs):
                lead_end = min(seg.end_ms, seg.start_ms + silence_lead_ms)
                if lead_end - seg.start_ms >= min(120, silence_lead_ms):
                    lead_rms = _avg_rms_in_range(envelope, seg.start_ms, lead_end)
                    if lead_rms < silence_thresh:
                        issues.append(
                            {
                                "severity": "warning",
                                "code": "START_IN_SILENCE",
                                "seg_id": seg.id,
                                "message": (
                                    f"segment starts in low-energy silence "
                                    f"({seg.start_ms / 1000:.2f}s, rms={lead_rms:.3f} < {silence_thresh:.3f})"
                                ),
                                "start_ms": seg.start_ms,
                                "lead_rms": round(lead_rms, 4),
                                "threshold": round(silence_thresh, 4),
                            }
                        )

                next_start = track_segs[idx + 1].start_ms if idx + 1 < len(track_segs) else duration_ms
                hard_limit = min(duration_ms, next_start, seg.end_ms + tail_max_search_ms)
                decay_end = _find_tail_decay_end_ms(
                    envelope,
                    seg.end_ms,
                    hard_limit_ms=hard_limit,
                    tail_thresh=tail_thresh,
                )
                if decay_end is not None and (decay_end - seg.end_ms) >= tail_min_gap_ms:
                    issues.append(
                        {
                            "severity": "warning",
                            "code": "TAIL_TRUNCATED",
                            "seg_id": seg.id,
                            "message": (
                                f"subtitle ends at {seg.end_ms / 1000:.2f}s before vocal tail decays "
                                f"at ~{decay_end / 1000:.2f}s (+{decay_end - seg.end_ms}ms)"
                            ),
                            "end_ms": seg.end_ms,
                            "decay_end_ms": decay_end,
                            "missing_tail_ms": decay_end - seg.end_ms,
                        }
                    )

    issues.extend(detect_alignment_word_anomalies(segments))
    if reference_segments is not None:
        issues.extend(compare_aligner_boundaries(segments, reference_segments, diff_threshold_ms=diff_threshold_ms))

    unmatched = find_unmatched_vocal_regions(active_regions, segments, min_duration_ms=unmatched_min_ms)
    result: dict[str, Any] = {
        "audio_path": str(wav_path),
        "duration_ms": duration_ms,
        "peak_rms": round(peak, 4),
        "active_threshold": round(threshold, 4),
        "leading_silence_ms": leading_silence_ms,
        "trailing_silence_ms": trailing_silence_ms,
        "active_regions": [[s, e] for s, e in active_regions],
        "unmatched_vocal_regions": unmatched,
        "issues": issues,
        "issue_counts": {
            "start_in_silence": sum(1 for i in issues if i["code"] == "START_IN_SILENCE"),
            "tail_truncated": sum(1 for i in issues if i["code"] == "TAIL_TRUNCATED"),
            "zero_duration_word": sum(1 for i in issues if i["code"] == "ZERO_DURATION_WORD"),
            "compressed_segment": sum(1 for i in issues if i["code"] == "COMPRESSED_SEGMENT"),
            "aligner_disagreement": sum(1 for i in issues if i["code"] == "ALIGNER_DISAGREEMENT"),
        },
    }
    if include_timeline:
        result["timeline_report"] = format_timeline_report(envelope, segments)
    return result
