from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

from ..core.config import expand_path
from ..core.env_manager import managed_bin_dir
from ..schema.response import (
    EXIT_HARDWARE,
    SubhueError,
    binary_missing,
)


def find_binary(cfg: dict[str, Any], name: str) -> Path:
    assert name in {"ffmpeg", "ffprobe"}
    explicit = cfg.get("binaries", {}).get(f"{name}_path") or ""
    if explicit:
        path = expand_path(explicit)
        if path.is_file():
            return path
        raise binary_missing(name, f"configured {name}_path not found: {path}")
    managed = managed_bin_dir(cfg) / (f"{name}.exe" if os.name == "nt" else name)
    if managed.is_file():
        return managed
    found = shutil.which(name)
    if found:
        return Path(found)
    raise binary_missing(
        name,
        "install via `subhue env install ffmpeg` or winget/brew/apt",
    )


def run_binary(
    cfg: dict[str, Any],
    name: str,
    args: list[str],
    *,
    timeout: float = 7200.0,
    cwd: Path | None = None,
) -> subprocess.CompletedProcess:
    binary = find_binary(cfg, name)
    try:
        proc = subprocess.run(
            [str(binary), *args],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            cwd=str(cwd) if cwd else None,
        )
    except subprocess.TimeoutExpired as exc:
        raise SubhueError("MEDIA_TIMEOUT", f"{name} timed out after {timeout}s") from exc
    if proc.returncode != 0:
        tail = (proc.stderr or "")[-1500:]
        raise SubhueError(
            "MEDIA_COMMAND_FAILED",
            f"{name} failed with exit {proc.returncode}",
            details={"command": [name, *args], "stderr": tail},
        )
    return proc


def _parse_fraction(value: str | None) -> float | None:
    if not value or value in {"0/0", "N/A"}:
        return None
    if "/" in value:
        num, _, den = value.partition("/")
        try:
            d = float(den)
            if d == 0:
                return None
            return float(num) / d
        except ValueError:
            return None
    try:
        return float(value)
    except ValueError:
        return None


def _parse_sar(value: str | None) -> tuple[int, int]:
    if not value or value in {"0:1", "N/A"}:
        return (1, 1)
    if ":" in value:
        a, _, b = value.partition(":")
        try:
            num, den = int(a), int(b)
            return (num, den) if num > 0 and den > 0 else (1, 1)
        except ValueError:
            return (1, 1)
    if "/" in value:
        a, _, b = value.partition("/")
        try:
            num, den = int(a), int(b)
            return (num, den) if num > 0 and den > 0 else (1, 1)
        except ValueError:
            return (1, 1)
    return (1, 1)


def parse_probe(
    raw: dict[str, Any],
    file_path: Path,
    *,
    audio_only_canvas: str = "1920x1080",
) -> dict[str, Any]:
    fmt = raw.get("format", {})
    streams = raw.get("streams", [])
    video = None
    for st in streams:
        if st.get("codec_type") == "video":
            if st.get("disposition", {}).get("attached_pic"):
                continue
            video = st
            break
    audio_streams = [s for s in streams if s.get("codec_type") == "audio"]
    audio = audio_streams[0] if audio_streams else None
    duration = float(fmt.get("duration") or 0)
    if duration <= 0 and video:
        duration = float(video.get("duration") or 0)
    if duration <= 0 and audio:
        duration = float(audio.get("duration") or 0)
    info: dict[str, Any] = {
        "file_name": file_path.name,
        "has_video": video is not None,
        "duration_ms": round(duration * 1000),
        "coded_width": None,
        "coded_height": None,
        "rotation": 0,
        "sar": "1:1",
        "display_width": None,
        "display_height": None,
        "aspect_profile": "landscape",
        "fps": None,
        "is_vfr": False,
        "pix_fmt": None,
        "color_space": None,
        "color_transfer": None,
        "color_primaries": None,
        "is_hdr": False,
        "audio_stream_index": None,
        "audio_codec": None,
        "audio_start_offset_ms": 0,
        "audio_channels": None,
        "sample_rate": None,
        "video_path": str(file_path),
        "video_codec": None,
        "video_bit_rate": None,
        "audio_bit_rate": None,
    }
    if video is not None:
        cw = int(video.get("width") or 0)
        ch = int(video.get("height") or 0)
        info["coded_width"] = cw
        info["coded_height"] = ch
        rotation = 0
        for sd in video.get("side_data_list", []) or []:
            if "rotation" in sd:
                try:
                    rotation = round(float(sd["rotation"]))
                except (TypeError, ValueError):
                    pass
        if rotation == 0:
            tag_rot = video.get("tags", {}).get("rotate")
            if tag_rot is not None:
                try:
                    rotation = int(tag_rot)
                except ValueError:
                    rotation = 0
        rotation = rotation % 360
        if rotation > 180:
            rotation -= 360
        info["rotation"] = rotation
        sar_raw = video.get("sample_aspect_ratio")
        sar = _parse_sar(sar_raw)
        info["sar"] = f"{sar[0]}:{sar[1]}"
        dw = round(cw * sar[0] / sar[1])
        dh = ch
        if abs(rotation) % 180 == 90:
            dw, dh = dh, dw
        info["display_width"] = dw
        info["display_height"] = dh
        if dw and dh:
            ratio = dw / dh
            if ratio >= 1.1:
                info["aspect_profile"] = "landscape"
            elif ratio <= 0.9:
                info["aspect_profile"] = "portrait"
            else:
                info["aspect_profile"] = "square"
        avg = _parse_fraction(video.get("avg_frame_rate"))
        rfr = _parse_fraction(video.get("r_frame_rate"))
        info["fps"] = round(avg, 3) if avg else None
        if avg and rfr and abs(rfr - avg) > 0.05:
            info["is_vfr"] = True
        info["pix_fmt"] = video.get("pix_fmt")
        color_space = video.get("color_space")
        color_transfer = video.get("color_transfer")
        color_primaries = video.get("color_primaries")
        info["color_space"] = color_space
        info["color_transfer"] = color_transfer
        info["color_primaries"] = color_primaries
        hdr_transfers = {"smpte2084", "arib-std-b67"}
        info["is_hdr"] = color_transfer in hdr_transfers
        info["video_codec"] = video.get("codec_name")
        v_br = 0
        try:
            v_br = int(video.get("bit_rate") or 0)
        except (TypeError, ValueError):
            v_br = 0
        a_br_hint = 0
        if audio is not None:
            try:
                a_br_hint = int(audio.get("bit_rate") or 0)
            except (TypeError, ValueError):
                a_br_hint = 0
        if v_br <= 0:
            fmt_br = 0
            try:
                fmt_br = int(fmt.get("bit_rate") or 0)
            except (TypeError, ValueError):
                fmt_br = 0
            if fmt_br <= 0 and duration > 0 and file_path.is_file():
                try:
                    fmt_br = round(file_path.stat().st_size * 8 / duration)
                except OSError:
                    fmt_br = 0
            if fmt_br > 0:
                v_br = max(0, fmt_br - a_br_hint)
        info["video_bit_rate"] = v_br if v_br > 0 else None
    else:
        m = re.match(r"(\d+)\s*[xX]\s*(\d+)", audio_only_canvas)
        width = int(m.group(1)) if m else 1920
        height = int(m.group(2)) if m else 1080
        info["display_width"] = width
        info["display_height"] = height
        info["aspect_profile"] = "landscape" if width >= height else "portrait"
    if audio is not None:
        info["audio_stream_index"] = 0
        info["audio_codec"] = audio.get("codec_name")
        info["audio_channels"] = audio.get("channels")
        info["sample_rate"] = int(audio.get("sample_rate") or 0) or None
        try:
            a_br = int(audio.get("bit_rate") or 0)
        except (TypeError, ValueError):
            a_br = 0
        info["audio_bit_rate"] = a_br if a_br > 0 else None
        try:
            a_start = float(audio.get("start_time") or 0)
            v_start = float(video.get("start_time") or 0) if video else 0.0
            info["audio_start_offset_ms"] = round((a_start - v_start) * 1000)
        except (TypeError, ValueError):
            info["audio_start_offset_ms"] = 0
    return info


def probe_media(path: str | Path, cfg: dict[str, Any]) -> dict[str, Any]:
    file_path = Path(path).expanduser().resolve()
    if not file_path.is_file():
        raise SubhueError("MEDIA_NOT_FOUND", f"media not found: {file_path}")
    proc = run_binary(
        cfg,
        "ffprobe",
        [
            "-v",
            "error",
            "-print_format",
            "json",
            "-show_format",
            "-show_streams",
            str(file_path),
        ],
    )
    raw = json.loads(proc.stdout or "{}")
    return parse_probe(
        raw,
        file_path,
        audio_only_canvas=cfg["defaults"].get("audio_only_canvas", "1920x1080"),
    )


def check_capabilities(cfg: dict[str, Any]) -> dict[str, Any]:
    result: dict[str, Any] = {
        "ffmpeg": {"available": False, "path": None, "version": None},
        "ffprobe": {"available": False, "path": None},
        "filters": {
            "libass": False,
            "subtitles": False,
            "zscale": False,
            "scdet": False,
            "dynaudnorm": False,
        },
        "encoders": {
            "libx264": False,
            "libx265": False,
            "nvenc": False,
            "qsv": False,
            "videotoolbox": False,
            "amf": False,
        },
        "ok": False,
    }
    try:
        ffmpeg = find_binary(cfg, "ffmpeg")
        result["ffmpeg"] = {"available": True, "path": str(ffmpeg), "version": None}
        ver = subprocess.run([str(ffmpeg), "-version"], capture_output=True, text=True, timeout=15)
        if ver.stdout:
            result["ffmpeg"]["version"] = ver.stdout.splitlines()[0].strip()
        fl = subprocess.run([str(ffmpeg), "-hide_banner", "-filters"], capture_output=True, text=True, timeout=20)
        filters_text = fl.stdout or ""
        filter_names = set()
        for line in filters_text.splitlines():
            parts = line.split()
            if len(parts) >= 2 and 2 <= len(parts[0]) <= 3 and all(ch in "TSC." for ch in parts[0]):
                filter_names.add(parts[1].strip())
        result["filters"]["libass"] = "ass" in filter_names
        result["filters"]["subtitles"] = "subtitles" in filter_names
        result["filters"]["zscale"] = "zscale" in filter_names
        result["filters"]["scdet"] = "scdet" in filter_names
        result["filters"]["dynaudnorm"] = "dynaudnorm" in filter_names
        enc = subprocess.run([str(ffmpeg), "-hide_banner", "-encoders"], capture_output=True, text=True, timeout=20)
        enc_names: set[str] = set()
        for line in (enc.stdout or "").splitlines():
            parts = line.split()
            if len(parts) >= 2 and len(parts[0]) == 6 and parts[0][0] in "VAS":
                enc_names.add(parts[1].strip())
        result["encoders"]["libx264"] = "libx264" in enc_names
        result["encoders"]["libx265"] = "libx265" in enc_names
        result["encoders"]["nvenc"] = "h264_nvenc" in enc_names
        result["encoders"]["qsv"] = "h264_qsv" in enc_names
        result["encoders"]["videotoolbox"] = "h264_videotoolbox" in enc_names
        result["encoders"]["amf"] = "h264_amf" in enc_names
        result["encoders"]["hevc_nvenc"] = "hevc_nvenc" in enc_names
        result["encoders"]["hevc_qsv"] = "hevc_qsv" in enc_names
        result["encoders"]["hevc_videotoolbox"] = "hevc_videotoolbox" in enc_names
        result["encoders"]["hevc_amf"] = "hevc_amf" in enc_names
        result["encoders"]["av1_nvenc"] = "av1_nvenc" in enc_names
        result["encoders"]["av1_qsv"] = "av1_qsv" in enc_names
        result["encoders"]["av1_amf"] = "av1_amf" in enc_names
        result["encoders"]["libsvtav1"] = "libsvtav1" in enc_names
    except SubhueError:
        pass
    try:
        ffprobe = find_binary(cfg, "ffprobe")
        result["ffprobe"] = {"available": True, "path": str(ffprobe)}
    except SubhueError:
        pass
    result["ok"] = bool(
        result["ffmpeg"]["available"] and result["ffprobe"]["available"] and result["filters"]["libass"]
    )
    return result


def _audio_filters(
    *,
    offset_ms: int = 0,
    center: bool = False,
    dynaudnorm: bool = False,
    channels: int = 1,
    sample_rate: int = 16000,
) -> str:
    parts: list[str] = []
    if center:
        parts.append("pan=mono|c0=c2")
    if offset_ms > 0:
        parts.append(f"adelay={offset_ms}:all=1")
    elif offset_ms < 0:
        parts.append(f"atrim=start={abs(offset_ms) / 1000:.3f},asetpts=PTS-STARTPTS")
    if dynaudnorm:
        parts.append("dynaudnorm=f=150:g=15")
    parts.append(f"aresample={sample_rate}")
    if center:
        parts.append("aformat=channel_layouts=mono")
    return ",".join(parts)


def extract_audio(
    media_path: str | Path,
    out_wav: str | Path,
    cfg: dict[str, Any],
    *,
    sample_rate: int = 16000,
    mono: bool = True,
    audio_stream_index: int | None = None,
    offset_ms: int = 0,
    center: bool = False,
    dynaudnorm: bool = False,
    channels: int | None = None,
) -> Path:
    out = Path(out_wav)
    out.parent.mkdir(parents=True, exist_ok=True)
    stream_idx = audio_stream_index if audio_stream_index is not None else 0
    out_channels = 1 if mono else 2
    if channels is not None:
        out_channels = channels
    filters = _audio_filters(
        offset_ms=offset_ms,
        center=center,
        dynaudnorm=dynaudnorm,
        channels=out_channels,
        sample_rate=sample_rate,
    )
    run_binary(
        cfg,
        "ffmpeg",
        [
            "-y",
            "-v",
            "error",
            "-i",
            str(media_path),
            "-vn",
            "-map",
            f"0:a:{min(stream_idx, 99)}",
            "-af",
            filters,
            "-ac",
            str(out_channels),
            "-ar",
            str(sample_rate),
            "-c:a",
            "pcm_s16le",
            str(out),
        ],
    )
    return out


def extract_stereo_source(
    media_path: str | Path,
    out_wav: str | Path,
    cfg: dict[str, Any],
    *,
    offset_ms: int = 0,
    audio_stream_index: int | None = None,
) -> Path:
    return extract_audio(
        media_path,
        out_wav,
        cfg,
        sample_rate=44100,
        mono=False,
        channels=2,
        offset_ms=offset_ms,
        audio_stream_index=audio_stream_index,
    )


def detect_shots(
    path: str | Path,
    cfg: dict[str, Any],
    threshold: float = 5.0,
    *,
    scale_width: int = 320,
    fps: float | None = 10.0,
) -> list[int]:
    vf_parts: list[str] = []
    if fps is not None and fps > 0:
        vf_parts.append(f"fps={fps:g}")
    if scale_width > 0:
        vf_parts.append(f"scale={int(scale_width)}:-2")
    vf_parts.append(f"scdet=threshold={threshold}")
    vf_parts.append("metadata=print")
    proc = run_binary(
        cfg,
        "ffmpeg",
        [
            "-hide_banner",
            "-threads",
            "0",
            "-i",
            str(path),
            "-an",
            "-vf",
            ",".join(vf_parts),
            "-f",
            "null",
            "-",
        ],
        timeout=1800,
    )
    text = proc.stderr or ""
    times: list[int] = []
    for match in re.finditer(r"lavfi\.scd\.time=([0-9]+(?:\.[0-9]+)?)", text):
        try:
            times.append(round(float(match.group(1)) * 1000))
        except ValueError:
            continue
    return sorted(set(times))


def extract_frame(
    media_path: str | Path,
    out_png: str | Path,
    cfg: dict[str, Any],
    *,
    at_ms: int = 0,
    scale_width: int | None = None,
    vf: str | None = None,
) -> Path:
    out = Path(out_png)
    out.parent.mkdir(parents=True, exist_ok=True)
    filters: list[str] = []
    if scale_width:
        filters.append(f"scale={int(scale_width)}:-2")
    if vf:
        filters.append(vf)
    args = [
        "-y",
        "-v",
        "error",
        "-ss",
        f"{max(at_ms, 0) / 1000:.3f}",
        "-i",
        str(media_path),
        "-frames:v",
        "1",
    ]
    if filters:
        args += ["-vf", ",".join(filters)]
    args.append(str(out))
    run_binary(cfg, "ffmpeg", args)
    return out


def check_disk_space(target: Path, required_bytes: int) -> None:
    probe = target.parent if target.parent.exists() else target
    while not probe.exists() and probe.parent != probe:
        probe = probe.parent
    usage = shutil.disk_usage(str(probe))
    if usage.free < required_bytes:
        raise SubhueError(
            "DISK_FULL",
            f"insufficient disk space: need {required_bytes // (1024 * 1024)} MB, have {usage.free // (1024 * 1024)} MB",
            exit_code=EXIT_HARDWARE,
        )


def has_video_stream(path: str | Path, cfg: dict[str, Any]) -> bool:
    try:
        return bool(probe_media(path, cfg).get("has_video"))
    except SubhueError:
        return False


def is_incompatible_mp4_audio(codec: str | None) -> bool:
    if not codec:
        return False
    return codec.lower() in {"dts", "truehd", "pcm_s16le", "pcm_s24le", "pcm_s32le", "pcm_f64le", "flac", "opus"}


_CROPDETECT_RE = re.compile(r"crop=(\d+):(\d+):(\d+):(\d+)")


def parse_cropdetect_stderr(
    stderr_text: str,
    frame_width: int,
    frame_height: int,
    *,
    min_bar_px: int = 12,
) -> dict[str, Any] | None:
    """Parse FFmpeg cropdetect output into median letterbox bar geometry."""
    crops = [
        (int(m.group(1)), int(m.group(2)), int(m.group(3)), int(m.group(4)))
        for m in _CROPDETECT_RE.finditer(stderr_text or "")
    ]
    if not crops or frame_width <= 0 or frame_height <= 0:
        return None
    # Pick the most frequent crop box to stay robust against occasional black transitions.
    counts: dict[tuple[int, int, int, int], int] = {}
    for c in crops:
        counts[c] = counts.get(c, 0) + 1
    cw, ch, cx, cy = max(counts, key=lambda k: (counts[k], k[0] * k[1]))
    top_px = max(0, cy)
    bottom_px = max(0, frame_height - (cy + ch))
    left_px = max(0, cx)
    right_px = max(0, frame_width - (cx + cw))
    is_letterboxed = top_px >= min_bar_px and bottom_px >= min_bar_px
    return {
        "frame_width": frame_width,
        "frame_height": frame_height,
        "content_top": top_px,
        "content_bottom": cy + ch,
        "top_px": top_px,
        "bottom_px": bottom_px,
        "left_px": left_px,
        "right_px": right_px,
        "is_letterboxed": is_letterboxed,
    }


def detect_letterbox(
    path: str | Path,
    cfg: dict[str, Any],
    *,
    media: dict[str, Any] | None = None,
    samples: int = 4,
    min_bar_px: int = 12,
) -> dict[str, Any] | None:
    """Sample a few frames with FFmpeg cropdetect to locate top/bottom letterbox bars."""
    info = media if media is not None else None
    if info is None:
        try:
            info = probe_media(path, cfg)
        except SubhueError:
            return None
    if not info.get("has_video"):
        return None
    fw = int(info.get("display_width") or info.get("coded_width") or 0)
    fh = int(info.get("display_height") or info.get("coded_height") or 0)
    dur_ms = int(info.get("duration_ms") or 0)
    if fw <= 0 or fh <= 0 or dur_ms <= 0:
        return None
    sample_times = [int(dur_ms * (i + 1) / (samples + 1)) for i in range(max(1, samples))]
    combined_err: list[str] = []
    for t_ms in sample_times:
        try:
            proc = run_binary(
                cfg,
                "ffmpeg",
                [
                    "-hide_banner",
                    "-v",
                    "info",
                    "-ss",
                    f"{t_ms / 1000:.3f}",
                    "-i",
                    str(path),
                    "-frames:v",
                    "5",
                    "-vf",
                    "cropdetect=24:2:0",
                    "-f",
                    "null",
                    "-",
                ],
                timeout=30.0,
            )
            combined_err.append(proc.stderr or "")
        except SubhueError:
            continue
    if not combined_err:
        return None
    return parse_cropdetect_stderr("\n".join(combined_err), fw, fh, min_bar_px=min_bar_px)
