from __future__ import annotations

import os
import shutil
import uuid
from pathlib import Path
from typing import Any

from ..export.ass_fx import ass_time
from .ffmpeg import (
    check_disk_space,
    is_incompatible_mp4_audio,
    probe_media,
    run_binary,
)

QUALITY_CRF = {"archival": 17, "high": 20, "balanced": 22, "web": 24}

# Quality scale offsets relative to libx264 CRF so hardware encoders do not bloat output sizes.
_ENCODER_QUALITY_OFFSET: dict[str, int] = {
    "libx264": 0,
    "libx265": 2,
    "libsvtav1": 8,
    "h264_nvenc": 4,
    "hevc_nvenc": 5,
    "av1_nvenc": 7,
    "h264_qsv": 3,
    "hevc_qsv": 4,
    "av1_qsv": 6,
    "h264_amf": 3,
    "hevc_amf": 4,
    "av1_amf": 6,
    "h264_videotoolbox": 0,
    "hevc_videotoolbox": 0,
}

VALID_CODECS = ("auto", "h264", "hevc", "av1")


def _normalize_codec_family(name: str | None) -> str:
    low = (name or "").strip().lower()
    if low in {"hevc", "h265", "x265", "hvc1", "hev1"} or "hevc" in low or "265" in low:
        return "hevc"
    if low in {"av1", "av01", "libsvtav1"} or "av1" in low:
        return "av1"
    if low in {"h264", "avc", "avc1", "x264"} or "264" in low:
        return "h264"
    return "other"


def effective_quality_value(codec: str, quality: str, *, crf_override: int | None = None) -> int:
    """Return calibrated CRF/CQ/QP value for the target encoder."""
    if crf_override is not None:
        return max(0, min(51, int(crf_override)))
    base = QUALITY_CRF.get(quality, 20)
    offset = _ENCODER_QUALITY_OFFSET.get(codec, 0)
    return max(0, min(51, base + offset))


def _codec_generation_ratio(source_codec: str | None, target_codec: str) -> float:
    src = _normalize_codec_family(source_codec)
    dst = _normalize_codec_family(target_codec)
    if src == "other" or dst == "other":
        return 1.3
    if src == dst:
        return 1.3
    if src in {"hevc", "av1"} and dst == "h264":
        return 2.2
    if src == "av1" and dst == "hevc":
        return 1.2
    if src == "hevc" and dst == "av1":
        return 0.9
    if src == "h264" and dst == "hevc":
        return 0.85
    if src == "h264" and dst == "av1":
        return 0.7
    return 1.3


def compute_maxrate_kbps(
    media: dict[str, Any],
    target_codec: str,
    *,
    maxrate_override_kbps: int | None = None,
    max_size_ratio: float = 1.0,
    rate_cap: bool = True,
) -> int | None:
    """Compute constrained-VBR maxrate cap (kbps) from source bitrate and codec generation."""
    if maxrate_override_kbps is not None and maxrate_override_kbps > 0:
        return int(maxrate_override_kbps)
    if not rate_cap:
        return None
    raw_vbr = media.get("video_bit_rate")
    try:
        src_bps = int(raw_vbr) if raw_vbr is not None else 0
    except (TypeError, ValueError):
        src_bps = 0
    if src_bps <= 0:
        return None
    src_kbps = src_bps / 1000.0
    ratio = _codec_generation_ratio(media.get("video_codec"), target_codec)
    cap = round(src_kbps * ratio * max(0.2, float(max_size_ratio)))
    return max(500, cap)


def parse_bitrate_kbps(value: str | int | None) -> int | None:
    """Parse bitrate string like '8M', '4500k', or integer kbps into kbps."""
    if value is None:
        return None
    if isinstance(value, int):
        return value if value > 0 else None
    text = str(value).strip().lower()
    if not text:
        return None
    mult = 1.0
    if text.endswith("kbps"):
        text = text[:-4].strip()
    elif text.endswith("mbps"):
        text = text[:-4].strip()
        mult = 1000.0
    elif text.endswith("k"):
        text = text[:-1].strip()
    elif text.endswith("m"):
        text = text[:-1].strip()
        mult = 1000.0
    try:
        parsed = round(float(text) * mult)
    except ValueError as exc:
        raise ValueError(f"invalid bitrate value: {value!r}") from exc
    return parsed if parsed > 0 else None


def _select_audio_aac_bitrate(media: dict[str, Any]) -> str:
    raw = media.get("audio_bit_rate")
    try:
        a_kbps = int(raw) / 1000.0 if raw is not None else 0.0
    except (TypeError, ValueError):
        a_kbps = 0.0
    if a_kbps >= 256:
        return "256k"
    return "192k"


def _escape_filter_value(value: str) -> str:
    return (
        value.replace("\\", "\\\\")
        .replace(":", "\\:")
        .replace("'", "\\'")
        .replace("[", "\\[")
        .replace("]", "\\]")
        .replace(",", "\\,")
        .replace(";", "\\;")
    )


def _ass_time_to_ms(value: str) -> int:
    text = value.strip()
    parts = text.split(":")
    if len(parts) != 3:
        return 0
    hours = int(parts[0])
    minutes = int(parts[1])
    sec, _, cs = parts[2].partition(".")
    cs = cs.ljust(2, "0")[:2] if cs else "00"
    return hours * 3_600_000 + minutes * 60_000 + int(sec) * 1000 + int(cs) * 10


def retime_ass(ass_text: str, start_ms: int, end_ms: int | None = None) -> str:
    out: list[str] = []
    for line in ass_text.splitlines():
        if line.startswith("Dialogue: "):
            parts = line.split(",", 9)
            if len(parts) == 10:
                ev_start = _ass_time_to_ms(parts[1])
                ev_end = _ass_time_to_ms(parts[2])
                limit = end_ms if end_ms is not None else ev_end
                if ev_end <= start_ms or ev_start >= limit:
                    continue
                new_start = max(0, ev_start - start_ms)
                new_end = min(ev_end, limit) - start_ms
                if new_end <= new_start:
                    continue
                parts[1] = ass_time(new_start)
                parts[2] = ass_time(new_end)
                line = ",".join(parts)
        out.append(line)
    return "\n".join(out) + "\n"


def stage_subtitle_files(
    stage_dir: Path,
    ass_text: str,
    font_files: list[Path] | None = None,
) -> dict[str, Path]:
    if stage_dir.exists():
        shutil.rmtree(stage_dir)
    stage_dir.mkdir(parents=True, exist_ok=True)
    sub_path = stage_dir / "sub.ass"
    sub_path.write_text(ass_text, encoding="utf-8-sig")
    fonts_dir = stage_dir / "fonts"
    fonts_dir.mkdir(exist_ok=True)
    for idx, font in enumerate(font_files or []):
        if not font.is_file():
            continue
        suffix = font.suffix.lower() or ".ttf"
        target = fonts_dir / f"font_{idx}{suffix}"
        try:
            os.link(font, target)
        except OSError:
            shutil.copy2(font, target)
    return {"stage_dir": stage_dir, "sub": sub_path, "fonts": fonts_dir}


def libass_filter(ass_name: str = "sub.ass", fonts_name: str = "fonts") -> str:
    return f"ass={_escape_filter_value(ass_name)}:fontsdir={_escape_filter_value(fonts_name)}"


def select_encoder(
    hwaccel: str,
    encoders: dict[str, bool],
    *,
    hdr_preserve: bool = False,
    codec: str = "auto",
    source_codec: str | None = None,
    height: int | None = None,
) -> dict[str, Any]:
    req_codec = (codec or "auto").strip().lower()
    if req_codec not in VALID_CODECS:
        req_codec = "auto"

    if hdr_preserve:
        family = "hevc"
    elif req_codec == "auto":
        src_fam = _normalize_codec_family(source_codec)
        prefer_hevc = src_fam in {"hevc", "av1"} or (height is not None and height >= 1440)
        hevc_available = any(
            encoders.get(k) for k in ("hevc_nvenc", "hevc_qsv", "hevc_videotoolbox", "hevc_amf", "libx265")
        )
        if prefer_hevc and hevc_available:
            family = "hevc"
        else:
            family = "h264"
    else:
        family = req_codec

    family_hw_maps: dict[str, dict[str, str]] = {
        "h264": {
            "nvenc": "h264_nvenc",
            "qsv": "h264_qsv",
            "videotoolbox": "h264_videotoolbox",
            "amf": "h264_amf",
        },
        "hevc": {
            "nvenc": "hevc_nvenc",
            "qsv": "hevc_qsv",
            "videotoolbox": "hevc_videotoolbox",
            "amf": "hevc_amf",
        },
        "av1": {
            "nvenc": "av1_nvenc",
            "qsv": "av1_qsv",
            "amf": "av1_amf",
        },
    }
    cpu_codecs = {"h264": "libx264", "hevc": "libx265", "av1": "libsvtav1"}

    def _hw_available(hw_name: str, enc_key: str) -> bool:
        if family == "h264":
            return bool(encoders.get(hw_name))
        return bool(encoders.get(enc_key))

    hw_map = family_hw_maps[family]
    cpu_codec = cpu_codecs[family]
    # Fallback cleanly if requested AV1 encoder is absent.
    if family == "av1" and not encoders.get(cpu_codec) and not any(encoders.get(k) for k in hw_map.values()):
        family = "hevc" if encoders.get("libx265") or encoders.get("hevc_nvenc") else "h264"
        hw_map = family_hw_maps[family]
        cpu_codec = cpu_codecs[family]

    if hwaccel in hw_map:
        enc_key = hw_map[hwaccel]
        if _hw_available(hwaccel, enc_key):
            return {"codec": enc_key, "kind": hwaccel, "family": family, "hdr_capable": family == "hevc"}
    elif hwaccel == "auto":
        for hw_name in ("nvenc", "qsv", "videotoolbox", "amf"):
            enc_key = hw_map.get(hw_name)
            if enc_key and _hw_available(hw_name, enc_key):
                return {"codec": enc_key, "kind": hw_name, "family": family, "hdr_capable": family == "hevc"}
    return {"codec": cpu_codec, "kind": "cpu", "family": family, "hdr_capable": family == "hevc"}


def _encoder_quality_args(
    kind: str,
    codec: str,
    qval: int,
    *,
    maxrate_kbps: int | None = None,
) -> list[str]:
    cap_args = ["-maxrate", f"{maxrate_kbps}k", "-bufsize", f"{maxrate_kbps * 2}k"] if maxrate_kbps else []
    if kind == "nvenc":
        return ["-rc", "vbr", "-cq", str(qval), *cap_args, "-b:v", "0"]
    if kind == "qsv":
        return ["-global_quality", str(qval), *cap_args]
    if kind == "amf":
        return ["-quality", "quality", "-qp_i", str(qval), "-qp_p", str(qval), *cap_args]
    if kind == "videotoolbox":
        return ["-q:v", str(max(1, 100 - qval * 2)), *cap_args]
    if codec == "libx265":
        return ["-preset", "medium", "-x265-params", f"crf={qval}", *cap_args]
    if codec == "libsvtav1":
        return ["-preset", "6", "-crf", str(qval), *cap_args]
    return ["-preset", "medium", "-crf", str(qval), *cap_args]


def build_burn_command(
    *,
    src_video: str,
    out_file: str,
    ass_name: str,
    fonts_name: str,
    media: dict[str, Any],
    quality: str = "high",
    hwaccel: str = "auto",
    encoders: dict[str, bool] | None = None,
    container: str = "mp4",
    hdr_mode: str | None = None,
    hdr_reference_white_nits: int = 203,
    cfr: float | None = None,
    range_ms: tuple[int, int] | None = None,
    cover_image: str | None = None,
    has_video: bool = True,
    audio_codec: str | None = None,
    codec: str = "auto",
    crf_override: int | None = None,
    maxrate_kbps: int | None = None,
    max_size_ratio: float = 1.0,
    rate_cap: bool = True,
) -> dict[str, Any]:
    encoders = encoders or {"libx264": True}
    preserve_hdr = hdr_mode == "preserve"
    tonemap = hdr_mode == "tonemap"
    height = int(media.get("display_height") or media.get("coded_height") or media.get("height") or 0) or None
    encoder = select_encoder(
        hwaccel,
        encoders,
        hdr_preserve=preserve_hdr,
        codec=codec,
        source_codec=media.get("video_codec"),
        height=height,
    )
    crf = effective_quality_value(encoder["codec"], quality, crf_override=crf_override)
    effective_maxrate = compute_maxrate_kbps(
        media,
        encoder["codec"],
        maxrate_override_kbps=maxrate_kbps,
        max_size_ratio=max_size_ratio,
        rate_cap=rate_cap,
    )
    ass = libass_filter(ass_name, fonts_name)
    args: list[str] = ["-y", "-v", "error"]
    if has_video:
        if range_ms:
            args += ["-ss", f"{range_ms[0] / 1000:.3f}"]
        args += ["-i", src_video]
        if range_ms:
            args += ["-t", f"{(range_ms[1] - range_ms[0]) / 1000:.3f}"]
    elif cover_image:
        args += ["-loop", "1", "-i", cover_image]
        if range_ms:
            args += ["-ss", f"{range_ms[0] / 1000:.3f}", "-t", f"{(range_ms[1] - range_ms[0]) / 1000:.3f}"]
        args += ["-i", src_video]
    else:
        raise ValueError("audio-only burn requires --cover")
    vf_parts: list[str] = []
    audio_args: list[str] = []
    hdr_transfer = "arib-std-b67" if media.get("color_transfer") == "arib-std-b67" else "smpte2084"
    if has_video:
        if preserve_hdr:
            ref = int(hdr_reference_white_nits)
            filter_complex = (
                f"[0:v]split=2[bg][fg];"
                f"[fg]format=rgba,colorchannelmixer=rr=0:gg=0:bb=0:aa=0,{ass}:alpha=1,split=2[sub_rgb][sub_a];"
                f"[sub_a]alphaextract,format=gray10le[alpha];"
                f"[sub_rgb]format=gbrpf32le,"
                f"zscale=pin=bt709:tin=iec61966-2-1:min=gbr:rin=pc:t=linear:npl={ref}:p=bt2020:m=gbr,"
                f"zscale=t={hdr_transfer}:p=bt2020:m=2020_ncl:r=tv:npl={ref},format=yuv420p10le[sub_pq];"
                f"[sub_pq][alpha]alphamerge[sub];"
                f"[bg][sub]overlay=format=auto,format=yuv420p10le[vout]"
            )
            args += ["-filter_complex", filter_complex, "-map", "[vout]"]
        else:
            if tonemap:
                vf_parts.append(
                    "zscale=t=linear:npl=100,format=gbrpf32le,zscale=p=bt709,"
                    "tonemap=tonemap=hable:desat=0,zscale=t=bt709:m=bt709:r=tv,format=yuv420p"
                )
            vf_parts.append(ass)
            args += ["-map", "0:v:0", "-vf", ",".join(vf_parts)]
        q_args = _encoder_quality_args(encoder["kind"], encoder["codec"], crf, maxrate_kbps=effective_maxrate)
        if preserve_hdr and encoder["codec"] == "libx265" and "-x265-params" in q_args:
            idx = q_args.index("-x265-params") + 1
            q_args[idx] = f"{q_args[idx]}:colorprim=bt2020:transfer={hdr_transfer}:colormatrix=bt2020nc:range=limited"
        args += ["-c:v", encoder["codec"], *q_args]
        if preserve_hdr:
            args += [
                "-pix_fmt",
                "yuv420p10le",
                "-colorspace",
                "bt2020nc",
                "-color_primaries",
                "bt2020",
                "-color_trc",
                hdr_transfer,
            ]
            if container == "mp4":
                args += ["-tag:v", "hvc1"]
        else:
            args += ["-pix_fmt", "yuv420p"]
            if container == "mp4" and encoder.get("family") == "hevc":
                args += ["-tag:v", "hvc1"]
        if tonemap or (not preserve_hdr and (media.get("color_space") in {None, "bt709"})):
            args += ["-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709"]
        if cfr:
            args += ["-r", str(cfr)]
        elif media.get("is_vfr"):
            args += ["-fps_mode", "passthrough"]
    elif cover_image:
        vf_parts.append(ass)
        args += ["-map", "1:a:0", "-vf", ",".join(vf_parts), "-map", "0:v:0"]
        args += ["-c:v", "libx264", "-preset", "medium", "-crf", str(crf), "-pix_fmt", "yuv420p"]
        args += ["-shortest"]
    if has_video:
        args += ["-map", "0:a?"]
    if audio_codec and is_incompatible_mp4_audio(audio_codec) and container == "mp4":
        audio_args += ["-c:a", "aac", "-b:a", _select_audio_aac_bitrate(media)]
    else:
        audio_args += ["-c:a", "copy"]
    args += audio_args
    meta_input = "0" if has_video else "1"
    args += ["-map_chapters", meta_input, "-map_metadata", meta_input]
    if container == "mp4" and quality == "web":
        args += ["-movflags", "+faststart"]
    args.append(out_file)
    return {
        "args": args,
        "encoder": encoder,
        "quality": quality,
        "crf": crf,
        "maxrate_kbps": effective_maxrate,
    }


def estimate_burn_output(
    src_video: str | Path,
    media: dict[str, Any],
    *,
    quality: str = "high",
    range_ms: tuple[int, int] | None = None,
    codec: str = "auto",
    hwaccel: str = "auto",
    encoders: dict[str, bool] | None = None,
    hdr_preserve: bool = False,
    crf_override: int | None = None,
    maxrate_kbps: int | None = None,
    max_size_ratio: float = 1.0,
    rate_cap: bool = True,
) -> dict[str, Any]:
    """Estimate output video bitrate and file size before running ffmpeg burn."""
    src = Path(src_video)
    total_dur_ms = max(1, int(media.get("duration_ms") or 0))
    eff_dur_ms = max(1, (range_ms[1] - range_ms[0])) if range_ms else total_dur_ms
    dur_s = eff_dur_ms / 1000.0
    width = int(media.get("display_width") or media.get("width") or 1920)
    height = int(media.get("display_height") or media.get("height") or 1080)
    encoder = select_encoder(
        hwaccel,
        encoders or {"libx264": True},
        hdr_preserve=hdr_preserve,
        codec=codec,
        source_codec=media.get("video_codec"),
        height=height,
    )
    eff_crf = effective_quality_value(encoder["codec"], quality, crf_override=crf_override)
    base_crf = QUALITY_CRF.get(quality, 20) + _ENCODER_QUALITY_OFFSET.get(encoder["codec"], 0)
    crf_delta = base_crf - eff_crf
    cap_kbps = compute_maxrate_kbps(
        media,
        encoder["codec"],
        maxrate_override_kbps=maxrate_kbps,
        max_size_ratio=max_size_ratio,
        rate_cap=rate_cap,
    )
    raw_vbr = media.get("video_bit_rate")
    src_v_kbps = round(int(raw_vbr) / 1000.0) if raw_vbr else 0
    if src_v_kbps > 0:
        gen_ratio = _codec_generation_ratio(media.get("video_codec"), encoder["codec"])
        video_kbps = round(src_v_kbps * gen_ratio * (2.0 ** (crf_delta / 6.0)))
    else:
        pixels = max(1, width * height)
        scale_1080 = pixels / (1920 * 1080)
        base_kbps = 4500.0 * (scale_1080**0.82)
        if encoder.get("family") == "hevc":
            base_kbps *= 0.65
        elif encoder.get("family") == "av1":
            base_kbps *= 0.5
        quality_factor = 2.0 ** ((20 + _ENCODER_QUALITY_OFFSET.get(encoder["codec"], 0) - eff_crf) / 6.0)
        video_kbps = round(max(400.0, min(60000.0, base_kbps * quality_factor)))
    if cap_kbps is not None:
        video_kbps = min(video_kbps, cap_kbps)
    audio_codec = media.get("audio_codec")
    if audio_codec and is_incompatible_mp4_audio(audio_codec):
        audio_kbps = int(_select_audio_aac_bitrate(media).rstrip("k"))
    elif media.get("audio_bit_rate"):
        audio_kbps = round(int(media["audio_bit_rate"]) / 1000.0)
    else:
        audio_kbps = 192 if audio_codec else 0
    total_kbps = video_kbps + audio_kbps
    est_bytes = round((total_kbps * 1000.0 / 8.0) * dur_s)
    src_bytes = src.stat().st_size if src.is_file() else 0
    range_fraction = (eff_dur_ms / total_dur_ms) if total_dur_ms > 0 else 1.0
    comparable_src_bytes = round(src_bytes * range_fraction) if src_bytes > 0 else 0
    source_ratio = round(est_bytes / comparable_src_bytes, 2) if comparable_src_bytes > 0 else None
    warnings: list[str] = []
    if source_ratio is not None and source_ratio >= 1.8:
        hint = "consider `--codec hevc`, `--quality balanced`, or lossless soft-sub `subhue mux`"
        warnings.append(f"estimated burn size is {source_ratio:.2f}x source; {hint}")
    return {
        "duration_s": round(dur_s, 2),
        "resolution": f"{width}x{height}",
        "source_codec": media.get("video_codec"),
        "source_video_kbps": src_v_kbps or None,
        "encoder": encoder["codec"],
        "quality": quality,
        "crf": eff_crf,
        "maxrate_kbps": cap_kbps,
        "estimated_video_kbps": video_kbps,
        "estimated_audio_kbps": audio_kbps,
        "estimated_total_kbps": total_kbps,
        "estimated_size_bytes": est_bytes,
        "estimated_size_mb": round(est_bytes / (1024 * 1024), 2),
        "source_size_bytes": src_bytes,
        "source_ratio": source_ratio,
        **({"warnings": warnings} if warnings else {}),
    }


def burn(
    *,
    src_video: str | Path,
    out_file: str | Path,
    workspace_dir: Path,
    ass_text: str,
    font_files: list[Path],
    cfg: dict[str, Any],
    media: dict[str, Any],
    capabilities: dict[str, Any],
    quality: str = "high",
    hwaccel: str = "auto",
    container: str = "mp4",
    hdr_mode: str | None = None,
    cfr: float | None = None,
    range_ms: tuple[int, int] | None = None,
    cover_image: str | Path | None = None,
    overwrite: bool = False,
    codec: str = "auto",
    crf_override: int | None = None,
    maxrate_kbps: int | None = None,
    max_size_ratio: float = 1.0,
    rate_cap: bool = True,
) -> dict[str, Any]:
    from ..schema.response import SubhueError

    src = Path(src_video).expanduser().resolve()
    out = Path(out_file).expanduser().resolve()
    if out == src:
        raise SubhueError("OUTPUT_OVERWRITES_SOURCE", "refusing to overwrite source video")
    if out.exists() and not overwrite:
        raise SubhueError(
            "OUTPUT_EXISTS",
            f"output file already exists: {out}",
            hint="pass --overwrite to replace it or choose a different --out path",
            details={"output": str(out)},
        )
    out.parent.mkdir(parents=True, exist_ok=True)
    source_size = src.stat().st_size if src.exists() else 0
    check_disk_space(out, int(source_size * 1.2) + 16 * 1024 * 1024)
    staged_ass = retime_ass(ass_text, range_ms[0], range_ms[1]) if range_ms else ass_text
    stage_root = workspace_dir / "burn_stage" / uuid.uuid4().hex[:8]
    stage = stage_subtitle_files(stage_root, staged_ass, font_files)
    part = out.with_name(f"{out.name}.{uuid.uuid4().hex[:8]}.part{out.suffix}")
    command = build_burn_command(
        src_video=str(src),
        out_file=str(part),
        ass_name="sub.ass",
        fonts_name="fonts",
        media=media,
        quality=quality,
        hwaccel=hwaccel,
        encoders=capabilities.get("encoders", {}),
        container=container,
        hdr_mode=hdr_mode,
        hdr_reference_white_nits=int(cfg.get("burn", {}).get("hdr_reference_white_nits", 203)),
        cfr=cfr,
        range_ms=range_ms,
        cover_image=str(Path(cover_image).expanduser().resolve()) if cover_image else None,
        has_video=bool(media.get("has_video", True)),
        audio_codec=media.get("audio_codec"),
        codec=codec,
        crf_override=crf_override,
        maxrate_kbps=maxrate_kbps,
        max_size_ratio=max_size_ratio,
        rate_cap=rate_cap,
    )
    run_binary(cfg, "ffmpeg", command["args"], cwd=stage["stage_dir"], timeout=14400)
    if not part.is_file():
        from ..schema.response import SubhueError

        raise SubhueError("BURN_FAILED", "ffmpeg produced no output")
    try:
        probed = probe_media(part, cfg)
        if probed.get("duration_ms", 0) <= 0:
            raise RuntimeError("output has zero duration")
    except Exception as exc:
        part.unlink(missing_ok=True)
        from ..schema.response import SubhueError

        raise SubhueError("BURN_VERIFY_FAILED", f"output verification failed: {exc}") from exc
    if not overwrite and out.exists():
        part.unlink(missing_ok=True)
        raise SubhueError(
            "OUTPUT_EXISTS",
            f"output file already exists: {out}",
            hint="pass --overwrite to replace it or choose a different --out path",
            details={"output": str(out)},
        )
    os.replace(part, out)
    return {
        "output": str(out),
        "size_bytes": out.stat().st_size,
        "encoder": command["encoder"]["codec"],
        "quality": quality,
        "crf": command["crf"],
        "maxrate_kbps": command["maxrate_kbps"],
        "duration_ms": probed.get("duration_ms"),
        "stage_dir": str(stage["stage_dir"]),
    }
