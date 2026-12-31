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

QUALITY_CRF = {"archival": 16, "high": 18, "balanced": 21, "web": 23}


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
) -> dict[str, Any]:
    if hdr_preserve:
        hevc_map = {
            "nvenc": "hevc_nvenc",
            "qsv": "hevc_qsv",
            "amf": "hevc_amf",
            "videotoolbox": "hevc_videotoolbox",
        }
        if hwaccel in hevc_map:
            hevc_key = hevc_map[hwaccel]
            if encoders.get(hevc_key):
                return {"codec": hevc_key, "kind": hwaccel, "hdr_capable": True}
        elif hwaccel == "auto":
            for name, hevc_key in hevc_map.items():
                if encoders.get(hevc_key):
                    return {"codec": hevc_key, "kind": name, "hdr_capable": True}
        return {"codec": "libx265", "kind": "cpu", "hdr_capable": True}
    mapping = {
        "nvenc": ("h264_nvenc", "nvenc"),
        "qsv": ("h264_qsv", "qsv"),
        "videotoolbox": ("h264_videotoolbox", "videotoolbox"),
        "amf": ("h264_amf", "amf"),
    }
    if hwaccel == "auto":
        for name in ("nvenc", "qsv", "videotoolbox", "amf"):
            if encoders.get(name):
                return {"codec": mapping[name][0], "kind": name, "hdr_capable": False}
        return {"codec": "libx264", "kind": "cpu", "hdr_capable": False}
    if hwaccel == "cpu":
        return {"codec": "libx264", "kind": "cpu", "hdr_capable": False}
    if hwaccel in mapping and encoders.get(hwaccel):
        return {"codec": mapping[hwaccel][0], "kind": hwaccel, "hdr_capable": False}
    return {"codec": "libx264", "kind": "cpu", "hdr_capable": False}


def _encoder_quality_args(kind: str, codec: str, crf: int) -> list[str]:
    if kind == "nvenc":
        return ["-rc", "vbr", "-cq", str(crf), "-b:v", "0"]
    if kind == "qsv":
        return ["-global_quality", str(crf)]
    if kind == "amf":
        return ["-quality", "quality", "-qp_i", str(crf), "-qp_p", str(crf)]
    if kind == "videotoolbox":
        return ["-q:v", str(max(1, 100 - crf * 2))]
    if codec == "libx265":
        return ["-preset", "medium", "-x265-params", f"crf={crf}"]
    return ["-preset", "medium", "-crf", str(crf)]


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
) -> dict[str, Any]:
    encoders = encoders or {"libx264": True}
    crf = QUALITY_CRF.get(quality, 18)
    preserve_hdr = hdr_mode == "preserve"
    tonemap = hdr_mode == "tonemap"
    encoder = select_encoder(hwaccel, encoders, hdr_preserve=preserve_hdr)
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
        q_args = _encoder_quality_args(encoder["kind"], encoder["codec"], crf)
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
        audio_args += ["-c:a", "aac", "-b:a", "320k"]
    else:
        audio_args += ["-c:a", "copy"]
    args += audio_args
    meta_input = "0" if has_video else "1"
    args += ["-map_chapters", meta_input, "-map_metadata", meta_input]
    if container == "mp4" and quality == "web":
        args += ["-movflags", "+faststart"]
    args.append(out_file)
    return {"args": args, "encoder": encoder, "quality": quality, "crf": crf}


def estimate_burn_output(
    src_video: str | Path,
    media: dict[str, Any],
    *,
    quality: str = "high",
    range_ms: tuple[int, int] | None = None,
) -> dict[str, Any]:
    """Estimate output video bitrate and file size before running ffmpeg burn."""
    src = Path(src_video)
    total_dur_ms = max(1, int(media.get("duration_ms") or 0))
    eff_dur_ms = max(1, (range_ms[1] - range_ms[0])) if range_ms else total_dur_ms
    dur_s = eff_dur_ms / 1000.0
    width = int(media.get("display_width") or media.get("width") or 1920)
    height = int(media.get("display_height") or media.get("height") or 1080)
    pixels = max(1, width * height)
    # Approximate target bitrate (kbps) scaled by resolution and quality tier.
    crf = QUALITY_CRF.get(quality, 19)
    scale_1080 = pixels / (1920 * 1080)
    base_kbps = 6000.0 * (scale_1080**0.82)
    quality_factor = 2.0 ** ((19 - crf) / 6.0)
    video_kbps = round(max(400.0, min(60000.0, base_kbps * quality_factor)))
    audio_kbps = 320 if media.get("audio_codec") else 0
    total_kbps = video_kbps + audio_kbps
    est_bytes = round((total_kbps * 1000.0 / 8.0) * dur_s)
    src_bytes = src.stat().st_size if src.is_file() else 0
    return {
        "duration_s": round(dur_s, 2),
        "resolution": f"{width}x{height}",
        "quality": quality,
        "crf": crf,
        "estimated_video_kbps": video_kbps,
        "estimated_audio_kbps": audio_kbps,
        "estimated_total_kbps": total_kbps,
        "estimated_size_bytes": est_bytes,
        "estimated_size_mb": round(est_bytes / (1024 * 1024), 2),
        "source_size_bytes": src_bytes,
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
    os.replace(part, out)
    return {
        "output": str(out),
        "size_bytes": out.stat().st_size,
        "encoder": command["encoder"]["codec"],
        "quality": quality,
        "duration_ms": probed.get("duration_ms"),
        "stage_dir": str(stage["stage_dir"]),
    }
