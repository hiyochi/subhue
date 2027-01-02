from __future__ import annotations

import statistics
from pathlib import Path
from typing import Any

from PIL import Image, ImageChops

from .ffmpeg import extract_frame


def _aspect_profile(width: int, height: int) -> str:
    if height <= 0:
        return "landscape"
    ratio = width / height
    if ratio < 0.87:
        return "portrait"
    if ratio <= 1.15:
        return "square"
    return "landscape"


def _base_safe_zones(width: int, height: int, aspect: str) -> tuple[dict[str, int], list[str]]:
    if aspect == "portrait":
        return (
            {
                "top": max(80, int(height * 0.08)),
                "bottom": max(160, int(height * 0.14)),
                "left": max(40, int(width * 0.05)),
                "right": max(96, int(width * 0.10)),
            },
            ["portrait_ui_chrome"],
        )
    if aspect == "square":
        return (
            {
                "top": max(36, int(height * 0.05)),
                "bottom": max(48, int(height * 0.07)),
                "left": max(36, int(width * 0.05)),
                "right": max(36, int(width * 0.05)),
            },
            [],
        )
    return (
        {
            "top": max(36, int(height * 0.04)),
            "bottom": max(48, int(height * 0.05)),
            "left": max(48, int(width * 0.04)),
            "right": max(48, int(width * 0.04)),
        },
        [],
    )


def sample_timestamps(duration_ms: int, count: int = 4) -> list[int]:
    if duration_ms <= 0 or count <= 0:
        return [0]
    if count == 1 or duration_ms < 1000:
        return [max(0, duration_ms // 2)]
    max_ms = max(duration_ms - 100, 0)
    start = int(duration_ms * 0.15)
    end = min(int(duration_ms * 0.85), max_ms)
    if end <= start:
        return [max(0, duration_ms // 2)]
    step = (end - start) / (count - 1)
    return [round(start + i * step) for i in range(count)]


def _row_stats(gray: Image.Image) -> tuple[list[float], list[float], list[float]]:
    w, h = gray.size
    if w < 2 or h < 1:
        return [], [], []
    # Horizontal gradient magnitude image (width w - 1)
    left = gray.crop((0, 0, w - 1, h))
    right = gray.crop((1, 0, w, h))
    grad = ImageChops.difference(left, right)
    grad_data = grad.tobytes()
    px_data = gray.tobytes()
    gw = w - 1
    edge_means: list[float] = []
    lum_means: list[float] = []
    v_edge_means: list[float] = [0.0] * h
    for y in range(h):
        g_slice = grad_data[y * gw : (y + 1) * gw]
        p_slice = px_data[y * w : (y + 1) * w]
        edge_means.append(sum(g_slice) / gw)
        lum_means.append(sum(p_slice) / w)
        if y > 0:
            prev_slice = px_data[(y - 1) * w : y * w]
            v_edge_means[y] = sum(abs(a - b) for a, b in zip(p_slice, prev_slice)) / w
    return edge_means, lum_means, v_edge_means


def _detect_edge_band(
    flags: list[bool],
    *,
    from_bottom: bool,
    max_frac: float,
) -> float:
    h = len(flags)
    if h == 0:
        return 0.0
    limit = max(1, int(h * max_frac))
    indices = range(h - 1, h - 1 - limit, -1) if from_bottom else range(limit)
    last_hit = -1
    misses = 0
    max_misses = max(2, int(h * 0.02))
    for depth, y in enumerate(indices, start=1):
        if flags[y]:
            last_hit = depth
            misses = 0
        else:
            misses += 1
            if misses > max_misses:
                break
    if last_hit <= 0:
        return 0.0
    return last_hit / h


def detect_safe_zones_from_images(
    images: list[Image.Image],
    display_width: int,
    display_height: int,
) -> dict[str, Any]:
    aspect = _aspect_profile(display_width, display_height)
    base, reasons = _base_safe_zones(display_width, display_height, aspect)
    if not images:
        return {
            "detected": False,
            "samples": 0,
            "aspect_profile": aspect,
            "recommended_safe_zones": base,
            "bottom_band_ratio": 0.0,
            "top_band_ratio": 0.0,
            "reasons": reasons,
        }
    target_w = min(320, max(images[0].size[0], 16))
    target_h = max(16, round(images[0].size[1] * (target_w / max(images[0].size[0], 1))))
    all_edges: list[list[float]] = []
    all_lums: list[list[float]] = []
    all_v_edges: list[list[float]] = []
    for img in images:
        gray = img.convert("L").resize((target_w, target_h))
        edges, lums, v_edges = _row_stats(gray)
        if edges:
            all_edges.append(edges)
            all_lums.append(lums)
            all_v_edges.append(v_edges)
    if not all_edges:
        return {
            "detected": False,
            "samples": 0,
            "aspect_profile": aspect,
            "recommended_safe_zones": base,
            "bottom_band_ratio": 0.0,
            "top_band_ratio": 0.0,
            "reasons": reasons,
        }
    h = len(all_edges[0])
    # Use the persistent minimum across samples so transient motion disappears.
    persistent_edge = [min(frame[y] for frame in all_edges) for y in range(h)]
    persistent_lum_mean = [statistics.fmean(frame[y] for frame in all_lums) for y in range(h)]
    persistent_lum_spread = [
        (max(frame[y] for frame in all_lums) - min(frame[y] for frame in all_lums)) for y in range(h)
    ]
    mid_lo = int(h * 0.30)
    mid_hi = max(mid_lo + 1, int(h * 0.70))
    interior_edge_med = statistics.median(persistent_edge[mid_lo:mid_hi])
    interior_lum_med = statistics.median(persistent_lum_mean[mid_lo:mid_hi])
    edge_threshold = max(10.0, interior_edge_med * 2.5 + 4.0)

    overlay_flags = []
    for y in range(h):
        high_static_edge = persistent_edge[y] >= edge_threshold
        static_contrast_bar = persistent_lum_spread[y] <= 6.0 and abs(persistent_lum_mean[y] - interior_lum_med) >= 35.0
        overlay_flags.append(high_static_edge or static_contrast_bar)

    bottom_ratio = _detect_edge_band(overlay_flags, from_bottom=True, max_frac=0.30)
    top_ratio = _detect_edge_band(overlay_flags, from_bottom=False, max_frac=0.22)
    # Detect persistent blurred/poster letterbox bands via sharp horizontal seams + smooth outer rows.
    persistent_v_edge = [min(frame[y] for frame in all_v_edges) for y in range(h)]
    interior_v_med = statistics.median(persistent_v_edge[mid_lo:mid_hi])
    seam_threshold = max(18.0, interior_v_med * 2.5)
    bot_lo = int(h * 0.65)
    bot_hi = int(h * 0.94)
    if bot_hi > bot_lo:
        bot_seam_y = max(range(bot_lo, bot_hi), key=persistent_v_edge.__getitem__)
        bot_outer = persistent_v_edge[min(h - 1, bot_seam_y + 2) :]
        if persistent_v_edge[bot_seam_y] >= seam_threshold and bot_outer and statistics.median(bot_outer) <= 2.0:
            bottom_ratio = max(bottom_ratio, (h - bot_seam_y) / h)
    top_lo = max(1, int(h * 0.06))
    top_hi = int(h * 0.30)
    if top_hi > top_lo:
        top_seam_y = max(range(top_lo, top_hi), key=persistent_v_edge.__getitem__)
        top_outer = persistent_v_edge[: max(1, top_seam_y - 2)]
        if persistent_v_edge[top_seam_y] >= seam_threshold and top_outer and statistics.median(top_outer) <= 2.0:
            top_ratio = max(top_ratio, top_seam_y / h)
    # Ignore 1-row border noise (< 2%).
    if bottom_ratio < 0.02:
        bottom_ratio = 0.0
    if top_ratio < 0.02:
        top_ratio = 0.0

    rec = dict(base)
    pad = max(12, int(display_height * 0.015))
    detected = False
    if bottom_ratio > 0.0:
        rec["bottom"] = min(
            int(display_height * 0.35),
            max(rec["bottom"], round(bottom_ratio * display_height) + pad),
        )
        reasons.append("persistent_bottom_overlay")
        detected = True
    if top_ratio > 0.0:
        rec["top"] = min(
            int(display_height * 0.25),
            max(rec["top"], round(top_ratio * display_height) + pad),
        )
        reasons.append("persistent_top_overlay")
        detected = True
    return {
        "detected": detected,
        "samples": len(all_edges),
        "aspect_profile": aspect,
        "recommended_safe_zones": rec,
        "bottom_band_ratio": round(bottom_ratio, 4),
        "top_band_ratio": round(top_ratio, 4),
        "reasons": reasons,
    }


def detect_safe_zones(
    video_path: str | Path,
    media: dict[str, Any],
    cfg: dict[str, Any],
    work_dir: Path,
    *,
    samples: int = 4,
) -> dict[str, Any]:
    import tempfile

    width = int(media.get("display_width") or media.get("coded_width") or 1920)
    height = int(media.get("display_height") or media.get("coded_height") or 1080)
    duration_ms = int(media.get("duration_ms") or 0)
    previews_dir = work_dir / "previews"
    previews_dir.mkdir(parents=True, exist_ok=True)
    images: list[Image.Image] = []
    try:
        with tempfile.TemporaryDirectory(prefix="_safe_zone_", dir=previews_dir) as tmp_str:
            tmp_dir = Path(tmp_str)
            for idx, at_ms in enumerate(sample_timestamps(duration_ms, samples)):
                frame_path = tmp_dir / f"s_{idx:02d}.png"
                extract_frame(video_path, frame_path, cfg, at_ms=at_ms, scale_width=320)
                with Image.open(frame_path) as raw:
                    images.append(raw.convert("RGB"))
            return detect_safe_zones_from_images(images, width, height)
    finally:
        try:
            if previews_dir.is_dir() and not any(previews_dir.iterdir()):
                previews_dir.rmdir()
        except OSError:
            pass
