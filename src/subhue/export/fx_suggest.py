from __future__ import annotations

import colorsys
import itertools
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path
from typing import Any

from rapidfuzz import fuzz

from ..core.config import global_config_path
from ..core.workspace import read_json, write_json_atomic
from ..media.ffmpeg import find_binary
from ..schema.fx_plan import FxPlan, SegmentRole
from ..schema.ir import Segment, TranscriptIR, grapheme_len
from ..schema.response import SubhueError
from .ass_fx import words_timing_healthy

_STRIP_PARENS_RE = re.compile(r"\([^)]*\)|（[^）]*）")
_PUNCT_RE = re.compile(r"[\s♪♫★☆!！?？.,。、・「」『』【】〜～…—\-_:：;；\"'`]")
_VOCALIZE_RE = re.compile(r"^(?:la|ra|na|oh|wo+|yeah|hey|ら|ラ|な|ナ|わ|ワ|おー|おお)+$", re.IGNORECASE)
_KANA_RE = re.compile(r"[\u3040-\u30ff]")
_HAN_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]")
_LATIN_RE = re.compile(r"[A-Za-z]")
_PROPER_PHRASE_RE = re.compile(
    r"(?:(?<!^)(?<![.!?]\s)\b[A-Z][A-Za-z0-9'’-]*(?:\s+(?:of|the|and|in|on|to|de|no|II|III|IV|V|[A-Z][A-Za-z0-9'’-]*))*)"
)
_CJK_TITLE_BRACKET_RE = re.compile(r"[《「『][^》」』]{1,30}[》」』]")
_COMMON_NON_PROPER_SINGLE = frozenset({"I", "I'm", "I've", "I'd", "I'll", "A", "OK", "TV", "AI", "PC", "UI"})


def _has_proper_noun_cluster(text: str) -> bool:
    """Detect speech lines dense with proper nouns or title enumerations worth extra verification."""
    if not text or not text.strip():
        return False
    if len(_CJK_TITLE_BRACKET_RE.findall(text)) >= 2:
        return True
    phrases = [m.group(0).strip() for m in _PROPER_PHRASE_RE.finditer(text)]
    meaningful = [p for p in phrases if p not in _COMMON_NON_PROPER_SINGLE and len(p) >= 2]
    return len(meaningful) >= 3


_VALID_FONT_STYLES = ("rounded", "sans", "serif", "display")
_FONT_CANDIDATES: dict[tuple[str, str], list[str]] = {
    ("zh", "sans"): ["Source Han Sans CN", "Noto Sans SC", "LXGW Neo XiHei"],
    ("ja", "sans"): ["Source Han Sans JP", "Noto Sans JP", "BIZ UDPGothic"],
    ("en", "sans"): ["Poppins", "Inter", "Roboto", "Open Sans"],
    ("zh", "rounded"): [
        "WenYuan Rounded SC",
        "Swei Half Moon CJK SC",
        "Resource Han Rounded CN",
        "ChillRoundM",
        "Source Han Sans CN",
    ],
    ("ja", "rounded"): ["M PLUS Rounded 1c", "Zen Maru Gothic", "LINE Seed JP", "Source Han Sans JP"],
    ("en", "rounded"): ["Nunito", "Rubik", "Varela Round", "Poppins"],
    ("zh", "serif"): ["Source Han Serif CN", "LXGW WenKai", "Source Han Sans CN"],
    ("ja", "serif"): ["Source Han Serif JP", "Shippori Mincho", "Klee One", "Source Han Sans JP"],
    ("en", "serif"): ["Lora", "Merriweather", "Libre Baskerville", "Poppins"],
    ("zh", "display"): ["Smiley Sans", "WenYuan Rounded SC", "Source Han Sans CN"],
    ("ja", "display"): ["Dela Gothic One", "Mochiy Pop One", "Smiley Sans", "Source Han Sans JP"],
    ("en", "display"): ["Anton", "Bangers", "Poppins"],
}

_WARM_RANGE = (12.0, 72.0)
_CYAN_RANGE = (160.0, 225.0)
_STARRY_RANGE = (240.0, 340.0)
_CRIMSON_LOW = 340.0
_DOMINANCE_MIN_RATIO = 0.25
_DOMINANCE_LEAD_FACTOR = 1.25
_EPHEMERAL_PLAN_KEYS = ("title_card", "calls", "segment_roles")
_PRESET_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9_-]*$")


def find_styles_dir() -> Path | None:
    here = Path(__file__).resolve()
    candidates = [
        here.parents[3] / "skill" / "templates" / "styles",
        here.parents[2] / "skill" / "templates" / "styles",
        Path(sys.prefix) / "share" / "subhue" / "skill" / "templates" / "styles",
        Path(sys.executable).resolve().parent.parent / "share" / "subhue" / "skill" / "templates" / "styles",
    ]
    return next((p for p in candidates if p.is_dir()), None)


def project_styles_dir(project_dir: Path | None = None) -> Path:
    base = Path(project_dir).resolve() if project_dir is not None else Path.cwd().resolve()
    return base / ".subhue" / "styles"


def global_styles_dir() -> Path:
    return global_config_path().parent / "styles"


def _style_search_roots(project_dir: Path | None = None) -> list[tuple[str, Path]]:
    roots: list[tuple[str, Path]] = []
    if project_dir is not None:
        roots.append(("project", project_styles_dir(project_dir)))
    roots.append(("global", global_styles_dir()))
    builtin = find_styles_dir()
    if builtin is not None:
        roots.append(("builtin", builtin))
    return roots


def list_style_presets(project_dir: Path | None = None) -> list[dict[str, str]]:
    seen: dict[str, dict[str, str]] = {}
    for scope, root in _style_search_roots(project_dir):
        if not root.is_dir():
            continue
        for path in sorted(root.glob("*.json")):
            name = path.stem
            if name not in seen and _PRESET_NAME_RE.fullmatch(name):
                seen[name] = {"name": name, "scope": scope, "path": str(path)}
    return [seen[k] for k in sorted(seen)]


def load_style_preset(preset_name: str, *, project_dir: Path | None = None) -> tuple[dict[str, Any], Path]:
    if not _PRESET_NAME_RE.fullmatch(preset_name or ""):
        raise SubhueError("STYLE_PRESET_NOT_FOUND", f"invalid style preset name: {preset_name!r}")
    roots = _style_search_roots(project_dir)
    if not roots:
        raise SubhueError("STYLES_DIR_NOT_FOUND", "templates/styles directory not found")
    for _scope, root in roots:
        if not root.is_dir():
            continue
        base = root.resolve()
        path = (base / f"{preset_name}.json").resolve()
        if path.is_relative_to(base) and path.is_file():
            return read_json(path), path
    raise SubhueError("STYLE_PRESET_NOT_FOUND", f"style preset not found: {preset_name}")


def save_style_preset(
    name: str,
    plan_data: dict[str, Any],
    *,
    scope: str = "project",
    project_dir: Path | None = None,
) -> Path:
    if not _PRESET_NAME_RE.fullmatch(name or ""):
        raise SubhueError(
            "BAD_STYLE_NAME",
            f"invalid style preset name: {name!r} (use lowercase letters, digits, '_' or '-')",
        )
    if scope not in {"project", "global"}:
        raise SubhueError(
            "BAD_STYLE_SCOPE", f"unsupported style scope: {scope!r}", details={"options": ["project", "global"]}
        )
    cleaned = {k: v for k, v in plan_data.items() if k not in _EPHEMERAL_PLAN_KEYS}
    FxPlan.model_validate(cleaned)
    target_dir = project_styles_dir(project_dir) if scope == "project" else global_styles_dir()
    target_dir.mkdir(parents=True, exist_ok=True)
    target_path = (target_dir / f"{name}.json").resolve()
    if not target_path.is_relative_to(target_dir.resolve()):
        raise SubhueError("BAD_STYLE_NAME", f"unsafe style preset path for {name!r}")
    write_json_atomic(target_path, cleaned)
    return target_path


def _normalize_lyric(text: str) -> str:
    cleaned = _STRIP_PARENS_RE.sub("", text)
    cleaned = _PUNCT_RE.sub("", cleaned).lower()
    return cleaned


def _is_vocalization(norm_text: str) -> bool:
    if not norm_text:
        return True
    return bool(_VOCALIZE_RE.fullmatch(norm_text))


def sample_video_palette(
    cfg: dict[str, Any],
    video_path: Path,
    duration_ms: int,
    count: int = 6,
    *,
    width: int = 64,
    height: int = 36,
) -> list[tuple[int, int, int]]:
    if not video_path.is_file() or duration_ms <= 0 or count <= 0:
        return []
    ffmpeg = find_binary(cfg, "ffmpeg")
    dur_s = duration_ms / 1000.0
    pixels: list[tuple[int, int, int]] = []
    if count > 1 and dur_s <= 180.0:
        start_s = max(0.0, dur_s * 0.15)
        span_s = max(0.2, dur_s * 0.70)
        fps = count / span_s
        try:
            proc = subprocess.run(
                [
                    str(ffmpeg),
                    "-loglevel",
                    "error",
                    "-ss",
                    f"{start_s:.3f}",
                    "-t",
                    f"{span_s:.3f}",
                    "-i",
                    str(video_path),
                    "-vf",
                    f"fps={fps:.4f},scale={width}:{height}",
                    "-frames:v",
                    str(count),
                    "-f",
                    "rawvideo",
                    "-pix_fmt",
                    "rgb24",
                    "-",
                ],
                capture_output=True,
                timeout=30.0,
            )
            if proc.returncode == 0 and proc.stdout:
                raw = proc.stdout
                usable = (len(raw) // 3) * 3
                pixels = [(raw[off], raw[off + 1], raw[off + 2]) for off in range(0, usable, 3)]
                return pixels
        except Exception:
            pass
    for idx in range(count):
        frac = 0.5 if count == 1 else 0.15 + 0.70 * (idx / (count - 1))
        ts = max(0.0, dur_s * frac)
        try:
            proc = subprocess.run(
                [
                    str(ffmpeg),
                    "-loglevel",
                    "error",
                    "-ss",
                    f"{ts:.3f}",
                    "-i",
                    str(video_path),
                    "-frames:v",
                    "1",
                    "-vf",
                    f"scale={width}:{height}",
                    "-f",
                    "rawvideo",
                    "-pix_fmt",
                    "rgb24",
                    "-",
                ],
                capture_output=True,
                timeout=15.0,
            )
        except Exception:
            continue
        if proc.returncode != 0 or not proc.stdout:
            continue
        raw = proc.stdout
        usable = (len(raw) // 3) * 3
        pixels.extend((raw[off], raw[off + 1], raw[off + 2]) for off in range(0, usable, 3))
    return pixels


def analyze_palette(palette_rgb: list[tuple[int, int, int]]) -> dict[str, Any]:
    total_weight = 0.0
    warm_weight = 0.0
    cyan_weight = 0.0
    starry_weight = 0.0
    crimson_weight = 0.0
    v_sum = 0.0
    hue_bins: Counter[int] = Counter()
    color_bins: Counter[tuple[int, int, int]] = Counter()
    chromatic_pixels = 0
    for r, g, b in palette_rgb:
        h, s, v = colorsys.rgb_to_hsv(r / 255.0, g / 255.0, b / 255.0)
        v_sum += v
        if v < 0.16 or s < 0.18:
            continue
        deg = h * 360.0
        total_weight += 1.0
        chromatic_pixels += 1
        hue_bins[int(deg // 15) * 15] += 1
        q_rgb = (min(255, (r // 32) * 32 + 16), min(255, (g // 32) * 32 + 16), min(255, (b // 32) * 32 + 16))
        color_bins[q_rgb] += 1
        if _WARM_RANGE[0] <= deg < _WARM_RANGE[1]:
            warm_weight += 1.0
        elif _CYAN_RANGE[0] <= deg <= _CYAN_RANGE[1]:
            cyan_weight += 1.0
        elif _STARRY_RANGE[0] <= deg < _CRIMSON_LOW:
            starry_weight += 1.0
        elif deg >= _CRIMSON_LOW or deg < _WARM_RANGE[0]:
            crimson_weight += 1.0
    mean_v = round(v_sum / len(palette_rgb), 3) if palette_rgb else None
    if mean_v is None:
        brightness = "unknown"
    elif mean_v >= 0.52:
        brightness = "bright"
    elif mean_v <= 0.30:
        brightness = "dark"
    else:
        brightness = "balanced"
    if total_weight <= 0.0:
        return {
            "sampled_pixels": len(palette_rgb),
            "chromatic_pixels": 0,
            "warm_ratio": 0.0,
            "cyan_ratio": 0.0,
            "starry_ratio": 0.0,
            "crimson_ratio": 0.0,
            "dominant_hue_bin": None,
            "dominant_colors": [],
            "mean_v": mean_v,
            "stage_brightness": brightness,
        }
    dominant_bin = hue_bins.most_common(1)[0][0] if hue_bins else None
    dominant_colors = [f"#{r:02X}{g:02X}{b:02X}" for (r, g, b), _ in color_bins.most_common(4)]
    return {
        "sampled_pixels": len(palette_rgb),
        "chromatic_pixels": chromatic_pixels,
        "warm_ratio": round(warm_weight / total_weight, 3),
        "cyan_ratio": round(cyan_weight / total_weight, 3),
        "starry_ratio": round(starry_weight / total_weight, 3),
        "crimson_ratio": round(crimson_weight / total_weight, 3),
        "dominant_hue_bin": dominant_bin,
        "dominant_colors": dominant_colors,
        "mean_v": mean_v,
        "stage_brightness": brightness,
    }


def classify_theme(
    aspect_profile: str,
    *,
    has_singing: bool,
    has_multi_color: bool,
    palette_rgb: list[tuple[int, int, int]],
) -> dict[str, Any]:
    palette = analyze_palette(palette_rgb)
    aspect = (aspect_profile or "landscape").lower()
    if aspect == "portrait":
        return {
            "preset": "portrait",
            "reason": "portrait aspect ratio detected",
            "palette": palette,
        }
    if aspect == "square":
        return {
            "preset": "square",
            "reason": "square aspect ratio detected",
            "palette": palette,
        }
    if not has_singing:
        return {
            "preset": "landscape",
            "reason": "landscape non-singing content (no singing segments in IR)",
            "palette": palette,
        }
    if palette["chromatic_pixels"] == 0:
        return {
            "preset": "live_concert_multi",
            "reason": "no chromatic frame sample available; defaulting to neutral multi-singer concert preset",
            "palette": palette,
        }
    warm = palette["warm_ratio"]
    starry = palette["starry_ratio"]
    if starry >= _DOMINANCE_MIN_RATIO and starry >= warm * _DOMINANCE_LEAD_FACTOR:
        return {
            "preset": "live_concert_starry",
            "reason": f"cool pink/purple/magenta stage palette dominates (starry_ratio={starry}, warm_ratio={warm})",
            "palette": palette,
        }
    if warm >= _DOMINANCE_MIN_RATIO and warm >= starry * _DOMINANCE_LEAD_FACTOR:
        return {
            "preset": "live_concert_amber",
            "reason": f"warm amber/gold stage palette dominates (warm_ratio={warm}, starry_ratio={starry})",
            "palette": palette,
        }
    note = "with multi-color spans" if has_multi_color else "with mixed stage palette"
    return {
        "preset": "live_concert_multi",
        "reason": f"balanced/mixed hues {note} (warm_ratio={warm}, starry_ratio={starry})",
        "palette": palette,
    }


def _group_repeated_indices(norm_texts: list[str], candidates: list[int]) -> set[int]:
    repeated: set[int] = set()
    for i_pos, i in enumerate(candidates):
        ti = norm_texts[i]
        if len(ti) < 4:
            continue
        for j in candidates[i_pos + 1 :]:
            tj = norm_texts[j]
            if len(tj) < 4:
                continue
            if ti == tj or fuzz.ratio(ti, tj) >= 88.0:
                repeated.add(i)
                repeated.add(j)
    return repeated


def suggest_segment_roles(ir: TranscriptIR) -> tuple[dict[str, SegmentRole], dict[str, Any]]:
    segs: list[Segment] = ir.segments
    norm_texts = [_normalize_lyric(s.text) for s in segs]
    is_vocal = [_is_vocalization(t) for t in norm_texts]
    singing_indices = [idx for idx, s in enumerate(segs) if s.kind == "singing" and not is_vocal[idx]]
    chorus_set = _group_repeated_indices(norm_texts, singing_indices)

    # Bridge short 1-2 line gaps between repeated chorus anchors within a continuous singing block.
    sorted_chorus = sorted(chorus_set)
    for a, b in itertools.pairwise(sorted_chorus):
        if 1 < b - a <= 3 and all(segs[k].kind == "singing" and not is_vocal[k] for k in range(a + 1, b)):
            for k in range(a + 1, b):
                chorus_set.add(k)

    # Conservative final hook candidate: short singing line immediately after the last chorus block
    # and before outro vocalizations/speech (or end of track).
    hook_idx: int | None = None
    if singing_indices and chorus_set:
        last_chorus = max(chorus_set)
        after_indices = [idx for idx in singing_indices if idx > last_chorus]
        if after_indices:
            cand = after_indices[0]
            cand_seg = segs[cand]
            total_dur = max(segs[-1].end_ms, 1)
            if (
                cand == last_chorus + 1
                and grapheme_len(cand_seg.text) <= 12
                and cand_seg.start_ms >= total_dur * 0.72
                and (len(after_indices) == 1)
            ):
                hook_idx = cand

    roles: dict[str, SegmentRole] = {}
    has_singing = any(s.kind == "singing" for s in segs)
    for idx, seg in enumerate(segs):
        if seg.kind == "speech" and has_singing:
            roles[seg.id] = "mc"
        elif idx == hook_idx:
            roles[seg.id] = "hook"
        elif idx in chorus_set:
            roles[seg.id] = "chorus"

    counts = Counter(roles.values())
    stats = {
        "total_segments": len(segs),
        "singing_segments": sum(1 for s in segs if s.kind == "singing"),
        "chorus": counts.get("chorus", 0),
        "hook": counts.get("hook", 0),
        "mc": counts.get("mc", 0),
        "hook_seg_id": segs[hook_idx].id if hook_idx is not None else None,
    }
    return roles, stats


def collect_review_items(ir: TranscriptIR, *, long_cue_ms: int = 7000) -> list[dict[str, Any]]:
    """List segments that deserve quick human/agent verification before burning."""
    items: list[dict[str, Any]] = []
    has_singing = any(s.kind == "singing" for s in ir.segments)
    speech_hint = (
        "verify spoken MC wording, band/member names, and English titles"
        if has_singing
        else "verify spoken wording, proper nouns, and technical/title terms"
    )
    for seg in ir.segments:
        norm = _normalize_lyric(seg.text)
        dur_ms = max(0, seg.end_ms - seg.start_ms)
        if seg.kind == "speech":
            if has_singing:
                items.append(
                    {
                        "seg_id": seg.id,
                        "reason": "mc_verify",
                        "start_ms": seg.start_ms,
                        "end_ms": seg.end_ms,
                        "text": seg.text,
                        "hint": speech_hint,
                    }
                )
            if _has_proper_noun_cluster(seg.text):
                items.append(
                    {
                        "seg_id": seg.id,
                        "reason": "proper_noun_check",
                        "start_ms": seg.start_ms,
                        "end_ms": seg.end_ms,
                        "text": seg.text,
                        "hint": "verify proper-noun/title enumeration against audio or on-screen text",
                    }
                )
        elif seg.kind == "singing" and _is_vocalization(norm):
            items.append(
                {
                    "seg_id": seg.id,
                    "reason": "vocalization",
                    "start_ms": seg.start_ms,
                    "end_ms": seg.end_ms,
                    "text": seg.text,
                    "hint": "confirm vocalization cue (e.g. Lalala......) matches audio",
                }
            )
        elif seg.kind == "singing" and dur_ms > long_cue_ms:
            items.append(
                {
                    "seg_id": seg.id,
                    "reason": "long_cue",
                    "start_ms": seg.start_ms,
                    "end_ms": seg.end_ms,
                    "duration_ms": dur_ms,
                    "text": seg.text,
                    "hint": "consider splitting or trimming trailing drift with set_timing",
                }
            )
    return items


def _karaoke_recommendation(ir: TranscriptIR) -> tuple[bool, str | None]:
    singing = [s for s in ir.segments if s.kind == "singing" and s.text.strip()]
    if not singing:
        return False, None
    unhealthy = 0
    missing_words = 0
    latin_chars = 0
    total_chars = 0
    cps_samples: list[float] = []
    for seg in singing:
        dur_s = max(0.05, (seg.end_ms - seg.start_ms) / 1000.0)
        compact = "".join(ch for ch in seg.text if not ch.isspace())
        total_chars += len(compact)
        latin_chars += sum(1 for ch in compact if "a" <= ch.lower() <= "z")
        cps_samples.append(len(compact) / dur_s)
        if not seg.words:
            missing_words += 1
        elif not words_timing_healthy(seg):
            unhealthy += 1
    n = len(singing)
    if (missing_words + unhealthy) / n > 0.25:
        return (
            False,
            f"word timing incomplete/unhealthy on {missing_words + unhealthy}/{n} singing lines; disabled karaoke sweep",
        )
    avg_cps = sum(cps_samples) / n
    latin_ratio = latin_chars / max(total_chars, 1)
    if avg_cps >= 9.0 and latin_ratio >= 0.12:
        return (
            False,
            f"fast mixed-language singing detected (avg_cps={avg_cps:.1f}, latin_ratio={latin_ratio:.2f}); disabled karaoke sweep",
        )
    return True, None


def _normalize_lang_code(code: str | None) -> str | None:
    if not code:
        return None
    low = code.strip().lower()
    if low.startswith(("ja", "jp")):
        return "ja"
    if low.startswith("zh"):
        return "zh"
    if low.startswith("en"):
        return "en"
    return None


def _detect_script_lang(
    texts: list[str],
    language_hint: str | None = None,
    *,
    weights: list[float] | None = None,
) -> str:
    if weights is not None and len(weights) == len(texts):
        kana = 0.0
        han = 0.0
        latin = 0.0
        for text, raw_w in zip(texts, weights, strict=True):
            if not text:
                continue
            w = max(0.0, float(raw_w))
            if w <= 0.0:
                continue
            kana += len(_KANA_RE.findall(text)) * w
            han += len(_HAN_RE.findall(text)) * w
            latin += len(_LATIN_RE.findall(text)) * w
    else:
        joined = " ".join(t for t in texts if t)
        kana = float(len(_KANA_RE.findall(joined))) if joined.strip() else 0.0
        han = float(len(_HAN_RE.findall(joined))) if joined.strip() else 0.0
        latin = float(len(_LATIN_RE.findall(joined))) if joined.strip() else 0.0
    total = han + kana + latin
    if total > 0:
        cjk = han + kana
        # Only classify as Japanese when CJK scripts make up a meaningful share overall,
        # so English commentary quoting a few kana terms stays Latin-primary.
        if cjk / total >= 0.20:
            if kana > 0 and kana / cjk >= 0.03:
                return "ja"
            if kana >= 2:
                return "ja"
            return "zh"
        if latin / total >= 0.50:
            return "en"
    return _normalize_lang_code(language_hint) or "zh"


def _preset_style_category(preset_name: str) -> str:
    low = preset_name.lower()
    if "rounded" in low:
        return "rounded"
    if "lyric" in low or "serif" in low or "cinema" in low:
        return "serif"
    return "sans"


def _installed_font_families(cfg: dict[str, Any], project_dir: Path | None) -> set[str]:
    if project_dir is None:
        return set()
    try:
        from .fonts import build_font_index, font_search_dirs

        dirs = font_search_dirs(cfg, project_dir)
        index = build_font_index(dirs)
        return {fam.strip().lower() for entry in index for fam in (entry.get("families") or []) if fam}
    except Exception:
        return set()


def _family_installed(family: str | None, installed: set[str]) -> bool:
    if not family or not installed:
        return False
    low = family.strip().lower()
    return any(low == item or low in item or item in low for item in installed)


def _scale_plan_for_resolution(
    plan_data: dict[str, Any],
    aspect_profile: str,
    display_height: int | None,
) -> tuple[float, int] | None:
    """Scale preset pixel metrics from design base height (1920p portrait, 1080p otherwise)."""
    base_h = 1920 if aspect_profile == "portrait" else 1080
    if not display_height or display_height <= 0:
        return None
    if abs(display_height - base_h) / base_h < 0.05:
        return None
    scale = max(0.4, min(4.0, float(display_height) / float(base_h)))

    def _si(val: Any, *, min_pos: int = 1) -> int:
        n = int(val)
        return max(min_pos, round(n * scale)) if n > 0 else 0

    def _sf(val: Any) -> float:
        return round(float(val) * scale, 2)

    orig = dict(plan_data.get("orig_style") or {})
    for key in ("font_size", "margin_v", "margin_h", "top_margin_v"):
        if key in orig and orig[key] is not None:
            orig[key] = _si(orig[key], min_pos=12 if key == "font_size" else 1)
    for key in ("outline_width", "shadow", "spacing"):
        if key in orig and orig[key] is not None:
            orig[key] = _sf(orig[key])
    plan_data["orig_style"] = orig

    tr = dict(plan_data.get("translation_style") or {})
    for key in ("font_size", "margin_v", "gap"):
        if key in tr and tr[key] is not None:
            tr[key] = _si(tr[key], min_pos=12 if key == "font_size" else 1)
    for key in ("outline_width", "shadow", "spacing"):
        if key in tr and tr[key] is not None:
            tr[key] = _sf(tr[key])
    plan_data["translation_style"] = tr

    sz = dict(plan_data.get("safe_zones") or {})
    for key in ("top", "bottom", "left", "right"):
        if key in sz and sz[key] is not None:
            sz[key] = _si(sz[key], min_pos=1)
    plan_data["safe_zones"] = sz

    if plan_data.get("lyric_font_size") is not None:
        plan_data["lyric_font_size"] = _si(plan_data["lyric_font_size"], min_pos=12)
    for key in (
        "lyric_outline_width",
        "lyric_shadow",
        "lyric_spacing",
        "lyric_translation_spacing",
        "text_blur",
        "glow_blur",
        "glow_outline_add",
        "chorus_glow_blur",
    ):
        if plan_data.get(key) is not None:
            plan_data[key] = _sf(plan_data[key])
    return scale, base_h


def _resolve_profile_safe(cfg: dict[str, Any], profile: str | None) -> dict[str, Any]:
    if not profile or str(profile).strip().lower() in {"auto", "external_subtitle"}:
        return {}
    try:
        from ..core.config import resolve_profile_dict

        profiles = cfg.get("profiles") or {}
        if not isinstance(profiles, dict):
            return {}
        return resolve_profile_dict(profiles, str(profile).strip())
    except Exception:
        return {}


def recommend_font_for_lang(
    lang: str,
    category: str = "rounded",
    *,
    installed_families: set[str] | None = None,
    custom_chains: dict[str, Any] | None = None,
) -> str | None:
    norm_lang = _normalize_lang_code(lang) or "zh"
    custom = (custom_chains or {}).get(norm_lang) if isinstance(custom_chains, dict) else None
    if isinstance(custom, list) and custom:
        candidates = [str(x).strip() for x in custom if str(x).strip()]
    else:
        candidates = _FONT_CANDIDATES.get((norm_lang, category)) or _FONT_CANDIDATES.get((norm_lang, "sans")) or []
    if not candidates:
        return None
    if installed_families:
        for cand in candidates:
            if _family_installed(cand, installed_families):
                return cand
    return candidates[0]


def build_fx_suggestion(
    ir: TranscriptIR,
    cfg: dict[str, Any],
    video_path: Path | None = None,
    *,
    sample_frames: bool = True,
    sample_count: int = 6,
    title: str | None = None,
    subtitle: str = "",
    preset: str | None = None,
    project_dir: Path | None = None,
    display_mode: str | None = None,
    installed_families: set[str] | None = None,
    profile: str | None = None,
    font_style: str | None = None,
) -> dict[str, Any]:
    if font_style is not None and font_style.strip().lower() not in _VALID_FONT_STYLES:
        raise SubhueError(
            "BAD_FONT_STYLE",
            f"unsupported font style: {font_style!r}",
            details={"options": list(_VALID_FONT_STYLES)},
        )
    warnings: list[str] = []
    adjustments: list[str] = []
    profile_dict = _resolve_profile_safe(cfg, profile)
    has_singing = any(s.kind == "singing" for s in ir.segments)
    has_multi_color = any(bool(s.color_spans) for s in ir.segments)
    palette_rgb: list[tuple[int, int, int]] = []
    if sample_frames and video_path is not None and (ir.media.aspect_profile or "landscape") == "landscape":
        try:
            palette_rgb = sample_video_palette(cfg, video_path, ir.media.duration_ms, count=sample_count)
            if not palette_rgb:
                warnings.append("no frames sampled from video; theme fell back to non-color heuristic")
        except SubhueError as exc:
            warnings.append(f"frame sampling skipped: {exc.message}")

    theme = classify_theme(
        ir.media.aspect_profile or "landscape",
        has_singing=has_singing,
        has_multi_color=has_multi_color,
        palette_rgb=palette_rgb,
    )
    if preset:
        preset_name = preset
        reason = f"explicit style preset {preset!r} selected"
    elif profile_dict.get("default_preset"):
        preset_name = str(profile_dict["default_preset"])
        reason = f"profile {profile!r} default preset {preset_name!r} selected"
    else:
        preset_name = theme["preset"]
        reason = theme["reason"]
    plan_data, preset_path = load_style_preset(preset_name, project_dir=project_dir)
    brightness = theme["palette"].get("stage_brightness")
    mean_v = theme["palette"].get("mean_v")
    if not preset and has_singing and preset_name.startswith("live_concert_"):
        if brightness == "bright":
            orig_style = dict(plan_data.get("orig_style") or {})
            tr_style = dict(plan_data.get("translation_style") or {})
            orig_style["outline_width"] = round(float(orig_style.get("outline_width", 3.0)) + 0.4, 2)
            tr_style["outline_width"] = round(float(tr_style.get("outline_width", 2.0)) + 0.4, 2)
            plan_data["orig_style"] = orig_style
            plan_data["translation_style"] = tr_style
            adjustments.append("bright stage detected: increased orig/translation outline_width by +0.4")
        elif brightness == "dark" and float(plan_data.get("chorus_glow_blur", 6.0)) > 5.0:
            plan_data["chorus_glow_blur"] = 5.0
            adjustments.append("dark stage detected: capped chorus_glow_blur at 5.0 for crisp readability")
    elif not preset and not has_singing and mean_v is not None and float(mean_v) >= 0.56:
        orig_style = dict(plan_data.get("orig_style") or {})
        tr_style = dict(plan_data.get("translation_style") or {})
        old_ow = float(orig_style.get("outline_width", 2.4))
        old_tw = float(tr_style.get("outline_width", 3.0))
        new_ow = round(min(4.0, old_ow + 0.4), 2)
        new_tw = round(min(4.0, old_tw + 0.4), 2)
        if new_ow > old_ow or new_tw > old_tw:
            orig_style["outline_width"] = new_ow
            tr_style["outline_width"] = new_tw
            plan_data["orig_style"] = orig_style
            plan_data["translation_style"] = tr_style
            adjustments.append(
                f"bright video frames detected (mean_v={float(mean_v):.2f}): increased outline_width "
                f"orig {old_ow}->{new_ow}, tr {old_tw}->{new_tw} for readability"
            )

    if not preset and plan_data.get("karaoke"):
        want_k, k_reason = _karaoke_recommendation(ir)
        if not want_k and k_reason:
            plan_data["karaoke"] = False
            adjustments.append(k_reason)

    if (
        not preset
        and not has_singing
        and (profile or "").strip().lower() in {"commentary", "speech", "podcast"}
        and plan_data.get("punctuation") is None
    ):
        plan_data["punctuation"] = "preserve_commas"
        plan_data["strip_trailing_punct"] = True
        plan_data["replace_inner_cjk_punct"] = False
        adjustments.append(
            f"profile {profile!r} conversational default: preserved inline Chinese commas (punctuation='preserve_commas')"
        )

    orig_texts = [s.text for s in ir.segments]
    orig_weights = [max(1.0, float(s.end_ms - s.start_ms)) for s in ir.segments]
    orig_lang = _detect_script_lang(
        orig_texts,
        language_hint=next((s.language for s in ir.segments if s.language), None),
        weights=orig_weights,
    )
    tr_key = str(plan_data.get("translation_language") or "zh-CN")
    tr_items = [
        (s.translations.get(tr_key, ""), max(1.0, float(s.end_ms - s.start_ms)))
        for s in ir.segments
        if s.translations.get(tr_key)
    ]
    tr_lang = _detect_script_lang(
        [t for t, _ in tr_items],
        language_hint=tr_key,
        weights=[w for _, w in tr_items],
    )
    fonts_cfg = cfg.get("fonts") or {}
    if font_style:
        style_category = font_style.strip().lower()
        style_source = "cli"
    elif profile_dict.get("font_style") and str(profile_dict["font_style"]).strip().lower() in _VALID_FONT_STYLES:
        style_category = str(profile_dict["font_style"]).strip().lower()
        style_source = f"profile:{profile}"
    elif fonts_cfg.get("preferred_style") and str(fonts_cfg["preferred_style"]).strip().lower() in _VALID_FONT_STYLES:
        style_category = str(fonts_cfg["preferred_style"]).strip().lower()
        style_source = "config:fonts.preferred_style"
    else:
        style_category = _preset_style_category(preset_name)
        style_source = f"preset:{preset_name}"

    merged_chains: dict[str, Any] = {}
    if isinstance(fonts_cfg.get("chains"), dict):
        merged_chains.update(fonts_cfg["chains"])
    if isinstance(profile_dict.get("font_candidates"), dict):
        merged_chains.update(profile_dict["font_candidates"])

    effective_display_mode = display_mode or str(plan_data.get("display_mode") or "bilingual")

    if effective_display_mode == "original_only":
        orig_s = dict(plan_data.get("orig_style") or {})
        tr_s = dict(plan_data.get("translation_style") or {})
        old_sz = int(orig_s.get("font_size") or 0)
        tr_sz = int(tr_s.get("font_size") or 0)
        if old_sz > 0 and tr_sz > old_sz:
            promoted_notes = [f"font_size {old_sz} -> {tr_sz}"]
            orig_s["font_size"] = tr_sz
            if float(orig_s.get("outline_width") or 0.0) < float(tr_s.get("outline_width") or 0.0):
                orig_s["outline_width"] = tr_s["outline_width"]
            if float(orig_s.get("spacing") or 0.0) < float(tr_s.get("spacing") or 0.0):
                orig_s["spacing"] = tr_s["spacing"]
            if tr_s.get("shadow") is not None and orig_s.get("shadow") != tr_s["shadow"]:
                orig_s["shadow"] = tr_s["shadow"]
            if not plan_data.get("bold") and plan_data.get("translation_bold"):
                plan_data["bold"] = True
                promoted_notes.append("bold -> true")
            plan_data["orig_style"] = orig_s
            adjustments.append(f"original_only mode: promoted orig_style ({', '.join(promoted_notes)})")

    aspect = ir.media.aspect_profile or "landscape"
    scaled_info = _scale_plan_for_resolution(plan_data, aspect, ir.media.display_height)
    if scaled_info is not None:
        scale_val, base_h = scaled_info
        adjustments.append(
            f"scaled preset metrics for {ir.media.display_width}x{ir.media.display_height} "
            f"({scale_val:.2f}x from {base_h}p base)"
        )

    if not preset:
        known_families = (
            installed_families if installed_families is not None else _installed_font_families(cfg, project_dir)
        )
        cjk_fallbacks = (
            ("Source Han Sans JP", "Source Han Sans CN", "Noto Sans JP", "Noto Sans SC")
            if orig_lang == "ja"
            else ("Source Han Sans CN", "Source Han Sans JP", "Noto Sans SC", "Noto Sans JP")
        )

        def _resolve_target_font(cur_fam: str, lang_code: str) -> tuple[str | None, bool]:
            rec = recommend_font_for_lang(
                lang_code,
                style_category,
                installed_families=known_families,
                custom_chains=merged_chains or None,
            )
            if rec and rec.lower() != cur_fam.lower():
                rec_ok = _family_installed(rec, known_families)
                cur_ok = _family_installed(cur_fam, known_families)
                if rec_ok or (not cur_ok and not known_families):
                    return rec, True
                if not cur_ok and known_families:
                    fb = next((f for f in cjk_fallbacks if _family_installed(f, known_families)), None)
                    if fb:
                        return fb, fb.lower() != cur_fam.lower()
            elif not _family_installed(cur_fam, known_families) and known_families:
                fb = next((f for f in cjk_fallbacks if _family_installed(f, known_families)), None)
                if fb:
                    return fb, fb.lower() != cur_fam.lower()
            return cur_fam, False

        cur_font = str(plan_data.get("font") or "Source Han Sans CN")
        new_orig, orig_changed = _resolve_target_font(cur_font, orig_lang)
        if orig_changed and new_orig:
            plan_data["font"] = new_orig
            adjustments.append(
                f"detected orig_lang={orig_lang} ({style_category}): switched font {cur_font} -> {new_orig}"
            )
        # Avoid Windows libass/DirectWrite silent fallback on legacy variable fonts (e.g. Nunito[wght].ttf).
        if installed_families is None and project_dir is not None and orig_lang == "en":
            try:
                from .fonts import build_font_index, find_font, font_search_dirs, is_variable_font_entry

                s_dirs = font_search_dirs(cfg, project_dir)
                f_idx = build_font_index(s_dirs)
                chosen_orig = str(plan_data.get("font") or "")
                chosen_entry = find_font(chosen_orig, s_dirs, index=f_idx)
                if chosen_entry is not None and is_variable_font_entry(chosen_entry):
                    var_file = Path(str(chosen_entry["path"])).name
                    chain = list(
                        _FONT_CANDIDATES.get(("en", style_category)) or _FONT_CANDIDATES.get(("en", "sans")) or []
                    )
                    replacement = None
                    for cand in chain:
                        if cand.lower() == chosen_orig.lower():
                            continue
                        cand_entry = find_font(cand, s_dirs, index=f_idx)
                        if cand_entry is not None and not is_variable_font_entry(cand_entry):
                            replacement = cand
                            break
                    if replacement:
                        plan_data["font"] = replacement
                        adjustments.append(
                            f"avoided variable font {chosen_orig} ({var_file}) for libass compatibility: switched to static {replacement}"
                        )
                    warnings.append(
                        f"font {chosen_orig!r} resolves to variable font {var_file!r}, which may fall back to Arial in libass/DirectWrite; "
                        f"run `subhue fonts pull {chosen_orig.lower().replace(' ', '-')} --force` to install static TTFs"
                    )
            except Exception:
                pass
        if effective_display_mode != "original_only":
            cur_tr = str(plan_data.get("translation_font") or plan_data.get("font") or "Source Han Sans CN")
            new_tr, tr_changed = _resolve_target_font(cur_tr, tr_lang)
            if tr_changed and new_tr:
                plan_data["translation_font"] = new_tr
                adjustments.append(
                    f"detected tr_lang={tr_lang} ({style_category}): switched translation_font {cur_tr} -> {new_tr}"
                )

    font_selection = {
        "orig_lang": orig_lang,
        "tr_lang": tr_lang if effective_display_mode != "original_only" else None,
        "category": style_category,
        "style_source": style_source,
        "font": plan_data.get("font"),
        "translation_font": plan_data.get("translation_font"),
        "accent_font": plan_data.get("accent_font"),
    }

    roles, role_stats = suggest_segment_roles(ir)
    if roles:
        plan_data["segment_roles"] = roles

    if title and title.strip():
        first_seg_start = min((s.start_ms for s in ir.segments if s.text.strip()), default=None)
        tc_start = 500
        tc_end = 4500
        if first_seg_start is not None and first_seg_start < tc_end:
            if first_seg_start >= 2100:
                tc_end = max(1800, first_seg_start - 300)
                adjustments.append(
                    f"clamped title_card end_ms to {tc_end}ms to avoid overlapping first cue at {first_seg_start}ms"
                )
            else:
                warnings.append(
                    f"title_card ({tc_start}-{tc_end}ms) overlaps first subtitle cue at {first_seg_start}ms; "
                    "remove title_card or adjust start_ms/end_ms before burn"
                )
        plan_data["title_card"] = {
            "start_ms": tc_start,
            "end_ms": tc_end,
            "title": title.strip(),
            "subtitle": subtitle.strip(),
        }
        adjustments.append(f"added title_card ({tc_start}-{tc_end}ms)")

    # Upgrade Latin-only primary font when orig segments or title_card contain CJK/kana characters,
    # picking the first candidate that actually covers all required glyphs when font dirs are available.
    if not preset:
        orig_all_text = "".join(orig_texts)
        if plan_data.get("title_card"):
            tc_title = str(plan_data["title_card"].get("title") or "")
            tc_sub = str(plan_data["title_card"].get("subtitle") or "")
            orig_all_text += tc_title
            # Chinese-only title_card subtitles render in translation_font (CardSub), so only include
            # kana-bearing or non-translated subtitles in the primary font coverage check.
            sub_has_han = bool(_HAN_RE.search(tc_sub))
            sub_has_kana = bool(_KANA_RE.search(tc_sub))
            if not (plan_data.get("translation_font") and sub_has_han and not sub_has_kana):
                orig_all_text += tc_sub
        has_kana = bool(_KANA_RE.search(orig_all_text))
        has_han = bool(_HAN_RE.search(orig_all_text))
        if (orig_lang == "en" and (has_kana or has_han)) or (has_kana and has_han):
            cjk_lang = "ja" if has_kana else "zh"
            alt_cjk_lang = "zh" if cjk_lang == "ja" else "ja"
            known_families_cjk = (
                installed_families if installed_families is not None else _installed_font_families(cfg, project_dir)
            )
            primary_chain = list(
                _FONT_CANDIDATES.get((cjk_lang, style_category)) or _FONT_CANDIDATES.get((cjk_lang, "sans")) or []
            )
            alt_chain = list(
                _FONT_CANDIDATES.get((alt_cjk_lang, style_category))
                or _FONT_CANDIDATES.get((alt_cjk_lang, "sans"))
                or []
            )
            base_fallbacks = (
                ["Source Han Sans CN", "Source Han Sans JP", "Noto Sans SC", "Noto Sans JP"]
                if has_han and not has_kana
                else ["Source Han Sans JP", "Source Han Sans CN", "Noto Sans JP", "Noto Sans SC"]
            )
            ordered_cands: list[str] = []
            seen_cands: set[str] = set()
            for fam in [*primary_chain, *alt_chain, *base_fallbacks]:
                low_f = fam.lower()
                if low_f not in seen_cands:
                    seen_cands.add(low_f)
                    ordered_cands.append(fam)
            installed_cands = (
                [f for f in ordered_cands if _family_installed(f, known_families_cjk)]
                if known_families_cjk
                else ordered_cands
            )
            if not installed_cands:
                installed_cands = ordered_cands
            cjk_pref: str | None = installed_cands[0] if installed_cands else None
            # Verify actual glyph coverage across mixed kana + simplified/traditional Han.
            if project_dir is not None and installed_cands:
                try:
                    from .fonts import check_fonts, font_search_dirs

                    search_dirs = font_search_dirs(cfg, project_dir)
                    best_fam = cjk_pref
                    best_missing = 10**9
                    for cand in installed_cands:
                        chk = check_fonts([cand], orig_all_text, search_dirs)
                        if chk.get("missing_fonts"):
                            continue
                        miss_cnt = len(chk.get("missing_glyphs") or [])
                        if miss_cnt == 0:
                            best_fam = cand
                            best_missing = 0
                            break
                        if miss_cnt < best_missing:
                            best_fam = cand
                            best_missing = miss_cnt
                    if best_fam is not None:
                        cjk_pref = best_fam
                except Exception:
                    pass
            prev_font = str(plan_data.get("font") or "")
            if cjk_pref and cjk_pref.lower() != prev_font.lower():
                plan_data["font"] = cjk_pref
                font_selection["font"] = cjk_pref
                font_selection["cjk_fallback_lang"] = cjk_lang
                adjustments.append(
                    f"mixed-script text contains {'kana' if has_kana else 'CJK'} characters: switched font {prev_font} -> {cjk_pref} for glyph coverage"
                )

    review_items = collect_review_items(ir)

    return {
        "recommended_preset": preset_name,
        "preset_path": str(preset_path),
        "reason": reason,
        "palette": theme["palette"],
        "font_selection": font_selection,
        "segment_roles": roles,
        "role_stats": role_stats,
        "review_items": review_items,
        "adjustments": adjustments,
        "fx_plan": plan_data,
        "warnings": warnings,
    }


def parse_box_spec(spec: str, width: int, height: int) -> tuple[int, int, int, int]:
    """Parse `x1,y1,x2,y2` as normalized (0..1) or pixel coordinates."""
    parts = [p.strip() for p in spec.split(",")]
    if len(parts) != 4:
        raise SubhueError("BAD_BOX", f"box must be x1,y1,x2,y2, got {spec!r}")
    try:
        vals = [float(p) for p in parts]
    except ValueError as exc:
        raise SubhueError("BAD_BOX", f"box coordinates must be numeric: {spec!r}") from exc
    if all(0.0 <= v <= 1.0 for v in vals):
        x1, y1, x2, y2 = (
            round(vals[0] * width),
            round(vals[1] * height),
            round(vals[2] * width),
            round(vals[3] * height),
        )
    else:
        x1, y1, x2, y2 = (round(v) for v in vals)
    x1 = max(0, min(width - 1, x1))
    y1 = max(0, min(height - 1, y1))
    x2 = max(0, min(width, x2))
    y2 = max(0, min(height, y2))
    if x2 <= x1 or y2 <= y1:
        raise SubhueError("BAD_BOX", f"box must have positive area inside frame ({width}x{height}): {spec!r}")
    return x1, y1, x2, y2


def _color_dist_sq(a: tuple[int, int, int], b: tuple[int, int, int]) -> int:
    return (a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2


def analyze_region_palette(pixels_rgb: list[tuple[int, int, int]], *, top: int = 6) -> dict[str, Any]:
    """Separate background, bright text fill, and saturated outline clusters from a region crop."""
    if not pixels_rgb:
        return {
            "sampled_pixels": 0,
            "background_colors": [],
            "fill_candidates": [],
            "outline_candidates": [],
            "suggested": {"lyric_color": None, "lyric_outline_color": None},
        }
    total_bins: Counter[tuple[int, int, int]] = Counter()
    bright_bins: Counter[tuple[int, int, int]] = Counter()
    outline_bins: Counter[tuple[int, int, int]] = Counter()
    for r, g, b in pixels_rgb:
        q = (min(255, (r // 8) * 8 + 4), min(255, (g // 8) * 8 + 4), min(255, (b // 8) * 8 + 4))
        total_bins[q] += 1
        _h, s, v = colorsys.rgb_to_hsv(r / 255.0, g / 255.0, b / 255.0)
        if min(r, g, b) >= 195 or (v >= 0.80 and s <= 0.30):
            bright_bins[q] += 1
        if s >= 0.32 and v >= 0.25:
            outline_bins[q] += 1

    def _fmt(counter: Counter[tuple[int, int, int]], limit: int) -> list[dict[str, Any]]:
        return [{"hex": f"#{r:02X}{g:02X}{b:02X}", "count": cnt} for (r, g, b), cnt in counter.most_common(limit)]

    bg_top = [rgb for rgb, _ in total_bins.most_common(2)]
    filtered_bright = Counter(
        {rgb: cnt for rgb, cnt in bright_bins.items() if all(_color_dist_sq(rgb, bg) > 28**2 for bg in bg_top[:1])}
    )
    fill_pool = filtered_bright if filtered_bright else bright_bins
    fill_list = _fmt(fill_pool, top)
    outline_list = _fmt(outline_bins, top)
    bg_list = _fmt(total_bins, top)

    return {
        "sampled_pixels": len(pixels_rgb),
        "background_colors": bg_list,
        "fill_candidates": fill_list,
        "outline_candidates": outline_list,
        "suggested": {
            "lyric_color": fill_list[0]["hex"] if fill_list else None,
            "lyric_outline_color": outline_list[0]["hex"] if outline_list else None,
        },
    }


def sample_region_colors(
    cfg: dict[str, Any],
    video_path: Path,
    at_ms: int,
    box_spec: str,
    *,
    top: int = 6,
) -> dict[str, Any]:
    """Extract a full-resolution frame at `at_ms` and cluster text fill/outline colors in `box_spec`."""
    import io

    from PIL import Image

    if not video_path.is_file():
        raise SubhueError("MEDIA_NOT_FOUND", f"video not found: {video_path}")
    ffmpeg = find_binary(cfg, "ffmpeg")
    ts_s = max(0.0, at_ms / 1000.0)
    try:
        proc = subprocess.run(
            [
                str(ffmpeg),
                "-loglevel",
                "error",
                "-copyts",
                "-ss",
                f"{ts_s:.3f}",
                "-i",
                str(video_path),
                "-frames:v",
                "1",
                "-f",
                "image2pipe",
                "-vcodec",
                "png",
                "-",
            ],
            capture_output=True,
            timeout=20.0,
        )
    except Exception as exc:
        raise SubhueError("FRAME_EXTRACT_FAILED", f"failed to extract frame at {ts_s:.3f}s: {exc}") from exc
    if proc.returncode != 0 or not proc.stdout:
        stderr_txt = proc.stderr.decode("utf-8", errors="replace").strip()
        raise SubhueError("FRAME_EXTRACT_FAILED", f"ffmpeg returned no frame at {ts_s:.3f}s: {stderr_txt}")
    img = Image.open(io.BytesIO(proc.stdout)).convert("RGB")
    width, height = img.size
    x1, y1, x2, y2 = parse_box_spec(box_spec, width, height)
    crop = img.crop((x1, y1, x2, y2))
    raw = crop.tobytes()
    pixels = [(raw[i], raw[i + 1], raw[i + 2]) for i in range(0, len(raw) - 2, 3)]
    analysis = analyze_region_palette(pixels, top=top)
    return {
        "at_ms": at_ms,
        "frame_size": [width, height],
        "box_px": [x1, y1, x2, y2],
        **analysis,
    }


def _ass_color_to_hex(raw: str) -> str | None:
    """Convert ASS &HAABBGGRR / &HBBGGRR color string to #RRGGBB."""
    s = (raw or "").strip().upper()
    m = re.fullmatch(r"&H([0-9A-F]{6,8})&?", s)
    if not m:
        return None
    hex_digits = m.group(1)
    if len(hex_digits) == 8:
        hex_digits = hex_digits[2:]
    bb, gg, rr = hex_digits[0:2], hex_digits[2:4], hex_digits[4:6]
    return f"#{rr}{gg}{bb}"


def parse_ass_style_to_fx_plan(
    ass_text: str,
    *,
    style_name: str = "Default",
    base_preset: str | None = None,
    project_dir: Path | None = None,
) -> dict[str, Any]:
    """Parse an ASS file's [Script Info] + [V4+ Styles] into a normalized 1080p FxPlan draft."""
    play_res_x: int | None = None
    play_res_y: int | None = None
    section = ""
    fmt_fields: list[str] = []
    styles: dict[str, dict[str, str]] = {}
    warnings: list[str] = []

    for raw_line in ass_text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith(";"):
            continue
        if line.startswith("[") and line.endswith("]"):
            section = line[1:-1].strip().lower()
            continue
        if section == "script info":
            k, sep, v = line.partition(":")
            if not sep:
                continue
            kl = k.strip().lower()
            if kl == "playresx":
                try:
                    play_res_x = int(float(v.strip()))
                except ValueError:
                    pass
            elif kl == "playresy":
                try:
                    play_res_y = int(float(v.strip()))
                except ValueError:
                    pass
        elif section in {"v4+ styles", "v4 styles"}:
            if line.lower().startswith("format:"):
                fmt_fields = [f.strip().lower() for f in line.split(":", 1)[1].split(",")]
            elif line.lower().startswith("style:") and fmt_fields:
                vals = [v.strip() for v in line.split(":", 1)[1].split(",")]
                if len(vals) >= len(fmt_fields):
                    row = dict(zip(fmt_fields, vals))
                    name = row.get("name", "")
                    if name:
                        styles[name] = row

    if not styles:
        raise SubhueError("ASS_STYLE_NOT_FOUND", "no [V4+ Styles] entries found in ASS file")

    matched_name = next((n for n in styles if n.lower() == style_name.lower()), None)
    if matched_name is None:
        if style_name == "Default":
            matched_name = next(iter(styles))
            warnings.append(f"style 'Default' not found; fell back to '{matched_name}'")
        else:
            raise SubhueError(
                "ASS_STYLE_NOT_FOUND",
                f"style {style_name!r} not found (available: {', '.join(styles)})",
            )
    st = styles[matched_name]

    if play_res_y is None or play_res_y <= 0:
        play_res_y = 288
        warnings.append("PlayResY missing in [Script Info]; assumed libass default 288")
    if play_res_x is None or play_res_x <= 0:
        play_res_x = round(play_res_y * 16 / 9)

    scale = 1080.0 / float(play_res_y)
    font_name = st.get("fontname") or "Source Han Sans CN"
    try:
        raw_fs = float(st.get("fontsize") or 40)
    except ValueError:
        raw_fs = 40.0
    try:
        raw_spacing = float(st.get("spacing") or 0.0)
    except ValueError:
        raw_spacing = 0.0
    try:
        raw_outline = float(st.get("outline") or 2.0)
    except ValueError:
        raw_outline = 2.0
    try:
        raw_shadow = float(st.get("shadow") or 0.0)
    except ValueError:
        raw_shadow = 0.0
    try:
        raw_ml = float(st.get("marginl") or 15)
        raw_mr = float(st.get("marginr") or 15)
        raw_mv = float(st.get("marginv") or 15)
    except ValueError:
        raw_ml = raw_mr = raw_mv = 15.0
    bold_flag = str(st.get("bold") or "0").strip() in {"-1", "1", "true", "True"}
    primary_hex = _ass_color_to_hex(st.get("primarycolour", "")) or "#FFFFFF"
    outline_hex = _ass_color_to_hex(st.get("outlinecolour", "")) or "#0D0F14"

    tr_size = max(12, min(200, round(raw_fs * scale)))
    orig_size = max(12, min(200, round(tr_size * 0.67)))
    spacing_1080 = round(max(0.0, raw_spacing * scale), 2)
    outline_1080 = round(max(0.0, raw_outline * scale), 2)
    shadow_1080 = round(max(0.0, raw_shadow * scale), 2)
    margin_v_1080 = max(0, round(raw_mv * scale))
    margin_l_1080 = max(0, round(raw_ml * scale))
    margin_r_1080 = max(0, round(raw_mr * scale))

    plan_data: dict[str, Any]
    if base_preset:
        loaded_plan, _ = load_style_preset(base_preset, project_dir=project_dir)
        plan_data = dict(loaded_plan)
    else:
        plan_data = {
            "version": "1.0.0",
            "display_mode": "bilingual",
            "bilingual_order": "tr_top",
            "strip_trailing_punct": True,
            "replace_inner_cjk_punct": True,
            "render_mode": "char",
            "clip_steps": 20,
            "translation_language": "zh-CN",
            "layers": {"fx": 0, "tr": 1, "orig": 2, "harmony": 3},
            "collision_avoidance": True,
            "glow_fx": False,
            "text_blur": 0.0,
            "fade_in_ms": 0,
            "fade_out_ms": 0,
            "suppress_continuous_fade": True,
            "continuous_gap_ms": 80,
            "karaoke": False,
        }

    top_track_scale = 1.0
    up_key = next((n for n in styles if n.lower() in {f"{matched_name.lower()}_up", "default_up", "top"}), None)
    if up_key and up_key != matched_name and raw_fs > 0:
        try:
            up_fs = float(styles[up_key].get("fontsize") or raw_fs)
            ratio = round(up_fs / raw_fs, 2)
            if 0.5 <= ratio <= 1.2 and ratio != 1.0:
                top_track_scale = ratio
        except ValueError:
            pass

    plan_data.update(
        {
            "font": font_name,
            "translation_font": font_name,
            "bold": bold_flag,
            "translation_bold": bold_flag,
            "safe_zones": {
                "top": margin_v_1080,
                "bottom": margin_v_1080,
                "left": margin_l_1080,
                "right": margin_r_1080,
            },
            "orig_style": {
                "alignment": 2,
                "margin_v": 0,
                "margin_h": max(margin_l_1080, margin_r_1080),
                "font_size": orig_size,
                "spacing": round(max(0.0, spacing_1080 * 0.8), 2),
                "outline_mode": "outline",
                "outline_color": outline_hex,
                "outline_width": round(max(0.0, outline_1080 * 0.9), 2),
                "shadow": shadow_1080,
                "max_lines": 2,
                "top_margin_v": margin_v_1080,
            },
            "translation_style": {
                "color_mode": "solid",
                "fallback_color": primary_hex,
                "font_size": tr_size,
                "spacing": spacing_1080,
                "outline_color": outline_hex,
                "outline_width": outline_1080,
                "shadow": shadow_1080,
                "margin_v": 0,
                "gap": 8,
            },
            "top_track_scale": top_track_scale,
        }
    )
    FxPlan.model_validate(plan_data)
    return {
        "fx_plan": plan_data,
        "meta": {
            "source_style": matched_name,
            "available_styles": list(styles.keys()),
            "source_play_res": [play_res_x, play_res_y],
            "scale_to_1080p": round(scale, 4),
            "top_track_scale": top_track_scale,
            "warnings": warnings,
        },
    }
