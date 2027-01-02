from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from fontTools import subset as ft_subset
from fontTools.ttLib import TTCollection, TTFont
from PIL import ImageFont

from ..core.config import expand_path
from ..core.workspace import read_json, write_json_atomic


def font_search_dirs(cfg: dict[str, Any], project_dir: Path) -> list[Path]:
    dirs: list[Path] = []

    def add(path: Path) -> None:
        if path.is_dir() and path not in dirs:
            dirs.append(path)

    fonts_cfg = cfg.get("defaults", {}).get("fonts_dir") or "./fonts"
    configured = Path(fonts_cfg)
    if not configured.is_absolute():
        configured = project_dir / configured
    add(configured)
    add(project_dir / "fonts")
    managed_raw = str(
        (cfg.get("fonts") or {}).get("dir") or os.environ.get("SUBHUE_FONTS_DIR") or "~/.local/share/subhue/fonts"
    )
    add(expand_path(managed_raw))
    if os.name == "nt":
        windir = os.environ.get("WINDIR", r"C:\Windows")
        add(Path(windir) / "Fonts")
        local = os.environ.get("LOCALAPPDATA")
        if local:
            add(Path(local) / "Microsoft" / "Windows" / "Fonts")
    elif os.uname().sysname == "Darwin":
        add(Path("/System/Library/Fonts"))
        add(Path("/Library/Fonts"))
        add(Path.home() / "Library" / "Fonts")
    else:
        add(Path("/usr/share/fonts"))
        add(Path("/usr/local/share/fonts"))
        add(Path.home() / ".local" / "share" / "fonts")
    return dirs


def _read_font_names(path: Path) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    suffix = path.suffix.lower()
    try:
        if suffix in {".ttc", ".otc"}:
            collection = TTCollection(str(path), lazy=True)
            for idx, font in enumerate(collection.fonts):
                entries.append(_font_meta(font, path, idx))
            collection.close()
        else:
            font = TTFont(str(path), lazy=True, fontNumber=0)
            entries.append(_font_meta(font, path, 0))
            font.close()
    except Exception:
        return []
    return entries


def is_variable_font_path(path: str | Path) -> bool:
    """Return True when a font path points to a variable font (e.g. Nunito[wght].ttf)."""
    name = Path(path).name.lower()
    if any(tok in name for tok in ("[wght]", "[wdth]", "[opsz]", "[slnt]", "[ital]", "-vf.", "_vf.")):
        return True
    return "[" in name and "]" in name and "wght" in name


def is_variable_font_entry(entry: dict[str, Any]) -> bool:
    if entry.get("is_variable") is True:
        return True
    return is_variable_font_path(str(entry.get("path") or ""))


def _font_meta(font: TTFont, path: Path, font_number: int) -> dict[str, Any]:
    name_table = font.get("name", None)
    families: set[str] = set()
    legacy_families: set[str] = set()
    typographic_families: set[str] = set()
    full_names: set[str] = set()
    postscript_names: set[str] = set()
    styles: set[str] = set()
    is_var = is_variable_font_path(path) or ("fvar" in font)
    if name_table is not None:
        for rec in getattr(name_table, "names", ()):
            try:
                val = rec.toUnicode().strip()
            except Exception:
                continue
            if not val:
                continue
            if rec.nameID == 1:
                families.add(val)
                legacy_families.add(val)
            elif rec.nameID == 16:
                families.add(val)
                typographic_families.add(val)
            elif rec.nameID == 4:
                full_names.add(val)
            elif rec.nameID == 6:
                postscript_names.add(val)
            elif rec.nameID in {2, 17}:
                styles.add(val)
    return {
        "path": str(path),
        "font_number": font_number,
        "families": sorted(f for f in families if f),
        "legacy_families": sorted(f for f in legacy_families if f),
        "typographic_families": sorted(f for f in typographic_families if f),
        "full_names": sorted(f for f in full_names if f),
        "postscript_names": sorted(f for f in postscript_names if f),
        "styles": sorted(s for s in styles if s),
        "is_variable": is_var,
    }


def _index_cache_path() -> Path:
    return expand_path("~/.cache/subhue/font_index.json")


def build_font_index(dirs: list[Path], *, use_cache: bool = True) -> list[dict[str, Any]]:
    cache_path = _index_cache_path()
    cache: dict[str, Any] = {}
    if use_cache and cache_path.is_file():
        try:
            cache = read_json(cache_path)
        except Exception:
            cache = {}
    result: list[dict[str, Any]] = []
    changed = False
    seen: set[str] = set()
    for directory in dirs:
        if not directory.is_dir():
            continue
        for path in sorted(directory.rglob("*")):
            if path.suffix.lower() not in {".ttf", ".otf", ".ttc", ".otc"}:
                continue
            key = str(path)
            if key in seen:
                continue
            seen.add(key)
            try:
                stat = path.stat()
            except OSError:
                continue
            sig = f"{stat.st_mtime_ns}:{stat.st_size}"
            cached = cache.get(key)
            if use_cache and cached and cached.get("sig") == sig:
                result.extend(cached.get("entries", []))
                continue
            entries = _read_font_names(path)
            cache[key] = {"sig": sig, "entries": entries}
            changed = True
            result.extend(entries)
    if use_cache and changed:
        try:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            write_json_atomic(cache_path, cache)
        except Exception:
            pass
    return result


def _default_style_rank(entry: dict[str, Any]) -> int:
    styles_l = [s.lower() for s in (entry.get("styles") or [])]
    is_italic = any("italic" in s or "oblique" in s for s in styles_l)
    is_heavy = any(
        k in s for s in styles_l for k in ("bold", "black", "heavy", "semibold", "demibold", "extrabold", "medium")
    )
    is_light = any(k in s for s in styles_l for k in ("light", "thin", "hairline", "extralight"))
    is_regular = any(s in {"regular", "normal", "book"} for s in styles_l) and not is_heavy and not is_light
    if is_regular and not is_italic:
        return 0
    if not is_heavy and not is_light and not is_italic:
        return 1
    if not is_italic and any("medium" in s for s in styles_l):
        return 2
    if not is_italic:
        return 3
    return 4


def _dir_priority(path_str: str, dirs: list[Path]) -> int:
    path = Path(path_str)
    for idx, d in enumerate(dirs):
        try:
            if path.is_relative_to(d):
                return idx
        except ValueError:
            continue
    return len(dirs)


def find_font(
    family: str,
    dirs: list[Path],
    *,
    style: str | None = None,
    index: list[dict[str, Any]] | None = None,
) -> dict[str, Any] | None:
    entries = index if index is not None else build_font_index(dirs)
    wanted = family.strip().lower()
    matches = []
    for entry in entries:
        for fam in entry["families"]:
            if fam.lower() == wanted:
                matches.append(entry)
                break
    if not matches:
        for entry in entries:
            alt_names = [*(entry.get("full_names") or ()), *(entry.get("postscript_names") or ())]
            if any(name.lower() == wanted for name in alt_names):
                matches.append(entry)
    if not matches:
        for entry in entries:
            for fam in entry["families"]:
                if wanted in fam.lower() or fam.lower() in wanted:
                    matches.append(entry)
                    break
    if not matches:
        return None
    if style:
        for entry in matches:
            if any(style.lower() in s.lower() for s in entry["styles"]):
                return entry
    return min(
        matches,
        key=lambda e: (_dir_priority(e["path"], dirs), 1 if is_variable_font_entry(e) else 0, _default_style_rank(e)),
    )


def load_font(path: str | Path, font_number: int = 0) -> TTFont:
    return TTFont(str(path), fontNumber=font_number)


def font_cmap(path: str | Path, font_number: int = 0) -> set[int]:
    font = load_font(path, font_number)
    try:
        cmap = font.getBestCmap() or {}
        return set(cmap.keys())
    finally:
        font.close()


def missing_glyphs_for_text(path: str | Path, font_number: int, text: str) -> list[str]:
    cmap = font_cmap(path, font_number)
    missing: list[str] = []
    seen: set[str] = set()
    for ch in text:
        if ch.isspace() or ch in seen:
            continue
        seen.add(ch)
        if ord(ch) not in cmap:
            missing.append(ch)
    return missing


def measure_text(
    font_path: str | Path,
    font_number: int,
    text: str,
    font_size: int,
) -> dict[str, float]:
    try:
        font = ImageFont.truetype(str(font_path), font_size, index=font_number)
        bbox = font.getbbox(text)
        width = bbox[2] - bbox[0]
        height = bbox[3] - bbox[1]
        return {"width": float(width), "height": float(height), "top": float(bbox[1])}
    except Exception:
        return {"width": float(len(text) * font_size * 0.6), "height": float(font_size * 1.2), "top": 0.0}


def check_fonts(
    required_families: list[str],
    required_text: str,
    dirs: list[Path],
) -> dict[str, Any]:
    index = build_font_index(dirs)
    resolved: dict[str, Any] = {}
    missing_fonts: list[str] = []
    missing_glyphs: list[str] = []
    for family in required_families:
        entry = find_font(family, dirs, index=index)
        if entry is None:
            missing_fonts.append(family)
            continue
        resolved[family] = {"path": entry["path"], "font_number": entry["font_number"]}
        missing = missing_glyphs_for_text(entry["path"], entry["font_number"], required_text)
        for ch in missing:
            if ch not in missing_glyphs:
                missing_glyphs.append(ch)
    return {
        "ok": not missing_fonts and not missing_glyphs,
        "resolved": resolved,
        "missing_fonts": missing_fonts,
        "missing_glyphs": missing_glyphs,
    }


def resolve_font_files(families: list[str], dirs: list[Path]) -> list[Path]:
    index = build_font_index(dirs)
    files: list[Path] = []
    for family in families:
        entry = find_font(family, dirs, index=index)
        if entry and Path(entry["path"]) not in files:
            files.append(Path(entry["path"]))
    return files


def subset_font(
    font_path: str | Path,
    text: str,
    out_path: str | Path,
    *,
    font_number: int = 0,
    family_hint: str | None = None,
) -> Path:
    src = Path(font_path)
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    suffix = src.suffix.lower()
    font = None
    collection = None
    try:
        if suffix in {".ttc", ".otc"}:
            if family_hint:
                collection = TTCollection(str(src), lazy=False)
                chosen_index = font_number
                for idx, candidate in enumerate(collection.fonts):
                    name_table = candidate["name"]
                    fams: list[str] = []
                    for rec in name_table.names:
                        if rec.nameID in {1, 16}:
                            try:
                                fams.append(rec.toUnicode().strip())
                            except Exception:
                                continue
                    if any(family_hint.lower() == f.lower() for f in fams):
                        chosen_index = idx
                        break
                font = collection.fonts[chosen_index]
            else:
                font = load_font(src, font_number)
        else:
            font = load_font(src, 0)
        options = ft_subset.Options()
        options.name_IDs = ["*"]  # ty: ignore[invalid-assignment]
        options.name_languages = ["*"]  # ty: ignore[invalid-assignment]
        options.layout_features = ["*"]
        options.notdef_outline = True
        options.recommended_glyphs = True
        options.drop_tables = []
        subsetter = ft_subset.Subsetter(options=options)
        unicodes = sorted({ord(ch) for ch in text if not ch.isspace()})
        subsetter.populate(unicodes=unicodes)
        subsetter.subset(font)
        is_cff = "CFF " in font or "CFF2" in font
        out_suffix = ".otf" if (suffix == ".otf" or is_cff) else ".ttf"
        target = out.with_suffix(out_suffix)
        font.save(str(target))
        return target
    finally:
        if collection is not None:
            for item in collection.fonts:
                try:
                    item.close()
                except Exception:
                    pass
        elif font is not None:
            try:
                font.close()
            except Exception:
                pass
