"""External ASS font resolution and libass fontselect fallback verification."""

from __future__ import annotations

import os
import re
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from ..media.burner import stage_subtitle_files
from ..media.ffmpeg import find_binary
from ..schema.response import SubhueError
from .ass_parse import parse_ass_document
from .fonts import build_font_index, find_font, font_search_dirs, is_variable_font_entry, resolve_font_files

_FONTSELECT_RE = re.compile(r"fontselect:\s*\(([^,]+),\s*(\d+),\s*(\d+)\)\s*->\s*([^,\r\n]+),\s*(-?\d+),\s*([^\r\n]+)")
_FALLBACK_GENERIC_FONTS = frozenset(
    {
        "arial",
        "arialmt",
        "arial-boldmt",
        "arial-italicmt",
        "arial-bolditalicmt",
        "helvetica",
        "dejavusans",
        "dejavu sans",
        "liberation sans",
        "liberationsans",
        "microsoft yahei",
        "segoe ui",
        "times new roman",
        "timesnewromanpsmt",
    }
)


def _norm_font_token(value: str) -> str:
    return re.sub(r"[^a-z0-9\u3040-\u9fff]+", "", (value or "").strip().lower())


def is_font_fallback(requested: str, selected_font: str, selected_postscript: str = "") -> bool:
    """Return True when libass selected a different/fallback font than requested."""
    req_norm = _norm_font_token(requested)
    if not req_norm:
        return False
    sel_name = Path(selected_font).stem if ("/" in selected_font or "\\" in selected_font) else selected_font
    sel_norm = _norm_font_token(sel_name)
    ps_norm = _norm_font_token(selected_postscript)
    # Match when normalized names share a strong prefix/containment relation.
    for cand in (sel_norm, ps_norm):
        if not cand:
            continue
        if req_norm == cand or req_norm in cand or cand in req_norm:
            return False
    # Check common style-stripped stem (e.g. 'NotoSansCJKsc-Regular' vs 'Noto Sans CJK SC').
    req_stem = re.sub(r"(regular|bold|italic|medium|light|heavy|black|semibold|demibold|extrabold)$", "", req_norm)
    for cand in (sel_norm, ps_norm):
        cand_stem = re.sub(r"(regular|bold|italic|medium|light|heavy|black|semibold|demibold|extrabold|mt)$", "", cand)
        if req_stem and cand_stem and (req_stem == cand_stem or req_stem in cand_stem or cand_stem in req_stem):
            return False
    if (selected_postscript.strip().lower() in _FALLBACK_GENERIC_FONTS) or (
        sel_name.strip().lower() in _FALLBACK_GENERIC_FONTS
    ):
        return True
    return True


def _suggest_legacy_names(entry: dict[str, Any] | None, *, requested: str, bold: bool) -> dict[str, Any] | None:
    if entry is None:
        return None
    if is_variable_font_entry(entry):
        font_name = Path(str(entry.get("path") or "")).name
        cmd_hint = None
        font_id = None
        try:
            from ..core.font_manager import find_catalog_suggestions_for_family

            sugs = find_catalog_suggestions_for_family(requested)
            if sugs and sugs[0].get("id"):
                font_id = str(sugs[0]["id"])
                cmd_hint = f"subhue fonts pull {font_id} --force"
        except Exception:
            pass
        return {
            "suggested_action": "pull_static",
            "font_id": font_id,
            "variable_file": font_name,
            "command": cmd_hint,
            "reason": (
                f"variable font {font_name!r} may fail libass/DirectWrite matching and fall back to Arial"
                + (f"; run `{cmd_hint}` to install static TTFs" if cmd_hint else "; install static Regular/Bold TTFs")
            ),
        }
    legacy_list: list[str] = list(entry.get("legacy_families") or [])
    typo_list: list[str] = list(entry.get("typographic_families") or [])
    styles_list: list[str] = list(entry.get("styles") or [])
    req_low = requested.strip().lower()
    if any(lf.lower() != req_low for lf in legacy_list):
        preferred = legacy_list[0]
        return {
            "suggested_fontname": preferred,
            "suggested_bold": 0 if bold else None,
            "reason": (
                f"Windows DirectWrite/libass often matches legacy family {preferred!r} (nameID 1) "
                f"instead of typographic family {typo_list[0] if typo_list else requested!r} (nameID 16)"
                + ("; set Bold=0 to avoid fake-bold mismatch" if bold else "")
            ),
            "styles_available": styles_list,
        }
    return None


def probe_libass_fontselect(
    cfg: dict[str, Any],
    requests: list[tuple[str, bool, bool]],
    *,
    font_files: list[Path] | None = None,
    timeout: float = 30.0,
) -> dict[str, Any]:
    """Run a tiny lavfi FFmpeg pass with -v verbose to capture real libass fontselect resolutions."""
    if not requests:
        return {"available": True, "matches": [], "error": None}
    try:
        ffmpeg_bin = str(find_binary(cfg, "ffmpeg"))
    except SubhueError:
        return {"available": False, "matches": [], "error": "ffmpeg not found"}

    lines = [
        "[Script Info]",
        "ScriptType: v4.00+",
        "PlayResX: 320",
        "PlayResY: 180",
        "",
        "[V4+ Styles]",
        (
            "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, "
            "Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, "
            "Alignment, MarginL, MarginR, MarginV, Encoding"
        ),
    ]
    for idx, (fam, bold, italic) in enumerate(requests):
        b_val = -1 if bold else 0
        i_val = -1 if italic else 0
        safe_fam = fam.replace(",", " ").strip()
        lines.append(
            f"Style: P{idx},{safe_fam},24,&H00FFFFFF,&H000000FF,&H00000000,&H00000000,"
            f"{b_val},{i_val},0,0,100,100,0,0,1,1,0,2,5,5,5,1"
        )
    lines.extend(["", "[Events]", "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text"])
    for idx in range(len(requests)):
        lines.append(f"Dialogue: 0,0:00:00.00,0:00:00.20,P{idx},,0,0,0,,Aあ中")
    probe_ass = "\n".join(lines) + "\n"

    with tempfile.TemporaryDirectory(prefix="subhue_fontprobe_") as tmp:
        stage = stage_subtitle_files(Path(tmp), probe_ass, font_files or [])
        args = [
            ffmpeg_bin,
            "-hide_banner",
            "-v",
            "verbose",
            "-f",
            "lavfi",
            "-i",
            "color=c=black:s=64x64:d=0.1:r=10",
            "-vf",
            "ass=sub.ass:fontsdir=fonts",
            "-frames:v",
            "1",
            "-f",
            "null",
            "-",
        ]
        creationflags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
        try:
            proc = subprocess.run(
                args,
                cwd=str(stage["stage_dir"]),
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout,
                creationflags=creationflags,
            )
        except Exception as exc:
            return {"available": False, "matches": [], "error": f"{type(exc).__name__}: {exc}"}

    matches: list[dict[str, Any]] = []
    for m in _FONTSELECT_RE.finditer(proc.stderr or ""):
        req_fam = m.group(1).strip()
        weight = int(m.group(2))
        italic = int(m.group(3))
        sel_target = m.group(4).strip()
        sel_index = int(m.group(5))
        sel_ps = m.group(6).strip()
        fallback = is_font_fallback(req_fam, sel_target, sel_ps)
        matches.append(
            {
                "requested": req_fam,
                "weight": weight,
                "italic": bool(italic),
                "selected_font": sel_target,
                "selected_index": sel_index,
                "selected_postscript": sel_ps,
                "is_fallback": fallback,
            }
        )
    return {
        "available": True,
        "matches": matches,
        "error": None if matches else (proc.stderr or "").strip()[-400:] or None,
    }


def parse_fontselect_stderr(stderr_text: str) -> list[dict[str, Any]]:
    """Extract fontselect fallback diagnostics from FFmpeg verbose stderr output."""
    out: list[dict[str, Any]] = []
    seen: set[tuple[str, int, str]] = set()
    for m in _FONTSELECT_RE.finditer(stderr_text or ""):
        req_fam = m.group(1).strip()
        weight = int(m.group(2))
        italic = int(m.group(3))
        sel_target = m.group(4).strip()
        sel_index = int(m.group(5))
        sel_ps = m.group(6).strip()
        key = (req_fam.lower(), weight, sel_ps.lower())
        if key in seen:
            continue
        seen.add(key)
        out.append(
            {
                "requested": req_fam,
                "weight": weight,
                "italic": bool(italic),
                "selected_font": sel_target,
                "selected_index": sel_index,
                "selected_postscript": sel_ps,
                "is_fallback": is_font_fallback(req_fam, sel_target, sel_ps),
            }
        )
    return out


def check_ass_fonts(
    ass_source: str | Path,
    cfg: dict[str, Any],
    project_dir: Path,
    *,
    extra_font_dirs: list[Path] | None = None,
    use_libass: bool = True,
) -> dict[str, Any]:
    """Check every style and inline \\fn font in an ASS file using fontTools + libass fontselect."""
    if isinstance(ass_source, Path) or (
        isinstance(ass_source, str) and "\n" not in ass_source and Path(ass_source).is_file()
    ):
        ass_path = Path(ass_source).expanduser()
        if not ass_path.is_file():
            raise SubhueError("SUBTITLE_NOT_FOUND", f"ASS file not found: {ass_path}")
        ass_text = ass_path.read_text(encoding="utf-8-sig", errors="replace")
        source_label = str(ass_path)
    else:
        ass_text = str(ass_source)
        source_label = "<memory>"

    parsed = parse_ass_document(ass_text)
    used_styles = {ev["style"] for ev in parsed["events"] if not ev.get("is_comment") and not ev.get("malformed")}
    dirs = font_search_dirs(cfg, project_dir)
    for d in extra_font_dirs or []:
        if d.is_dir() and d not in dirs:
            dirs.insert(0, d)
    index = build_font_index(dirs)

    requests: list[tuple[str, bool, bool]] = []
    seen_req: set[tuple[str, bool, bool]] = set()
    rows: list[dict[str, Any]] = []
    referenced_families: list[str] = []

    for style_name, st in parsed["styles"].items():
        fam = st["fontname"]
        if not fam:
            continue
        if fam not in referenced_families:
            referenced_families.append(fam)
        req_key = (fam, bool(st["bold"]), bool(st["italic"]))
        if req_key not in seen_req:
            seen_req.add(req_key)
            requests.append(req_key)
        entry = find_font(fam, dirs, index=index)
        rows.append(
            {
                "kind": "style",
                "style": style_name,
                "used": style_name in used_styles,
                "requested_font": fam,
                "bold": bool(st["bold"]),
                "italic": bool(st["italic"]),
                "index_match": entry["path"] if entry else None,
                "index_families": entry.get("families") if entry else [],
                "index_legacy_families": entry.get("legacy_families") if entry else [],
                "suggestion": _suggest_legacy_names(entry, requested=fam, bold=bool(st["bold"])),
            }
        )

    for inf in parsed["inline_fonts"]:
        fam = inf["fontname"]
        if fam not in referenced_families:
            referenced_families.append(fam)
        req_key = (fam, bool(inf["bold"]), False)
        if req_key not in seen_req:
            seen_req.add(req_key)
            requests.append(req_key)
        entry = find_font(fam, dirs, index=index)
        rows.append(
            {
                "kind": "inline_fn",
                "style": None,
                "used": True,
                "requested_font": fam,
                "bold": bool(inf["bold"]),
                "italic": False,
                "index_match": entry["path"] if entry else None,
                "index_families": entry.get("families") if entry else [],
                "index_legacy_families": entry.get("legacy_families") if entry else [],
                "suggestion": _suggest_legacy_names(entry, requested=fam, bold=bool(inf["bold"])),
            }
        )

    font_files = resolve_font_files(referenced_families, dirs)
    libass_probe: dict[str, Any] = {"available": False, "matches": [], "error": "skipped"}
    if use_libass and requests:
        libass_probe = probe_libass_fontselect(cfg, requests, font_files=font_files)

    by_req: dict[tuple[str, bool], list[dict[str, Any]]] = {}
    for m in libass_probe.get("matches") or []:
        key = (m["requested"].strip().lower(), int(m["weight"]) >= 600)
        by_req.setdefault(key, []).append(m)

    fallbacks: list[dict[str, Any]] = []
    missing: list[str] = []
    warnings: list[str] = []
    for row in rows:
        fam_low = row["requested_font"].strip().lower()
        candidates = by_req.get((fam_low, row["bold"])) or by_req.get((fam_low, not row["bold"])) or []
        if candidates:
            chosen = candidates[0]
            row["libass_selected"] = chosen["selected_font"]
            row["libass_postscript"] = chosen["selected_postscript"]
            row["is_fallback"] = bool(chosen["is_fallback"])
            if not chosen["is_fallback"]:
                # Matched cleanly — suppress noisy legacy/bold suggestions.
                row["suggestion"] = None
            if chosen["is_fallback"]:
                fb_info = {
                    "style": row["style"],
                    "requested": row["requested_font"],
                    "bold": row["bold"],
                    "selected": chosen["selected_postscript"] or chosen["selected_font"],
                    "selected_font": chosen["selected_font"],
                    "suggestion": row.get("suggestion"),
                }
                fallbacks.append(fb_info)
                hint = ""
                s = row.get("suggestion")
                if isinstance(s, dict):
                    if s.get("suggested_fontname"):
                        hint = f" (try legacy family {s['suggested_fontname']!r}" + (
                            " with Bold=0)" if s.get("suggested_bold") == 0 else ")"
                        )
                    elif s.get("command"):
                        hint = f" (variable font {s.get('variable_file')!r}; run `{s['command']}`)"
                    elif s.get("variable_file"):
                        hint = f" (variable font {s.get('variable_file')!r}; install static TTFs)"
                warnings.append(
                    f"font fallback: {row['requested_font']!r} (bold={int(row['bold'])}) -> "
                    f"{chosen['selected_postscript'] or chosen['selected_font']!r}{hint}"
                )
        else:
            row["libass_selected"] = None
            row["libass_postscript"] = None
            row["is_fallback"] = row["index_match"] is None
            if row["index_match"] is not None:
                # Avoid emitting redundant suggestions when requested name already matches legacy name.
                sug = row.get("suggestion")
                if (
                    isinstance(sug, dict)
                    and sug.get("suggested_fontname")
                    and sug["suggested_fontname"].strip().lower() == row["requested_font"].strip().lower()
                    and sug.get("suggested_bold") != 0
                ):
                    row["suggestion"] = None
            if row["index_match"] is None:
                if row["requested_font"] not in missing:
                    missing.append(row["requested_font"])
                warnings.append(f"font not found in search dirs: {row['requested_font']!r}")

    return {
        "ok": not fallbacks and not missing,
        "file": source_label,
        "libass_probed": bool(libass_probe.get("available") and libass_probe.get("matches")),
        "libass_error": libass_probe.get("error"),
        "checked": rows,
        "fallbacks": fallbacks,
        "missing_fonts": missing,
        "font_files": [str(p) for p in font_files],
        "warnings": warnings,
    }


def summarize_font_check_brief(result: dict[str, Any]) -> dict[str, Any]:
    """Deduplicate per-style font check entries into a compact summary."""
    seen: set[tuple[str, bool, bool, str | None, bool]] = set()
    fonts_summary: list[dict[str, Any]] = []
    for row in result.get("checked") or []:
        req = str(row.get("requested_font") or "")
        bold = bool(row.get("bold"))
        italic = bool(row.get("italic"))
        sel = row.get("libass_postscript") or row.get("libass_selected") or row.get("index_match")
        fb = bool(row.get("is_fallback"))
        key = (req, bold, italic, str(sel) if sel else None, fb)
        if key in seen:
            continue
        seen.add(key)
        item: dict[str, Any] = {
            "requested": req,
            "bold": bold,
            "selected": sel,
            "is_fallback": fb,
        }
        if row.get("suggestion"):
            item["suggestion"] = row["suggestion"]
        fonts_summary.append(item)
    return {
        "ok": bool(result.get("ok")),
        "brief": True,
        "file": result.get("file"),
        "libass_probed": bool(result.get("libass_probed")),
        "styles_checked": len(result.get("checked") or []),
        "unique_fonts": fonts_summary,
        "fallbacks": result.get("fallbacks") or [],
        "missing_fonts": result.get("missing_fonts") or [],
        "warnings": result.get("warnings") or [],
    }
