"""External ASS font fallback verification, structural linting, previewing, and rendering."""

from __future__ import annotations

import os
import re
import subprocess
import tempfile
import uuid
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw

from ..media.burner import _ass_time_to_ms, burn, estimate_burn_output, retime_ass, stage_subtitle_files
from ..media.ffmpeg import check_capabilities, find_binary, probe_media, run_binary
from ..schema.ir import Segment
from ..schema.response import SubhueError
from .fonts import build_font_index, find_font, font_search_dirs, is_variable_font_entry, resolve_font_files

_INLINE_FN_RE = re.compile(r"\\fn([^\\}]+)")
_INLINE_BOLD_RE = re.compile(r"\\b(\d+)")
_OVERRIDE_BLOCK_RE = re.compile(r"\{[^}]*\}")
_FSC_RE = re.compile(r"\\fsc[xy](-?\d+(?:\.\d+)?)")
_BLUR_RE = re.compile(r"\\blur(\d+(?:\.\d+)?)")
_FLOAT_BLOAT_RE = re.compile(r"\d+\.\d{6,}")
_DRAW_RECT_RE = re.compile(r"m\s+0\s+0\s+l\s+(\d+)\s+0\s+\1\s+(\d+)\s+0\s+\2", re.IGNORECASE)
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


def _check_brace_balance(text: str) -> tuple[bool, int]:
    depth = 0
    for ch in text:
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth < 0:
                return False, depth
    return depth == 0, depth


def parse_ass_document(ass_text: str) -> dict[str, Any]:
    """Parse [Script Info], [V4+ Styles], and [Events] from an ASS/SSA document."""
    play_res_x = 1920
    play_res_y = 1080
    styles: dict[str, dict[str, Any]] = {}
    style_fields: list[str] = []
    event_fields: list[str] = []
    events: list[dict[str, Any]] = []
    section = ""
    inline_fonts: list[dict[str, Any]] = []
    seen_inline: set[tuple[str, int]] = set()

    for line_no, raw_line in enumerate(ass_text.splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith("[") and line.endswith("]"):
            section = line[1:-1].strip().lower()
            continue
        if section == "script info":
            if line.lower().startswith("playresx:"):
                try:
                    play_res_x = int(line.split(":", 1)[1].strip())
                except ValueError:
                    pass
            elif line.lower().startswith("playresy:"):
                try:
                    play_res_y = int(line.split(":", 1)[1].strip())
                except ValueError:
                    pass
            continue
        if section in {"v4+ styles", "v4 styles"}:
            if line.lower().startswith("format:"):
                style_fields = [f.strip().lower() for f in line.split(":", 1)[1].split(",")]
            elif line.lower().startswith("style:"):
                raw_vals = line.split(":", 1)[1].split(",")
                if style_fields and len(raw_vals) >= len(style_fields):
                    row = {style_fields[i]: raw_vals[i].strip() for i in range(len(style_fields))}
                    name = row.get("name") or ""
                    if name:
                        try:
                            bold_raw = int(row.get("bold") or 0)
                        except ValueError:
                            bold_raw = 0
                        try:
                            italic_raw = int(row.get("italic") or 0)
                        except ValueError:
                            italic_raw = 0
                        try:
                            fontsize = float(row.get("fontsize") or 48.0)
                        except ValueError:
                            fontsize = 48.0
                        try:
                            margin_l = int(float(row.get("marginl") or 0))
                            margin_r = int(float(row.get("marginr") or 0))
                            margin_v = int(float(row.get("marginv") or 0))
                        except ValueError:
                            margin_l = margin_r = margin_v = 0
                        styles[name] = {
                            "name": name,
                            "fontname": row.get("fontname") or "",
                            "fontsize": fontsize,
                            "bold": bold_raw != 0,
                            "bold_raw": bold_raw,
                            "italic": italic_raw != 0,
                            "margin_l": margin_l,
                            "margin_r": margin_r,
                            "margin_v": margin_v,
                            "raw_line": raw_line,
                            "line_no": line_no,
                        }
            continue
        if section == "events":
            if line.lower().startswith("format:"):
                event_fields = [f.strip().lower() for f in line.split(":", 1)[1].split(",")]
            elif line.lower().startswith("dialogue:") or line.lower().startswith("comment:"):
                kind, _, rest = line.partition(":")
                is_comment = kind.strip().lower() == "comment"
                n_cols = len(event_fields) if event_fields else 10
                parts = rest.strip().split(",", n_cols - 1)
                if len(parts) < min(10, n_cols):
                    events.append(
                        {
                            "line_no": line_no,
                            "is_comment": is_comment,
                            "malformed": True,
                            "raw": raw_line,
                        }
                    )
                    continue
                if event_fields and len(parts) == len(event_fields):
                    row = {event_fields[i]: parts[i].strip() for i in range(len(event_fields))}
                else:
                    row = {
                        "layer": parts[0].strip(),
                        "start": parts[1].strip(),
                        "end": parts[2].strip(),
                        "style": parts[3].strip(),
                        "name": parts[4].strip(),
                        "text": parts[9] if len(parts) > 9 else "",
                    }
                try:
                    layer = int(row.get("layer") or 0)
                except ValueError:
                    layer = 0
                start_ms = _ass_time_to_ms(row.get("start") or "0:00:00.00")
                end_ms = _ass_time_to_ms(row.get("end") or "0:00:00.00")
                style_name = row.get("style") or "Default"
                raw_text = row.get("text") or ""
                plain = _OVERRIDE_BLOCK_RE.sub("", raw_text).replace("\\N", "\n").replace("\\n", "\n")
                events.append(
                    {
                        "line_no": line_no,
                        "is_comment": is_comment,
                        "malformed": False,
                        "layer": layer,
                        "start_ms": start_ms,
                        "end_ms": end_ms,
                        "style": style_name,
                        "name": row.get("name") or "",
                        "raw_text": raw_text,
                        "plain_text": plain,
                    }
                )
                if not is_comment:
                    cur_bold = 1 if (styles.get(style_name) or {}).get("bold") else 0
                    for block in _OVERRIDE_BLOCK_RE.findall(raw_text):
                        bm = _INLINE_BOLD_RE.search(block)
                        if bm:
                            cur_bold = 1 if int(bm.group(1)) != 0 else 0
                        for fn_m in _INLINE_FN_RE.finditer(block):
                            fn_name = fn_m.group(1).strip()
                            if fn_name and (fn_name, cur_bold) not in seen_inline:
                                seen_inline.add((fn_name, cur_bold))
                                inline_fonts.append({"fontname": fn_name, "bold": bool(cur_bold)})

    return {
        "play_res_x": play_res_x,
        "play_res_y": play_res_y,
        "styles": styles,
        "events": events,
        "inline_fonts": inline_fonts,
    }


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
                        hint = f" (variable font {s['variable_file']!r}; install static TTFs)"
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


def slim_ass_floats(ass_text: str, *, decimals: int = 2) -> tuple[str, int]:
    """Round overly precise floats (4+ decimals) inside ASS override blocks {...} without touching dialogue text."""
    replacements = 0
    long_float_re = re.compile(r"(-?\d+\.\d{4,})")

    def _round_num(m: re.Match[str]) -> str:
        nonlocal replacements
        raw = m.group(1)
        val = float(raw)
        formatted = f"{val:.{decimals}f}".rstrip("0").rstrip(".")
        if formatted in {"", "-0"}:
            formatted = "0"
        if formatted != raw:
            replacements += 1
        return formatted

    def _rewrite_block(m: re.Match[str]) -> str:
        return long_float_re.sub(_round_num, m.group(0))

    out_lines: list[str] = []
    for line in ass_text.splitlines(keepends=True):
        if line.startswith("Dialogue:"):
            parts = line.split(",", 9)
            if len(parts) == 10:
                parts[9] = _OVERRIDE_BLOCK_RE.sub(_rewrite_block, parts[9])
                out_lines.append(",".join(parts))
                continue
        out_lines.append(line)
    return "".join(out_lines), replacements


def _estimate_plain_text_width(text: str, fontsize: float) -> float:
    width = 0.0
    for ch in text:
        if ch == "\n":
            continue
        code = ord(ch)
        if code >= 0x2E80:
            width += fontsize * 1.0
        elif ch.isspace():
            width += fontsize * 0.3
        else:
            width += fontsize * 0.56
    return width


def lint_ass_file(
    ass_path: Path,
    *,
    audio_path: Path | None = None,
    energy_qa: bool = False,
    include_timeline: bool = False,
    min_duration_ms: int = 120,
    max_duration_ms: int = 15_000,
) -> dict[str, Any]:
    """Validate structure, braces, style references, timing, and estimated width of any external ASS file."""
    if not ass_path.is_file():
        raise SubhueError("SUBTITLE_NOT_FOUND", f"ASS file not found: {ass_path}")
    ass_text = ass_path.read_text(encoding="utf-8-sig", errors="replace")
    parsed = parse_ass_document(ass_text)
    styles = parsed["styles"]
    play_res_x = int(parsed["play_res_x"] or 1920)
    play_res_y = int(parsed["play_res_y"] or 1080)
    issues: list[dict[str, Any]] = []
    dialogue_events = [ev for ev in parsed["events"] if not ev.get("is_comment")]
    undefined_styles: set[str] = set()
    zero_dur_count = 0
    bad_brace_count = 0
    short_event_count = 0
    width_overflow_count = 0
    extreme_scale_count = 0
    float_bloat_lines = 0
    flash_starts_ms: list[int] = []
    bucket_counts: dict[int, int] = {}

    for ev in dialogue_events:
        if ev.get("malformed"):
            issues.append(
                {
                    "severity": "error",
                    "code": "ASS_MALFORMED_EVENT",
                    "line_no": ev.get("line_no"),
                    "message": f"line {ev.get('line_no')}: malformed Dialogue event",
                }
            )
            continue
        raw_text = str(ev.get("raw_text") or "")
        s_ms = int(ev["start_ms"])
        e_ms = int(ev["end_ms"])
        if e_ms > s_ms:
            b0 = s_ms // 1000
            b1 = min(b0 + 60, (e_ms - 1) // 1000)
            for b in range(b0, b1 + 1):
                bucket_counts[b] = bucket_counts.get(b, 0) + 1
        if _FLOAT_BLOAT_RE.search(raw_text):
            float_bloat_lines += 1
        max_fsc = max((abs(float(m)) for m in _FSC_RE.findall(raw_text)), default=0.0)
        max_blur = max((float(m) for m in _BLUR_RE.findall(raw_text)), default=0.0)
        if max_fsc > 1000.0:
            extreme_scale_count += 1
            if extreme_scale_count <= 10:
                sev = "warning" if max_blur >= 30.0 or max_fsc >= 5000.0 else "info"
                issues.append(
                    {
                        "severity": sev,
                        "code": "ASS_EXTREME_SCALE",
                        "line_no": ev.get("line_no"),
                        "max_scale_pct": round(max_fsc, 1),
                        "blur": round(max_blur, 1),
                        "message": (
                            f"line {ev.get('line_no')}: extreme scale \\fscx/\\fscy={max_fsc:.0f}%"
                            + (f" with \\blur{max_blur:g}" if max_blur > 0 else "")
                            + " (check px vs multiplier unit bug and render cost)"
                        ),
                    }
                )
        if re.search(r"\\p[1-9]", raw_text):
            rect_m = _DRAW_RECT_RE.search(raw_text)
            if rect_m:
                rw, rh = int(rect_m.group(1)), int(rect_m.group(2))
                if rw >= play_res_x * 0.8 and rh >= play_res_y * 0.8 and 0 < (e_ms - s_ms) <= 1000:
                    flash_starts_ms.append(s_ms)
        balanced, _depth = _check_brace_balance(raw_text)
        if not balanced:
            bad_brace_count += 1
            issues.append(
                {
                    "severity": "error",
                    "code": "ASS_UNBALANCED_BRACES",
                    "line_no": ev.get("line_no"),
                    "message": f"line {ev.get('line_no')}: unbalanced '{{' / '}}' override braces",
                }
            )
        style_name = str(ev.get("style") or "")
        if style_name and style_name not in styles and style_name not in undefined_styles:
            undefined_styles.add(style_name)
            issues.append(
                {
                    "severity": "error",
                    "code": "ASS_UNDEFINED_STYLE",
                    "line_no": ev.get("line_no"),
                    "style": style_name,
                    "message": f"Dialogue references undefined style {style_name!r}",
                }
            )
        dur = int(ev["end_ms"]) - int(ev["start_ms"])
        if dur <= 0:
            zero_dur_count += 1
            issues.append(
                {
                    "severity": "error",
                    "code": "ASS_NONPOSITIVE_DURATION",
                    "line_no": ev.get("line_no"),
                    "duration_ms": dur,
                    "message": f"line {ev.get('line_no')}: non-positive duration ({dur}ms)",
                }
            )
        elif dur < min_duration_ms and not re.search(r"\\p[1-9]", raw_text):
            short_event_count += 1
            if short_event_count <= 20:
                issues.append(
                    {
                        "severity": "info",
                        "code": "ASS_ULTRA_SHORT_EVENT",
                        "line_no": ev.get("line_no"),
                        "duration_ms": dur,
                        "message": f"line {ev.get('line_no')}: event shorter than {min_duration_ms}ms ({dur}ms)",
                    }
                )
        elif dur > max_duration_ms:
            issues.append(
                {
                    "severity": "warning",
                    "code": "ASS_LONG_EVENT",
                    "line_no": ev.get("line_no"),
                    "duration_ms": dur,
                    "message": f"line {ev.get('line_no')}: event lasts {dur}ms (> {max_duration_ms}ms)",
                }
            )
        plain = str(ev.get("plain_text") or "").strip()
        if plain and style_name in styles and not re.search(r"\\p[1-9]", raw_text):
            st = styles[style_name]
            usable_w = max(100.0, float(play_res_x - st["margin_l"] - st["margin_r"]))
            max_line_w = max((_estimate_plain_text_width(ln, st["fontsize"]) for ln in plain.split("\n")), default=0.0)
            if max_line_w > usable_w * 1.05:
                width_overflow_count += 1
                if width_overflow_count <= 20:
                    issues.append(
                        {
                            "severity": "warning",
                            "code": "ASS_ESTIMATED_WIDTH_OVERFLOW",
                            "line_no": ev.get("line_no"),
                            "estimated_width_px": round(max_line_w, 1),
                            "usable_width_px": round(usable_w, 1),
                            "message": (
                                f"line {ev.get('line_no')}: estimated width {max_line_w:.0f}px "
                                f"exceeds usable width {usable_w:.0f}px (PlayResX={play_res_x})"
                            ),
                        }
                    )

    flash_starts_ms.sort()
    rapid_flash_pairs = sum(
        1 for i in range(1, len(flash_starts_ms)) if flash_starts_ms[i] - flash_starts_ms[i - 1] < 1500
    )
    if rapid_flash_pairs > 0 or len(flash_starts_ms) >= 12:
        issues.append(
            {
                "severity": "warning" if rapid_flash_pairs >= 2 else "info",
                "code": "ASS_FLASH_DENSITY",
                "flash_count": len(flash_starts_ms),
                "rapid_flash_pairs": rapid_flash_pairs,
                "message": (
                    f"{len(flash_starts_ms)} fullscreen flash event(s) detected"
                    + (
                        f" ({rapid_flash_pairs} pair(s) < 1.5s apart; check photosensitive comfort)"
                        if rapid_flash_pairs
                        else ""
                    )
                ),
            }
        )
    if float_bloat_lines >= 10:
        issues.append(
            {
                "severity": "info",
                "code": "ASS_FLOAT_BLOAT",
                "float_bloat_lines": float_bloat_lines,
                "message": (
                    f"{float_bloat_lines} event line(s) contain 6+ decimal floats; "
                    "round \\frz/\\fscx/\\fscy to 1-2 decimals to shrink ASS size"
                ),
            }
        )
    max_concurrent = max(bucket_counts.values(), default=0)
    if max_concurrent >= 60:
        issues.append(
            {
                "severity": "warning",
                "code": "ASS_CONCURRENCY_SPIKE",
                "max_concurrent_events": max_concurrent,
                "message": f"peak {max_concurrent} concurrent events/s; heavy libass layering may drop frames",
            }
        )

    energy_report: dict[str, Any] | None = None
    if energy_qa and audio_path is not None and audio_path.is_file():
        from ..align.energy_qa import analyze_energy_qa

        # Deduplicate layered FX events sharing the same plain text & overlapping span before energy QA.
        grouped: dict[tuple[str, int], Segment] = {}
        for ev in dialogue_events:
            if ev.get("malformed"):
                continue
            plain = str(ev.get("plain_text") or "").strip()
            if not plain or re.search(r"\\p[1-9]", str(ev.get("raw_text") or "")):
                continue
            key = (plain, int(ev["start_ms"]) // 500)
            existing = grouped.get(key)
            if existing is None:
                grouped[key] = Segment(
                    id=f"line_{ev['line_no']}",
                    start_ms=int(ev["start_ms"]),
                    end_ms=int(ev["end_ms"]),
                    text=plain,
                    kind="singing",
                )
            else:
                existing.start_ms = min(existing.start_ms, int(ev["start_ms"]))
                existing.end_ms = max(existing.end_ms, int(ev["end_ms"]))
        segs = sorted(grouped.values(), key=lambda s: (s.start_ms, s.end_ms))
        energy_report = analyze_energy_qa(segs, audio_path, include_timeline=include_timeline)
        issues.extend(energy_report.get("issues") or [])

    counts = {
        "error": sum(1 for i in issues if i.get("severity") == "error"),
        "warning": sum(1 for i in issues if i.get("severity") == "warning"),
        "info": sum(1 for i in issues if i.get("severity") == "info"),
    }
    return {
        "ok": counts["error"] == 0,
        "file": str(ass_path),
        "play_res": {"x": play_res_x, "y": play_res_y},
        "style_count": len(styles),
        "dialogue_count": len(dialogue_events),
        "summary": {
            "undefined_styles": sorted(undefined_styles),
            "unbalanced_braces": bad_brace_count,
            "zero_duration_events": zero_dur_count,
            "short_events": short_event_count,
            "width_overflow_events": width_overflow_count,
            "extreme_scale_events": extreme_scale_count,
            "float_bloat_lines": float_bloat_lines,
            "fullscreen_flash_count": len(flash_starts_ms),
            "rapid_flash_pairs": rapid_flash_pairs,
            "max_concurrent_events": max_concurrent,
        },
        "fx_budget": {
            "max_concurrent_events": max_concurrent,
            "fullscreen_flash_count": len(flash_starts_ms),
            "rapid_flash_pairs": rapid_flash_pairs,
            "extreme_scale_events": extreme_scale_count,
            "float_bloat_lines": float_bloat_lines,
        },
        "counts": counts,
        "issues": issues,
        **({"energy_qa": energy_report} if energy_report is not None else {}),
    }


def preview_ass_file(
    ass_path: Path,
    video_path: Path,
    cfg: dict[str, Any],
    project_dir: Path,
    *,
    at: str | None = None,
    times: str | None = None,
    scale: str | None = None,
    contact_sheet: str | None = None,
    out: str | None = None,
    fonts_dir: Path | None = None,
    strict_fonts: bool = False,
) -> dict[str, Any]:
    """Render accurate preview frame(s) or a contact sheet for any standalone ASS file without a workspace."""
    from ..cli.common import parse_time_ms
    from ..cli.io_preview import parse_scale, parse_sheet

    if not ass_path.is_file():
        raise SubhueError("SUBTITLE_NOT_FOUND", f"ASS file not found: {ass_path}")
    if not video_path.is_file():
        raise SubhueError("VIDEO_NOT_FOUND", f"video file not found: {video_path}")

    ass_text = ass_path.read_text(encoding="utf-8-sig", errors="replace")
    parsed = parse_ass_document(ass_text)
    media = probe_media(video_path, cfg)
    dur_ms = int(media.get("duration_ms") or 0)
    extra_dirs = [fonts_dir] if fonts_dir and fonts_dir.is_dir() else []
    font_check = check_ass_fonts(ass_path, cfg, project_dir, extra_font_dirs=extra_dirs, use_libass=True)
    if strict_fonts and not font_check["ok"]:
        raise SubhueError(
            "FONT_FALLBACK",
            f"font preflight failed for {ass_path.name}: {'; '.join(font_check['warnings'][:3])}",
            hint="fix Style Fontname/Bold (see `subhue fonts check-ass`) or drop --strict-fonts",
            details=font_check,
        )

    sheet = parse_sheet(contact_sheet)
    height = parse_scale(scale)
    sample_times: list[int] = []
    if times:
        sample_times = [parse_time_ms(t) for t in times.split(",") if t.strip()]
    elif at:
        sample_times = [parse_time_ms(at)]
    else:
        cell_count = (sheet[0] * sheet[1]) if sheet else 4
        dialogue_spans = sorted(
            (ev["start_ms"], ev["end_ms"])
            for ev in parsed["events"]
            if not ev.get("is_comment") and not ev.get("malformed") and ev["end_ms"] > ev["start_ms"]
        )
        if dialogue_spans:
            if len(dialogue_spans) <= cell_count:
                sample_times = [(s + e) // 2 for s, e in dialogue_spans]
            else:
                step = (len(dialogue_spans) - 1) / max(cell_count - 1, 1)
                sample_times = [
                    (dialogue_spans[round(i * step)][0] + dialogue_spans[round(i * step)][1]) // 2
                    for i in range(cell_count)
                ]
        elif dur_ms > 0:
            sample_times = [int(dur_ms * (i + 1) / (cell_count + 1)) for i in range(cell_count)]
        else:
            sample_times = [0]

    out_dir = (
        Path(out).expanduser().parent
        if (out and Path(out).suffix.lower() == ".png")
        else (Path(out).expanduser() if out else ass_path.parent / f"{ass_path.stem}_preview")
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    font_paths = [Path(p) for p in font_check.get("font_files") or []]
    scale_filter = f"scale=-2:{height}," if height else ""
    frames: list[dict[str, Any]] = []
    cell_images: list[tuple[Path, int]] = []
    warnings = list(font_check.get("warnings") or [])
    letterbox: dict[str, Any] | None = None
    try:
        from ..media.ffmpeg import detect_letterbox

        letterbox = detect_letterbox(video_path, cfg, media=media)
        if letterbox and letterbox.get("is_letterboxed"):
            warnings.append(
                f"letterbox detected: top={letterbox['top_px']}px bottom={letterbox['bottom_px']}px "
                f"(content y={letterbox['content_top']}..{letterbox['content_bottom']}); "
                "verify subtitles sit cleanly inside bars or content area"
            )
    except Exception:
        letterbox = None

    import os

    with tempfile.TemporaryDirectory(prefix="subhue_assprev_") as tmp:
        tmp_root = Path(tmp)
        for idx, at_ms in enumerate(sample_times):
            # Retime ASS relative to at_ms so fast input seeking (-ss before -i) never zeroes out subtitle timestamps.
            shifted_ass = retime_ass(ass_text, at_ms, at_ms + 1000)
            stage = stage_subtitle_files(tmp_root / f"f_{idx:02d}", shifted_ass, font_paths)
            png_path = out_dir / f"ass_frame_{idx:02d}_{at_ms}ms.png"
            tmp_png = out_dir / f".{png_path.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp.png"
            proc = run_binary(
                cfg,
                "ffmpeg",
                [
                    "-y",
                    "-v",
                    "verbose",
                    "-ss",
                    f"{at_ms / 1000:.3f}",
                    "-i",
                    str(video_path.resolve()),
                    "-vf",
                    f"{scale_filter}ass=sub.ass:fontsdir=fonts",
                    "-frames:v",
                    "1",
                    str(tmp_png.resolve()),
                ],
                cwd=stage["stage_dir"],
            )
            fs_entries = parse_fontselect_stderr(proc.stderr or "")
            for entry in fs_entries:
                if entry["is_fallback"]:
                    msg = f"libass font fallback at {at_ms}ms: {entry['requested']!r} -> {entry['selected_postscript'] or entry['selected_font']!r}"
                    if msg not in warnings:
                        warnings.append(msg)
            if tmp_png.is_file():
                os.replace(tmp_png, png_path)
            else:
                tmp_png.unlink(missing_ok=True)
            frames.append({"at_ms": at_ms, "image_path": str(png_path)})
            cell_images.append((png_path, at_ms))

    sheet_path: str | None = None
    if sheet and cell_images:
        cols, rows_n = sheet
        imgs: list[Image.Image] = []
        for p, _t in cell_images:
            with Image.open(p) as im:
                imgs.append(im.convert("RGB"))
        cw = max(i.size[0] for i in imgs)
        ch = max(i.size[1] for i in imgs)
        pad = 8
        canvas = Image.new("RGB", (cols * cw + (cols + 1) * pad, rows_n * ch + (rows_n + 1) * pad), (16, 16, 16))
        draw = ImageDraw.Draw(canvas)
        for idx, (im, (_p, at_ms)) in enumerate(zip(imgs, cell_images)):
            col = idx % cols
            row = idx // cols
            if row >= rows_n:
                break
            x = pad + col * (cw + pad)
            y = pad + row * (ch + pad)
            canvas.paste(im, (x, y))
            label = f"{at_ms / 1000:07.3f}s"
            draw.rectangle([x, y, x + len(label) * 7 + 8, y + 16], fill=(0, 0, 0))
            draw.text((x + 4, y + 3), label, fill=(255, 255, 255))
        target_sheet = (
            Path(out).expanduser() if (out and Path(out).suffix.lower() == ".png") else out_dir / "contact_sheet.png"
        )
        target_sheet.parent.mkdir(parents=True, exist_ok=True)
        tmp_sheet = target_sheet.with_name(f".{target_sheet.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp.png")
        try:
            canvas.save(tmp_sheet)
            os.replace(tmp_sheet, target_sheet)
        except BaseException:
            tmp_sheet.unlink(missing_ok=True)
            raise
        sheet_path = str(target_sheet)

    return {
        "ok": True,
        "ass_file": str(ass_path),
        "video": str(video_path),
        "sample_times_ms": sample_times,
        "frames": frames,
        **(
            {"contact_sheet": sheet_path, "contact_sheet_layout": {"cols": sheet[0], "rows": sheet[1]}}
            if sheet_path and sheet
            else {}
        ),
        **({"letterbox": letterbox} if letterbox is not None else {}),
        "font_check": font_check,
        "warnings": warnings,
    }


def render_ass_file(
    ass_path: Path,
    video_path: Path,
    out_file: Path | None,
    cfg: dict[str, Any],
    project_dir: Path,
    *,
    quality: str = "high",
    codec: str = "auto",
    crf: int | None = None,
    range_ms: tuple[int, int] | None = None,
    fonts_dir: Path | None = None,
    overwrite: bool = False,
    dry_run: bool = False,
    strict_fonts: bool = False,
) -> dict[str, Any]:
    """Burn any standalone ASS file onto a video without requiring a .subwork workspace."""
    if not ass_path.is_file():
        raise SubhueError("SUBTITLE_NOT_FOUND", f"ASS file not found: {ass_path}")
    if not video_path.is_file():
        raise SubhueError("VIDEO_NOT_FOUND", f"video file not found: {video_path}")
    media = probe_media(video_path, cfg)
    caps = check_capabilities(cfg)
    extra_dirs = [fonts_dir] if fonts_dir and fonts_dir.is_dir() else []
    font_check = check_ass_fonts(ass_path, cfg, project_dir, extra_font_dirs=extra_dirs, use_libass=True)
    if strict_fonts and not font_check["ok"]:
        raise SubhueError(
            "FONT_FALLBACK",
            f"font preflight failed for {ass_path.name}: {'; '.join(font_check['warnings'][:3])}",
            hint="fix Style Fontname/Bold (see `subhue fonts check-ass`) or drop --strict-fonts",
            details=font_check,
        )

    target = out_file or video_path.with_name(f"{video_path.stem}.{ass_path.stem}.mp4")
    est = estimate_burn_output(
        video_path,
        media,
        quality=quality,
        range_ms=range_ms,
        codec=codec,
        encoders=caps.get("encoders", {}),
        crf_override=crf,
    )
    if dry_run:
        warnings = list(font_check.get("warnings") or [])
        warnings.extend(est.get("warnings") or [])
        return {
            "ok": True,
            "dry_run": True,
            "ass_file": str(ass_path),
            "video": str(video_path),
            "output": str(target),
            "estimate": est,
            "font_check": font_check,
            "warnings": warnings,
        }

    ass_text = ass_path.read_text(encoding="utf-8-sig", errors="replace")
    font_paths = [Path(p) for p in font_check.get("font_files") or []]
    with tempfile.TemporaryDirectory(prefix=f"subhue_render_{uuid.uuid4().hex[:6]}_") as tmp:
        res = burn(
            src_video=video_path,
            out_file=target,
            workspace_dir=Path(tmp),
            ass_text=ass_text,
            font_files=font_paths,
            cfg=cfg,
            media=media,
            capabilities=caps,
            quality=quality,
            container=target.suffix.lstrip(".").lower() or "mp4",
            range_ms=range_ms,
            overwrite=overwrite,
            codec=codec,
            crf_override=crf,
        )
    return {
        "ok": True,
        "ass_file": str(ass_path),
        "video": str(video_path),
        **res,
        "font_check": font_check,
        "warnings": font_check.get("warnings") or [],
    }
