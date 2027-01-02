from __future__ import annotations

import ctypes
import fnmatch
import os
import shutil
import subprocess
import sys
import tempfile
import uuid
import zipfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx
import py7zr
from filelock import FileLock

ProgressCallback = Callable[[dict[str, Any]], None]

from ..export.fonts import _read_font_names, build_font_index, font_search_dirs
from ..schema.response import EXIT_NETWORK, EXIT_USAGE, SubhueError
from .config import expand_path
from .env_manager import sha256_file, verify_sha256_file
from .workspace import read_json, write_json_atomic

CATALOG_PATH = Path(__file__).resolve().parent.parent / "data" / "fonts_catalog.json"
MANIFEST_NAME = "manifest.json"
FONT_EXTS = {".ttf", ".otf", ".ttc", ".otc"}
_WIN_REG_FONTS_KEY = r"SOFTWARE\Microsoft\Windows NT\CurrentVersion\Fonts"
_HWND_BROADCAST = 0xFFFF
_WM_FONTCHANGE = 0x001D
_SMTO_ABORTIFHUNG = 0x0002
_DEFAULT_TIMEOUT = 120.0
_MAX_ZIP_TOTAL_BYTES = 512 * 1024 * 1024


def managed_fonts_dir(cfg: dict[str, Any] | None = None) -> Path:
    configured = ((cfg or {}).get("fonts") or {}).get("dir") if cfg else None
    raw = str(configured or os.environ.get("SUBHUE_FONTS_DIR") or "~/.local/share/subhue/fonts")
    return expand_path(raw)


def system_user_font_dir() -> Path:
    if os.name == "nt":
        local = os.environ.get("LOCALAPPDATA")
        base = Path(local) if local else Path.home() / "AppData" / "Local"
        return base / "Microsoft" / "Windows" / "Fonts"
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Fonts" / "subhue"
    xdg_data = os.environ.get("XDG_DATA_HOME")
    base = Path(xdg_data) if xdg_data else Path.home() / ".local" / "share"
    return base / "fonts" / "subhue"


def _project_fonts_dir(cfg: dict[str, Any], project_dir: Path) -> Path:
    fonts_cfg = (cfg.get("defaults") or {}).get("fonts_dir") or "./fonts"
    configured = Path(fonts_cfg)
    if not configured.is_absolute():
        configured = project_dir / configured
    return configured


def _manifest_path(root: Path) -> Path:
    return root / MANIFEST_NAME


def read_font_manifest(root: Path) -> dict[str, Any]:
    path = _manifest_path(root)
    if not path.is_file():
        return {"schema_version": 1, "fonts": {}}
    try:
        data = read_json(path)
        if isinstance(data, dict) and isinstance(data.get("fonts"), dict):
            return data
    except Exception:
        pass
    return {"schema_version": 1, "fonts": {}}


def write_font_manifest(root: Path, data: dict[str, Any]) -> None:
    root.mkdir(parents=True, exist_ok=True)
    write_json_atomic(_manifest_path(root), data)


def load_catalog(path: Path | None = None) -> dict[str, Any]:
    target = path or CATALOG_PATH
    if not target.is_file():
        raise SubhueError(
            "FONT_CATALOG_MISSING",
            f"font catalog not found: {target}",
            exit_code=EXIT_USAGE,
        )
    data = read_json(target)
    if not isinstance(data, dict) or not isinstance(data.get("fonts"), list):
        raise SubhueError(
            "FONT_CATALOG_INVALID",
            f"invalid font catalog format: {target}",
            exit_code=EXIT_USAGE,
        )
    return data


def _catalog_index(catalog: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {str(item["id"]): item for item in catalog.get("fonts") or [] if item.get("id")}


def find_catalog_suggestions_for_family(family: str, catalog: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    cat = catalog if catalog is not None else load_catalog()
    wanted = family.strip().lower()
    if not wanted:
        return []
    exact: list[dict[str, Any]] = []
    partial: list[dict[str, Any]] = []
    for entry in cat.get("fonts") or []:
        names = [str(n).strip().lower() for n in (entry.get("family_names") or []) if n]
        display = str(entry.get("display_name") or "").lower()
        eid = str(entry.get("id") or "").lower()
        if wanted in names or wanted == eid:
            exact.append(entry)
        elif any(wanted in n or n in wanted for n in names) or wanted in display:
            partial.append(entry)
    return exact or partial


def list_catalog_fonts(
    *,
    lang: str | None = None,
    category: str | None = None,
    pack: str | None = None,
    source_mode: str | None = None,
    catalog: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    cat = catalog if catalog is not None else load_catalog()
    items = list(cat.get("fonts") or [])
    if lang:
        wanted = lang.strip().lower()
        items = [x for x in items if str(x.get("lang") or "").lower() == wanted]
    if category:
        wanted = category.strip().lower()
        items = [x for x in items if str(x.get("category") or "").lower() == wanted]
    if pack:
        wanted = pack.strip().lower()
        if wanted == "all-direct":
            items = [x for x in items if str(x.get("source_mode") or "") == "direct"]
        else:
            known_packs = set((cat.get("packs") or {}).keys())
            if known_packs and wanted not in known_packs:
                raise SubhueError(
                    "UNKNOWN_FONT_PACK",
                    f"unknown font pack: {pack!r}",
                    exit_code=EXIT_USAGE,
                    details={"available_packs": sorted(known_packs | {"all-direct"})},
                )
            items = [x for x in items if wanted in [str(p).lower() for p in (x.get("packs") or [])]]
    if source_mode:
        wanted = source_mode.strip().lower()
        items = [x for x in items if str(x.get("source_mode") or "").lower() == wanted]
    return items


def resolve_font_selection(
    ids: list[str] | None,
    pack: str | None,
    *,
    catalog: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    cat = catalog if catalog is not None else load_catalog()
    by_id = _catalog_index(cat)
    selected: list[dict[str, Any]] = []
    seen: set[str] = set()

    def add(entry: dict[str, Any]) -> None:
        fid = str(entry["id"])
        if fid not in seen:
            seen.add(fid)
            selected.append(entry)

    if pack:
        for entry in list_catalog_fonts(pack=pack, catalog=cat):
            add(entry)
    for fid in ids or []:
        key = fid.strip()
        if not key:
            continue
        entry = by_id.get(key)
        if entry is None:
            raise SubhueError(
                "UNKNOWN_FONT_ID",
                f"unknown font id: {key!r}",
                exit_code=EXIT_USAGE,
                hint="run `subhue fonts list` to see available ids",
            )
        add(entry)
    if not ids and not pack:
        for entry in list_catalog_fonts(pack="starter", catalog=cat):
            add(entry)
    return selected


def _resolve_mirror_url(url: str, mirror_prefix: str | None) -> str:
    prefix = (mirror_prefix or "").strip()
    if not prefix:
        return url
    if url.startswith(prefix):
        return url
    if not prefix.endswith("/"):
        prefix = prefix + "/"
    return f"{prefix}{url}"


def _entry_estimated_mb(entry: dict[str, Any]) -> float:
    total = 0.0
    for f in entry.get("files") or []:
        total += float(f.get("size_mb") or 0.0)
    return round(total, 2)


def _emit_progress(on_progress: ProgressCallback | None, event: dict[str, Any]) -> None:
    if on_progress is None:
        return
    try:
        on_progress(event)
    except Exception:
        pass


def _font_manifest_lock(root: Path, *, timeout: float = 30.0) -> FileLock:
    root.mkdir(parents=True, exist_ok=True)
    return FileLock(str(root / ".manifest.lock"), timeout=timeout)


def _font_entry_lock(root: Path, fid: str, *, timeout: float = 600.0) -> FileLock:
    root.mkdir(parents=True, exist_ok=True)
    safe = "".join(ch if (ch.isalnum() or ch in "-_.") else "_" for ch in fid)
    return FileLock(str(root / f".font_{safe}.lock"), timeout=timeout)


def _download_file(
    url: str,
    target: Path,
    *,
    timeout: float = _DEFAULT_TIMEOUT,
    on_bytes: Callable[[int, int], None] | None = None,
) -> int:
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_name(f"{target.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.part")
    total_bytes = 0
    try:
        with httpx.stream("GET", url, follow_redirects=True, timeout=timeout) as resp:
            resp.raise_for_status()
            raw_len = resp.headers.get("content-length")
            expected_bytes = int(raw_len) if raw_len and raw_len.isdigit() else 0
            if on_bytes is not None:
                on_bytes(0, expected_bytes)
            with part.open("wb") as fh:
                for chunk in resp.iter_bytes(chunk_size=65536):
                    if chunk:
                        fh.write(chunk)
                        total_bytes += len(chunk)
                        if on_bytes is not None:
                            on_bytes(total_bytes, expected_bytes)
        part.replace(target)
        return total_bytes
    except httpx.HTTPError as exc:
        if part.exists():
            part.unlink(missing_ok=True)
        raise SubhueError(
            "FONT_DOWNLOAD_FAILED",
            f"failed to download {url}: {exc}",
            exit_code=EXIT_NETWORK,
            details={"url": url},
        ) from exc
    except Exception:
        if part.exists():
            part.unlink(missing_ok=True)
        raise


def _extract_zip_safe(
    archive_path: Path,
    dest_dir: Path,
    include_patterns: list[str] | None = None,
) -> list[Path]:
    extracted: list[Path] = []
    dest_resolved = dest_dir.resolve()
    total_uncompressed = 0
    patterns = [p.lower() for p in (include_patterns or []) if p]
    with zipfile.ZipFile(archive_path, "r") as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            member_name = info.filename.replace("\\", "/")
            if member_name.startswith("/") or ".." in Path(member_name).parts:
                raise SubhueError(
                    "FONT_ARCHIVE_UNSAFE",
                    f"unsafe archive member path rejected: {info.filename}",
                    exit_code=EXIT_USAGE,
                )
            basename = Path(member_name).name
            suffix = Path(basename).suffix.lower()
            is_license = basename.lower() in {"license", "license.txt", "license.md", "ofl.txt", "ofl"}
            if not is_license:
                if suffix not in FONT_EXTS:
                    continue
                if patterns and not any(
                    fnmatch.fnmatch(basename.lower(), pat) or fnmatch.fnmatch(member_name.lower(), pat)
                    for pat in patterns
                ):
                    continue
            total_uncompressed += int(info.file_size or 0)
            if total_uncompressed > _MAX_ZIP_TOTAL_BYTES:
                raise SubhueError(
                    "FONT_ARCHIVE_TOO_LARGE",
                    "archive uncompressed size exceeds safety limit",
                    exit_code=EXIT_USAGE,
                )
            out_path = (dest_dir / basename).resolve()
            if not str(out_path).startswith(str(dest_resolved) + os.sep) and out_path != dest_resolved:
                raise SubhueError(
                    "FONT_ARCHIVE_UNSAFE",
                    f"unsafe extracted path rejected: {info.filename}",
                    exit_code=EXIT_USAGE,
                )
            dest_dir.mkdir(parents=True, exist_ok=True)
            with zf.open(info, "r") as src, out_path.open("wb") as dst:
                shutil.copyfileobj(src, dst)
            extracted.append(out_path)
    return extracted


def _extract_7z_safe(
    archive_path: Path,
    dest_dir: Path,
    include_patterns: list[str] | None = None,
) -> list[Path]:
    extracted: list[Path] = []
    dest_resolved = dest_dir.resolve()
    total_uncompressed = 0
    patterns = [p.lower() for p in (include_patterns or []) if p]
    with py7zr.SevenZipFile(archive_path, mode="r") as archive:
        selected_names: list[str] = []
        for info in archive.list():
            if info.is_directory:
                continue
            member_name = info.filename.replace("\\", "/")
            if member_name.startswith("/") or ".." in Path(member_name).parts:
                raise SubhueError(
                    "FONT_ARCHIVE_UNSAFE",
                    f"unsafe archive member path rejected: {info.filename}",
                    exit_code=EXIT_USAGE,
                )
            basename = Path(member_name).name
            suffix = Path(basename).suffix.lower()
            is_license = basename.lower() in {"license", "license.txt", "license.md", "ofl.txt", "ofl"}
            if not is_license:
                if suffix not in FONT_EXTS:
                    continue
                if patterns and not any(
                    fnmatch.fnmatch(basename.lower(), pat) or fnmatch.fnmatch(member_name.lower(), pat)
                    for pat in patterns
                ):
                    continue
            total_uncompressed += int(info.uncompressed or 0)
            if total_uncompressed > _MAX_ZIP_TOTAL_BYTES:
                raise SubhueError(
                    "FONT_ARCHIVE_TOO_LARGE",
                    "archive uncompressed size exceeds safety limit",
                    exit_code=EXIT_USAGE,
                )
            selected_names.append(info.filename)
        if not selected_names:
            return extracted
        with tempfile.TemporaryDirectory(prefix="subhue_7z_") as tmp_extract:
            archive.extract(path=Path(tmp_extract), targets=selected_names)
            for member in selected_names:
                src_path = Path(tmp_extract) / member
                if not src_path.is_file():
                    continue
                out_path = (dest_dir / Path(member).name).resolve()
                if not str(out_path).startswith(str(dest_resolved) + os.sep) and out_path != dest_resolved:
                    raise SubhueError(
                        "FONT_ARCHIVE_UNSAFE",
                        f"unsafe extracted path rejected: {member}",
                        exit_code=EXIT_USAGE,
                    )
                dest_dir.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src_path, out_path)
                extracted.append(out_path)
    return extracted


def _windows_registry_label(font_path: Path) -> str:
    suffix = font_path.suffix.lower()
    kind = "OpenType" if suffix == ".otf" else "TrueType"
    meta_list = _read_font_names(font_path)
    if meta_list:
        meta = meta_list[0]
        fams = meta.get("families") or []
        styles = meta.get("styles") or []
        fam = fams[0] if fams else font_path.stem
        style = styles[0] if styles else ""
        if style and style.lower() not in {"regular", "normal"}:
            return f"{fam} {style} ({kind})"
        return f"{fam} ({kind})"
    return f"{font_path.stem} ({kind})"


def _register_windows_font(label: str, font_path: Path) -> None:
    if os.name != "nt":
        return
    import winreg

    with winreg.CreateKey(winreg.HKEY_CURRENT_USER, _WIN_REG_FONTS_KEY) as key:
        winreg.SetValueEx(key, label, 0, winreg.REG_SZ, str(font_path))


def _unregister_windows_font(label: str) -> bool:
    if os.name != "nt":
        return False
    import winreg

    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, _WIN_REG_FONTS_KEY, 0, winreg.KEY_SET_VALUE) as key:
            winreg.DeleteValue(key, label)
            return True
    except FileNotFoundError:
        return False
    except OSError:
        return False


def _notify_windows_font_change() -> None:
    if os.name != "nt":
        return
    try:
        ctypes.windll.user32.SendMessageTimeoutW(
            _HWND_BROADCAST,
            _WM_FONTCHANGE,
            0,
            0,
            _SMTO_ABORTIFHUNG,
            1000,
            None,
        )
    except Exception:
        pass


def _refresh_linux_font_cache() -> bool:
    if os.name == "nt" or sys.platform == "darwin":
        return False
    fc_cache = shutil.which("fc-cache")
    if not fc_cache:
        return False
    try:
        subprocess.run([fc_cache, "-f"], check=False, capture_output=True, timeout=60)
        return True
    except Exception:
        return False


def install_font_files_to_system(
    font_files: list[Path],
    *,
    existing_system_files: list[str] | None = None,
    sys_dir: Path | None = None,
) -> dict[str, Any]:
    target_dir = sys_dir if sys_dir is not None else system_user_font_dir()
    target_dir.mkdir(parents=True, exist_ok=True)
    owned = {str(Path(p).resolve()) for p in (existing_system_files or [])}
    installed_files: list[str] = []
    registry_values: list[str] = []
    skipped_conflicts: list[dict[str, str]] = []
    changed = False

    for src in font_files:
        if src.suffix.lower() not in FONT_EXTS or not src.is_file():
            continue
        dst = target_dir / src.name
        src_hash = sha256_file(src)
        if dst.exists():
            dst_resolved = str(dst.resolve())
            try:
                dst_hash = sha256_file(dst)
            except OSError:
                dst_hash = ""
            if dst_resolved not in owned and dst_hash != src_hash:
                skipped_conflicts.append({"source": str(src), "target": str(dst), "reason": "different_file_exists"})
                continue
        if not dst.exists() or sha256_file(dst) != src_hash:
            tmp_dst = dst.with_name(f".{dst.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp")
            try:
                shutil.copy2(src, tmp_dst)
                os.replace(tmp_dst, dst)
            except BaseException:
                tmp_dst.unlink(missing_ok=True)
                raise
            changed = True
        installed_files.append(str(dst))
        if os.name == "nt":
            label = _windows_registry_label(dst)
            _register_windows_font(label, dst)
            registry_values.append(label)

    if changed:
        if os.name == "nt":
            _notify_windows_font_change()
        else:
            _refresh_linux_font_cache()

    return {
        "system_dir": str(target_dir),
        "installed_files": installed_files,
        "registry_values": registry_values,
        "skipped_conflicts": skipped_conflicts,
    }


def _uninstall_system_files(system_files: list[str], registry_values: list[str]) -> dict[str, Any]:
    removed_files: list[str] = []
    removed_registry: list[str] = []
    for raw_path in system_files:
        path = Path(raw_path)
        if path.is_file():
            try:
                path.unlink()
                removed_files.append(str(path))
            except OSError:
                pass
    if os.name == "nt":
        for label in registry_values:
            if _unregister_windows_font(label):
                removed_registry.append(label)
        if removed_files or removed_registry:
            _notify_windows_font_change()
    elif removed_files:
        _refresh_linux_font_cache()
    return {"removed_files": removed_files, "removed_registry": removed_registry}


def _resolve_github_latest_release(spec: dict[str, Any]) -> tuple[list[dict[str, Any]], str | None] | None:
    """Resolve latest GitHub Release asset(s) via REST API, falling back to /releases/latest redirect."""
    repo = str(spec.get("repo") or "").strip().strip("/")
    asset_pattern = str(spec.get("asset_pattern") or "").strip()
    if not repo or not asset_pattern:
        return None
    include_patterns = spec.get("include_patterns")
    headers = {"User-Agent": "subhue", "Accept": "application/vnd.github+json"}
    token = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"

    # 1. Try GitHub REST API (handles renamed assets and optional sha256 digest).
    try:
        resp = httpx.get(
            f"https://api.github.com/repos/{repo}/releases/latest",
            headers=headers,
            follow_redirects=True,
            timeout=10.0,
        )
        if resp.status_code == 200:
            payload = resp.json()
            tag = str(payload.get("tag_name") or "").strip() or None
            matched: list[dict[str, Any]] = []
            for asset in payload.get("assets") or []:
                name = str(asset.get("name") or "")
                dl_url = str(asset.get("browser_download_url") or "")
                if not name or not dl_url:
                    continue
                if fnmatch.fnmatch(name.lower(), asset_pattern.lower()):
                    item: dict[str, Any] = {
                        "filename": name,
                        "url": dl_url,
                        "size_mb": round(float(asset.get("size") or 0) / (1024 * 1024), 2),
                    }
                    digest = str(asset.get("digest") or "")
                    if digest.startswith("sha256:") and len(digest) == 71:
                        item["sha256"] = digest.split(":", 1)[1].lower()
                    if include_patterns:
                        item["include_patterns"] = list(include_patterns)
                    matched.append(item)
            if matched:
                return matched, tag
    except Exception:
        pass

    # 2. Fallback: follow /releases/latest HEAD redirect (avoids api.github.com rate limits).
    asset_template = str(spec.get("asset_template") or "").strip()
    if asset_template:
        try:
            resp = httpx.head(
                f"https://github.com/{repo}/releases/latest",
                headers={"User-Agent": "subhue"},
                follow_redirects=False,
                timeout=10.0,
            )
            loc = str(resp.headers.get("location") or "")
            if "/releases/tag/" in loc:
                tag = loc.rstrip("/").split("/releases/tag/", 1)[1].strip()
                if tag:
                    tag_no_v = tag[1:] if tag.startswith(("v", "V")) else tag
                    filename = asset_template.format(tag=tag, tag_no_v=tag_no_v)
                    item = {
                        "filename": filename,
                        "url": f"https://github.com/{repo}/releases/download/{tag}/{filename}",
                        "size_mb": 0.0,
                    }
                    if include_patterns:
                        item["include_patterns"] = list(include_patterns)
                    return [item], tag
        except Exception:
            pass

    return None


def _download_spec_list(
    files_spec: list[dict[str, Any]],
    dest_dir: Path,
    *,
    font_id: str = "",
    mirror_prefix: str | None = None,
    on_progress: ProgressCallback | None = None,
) -> tuple[list[Path], list[dict[str, Any]], int]:
    saved_fonts: list[Path] = []
    saved_meta: list[dict[str, Any]] = []
    total_bytes = 0
    for spec in files_spec:
        raw_url = str(spec["url"])
        url = _resolve_mirror_url(raw_url, mirror_prefix)
        filename = str(spec.get("filename") or Path(raw_url.split("?", 1)[0]).name)
        expected_sha = spec.get("sha256")
        fallback_total = int(float(spec.get("size_mb") or 0.0) * 1024 * 1024)
        started = {"sent": False, "last_total": fallback_total}

        def _on_bytes(
            cur: int, expected: int, *, _fid: str = font_id, _fn: str = filename, _st: dict[str, Any] = started
        ) -> None:
            total = expected or _st["last_total"]
            _st["last_total"] = total
            if not _st["sent"]:
                _st["sent"] = True
                _emit_progress(
                    on_progress,
                    {"event": "file_start", "font_id": _fid, "filename": _fn, "total_bytes": total},
                )
            else:
                _emit_progress(
                    on_progress,
                    {
                        "event": "file_progress",
                        "font_id": _fid,
                        "filename": _fn,
                        "downloaded_bytes": cur,
                        "total_bytes": total,
                    },
                )

        lower_name = filename.lower()
        if lower_name.endswith((".zip", ".7z")):
            with tempfile.TemporaryDirectory(prefix="subhue_font_") as tmp:
                archive_path = Path(tmp) / filename
                got = (
                    _download_file(url, archive_path, on_bytes=_on_bytes)
                    if on_progress is not None
                    else _download_file(url, archive_path)
                )
                total_bytes += got
                _emit_progress(
                    on_progress,
                    {
                        "event": "file_done",
                        "font_id": font_id,
                        "filename": filename,
                        "downloaded_bytes": got,
                        "total_bytes": started["last_total"] or got,
                    },
                )
                if expected_sha:
                    verify_sha256_file(archive_path, str(expected_sha))
                _emit_progress(
                    on_progress,
                    {"event": "archive_extract", "font_id": font_id, "filename": filename},
                )
                extractor = _extract_7z_safe if lower_name.endswith(".7z") else _extract_zip_safe
                extracted = extractor(archive_path, dest_dir, spec.get("include_patterns"))
                for out_path in extracted:
                    if out_path.suffix.lower() in FONT_EXTS:
                        saved_fonts.append(out_path)
                        saved_meta.append(
                            {
                                "filename": out_path.name,
                                "path": str(out_path),
                                "sha256": sha256_file(out_path),
                                "url": raw_url,
                            }
                        )
        else:
            out_path = dest_dir / filename
            got = (
                _download_file(url, out_path, on_bytes=_on_bytes)
                if on_progress is not None
                else _download_file(url, out_path)
            )
            total_bytes += got
            _emit_progress(
                on_progress,
                {
                    "event": "file_done",
                    "font_id": font_id,
                    "filename": filename,
                    "downloaded_bytes": got,
                    "total_bytes": started["last_total"] or got,
                },
            )
            if expected_sha:
                verify_sha256_file(out_path, str(expected_sha))
            saved_fonts.append(out_path)
            saved_meta.append(
                {
                    "filename": out_path.name,
                    "path": str(out_path),
                    "sha256": sha256_file(out_path),
                    "url": raw_url,
                }
            )
    return saved_fonts, saved_meta, total_bytes


def _fetch_entry_into_dir(
    entry: dict[str, Any],
    dest_dir: Path,
    *,
    mirror_prefix: str | None = None,
    on_progress: ProgressCallback | None = None,
) -> dict[str, Any]:
    fid = str(entry.get("id") or "")
    pinned_files = list(entry.get("files") or [])
    gh_spec = entry.get("github_release")
    resolved_version: str | None = entry.get("version")
    dynamic_files: list[dict[str, Any]] | None = None

    if isinstance(gh_spec, dict):
        resolved = _resolve_github_latest_release(gh_spec)
        if resolved is not None:
            dynamic_files, resolved_version = resolved
            _emit_progress(
                on_progress,
                {
                    "event": "font_resolve",
                    "font_id": fid,
                    "repo": gh_spec.get("repo"),
                    "version": resolved_version,
                },
            )

    if not dynamic_files and not pinned_files:
        raise SubhueError(
            "FONT_NO_DIRECT_FILES",
            f"font {entry.get('id')} has no direct download files",
            exit_code=EXIT_USAGE,
        )
    dest_dir.mkdir(parents=True, exist_ok=True)
    if dynamic_files:
        try:
            saved_fonts, saved_meta, total_bytes = _download_spec_list(
                dynamic_files, dest_dir, font_id=fid, mirror_prefix=mirror_prefix, on_progress=on_progress
            )
        except SubhueError:
            if not pinned_files:
                raise
            saved_fonts, saved_meta, total_bytes = _download_spec_list(
                pinned_files, dest_dir, font_id=fid, mirror_prefix=mirror_prefix, on_progress=on_progress
            )
            resolved_version = entry.get("version")
    else:
        saved_fonts, saved_meta, total_bytes = _download_spec_list(
            pinned_files, dest_dir, font_id=fid, mirror_prefix=mirror_prefix, on_progress=on_progress
        )

    # Best-effort license preservation alongside font files (SIL OFL / Apache / IPA compliance).
    license_raw_url = entry.get("license_raw_url")
    if license_raw_url:
        lic_path = dest_dir / "LICENSE.txt"
        try:
            _download_file(_resolve_mirror_url(str(license_raw_url), mirror_prefix), lic_path, timeout=30.0)
        except Exception:
            pass

    return {
        "files": saved_fonts,
        "meta": saved_meta,
        "bytes": total_bytes,
        "version": resolved_version,
    }


def pull_fonts(
    ids: list[str] | None,
    pack: str | None,
    cfg: dict[str, Any],
    proj_dir: Path,
    *,
    dest: str = "global",
    install_system: bool = False,
    dry_run: bool = False,
    force: bool = False,
    mirror: str | None = None,
    catalog: dict[str, Any] | None = None,
    on_progress: ProgressCallback | None = None,
) -> dict[str, Any]:
    if dest not in {"global", "project"}:
        raise SubhueError(
            "INVALID_FONT_DEST",
            f"invalid --dest value: {dest!r} (expected 'global' or 'project')",
            exit_code=EXIT_USAGE,
        )
    selected = resolve_font_selection(ids, pack, catalog=catalog)
    root = managed_fonts_dir(cfg) if dest == "global" else _project_fonts_dir(cfg, proj_dir)
    sys_dir = system_user_font_dir()
    mirror_prefix = mirror or str(
        (cfg.get("fonts") or {}).get("mirror_prefix") or os.environ.get("SUBHUE_FONT_MIRROR") or ""
    )

    direct = [e for e in selected if e.get("source_mode") == "direct"]
    manual = [
        {
            "id": e["id"],
            "display_name": e.get("display_name"),
            "license": e.get("license"),
            "homepage_url": e.get("homepage_url"),
            "notes": e.get("notes"),
        }
        for e in selected
        if e.get("source_mode") != "direct"
    ]

    est_mb = round(sum(_entry_estimated_mb(e) for e in direct), 2)
    if dry_run:
        return {
            "ok": True,
            "dry_run": True,
            "dest": dest,
            "dest_dir": str(root),
            "system_font_dir": str(sys_dir),
            "install_system": install_system,
            "force": force,
            "estimated_mb": est_mb,
            "direct": [
                {
                    "id": e["id"],
                    "display_name": e.get("display_name"),
                    "license": e.get("license"),
                    "estimated_mb": _entry_estimated_mb(e),
                    "file_count": len(e.get("files") or []),
                    "dynamic_latest": isinstance(e.get("github_release"), dict),
                }
                for e in direct
            ],
            "manual_only": manual,
            "system_install_available": True,
        }

    installed: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    failed: list[dict[str, Any]] = []
    system_conflicts: list[dict[str, str]] = []

    total_direct = len(direct)
    for idx, entry in enumerate(direct, start=1):
        fid = str(entry["id"])
        entry_dir = root / fid
        _emit_progress(
            on_progress,
            {"event": "font_start", "font_id": fid, "index": idx, "total_fonts": total_direct},
        )
        try:
            with _font_entry_lock(root, fid):
                with _font_manifest_lock(root):
                    manifest = read_font_manifest(root)
                    raw_existing = (manifest.get("fonts") or {}).get(fid)
                    existing: dict[str, Any] = raw_existing if isinstance(raw_existing, dict) else {}
                existing_paths = [Path(m["path"]) for m in (existing.get("files") or []) if m.get("path")]
                from ..export.fonts import is_variable_font_path

                stale_variable = (entry.get("variable") is False) and any(
                    is_variable_font_path(p) for p in existing_paths
                )
                already_complete = (
                    bool(existing_paths)
                    and len(existing_paths) >= len(entry.get("files") or [])
                    and all(p.is_file() for p in existing_paths)
                    and not stale_variable
                )
                replaced = False
                if already_complete and not force:
                    font_files = existing_paths
                    status_kind = "skipped"
                    dl_bytes = 0
                    ver = existing.get("version")
                    updated_record = dict(existing) if existing else None
                    _emit_progress(
                        on_progress,
                        {"event": "font_skip", "font_id": fid, "index": idx, "total_fonts": total_direct},
                    )
                else:
                    res = _fetch_entry_into_dir(
                        entry,
                        entry_dir,
                        mirror_prefix=mirror_prefix or None,
                        on_progress=on_progress,
                    )
                    font_files = res["files"]
                    dl_bytes = res["bytes"]
                    ver = res.get("version")
                    replaced = bool(existing_paths)
                    new_resolved = {str(p.resolve()) for p in font_files}
                    if replaced:
                        for old_path in existing_paths:
                            if old_path.is_file() and str(old_path.resolve()) not in new_resolved:
                                try:
                                    old_path.unlink()
                                except OSError:
                                    pass
                    updated_record = {
                        "id": fid,
                        "display_name": entry.get("display_name"),
                        "license": entry.get("license"),
                        "version": ver,
                        "family_names": entry.get("family_names") or [],
                        "files": res["meta"],
                        "system_files": existing.get("system_files") or [],
                        "registry_values": existing.get("registry_values") or [],
                    }
                    status_kind = "installed"

                sys_res = None
                should_sync_system = install_system or (force and replaced and bool(existing.get("system_files")))
                if should_sync_system:
                    _emit_progress(
                        on_progress,
                        {"event": "system_install", "font_id": fid, "file_count": len(font_files)},
                    )
                    old_sys_files = list((updated_record or {}).get("system_files") or [])
                    old_reg_vals = list((updated_record or {}).get("registry_values") or [])
                    sys_res = install_font_files_to_system(
                        font_files,
                        existing_system_files=old_sys_files,
                        sys_dir=sys_dir,
                    )
                    new_sys_set = {str(Path(p).resolve()) for p in sys_res["installed_files"]}
                    stale_sys = [p for p in old_sys_files if str(Path(p).resolve()) not in new_sys_set]
                    if stale_sys:
                        stale_reg = [v for v in old_reg_vals if v not in sys_res["registry_values"]]
                        _uninstall_system_files(stale_sys, stale_reg)
                    if updated_record is not None:
                        updated_record["system_files"] = sys_res["installed_files"]
                        updated_record["registry_values"] = sys_res["registry_values"]
                    system_conflicts.extend(sys_res["skipped_conflicts"])

                if updated_record is not None:
                    with _font_manifest_lock(root):
                        latest_manifest = read_font_manifest(root)
                        latest_manifest.setdefault("fonts", {})[fid] = updated_record
                        write_font_manifest(root, latest_manifest)

                item_summary = {
                    "id": fid,
                    "display_name": entry.get("display_name"),
                    "dir": str(entry_dir),
                    "version": ver,
                    "file_count": len(font_files),
                    "bytes": dl_bytes,
                    "replaced": replaced,
                    "installed_to_system": bool(sys_res and sys_res["installed_files"]),
                }
                if status_kind == "installed":
                    installed.append(item_summary)
                else:
                    skipped.append(item_summary)
        except SubhueError as exc:
            _emit_progress(on_progress, {"event": "font_error", "font_id": fid, "message": exc.message})
            failed.append({"id": fid, "code": exc.error_code, "message": exc.message})
        except Exception as exc:
            msg = f"{type(exc).__name__}: {exc}"
            _emit_progress(on_progress, {"event": "font_error", "font_id": fid, "message": msg})
            failed.append({"id": fid, "code": "FONT_INSTALL_ERROR", "message": msg})

    if direct and len(failed) == len(direct):
        raise SubhueError(
            "FONT_DOWNLOAD_ALL_FAILED",
            f"all {len(direct)} direct font downloads failed",
            exit_code=EXIT_NETWORK,
            hint="check network connectivity or configure --mirror / fonts.mirror_prefix",
            details={"failed": failed, "manual_only": manual},
        )

    return {
        "ok": len(failed) == 0,
        "dest": dest,
        "dest_dir": str(root),
        "system_font_dir": str(sys_dir),
        "installed_to_system": install_system,
        "system_install_available": not install_system,
        "installed": installed,
        "skipped": skipped,
        "failed": failed,
        "manual_only": manual,
        "system_conflicts": system_conflicts,
    }


def install_managed_fonts_to_system(
    ids: list[str] | None,
    pack: str | None,
    cfg: dict[str, Any],
    *,
    sys_dir: Path | None = None,
) -> dict[str, Any]:
    root = managed_fonts_dir(cfg)
    target_dir = sys_dir if sys_dir is not None else system_user_font_dir()
    installed: list[dict[str, Any]] = []
    missing_managed: list[str] = []
    conflicts: list[dict[str, str]] = []

    with _font_manifest_lock(root):
        manifest = read_font_manifest(root)
        manifest_fonts: dict[str, Any] = manifest.get("fonts") or {}
        if ids or pack:
            selected_ids = [str(e["id"]) for e in resolve_font_selection(ids, pack)]
        else:
            selected_ids = sorted(manifest_fonts.keys())

        for fid in selected_ids:
            rec = manifest_fonts.get(fid)
            if not isinstance(rec, dict):
                missing_managed.append(fid)
                continue
            files = [Path(m["path"]) for m in (rec.get("files") or []) if m.get("path") and Path(m["path"]).is_file()]
            if not files:
                missing_managed.append(fid)
                continue
            sys_res = install_font_files_to_system(
                files,
                existing_system_files=rec.get("system_files") or [],
                sys_dir=target_dir,
            )
            rec["system_files"] = sys_res["installed_files"]
            rec["registry_values"] = sys_res["registry_values"]
            conflicts.extend(sys_res["skipped_conflicts"])
            installed.append(
                {
                    "id": fid,
                    "files": sys_res["installed_files"],
                    "registry_values": sys_res["registry_values"],
                }
            )

        write_font_manifest(root, manifest)
    return {
        "ok": True,
        "system_dir": str(target_dir),
        "installed": installed,
        "missing_managed": missing_managed,
        "skipped_conflicts": conflicts,
    }


def remove_managed_fonts(
    ids: list[str],
    cfg: dict[str, Any],
    *,
    keep_system: bool = False,
    system_only: bool = False,
) -> dict[str, Any]:
    root = managed_fonts_dir(cfg)
    removed: list[dict[str, Any]] = []
    not_found: list[str] = []

    with _font_manifest_lock(root):
        manifest = read_font_manifest(root)
        manifest_fonts: dict[str, Any] = manifest.get("fonts") or {}

        for fid in ids:
            rec = manifest_fonts.get(fid)
            entry_dir = root / fid
            if not isinstance(rec, dict) and not entry_dir.exists():
                not_found.append(fid)
                continue
            sys_cleanup = {"removed_files": [], "removed_registry": []}
            if isinstance(rec, dict) and not keep_system:
                sys_cleanup = _uninstall_system_files(
                    list(rec.get("system_files") or []),
                    list(rec.get("registry_values") or []),
                )
                rec["system_files"] = []
                rec["registry_values"] = []
            removed_dir = False
            if not system_only:
                if entry_dir.is_dir():
                    shutil.rmtree(entry_dir, ignore_errors=True)
                    removed_dir = True
                manifest_fonts.pop(fid, None)
            removed.append(
                {
                    "id": fid,
                    "removed_managed_dir": removed_dir,
                    **sys_cleanup,
                }
            )

        write_font_manifest(root, manifest)
    return {"ok": True, "removed": removed, "not_found": not_found}


def fonts_status(
    cfg: dict[str, Any],
    proj_dir: Path,
    *,
    catalog: dict[str, Any] | None = None,
) -> dict[str, Any]:
    cat = catalog if catalog is not None else load_catalog()
    root = managed_fonts_dir(cfg)
    sys_dir = system_user_font_dir()
    manifest = read_font_manifest(root)
    manifest_fonts: dict[str, Any] = manifest.get("fonts") or {}
    dirs = font_search_dirs(cfg, proj_dir)
    index = build_font_index(dirs)
    known_families = {fam.lower() for entry in index for fam in (entry.get("families") or []) if fam}

    items: list[dict[str, Any]] = []
    managed_count = 0
    system_count = 0
    available_count = 0
    for entry in cat.get("fonts") or []:
        fid = str(entry["id"])
        raw_rec = manifest_fonts.get(fid)
        rec: dict[str, Any] = raw_rec if isinstance(raw_rec, dict) else {}
        managed_files = [m["path"] for m in (rec.get("files") or []) if m.get("path") and Path(m["path"]).is_file()]
        is_managed = bool(managed_files)
        sys_files = [p for p in (rec.get("system_files") or []) if p and Path(p).is_file()]
        is_system = bool(sys_files)
        families = [str(n) for n in (entry.get("family_names") or []) if n]
        is_available = is_managed or any(fam.lower() in known_families for fam in families)
        if is_managed:
            managed_count += 1
        if is_system:
            system_count += 1
        if is_available:
            available_count += 1
        items.append(
            {
                "id": fid,
                "display_name": entry.get("display_name"),
                "lang": entry.get("lang"),
                "category": entry.get("category"),
                "license": entry.get("license"),
                "source_mode": entry.get("source_mode"),
                "packs": entry.get("packs") or [],
                "managed": is_managed,
                "system_installed": is_system,
                "available": is_available,
            }
        )

    return {
        "ok": True,
        "managed_dir": str(root),
        "system_font_dir": str(sys_dir),
        "search_dirs": [str(d) for d in dirs],
        "counts": {
            "total": len(items),
            "managed": managed_count,
            "system_installed": system_count,
            "available": available_count,
        },
        "fonts": items,
    }
