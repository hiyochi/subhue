from __future__ import annotations

import hashlib
import json
import os
import tempfile
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from filelock import FileLock

from .workspace import read_json, write_json_atomic


def cache_id(*parts: Any) -> str:
    payload = json.dumps(parts, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]


def path_lock(path: Path, *, timeout: float = 15.0) -> FileLock:
    """Return a cross-process FileLock sibling for the given target file path."""
    path.parent.mkdir(parents=True, exist_ok=True)
    return FileLock(str(path.with_name(f".{path.name}.lock")), timeout=timeout)


def merge_json_locked(path: Path, updates: dict[str, Any], *, timeout: float = 15.0) -> dict[str, Any]:
    """Safely merge top-level keys into a JSON dict file under a cross-process FileLock."""
    with path_lock(path, timeout=timeout):
        data: dict[str, Any] = {}
        if path.is_file():
            try:
                raw = read_json(path)
                if isinstance(raw, dict):
                    data = raw
            except Exception:
                data = {}
        data.update(updates)
        write_json_atomic(path, data)
        return data


def append_json_list_locked(path: Path, item: Any, *, timeout: float = 15.0) -> list[Any]:
    """Safely append an entry to a JSON list file under a cross-process FileLock."""
    with path_lock(path, timeout=timeout):
        entries: list[Any] = []
        if path.is_file():
            try:
                raw = read_json(path)
                if isinstance(raw, list):
                    entries = raw
            except Exception:
                entries = []
        entries.append(item)
        write_json_atomic(path, entries)
        return entries


@contextmanager
def atomic_media_output(path: Path) -> Generator[Path]:
    """Publish encoded media only after the encoder finishes successfully."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".encode_", dir=path.parent) as temp:
        staged = Path(temp) / path.name
        yield staged
        if not staged.is_file() or staged.stat().st_size == 0:
            from ..schema.response import SubhueError

            raise SubhueError("MEDIA_OUTPUT_EMPTY", f"encoder produced no media for {path.name}")
        os.replace(staged, path)


def hash_file(path: str | Path) -> str:
    hasher = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for block in iter(lambda: fh.read(1024 * 1024), b""):
            hasher.update(block)
    return hasher.hexdigest()


def stem_vocals_path(workspace_dir: Path) -> Path:
    stems = workspace_dir / "stems"
    stems.mkdir(parents=True, exist_ok=True)
    return stems / "vocals_stereo.wav"


def cache_dir(workspace_dir: Path) -> Path:
    """Reusable JSON metadata cache directory (L2, preserved by media cleanup)."""
    path = workspace_dir / "chunks" / "meta"
    path.mkdir(parents=True, exist_ok=True)
    return path


def legacy_cache_dir(workspace_dir: Path) -> Path:
    return workspace_dir / "chunks"


def media_chunks_dir(workspace_dir: Path) -> Path:
    """Disposable encoded media slices directory (L1, safe to clean after delivery)."""
    path = workspace_dir / "chunks" / "media"
    path.mkdir(parents=True, exist_ok=True)
    return path


def gemini_state_path(workspace_dir: Path) -> Path:
    return cache_dir(workspace_dir) / "gemini_state.json"


def find_gemini_state_path(workspace_dir: Path) -> Path | None:
    new_path = workspace_dir / "chunks" / "meta" / "gemini_state.json"
    if new_path.is_file():
        return new_path
    legacy = workspace_dir / "chunks" / "gemini_state.json"
    if legacy.is_file():
        return legacy
    return None


def find_media_chunk_file(workspace_dir: Path, *names: str) -> Path | None:
    for base in (workspace_dir / "chunks" / "media", workspace_dir / "chunks"):
        for name in names:
            cand = base / name
            if cand.is_file():
                return cand
    return None


def load_cache_index(workspace_dir: Path) -> dict[str, Any]:
    path = cache_dir(workspace_dir) / "index.json"
    if path.is_file():
        return read_json(path)
    legacy = legacy_cache_dir(workspace_dir) / "index.json"
    if legacy.is_file():
        return read_json(legacy)
    return {}


def save_cache_index(workspace_dir: Path, data: dict[str, Any]) -> None:
    write_json_atomic(cache_dir(workspace_dir) / "index.json", data)


def get_cached(workspace_dir: Path, key: str) -> dict[str, Any] | None:
    for base in (cache_dir(workspace_dir), legacy_cache_dir(workspace_dir)):
        idx_path = base / "index.json"
        if not idx_path.is_file():
            continue
        index = read_json(idx_path)
        entry = index.get(key)
        if not entry:
            continue
        path = base / entry["file"]
        if path.is_file():
            return read_json(path)
    return None


def put_cached(workspace_dir: Path, key: str, data: dict[str, Any]) -> None:
    cdir = cache_dir(workspace_dir)
    filename = f"{hashlib.sha256(key.encode()).hexdigest()[:16]}.json"
    write_json_atomic(cdir / filename, data)
    lock = FileLock(str(cdir / ".index.lock"), timeout=15)
    with lock:
        idx_path = cdir / "index.json"
        index = read_json(idx_path) if idx_path.is_file() else {}
        index[key] = {"file": filename}
        save_cache_index(workspace_dir, index)


def shared_shots_cache_path(
    project_dir: Path,
    *,
    fingerprint: str | None = None,
    size: int = 0,
    mtime_ns: int = 0,
    threshold: float = 5.0,
    scale_width: int = 320,
    fps: float | None = 10.0,
) -> Path:
    from .config import runs_dir as configured_runs_dir

    rdir = configured_runs_dir(project_dir)
    shots_dir = rdir.parent / "cache" / "shots"
    shots_dir.mkdir(parents=True, exist_ok=True)
    key = cache_id(
        {
            "v": 1,
            "fingerprint": fingerprint or "",
            "size": int(size),
            "mtime_ns": int(mtime_ns),
            "threshold": round(float(threshold), 3),
            "scale_width": int(scale_width),
            "fps": round(float(fps), 3) if (fps is not None and fps > 0) else 0.0,
        }
    )
    return shots_dir / f"{key}.json"


def load_shared_shots(
    project_dir: Path,
    *,
    fingerprint: str | None = None,
    size: int = 0,
    mtime_ns: int = 0,
    threshold: float = 5.0,
    scale_width: int = 320,
    fps: float | None = 10.0,
) -> list[int] | None:
    if not fingerprint and size <= 0:
        return None
    path = shared_shots_cache_path(
        project_dir,
        fingerprint=fingerprint,
        size=size,
        mtime_ns=mtime_ns,
        threshold=threshold,
        scale_width=scale_width,
        fps=fps,
    )
    if not path.is_file():
        return None
    try:
        raw = read_json(path)
    except Exception:
        return None
    if not isinstance(raw, dict):
        return None
    pts = raw.get("points")
    if not isinstance(pts, list):
        return None
    try:
        return [int(x) for x in pts]
    except (TypeError, ValueError):
        return None


def save_shared_shots(
    project_dir: Path,
    points: list[int],
    *,
    fingerprint: str | None = None,
    size: int = 0,
    mtime_ns: int = 0,
    threshold: float = 5.0,
    scale_width: int = 320,
    fps: float | None = 10.0,
) -> Path | None:
    if not fingerprint and size <= 0:
        return None
    try:
        path = shared_shots_cache_path(
            project_dir,
            fingerprint=fingerprint,
            size=size,
            mtime_ns=mtime_ns,
            threshold=threshold,
            scale_width=scale_width,
            fps=fps,
        )
        write_json_atomic(
            path,
            {
                "fingerprint": fingerprint,
                "size": int(size),
                "mtime_ns": int(mtime_ns),
                "threshold": float(threshold),
                "scale_width": int(scale_width),
                "fps": float(fps) if (fps is not None and fps > 0) else None,
                "points": [int(x) for x in points],
            },
        )
        return path
    except Exception:
        return None
