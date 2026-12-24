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
    path = workspace_dir / "chunks"
    path.mkdir(parents=True, exist_ok=True)
    return path


def load_cache_index(workspace_dir: Path) -> dict[str, Any]:
    path = cache_dir(workspace_dir) / "index.json"
    return read_json(path) if path.is_file() else {}


def save_cache_index(workspace_dir: Path, data: dict[str, Any]) -> None:
    write_json_atomic(cache_dir(workspace_dir) / "index.json", data)


def get_cached(workspace_dir: Path, key: str) -> dict[str, Any] | None:
    index = load_cache_index(workspace_dir)
    entry = index.get(key)
    if not entry:
        return None
    path = cache_dir(workspace_dir) / entry["file"]
    if not path.is_file():
        return None
    return read_json(path)


def put_cached(workspace_dir: Path, key: str, data: dict[str, Any]) -> None:
    cdir = cache_dir(workspace_dir)
    filename = f"{hashlib.sha256(key.encode()).hexdigest()[:16]}.json"
    write_json_atomic(cdir / filename, data)
    lock = FileLock(str(cdir / ".index.lock"), timeout=15)
    with lock:
        index = load_cache_index(workspace_dir)
        index[key] = {"file": filename}
        save_cache_index(workspace_dir, index)
