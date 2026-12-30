"""Download or verify cached multilingual TTS test fixtures (stdlib only)."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import tarfile
import tempfile
import urllib.request
from pathlib import Path

DEFAULT_CACHE_DIR = Path.home() / ".cache" / "subhue" / "fixtures"
META_NAME = "manifest.generated.json"


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _safe_extract_tar(archive: Path, dest_dir: Path) -> list[Path]:
    dest_root = dest_dir.resolve()
    dest_root.mkdir(parents=True, exist_ok=True)
    extracted: list[Path] = []
    with tarfile.open(archive, "r:*") as tf:
        for member in tf.getmembers():
            if member.issym() or member.islnk() or member.isdev():
                raise ValueError(f"Refusing unsafe tar entry: {member.name}")
            if not member.isfile():
                continue
            target = (dest_root / member.name).resolve()
            if dest_root not in target.parents:
                raise ValueError(f"Refusing path traversal entry: {member.name}")
            target.parent.mkdir(parents=True, exist_ok=True)
            src = tf.extractfile(member)
            if src is None:
                continue
            with src, target.open("wb") as out:
                shutil.copyfileobj(src, out)
            extracted.append(target)
    return extracted


def _verify_dir(dest_dir: Path) -> dict[str, object]:
    meta_path = dest_dir / META_NAME
    if not meta_path.is_file():
        raise FileNotFoundError(f"Missing {meta_path}; generate locally or download with --url.")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    files = list(meta.get("files") or [])
    if not files:
        raise ValueError(f"{meta_path} lists no files")
    missing: list[str] = []
    mismatched: list[str] = []
    for entry in files:
        rel = str(entry["file"])
        path = (dest_dir / rel).resolve()
        if dest_dir.resolve() not in path.parents or not path.is_file():
            missing.append(rel)
            continue
        expected = str(entry.get("sha256") or "").lower()
        actual = _sha256_file(path)
        if expected and actual != expected:
            mismatched.append(rel)
    if missing or mismatched:
        raise ValueError(f"Fixture verification failed (missing={missing}, mismatched={mismatched})")
    return {"ok": True, "dir": str(dest_dir), "model": meta.get("model"), "count": len(files)}


def fetch_and_extract(url: str, dest_dir: Path, expected_sha256: str | None = None) -> dict[str, object]:
    if not url.startswith(("https://", "http://")):
        raise ValueError(f"Unsupported fixture URL scheme: {url}")
    with tempfile.TemporaryDirectory(prefix="subhue-fixtures-") as tmp:
        archive = Path(tmp) / "fixtures.tar.gz"
        urllib.request.urlretrieve(url, archive)
        actual_sha = _sha256_file(archive)
        if expected_sha256 and actual_sha != expected_sha256.strip().lower():
            raise ValueError(f"Archive sha256 mismatch: expected {expected_sha256}, got {actual_sha}")
        _safe_extract_tar(archive, dest_dir)
    result = _verify_dir(dest_dir)
    result["archive_sha256"] = actual_sha
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default=os.environ.get("SUBHUE_FIXTURES_URL"), help="Release asset tarball URL.")
    parser.add_argument("--sha256", default=os.environ.get("SUBHUE_FIXTURES_SHA256"), help="Expected tarball SHA256.")
    parser.add_argument("--dest", type=Path, default=DEFAULT_CACHE_DIR, help="Local cache directory.")
    parser.add_argument("--verify-only", action="store_true", help="Only verify already-cached fixtures.")
    args = parser.parse_args()

    dest = args.dest.resolve()
    if args.verify_only or not args.url:
        result = _verify_dir(dest)
    else:
        result = fetch_and_extract(args.url, dest, expected_sha256=args.sha256)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
