from __future__ import annotations

import gzip
import hashlib
import json
import os
import re
import threading
import time
import uuid
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from filelock import FileLock, Timeout

from .. import SCHEMA_VERSION
from ..schema.ir import TranscriptIR, migrate_ir
from ..schema.response import SubhueError
from .config import runs_dir as configured_runs_dir

STAGE_ORDER = [
    "01_raw",
    "02_proposed",
    "03_resolved",
    "04_aligned",
    "05_timed",
    "06_translated",
    "07_formatted",
]
STAGE_FILES = {stage: f"{stage}.json" for stage in STAGE_ORDER}
FX_PLAN_FILENAME = "fx_plan.json"


def now_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def safe_slug(name: str, limit: int = 24) -> str:
    text = re.sub(r"[^a-zA-Z0-9]+", "_", name).strip("_").lower()
    text = text.strip("_") or "video"
    return text[:limit].rstrip("_") or "video"


def file_fingerprint(path: str | Path, sample_bytes: int = 1024 * 1024) -> str:
    file_path = Path(path)
    size = file_path.stat().st_size
    hasher = hashlib.sha256()
    hasher.update(str(size).encode())
    with file_path.open("rb") as fh:
        hasher.update(fh.read(sample_bytes))
        if size > sample_bytes * 2:
            fh.seek(size // 2 - sample_bytes // 2)
            hasher.update(fh.read(sample_bytes))
        if size > sample_bytes:
            fh.seek(max(0, size - sample_bytes))
            hasher.update(fh.read(sample_bytes))
    return hasher.hexdigest()[:8]


def file_sha256(path: str | Path) -> str:
    hasher = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for block in iter(lambda: fh.read(1024 * 1024), b""):
            hasher.update(block)
    return hasher.hexdigest()


def _replace_with_retry(src: Path, dst: Path, *, attempts: int = 5) -> None:
    for attempt in range(attempts):
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            if attempt == attempts - 1:
                src.unlink(missing_ok=True)
                raise
            time.sleep(0.05 * (attempt + 1))


def write_text_atomic(path: Path, content: str, *, encoding: str = "utf-8", overwrite: bool = True) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp{os.getpid()}.{threading.get_ident()}.{uuid.uuid4().hex[:8]}")
    tmp.write_text(content, encoding=encoding)
    if overwrite:
        _replace_with_retry(tmp, path)
        return
    try:
        os.link(tmp, path)
    except FileExistsError:
        tmp.unlink(missing_ok=True)
        raise
    except OSError:
        if path.exists():
            tmp.unlink(missing_ok=True)
            raise FileExistsError(str(path))
        _replace_with_retry(tmp, path)
    else:
        tmp.unlink(missing_ok=True)


def write_json_atomic(path: Path, data: Any) -> None:
    write_text_atomic(path, json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8", overwrite=True)


def read_json(path: Path) -> Any:
    for attempt in range(5):
        try:
            return json.loads(path.read_text(encoding="utf-8-sig"))
        except PermissionError:
            if attempt == 4:
                raise
            time.sleep(0.05 * (attempt + 1))


def _max_seg_num(ir: TranscriptIR) -> int:
    nums = [int(m.group(1)) for s in ir.segments if (m := re.match(r"seg_(\d+)$", s.id))]
    return max(nums, default=0)


def _write_gzip_json_atomic(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(data, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    compressed = gzip.compress(payload, compresslevel=6)
    tmp = path.with_suffix(path.suffix + f".{os.getpid()}.{uuid.uuid4().hex[:6]}.tmp")
    tmp.write_bytes(compressed)
    _replace_with_retry(tmp, path)


def read_snapshot_json(path: Path) -> Any:
    """Read a JSON or gzip-compressed JSON snapshot."""
    if path.suffix == ".gz":
        return json.loads(gzip.decompress(path.read_bytes()).decode("utf-8"))
    return read_json(path)


class Workspace:
    def __init__(self, project_dir: Path, run_dir: Path) -> None:
        self.project_dir = project_dir
        self.run_dir = run_dir
        self._lock = FileLock(str(run_dir / ".lock"))
        self.manifest_path = run_dir / "manifest.json"
        self.manifest = read_json(self.manifest_path) if self.manifest_path.is_file() else {}

    @classmethod
    def create(
        cls,
        project_dir: str | Path,
        video_path: str | Path,
        *,
        run_name: str | None = None,
    ) -> Workspace:
        root = Path(project_dir).expanduser().resolve()
        video = Path(video_path).expanduser().resolve()
        fingerprint = file_fingerprint(video)
        base = f"{safe_slug(video.stem)}_{fingerprint}"
        if run_name:
            base = f"{base}_{safe_slug(run_name)}"
        runs_dir = configured_runs_dir(root)
        runs_dir.mkdir(parents=True, exist_ok=True)
        run_dir = runs_dir / base
        with FileLock(str(runs_dir / ".create.lock"), timeout=30.0):
            if run_name is None and not run_dir.exists() and runs_dir.is_dir():
                for candidate in runs_dir.iterdir():
                    mpath = candidate / "manifest.json"
                    if not mpath.is_file():
                        continue
                    try:
                        manifest = read_json(mpath)
                    except Exception:
                        continue
                    vinfo = manifest.get("video", {})
                    if vinfo.get("fingerprint") == fingerprint and not manifest.get("run_name"):
                        run_dir = candidate
                        break
            run_dir.mkdir(parents=True, exist_ok=True)
            with FileLock(str(run_dir / ".lock"), timeout=30.0):
                if not (run_dir / "manifest.json").is_file():
                    manifest = {
                        "schema_version": SCHEMA_VERSION,
                        "video": {
                            "path": str(video),
                            "name": video.name,
                            "fingerprint": fingerprint,
                            "slug": safe_slug(video.stem),
                        },
                        "run_name": run_name,
                        "media": None,
                        "stages": {},
                        "frozen": False,
                        "current_revision": 0,
                        "created_at": now_iso(),
                        "updated_at": now_iso(),
                    }
                    write_json_atomic(run_dir / "manifest.json", manifest)
        return cls(root, run_dir)

    @classmethod
    def find(
        cls,
        project_dir: str | Path,
        *,
        video_path: str | Path | None = None,
        work_dir: str | Path | None = None,
    ) -> Workspace:
        root = Path(project_dir).expanduser().resolve()
        if work_dir:
            wdir = Path(work_dir).expanduser()
            wdir = (root / wdir).resolve() if not wdir.is_absolute() else wdir.resolve()
            if not (wdir / "manifest.json").is_file():
                raise SubhueError("WORKSPACE_NOT_FOUND", f"no workspace manifest in {wdir}")
            # Bind project_dir to the owning folder when -w points into another dir's .subwork/runs/<run>.
            owner_root = root
            if (
                wdir.parent.name == "runs"
                and wdir.parent.parent.name == ".subwork"
                and wdir.parent.parent.parent.is_dir()
            ):
                owner_root = wdir.parent.parent.parent
            return cls(owner_root, wdir)
        if not video_path:
            raise SubhueError("USAGE", "either --for VIDEO or -w WORK_DIR is required")
        video = Path(video_path).expanduser()
        if not video.is_absolute() and not video.exists():
            candidate = root / video
            if candidate.exists():
                video = candidate
        video = video.resolve()
        if not video.exists():
            raise SubhueError("MEDIA_NOT_FOUND", f"video not found: {video}")
        fingerprint = file_fingerprint(video)
        runs_dir = configured_runs_dir(root)
        matches: list[Path] = []
        if runs_dir.is_dir():
            for candidate in runs_dir.iterdir():
                mpath = candidate / "manifest.json"
                if not mpath.is_file():
                    continue
                try:
                    manifest = read_json(mpath)
                except Exception:
                    continue
                if manifest.get("video", {}).get("fingerprint") == fingerprint:
                    matches.append(candidate)
        if not matches:
            raise SubhueError(
                "WORKSPACE_NOT_FOUND",
                "no workspace initialized for this video; run `subhue probe` first",
                hint=f"subhue probe {video}",
            )
        matches.sort(key=lambda p: p.stat().st_mtime, reverse=True)
        return cls(root, matches[0])

    def load_manifest(self) -> dict[str, Any]:
        if self.manifest_path.is_file():
            self.manifest = read_json(self.manifest_path)
        return self.manifest

    def save_manifest(self) -> None:
        self.manifest["updated_at"] = now_iso()
        write_json_atomic(self.manifest_path, self.manifest)

    @contextmanager
    def lock(self, timeout: float = 30.0) -> Generator[None, None, None]:
        try:
            self._lock.acquire(timeout=timeout)
        except Timeout as exc:
            raise SubhueError(
                "WORKSPACE_LOCKED",
                f"workspace busy: {self.run_dir}",
                hint="another subhue process is writing this workspace; wait or run `subhue status`",
            ) from exc
        try:
            yield
        finally:
            self._lock.release()

    def is_locked(self) -> bool:
        """Non-blocking probe whether another process holds this workspace lock."""
        try:
            self._lock.acquire(timeout=0.0)
        except Timeout:
            return True
        else:
            self._lock.release()
            return False

    @property
    def media(self) -> dict[str, Any] | None:
        return self.load_manifest().get("media")

    @property
    def fx_plan_path(self) -> Path:
        return self.run_dir / FX_PLAN_FILENAME

    def set_media(self, media: dict[str, Any]) -> None:
        with self.lock():
            self.load_manifest()
            self.manifest["media"] = media
            self.save_manifest()

    def stage_path(self, stage: str) -> Path:
        return self.run_dir / STAGE_FILES[stage]

    def has_stage(self, stage: str) -> bool:
        return self.stage_path(stage).is_file()

    def load_stage(self, stage: str) -> TranscriptIR:
        path = self.stage_path(stage)
        if not path.is_file():
            raise SubhueError(
                "STAGE_MISSING",
                f"stage {stage} not found in {self.run_dir}",
                details={"stage": stage},
            )
        raw = read_json(path)
        try:
            return migrate_ir(raw)
        except Exception as exc:
            raise SubhueError("SCHEMA_INVALID", f"invalid IR in {stage}: {exc}") from exc

    def latest_stage(self, candidates: list[str] | None = None) -> str | None:
        order = candidates or STAGE_ORDER
        for stage in reversed(order):
            if self.has_stage(stage):
                return stage
        return None

    def _upstream_hash(self, stage: str) -> str | None:
        idx = STAGE_ORDER.index(stage)
        for prev in reversed(STAGE_ORDER[:idx]):
            prev_path = self.stage_path(prev)
            if prev_path.is_file():
                return file_sha256(prev_path)
        return None

    def refresh_stale(self) -> dict[str, Any]:
        with self.lock():
            return self._refresh_stale_locked()

    def _refresh_stale_locked(self) -> dict[str, Any]:
        self.load_manifest()
        stages = self.manifest.setdefault("stages", {})
        prev_hash: str | None = None
        upstream_stale = False
        changed = False
        for stage in STAGE_ORDER:
            path = self.stage_path(stage)
            entry = stages.get(stage)
            if not path.is_file():
                if entry is not None and not entry.get("stale"):
                    entry["stale"] = True
                    changed = True
                continue
            actual = file_sha256(path)
            if entry is None:
                entry = {
                    "file": STAGE_FILES[stage],
                    "sha256": actual,
                    "upstream_hash": prev_hash,
                    "revision": self._stage_revision(path),
                    "stale": False,
                    "updated_at": now_iso(),
                }
                stages[stage] = entry
                changed = True
            stale = False
            if upstream_stale:
                stale = True
            if entry.get("sha256") != actual:
                stale = True
            if entry.get("upstream_hash") != prev_hash:
                stale = True
            if entry.get("stale") != stale:
                entry["stale"] = stale
                changed = True
            prev_hash = actual
            upstream_stale = stale
        if changed:
            self.save_manifest()
        return stages

    def write_stage(self, stage: str, ir: TranscriptIR, *, skip_downstream: bool = False) -> dict[str, Any]:
        with self.lock():
            self.load_manifest()
            path = self.stage_path(stage)
            stages = self.manifest.setdefault("stages", {})
            prev_sha = stages.get(stage, {}).get("sha256")
            write_json_atomic(path, ir.model_dump(mode="json"))
            sha = file_sha256(path)
            upstream = self._upstream_hash(stage)
            translated_count = sum(1 for s in ir.segments if any(v.strip() for v in s.translations.values()))
            stages[stage] = {
                "file": STAGE_FILES[stage],
                "sha256": sha,
                "upstream_hash": upstream,
                "revision": ir.revision,
                "stale": False,
                "translated_count": translated_count,
                "total_count": len(ir.segments),
                "updated_at": now_iso(),
            }
            next_num = max(int(self.manifest.get("next_seg_num") or 1), _max_seg_num(ir) + 1)
            self.manifest["next_seg_num"] = next_num
            if not skip_downstream and prev_sha != sha:
                idx = STAGE_ORDER.index(stage)
                for downstream in STAGE_ORDER[idx + 1 :]:
                    if downstream in stages:
                        stages[downstream]["stale"] = True
            self.manifest["current_revision"] = ir.revision
            self.save_manifest()
            return stages[stage]

    def next_seg_num(self) -> int:
        self.load_manifest()
        return max(1, int(self.manifest.get("next_seg_num") or 1))

    def record_next_seg_num(self, value: int) -> None:
        with self.lock():
            self.load_manifest()
            cur = max(1, int(self.manifest.get("next_seg_num") or 1))
            if value > cur:
                self.manifest["next_seg_num"] = int(value)
                self.save_manifest()

    def _stage_revision(self, path: Path) -> int:
        try:
            return int(read_json(path).get("revision", 0))
        except Exception:
            return 0

    def stage_info(self, stage: str) -> dict[str, Any]:
        self.refresh_stale()
        return self.manifest["stages"].get(stage, {})

    def check_not_stale(self, stages: list[str] | None = None) -> None:
        self.refresh_stale()
        stages = stages or STAGE_ORDER
        stale = [s for s in stages if self.has_stage(s) and self.manifest.get("stages", {}).get(s, {}).get("stale")]
        if stale:
            raise SubhueError(
                "STALE_SNAPSHOT",
                f"downstream snapshots are stale: {', '.join(stale)}",
                hint="re-run the affected stages or rollback upstream changes",
                details={"stale_stages": stale},
            )

    def patches_dir(self) -> Path:
        path = self.run_dir / "patches"
        path.mkdir(parents=True, exist_ok=True)
        return path

    def backup_stage(self, stage: str, prefix: str) -> str | None:
        """Save a safety snapshot of an existing stage before overwriting it."""
        path = self.stage_path(stage)
        if not path.is_file():
            return None
        stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
        backup_path = self.patches_dir() / f"{prefix}_{stamp}_{uuid.uuid4().hex[:6]}.before.json"
        write_json_atomic(backup_path, read_json(path))
        return str(backup_path)

    def list_patch_revs(self) -> list[int]:
        revs: list[int] = []
        for f in self.patches_dir().glob("rev_*.json"):
            if f.name.endswith(".before.json"):
                continue
            m = re.match(r"rev_(\d+)\.json$", f.name)
            if m:
                revs.append(int(m.group(1)))
        return sorted(revs)

    def find_before_snapshot(self, rev: int) -> Path | None:
        pdir = self.patches_dir()
        for name in (f"rev_{rev:04d}.before.json.gz", f"rev_{rev:04d}.before.json"):
            cand = pdir / name
            if cand.is_file():
                return cand
        return None

    def record_patch(
        self,
        rev: int,
        request: dict[str, Any],
        before_ir: TranscriptIR,
        after_ir: TranscriptIR,
        *,
        target_stage: str,
    ) -> Path:
        pdir = self.patches_dir()
        if self.find_before_snapshot(rev) is None:
            _write_gzip_json_atomic(pdir / f"rev_{rev:04d}.before.json.gz", before_ir.model_dump(mode="json"))
        log = {
            "rev": rev,
            "created_at": now_iso(),
            "target_stage": target_stage,
            "base_revision": request.get("base_revision"),
            "mode": request.get("mode"),
            "operations": request.get("operations", []),
            "before_revision": before_ir.revision,
            "after_revision": after_ir.revision,
            "before_sha256": hashlib.sha256(before_ir.model_dump_json().encode()).hexdigest(),
            "after_sha256": hashlib.sha256(after_ir.model_dump_json().encode()).hexdigest(),
        }
        log_path = pdir / f"rev_{rev:04d}.json"
        write_json_atomic(log_path, log)
        return log_path

    def rollback(self, target_stage: str, to_rev: int) -> TranscriptIR:
        revs = self.list_patch_revs()
        if not revs:
            raise SubhueError("NO_PATCHES", "no patch history to rollback")
        candidate = self.find_before_snapshot(to_rev + 1)
        if to_rev not in revs and to_rev not in {0} and candidate is None:
            raise SubhueError(
                "REVISION_NOT_FOUND",
                f"cannot rollback to rev {to_rev}; available revs: {revs}",
            )
        pdir = self.patches_dir()
        if candidate is not None:
            raw = read_snapshot_json(candidate)
        else:
            current = self.load_stage(target_stage)
            if current.revision != to_rev:
                raise SubhueError(
                    "REVISION_NOT_FOUND",
                    f"no stored state for rev {to_rev}",
                )
            return current
        ir = migrate_ir(raw)
        ir.revision = to_rev
        keep = {r for r in revs if r <= to_rev}
        for f in pdir.iterdir():
            m = re.match(r"rev_(\d+)\.(before\.)?json(\.gz)?$", f.name)
            if not m:
                continue
            num = int(m.group(1))
            if num > to_rev or (num == to_rev + 1 and m.group(2)) or num not in keep and not m.group(2):
                f.unlink(missing_ok=True)
        return ir

    def all_workspaces(self) -> list[Workspace]:
        runs_dir = configured_runs_dir(self.project_dir)
        out: list[Workspace] = []
        if runs_dir.is_dir():
            for candidate in sorted(runs_dir.iterdir()):
                if (candidate / "manifest.json").is_file():
                    out.append(Workspace(self.project_dir, candidate))
        return out

    def cleanup_part_files(self) -> list[str]:
        removed: list[str] = []
        for pattern in ("**/*.part", "**/*.tmp*"):
            for f in self.run_dir.glob(pattern):
                if f.is_file():
                    try:
                        f.unlink()
                        removed.append(str(f))
                    except OSError:
                        pass
        return removed

    def storage_breakdown(self) -> dict[str, int]:
        """Compute byte usage grouped by retention tier for this workspace."""
        total = path_size_bytes(self.run_dir)
        scratch = sum(path_size_bytes(self.run_dir / name) for name in SCRATCH_DIRS)
        for pattern in ("**/*.part", "**/*.tmp*"):
            for f in self.run_dir.glob(pattern):
                if f.is_file() and not any((self.run_dir / name) in f.parents for name in SCRATCH_DIRS):
                    scratch += path_size_bytes(f)
        media = sum(path_size_bytes(p) for p in self.media_cache_targets())
        stems = path_size_bytes(self.run_dir / "stems")
        meta = path_size_bytes(self.run_dir / "chunks" / "meta")
        state = max(0, total - scratch - media - stems - meta)
        return {
            "total_bytes": total,
            "scratch_bytes": scratch,
            "media_bytes": media,
            "stems_bytes": stems,
            "meta_cache_bytes": meta,
            "state_bytes": state,
        }

    def media_cache_targets(self) -> list[Path]:
        """Return disposable L1 media-slice directories/files (preserving JSON metadata caches)."""
        targets: list[Path] = []
        for rel in (Path("chunks") / "media", Path("review_clips")):
            p = self.run_dir / rel
            if p.exists():
                targets.append(p)
        for legacy_dir in (self.run_dir / "chunks", self.run_dir / "chunks" / "host_agent"):
            if not legacy_dir.is_dir():
                continue
            for entry in sorted(legacy_dir.iterdir()):
                if not entry.is_file():
                    continue
                if is_disposable_media_file(entry):
                    targets.append(entry)
        return targets

    def scratch_targets(self) -> list[Path]:
        """Return L0 transient scratch dirs and `.part`/`.tmp*` files."""
        targets: list[Path] = []
        for name in SCRATCH_DIRS:
            p = self.run_dir / name
            if p.exists():
                targets.append(p)
        for pattern in ("**/*.part", "**/*.tmp*"):
            for f in sorted(self.run_dir.glob(pattern)):
                if f.is_file() and not any((self.run_dir / name) in f.parents for name in SCRATCH_DIRS):
                    targets.append(f)
        return targets

    def preserved_capabilities(self, removed_levels: set[str]) -> list[str]:
        """Describe what can still be re-run without starting over."""
        caps: list[str] = []
        if "all" in removed_levels:
            return caps
        if self.has_stage("01_raw") or self.has_stage("05_timed"):
            caps.append("retranslate_and_restyle_without_asr")
        if self.has_stage("06_translated") or self.has_stage("07_formatted"):
            caps.append("reexport_remux_reburn_without_retranslation")
        if (self.run_dir / "chunks" / "meta").is_dir() or (self.run_dir / "chunks" / "index.json").is_file():
            caps.append("resume_cached_asr_chunks")
        if (self.run_dir / "stems" / "vocals_stereo.wav").is_file() and "stems" not in removed_levels:
            caps.append("realign_with_cached_vocal_stem")
        return caps

    def prune_empty_chunk_dirs(self) -> None:
        for rel in (
            Path("chunks") / "media" / "host_agent",
            Path("chunks") / "media",
            Path("chunks") / "host_agent",
            Path("chunks"),
        ):
            d = self.run_dir / rel
            if d.is_dir():
                try:
                    if not any(d.iterdir()):
                        d.rmdir()
                except OSError:
                    pass


SCRATCH_DIRS = ("burn_stage", "burn_stage_preview", "mux_fonts")
DISPOSABLE_MEDIA_EXTS = {
    ".wav",
    ".m4a",
    ".mp4",
    ".mkv",
    ".webm",
    ".mov",
    ".mp3",
    ".flac",
    ".ogg",
    ".png",
    ".jpg",
    ".jpeg",
    ".webp",
}


def is_disposable_media_file(path: Path) -> bool:
    name = path.name.lower()
    if name.endswith(".wav.sig.json"):
        return True
    return path.suffix.lower() in DISPOSABLE_MEDIA_EXTS


def path_size_bytes(path: Path) -> int:
    if not path.exists():
        return 0
    if path.is_file():
        try:
            return path.stat().st_size
        except OSError:
            return 0
    total = 0
    for item in path.rglob("*"):
        if item.is_file():
            try:
                total += item.stat().st_size
            except OSError:
                pass
    return total


def newest_mtime(path: Path) -> float:
    if not path.exists():
        return 0.0
    if path.is_file():
        try:
            return path.stat().st_mtime
        except OSError:
            return 0.0
    latest = 0.0
    for item in path.rglob("*"):
        try:
            mt = item.stat().st_mtime
        except OSError:
            continue
        latest = max(latest, mt)
    if latest == 0.0:
        try:
            latest = path.stat().st_mtime
        except OSError:
            return 0.0
    return latest
