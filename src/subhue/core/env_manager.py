from __future__ import annotations

import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import uuid
import zipfile
from pathlib import Path
from typing import Any

import httpx
from filelock import FileLock

from ..schema.response import EXIT_DEPENDENCY, SubhueError, log
from .config import expand_path
from .runner import ENV_GROUPS, MODEL_REGISTRY, env_dir, env_python, model_cache_dir

FFMPEG_DOWNLOADS = {
    "win32": {
        "url": "https://www.gyan.dev/ffmpeg/builds/ffmpeg-release-essentials.zip",
        "sha256_url": "https://www.gyan.dev/ffmpeg/builds/ffmpeg-release-essentials.zip.sha256",
        "binary": "ffmpeg.exe",
        "probe": "ffprobe.exe",
    },
    "darwin": {
        "url": "https://evermeet.cx/ffmpeg/getrelease/zip",
        "sha256_url": None,
        "binary": "ffmpeg",
        "probe": "ffprobe",
    },
    "linux": {
        "url": "https://johnvansickle.com/ffmpeg/releases/ffmpeg-release-amd64-static.tar.xz",
        "sha256_url": "https://johnvansickle.com/ffmpeg/releases/ffmpeg-release-amd64-static.tar.xz.sha256",
        "binary": "ffmpeg",
        "probe": "ffprobe",
    },
}

_SHA256_RE = re.compile(r"\b([0-9a-fA-F]{64})\b")


def sha256_file(path: str | Path) -> str:
    import hashlib

    hasher = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for block in iter(lambda: fh.read(1024 * 1024), b""):
            hasher.update(block)
    return hasher.hexdigest()


def parse_checksum_text(text: str) -> str | None:
    match = _SHA256_RE.search(text or "")
    return match.group(1).lower() if match else None


def verify_sha256_file(path: str | Path, expected: str) -> str:
    actual = sha256_file(path)
    if actual.lower() != expected.strip().lower():
        raise SubhueError(
            "FFMPEG_CHECKSUM_MISMATCH",
            "downloaded archive SHA-256 does not match expected checksum",
            exit_code=EXIT_DEPENDENCY,
            details={"expected": expected.strip().lower(), "actual": actual},
        )
    return actual


def _expected_ffmpeg_sha256(
    cfg: dict[str, Any],
    spec: dict[str, Any],
    *,
    explicit: str | None = None,
    fetch_remote: bool = True,
) -> str | None:
    if explicit:
        parsed = parse_checksum_text(explicit) or explicit.strip().lower()
        return parsed
    configured = cfg.get("binaries", {}).get("ffmpeg_sha256") or os.environ.get("SUBHUE_FFMPEG_SHA256")
    if configured:
        return parse_checksum_text(str(configured)) or str(configured).strip().lower()
    sha_url = spec.get("sha256_url") if fetch_remote else None
    if sha_url:
        try:
            resp = httpx.get(sha_url, follow_redirects=True, timeout=30.0)
            resp.raise_for_status()
            parsed = parse_checksum_text(resp.text)
            if parsed:
                return parsed
        except httpx.HTTPError as exc:
            raise SubhueError(
                "FFMPEG_CHECKSUM_FETCH_FAILED",
                f"failed to fetch ffmpeg SHA-256 checksum from {sha_url}: {exc}",
                exit_code=EXIT_DEPENDENCY,
                hint="check network connectivity or pin binaries.ffmpeg_sha256 in config.toml",
            ) from exc
        raise SubhueError(
            "FFMPEG_CHECKSUM_FETCH_FAILED",
            f"invalid SHA-256 checksum response from {sha_url}",
            exit_code=EXIT_DEPENDENCY,
        )
    return None


def detect_gpu() -> dict[str, Any]:
    info: dict[str, Any] = {"kind": "cpu", "cuda_version": None, "name": None, "mps": False}
    if platform.system() == "Darwin" and platform.machine() in {"arm64", "aarch64"}:
        info.update({"kind": "mps", "mps": True})
        return info
    smi = shutil.which("nvidia-smi")
    if not smi:
        return info
    try:
        proc = subprocess.run(
            [smi, "--query-gpu=name,driver_version", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=8,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            info["name"] = proc.stdout.strip().splitlines()[0].split(",")[0].strip()
        proc2 = subprocess.run(
            [smi],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=8,
        )
        import re

        m = re.search(r"CUDA\s+(?:UMD\s+)?Version:\s*([0-9]+\.[0-9]+)", proc2.stdout)
        if m:
            info.update({"kind": "cuda", "cuda_version": m.group(1)})
        elif info["name"]:
            info.update({"kind": "cuda", "cuda_version": "12.4"})
    except Exception:
        pass
    return info


def torch_index_for(cuda: str, detected: dict[str, Any]) -> str | None:
    if cuda == "cpu" or (cuda == "auto" and detected["kind"] != "cuda"):
        return "https://download.pytorch.org/whl/cpu"
    raw = str(cuda).strip().lower()
    cu_match = re.fullmatch(r"cu(\d{2})(\d)", raw)
    if cu_match:
        major = int(cu_match.group(1))
        minor = int(cu_match.group(2))
    else:
        version = raw if raw not in {"auto", "cu"} else (detected.get("cuda_version") or "12.4")
        parts = [p for p in str(version).split(".")[:2] if p.isdigit()]
        major = int(parts[0]) if parts else 12
        minor = int(parts[1]) if len(parts) > 1 else 0
    if major >= 13:
        tag = "cu130"
    elif (major, minor) >= (12, 6):
        tag = "cu126"
    elif (major, minor) >= (12, 4):
        tag = "cu124"
    else:
        tag = "cu121"
    return f"https://download.pytorch.org/whl/{tag}"


def _extra_pip_packages_for_env(extra: str, index_url: str | None) -> list[str]:
    """Return conditional runtime helper packages needed for the resolved CUDA tag."""
    if extra == "local-asr" and index_url and "/cu13" in index_url:
        # ctranslate2 wheels currently link cublas64_12.dll; pair torch+cu13x with CUDA 12 cuBLAS.
        return ["nvidia-cublas-cu12"]
    return []


def _cuda_lib_presence(python_path: str | None) -> dict[str, Any]:
    """Fast filesystem check for CUDA DLL/shared-library availability inside a venv."""
    if not python_path:
        return {}
    py = Path(python_path)
    venv_root = py.parent.parent
    site_packages = [
        venv_root / "Lib" / "site-packages",
        *venv_root.glob("lib/python*/site-packages"),
    ]
    cublas12 = False
    cublas13 = False
    cudnn9 = False
    for sp in site_packages:
        if not sp.is_dir():
            continue
        for candidate in (sp / "torch" / "lib", *sp.glob("nvidia/*/bin"), *sp.glob("nvidia/*/lib")):
            if not candidate.is_dir():
                continue
            if (candidate / "cublas64_12.dll").is_file() or any(candidate.glob("libcublas.so.12*")):
                cublas12 = True
            if (candidate / "cublas64_13.dll").is_file() or any(candidate.glob("libcublas.so.13*")):
                cublas13 = True
            if (candidate / "cudnn64_9.dll").is_file() or any(candidate.glob("libcudnn.so.9*")):
                cudnn9 = True
    return {
        "cublas12_bundled": cublas12,
        "cublas13_bundled": cublas13,
        "cudnn9_bundled": cudnn9,
    }


def probe_runtime_cuda(python_path: str | None, *, timeout: float = 25.0) -> dict[str, Any]:
    """Run a real Python probe inside a worker venv for PyTorch, CTranslate2, and ONNX Runtime CUDA."""
    if not python_path:
        return {"ok": False, "reason": "not_installed"}
    script = (
        "import json\n"
        "out = {}\n"
        "try:\n"
        "    import torch\n"
        "    out['torch'] = {\n"
        "        'version': torch.__version__,\n"
        "        'cuda_compiled': torch.version.cuda,\n"
        "        'cuda_available': torch.cuda.is_available(),\n"
        "        'device_name': torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,\n"
        "        'bf16_supported': torch.cuda.is_bf16_supported() if torch.cuda.is_available() else False,\n"
        "    }\n"
        "except Exception as exc:\n"
        "    out['torch_error'] = repr(exc)\n"
        "try:\n"
        "    import ctranslate2\n"
        "    cnt = ctranslate2.get_cuda_device_count()\n"
        "    out['ctranslate2'] = {\n"
        "        'version': ctranslate2.__version__,\n"
        "        'cuda_device_count': cnt,\n"
        "        'cuda_compute_types': sorted(ctranslate2.get_supported_compute_types('cuda')) if cnt > 0 else [],\n"
        "    }\n"
        "except ImportError:\n"
        "    pass\n"
        "except Exception as exc:\n"
        "    out['ctranslate2_error'] = repr(exc)\n"
        "try:\n"
        "    import onnxruntime as ort\n"
        "    out['onnxruntime'] = {'version': ort.__version__, 'providers': ort.get_available_providers()}\n"
        "except ImportError:\n"
        "    pass\n"
        "except Exception as exc:\n"
        "    out['onnxruntime_error'] = repr(exc)\n"
        "print(json.dumps(out, ensure_ascii=False))\n"
    )
    from .runner import worker_env_vars

    py = Path(python_path)
    env = worker_env_vars({}, "", py)
    creationflags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    try:
        proc = subprocess.run(
            [python_path, "-c", script],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=env,
            timeout=timeout,
            creationflags=creationflags,
        )
    except Exception as exc:
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
    if proc.returncode != 0:
        return {"ok": False, "returncode": proc.returncode, "stderr": proc.stderr[-500:].strip()}
    for line in reversed(proc.stdout.splitlines()):
        try:
            data = json.loads(line)
            if isinstance(data, dict):
                return {"ok": True, **data, **_cuda_lib_presence(python_path)}
        except json.JSONDecodeError:
            continue
    return {"ok": False, "error": "invalid probe JSON output"}


def env_status(cfg: dict[str, Any]) -> dict[str, Any]:
    entries = {}
    for name, group in ENV_GROUPS.items():
        python = env_python(cfg, name)
        root = env_dir(cfg, name)
        entries[name] = {
            "installed": python.is_file(),
            "path": str(root),
            "python": str(python) if python.is_file() else None,
            "packages": group["packages"],
            "size_mb": group["size_mb"],
            "cuda_libs": _cuda_lib_presence(str(python)) if python.is_file() else {},
        }
    bins = managed_bin_dir(cfg)
    return {
        "env_root": str(expand_path(cfg["models"]["env_root"])),
        "gpu": detect_gpu(),
        "groups": entries,
        "managed_ffmpeg": {
            "dir": str(bins),
            "ffmpeg": (bins / _bin_name("ffmpeg")).is_file(),
            "ffprobe": (bins / _bin_name("ffprobe")).is_file(),
        },
    }


def managed_bin_dir(cfg: dict[str, Any]) -> Path:
    return expand_path(cfg["models"]["env_root"]).parent / "bin"


def _bin_name(name: str) -> str:
    return f"{name}.exe" if os.name == "nt" else name


def _run(cmd: list[str], *, cwd: Path | None = None) -> None:
    log("$ " + " ".join(cmd))
    proc = subprocess.run(
        cmd,
        cwd=str(cwd) if cwd else None,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if proc.returncode != 0:
        raise SubhueError(
            "ENV_INSTALL_FAILED",
            f"command failed: {' '.join(cmd)}",
            exit_code=EXIT_DEPENDENCY,
            details={"stderr": proc.stderr[-2000:]},
        )


def _venv_python_version(python: Path) -> str | None:
    if not python.is_file():
        return None
    try:
        proc = subprocess.run(
            [str(python), "-c", "import sys; print(f'{sys.version_info[0]}.{sys.version_info[1]}')"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=15,
        )
        if proc.returncode == 0:
            return proc.stdout.strip() or None
    except Exception:
        return None
    return None


def install_env(cfg: dict[str, Any], extra: str, cuda: str = "auto") -> dict[str, Any]:
    if extra not in ENV_GROUPS:
        raise SubhueError(
            "UNKNOWN_ENV",
            f"unknown environment group: {extra}",
            details={"available": list(ENV_GROUPS)},
        )
    group = ENV_GROUPS[extra]
    root = env_dir(cfg, extra)
    root.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(root.parent / f".env_{extra}.lock"), timeout=1800):
        python = env_python(cfg, extra)
        target_py = str(group.get("python") or "")
        uv = shutil.which("uv")
        detected = detect_gpu()
        if target_py and uv and python.is_file():
            current_py = _venv_python_version(python)
            if current_py and current_py != target_py:
                log(f"recreating {extra} venv from Python {current_py} to {target_py}")
                shutil.rmtree(root)
        if not python.is_file():
            if uv:
                _run(["uv", "venv", str(root), "--python", target_py or sys.executable])
            else:
                _run([sys.executable, "-m", "venv", str(root)])
        index_url = torch_index_for(cuda, detected) if group.get("extra_index") == "torch" else None
        # Install torch* packages first so transitive deps reuse the CUDA wheel instead of pulling CPU torch.
        ordered_pkgs = [p for p in group["packages"] if p == "torch" or p.startswith("torch")] + [
            p for p in group["packages"] if not (p == "torch" or p.startswith("torch"))
        ]
        extra_pkgs = _extra_pip_packages_for_env(extra, index_url)
        ordered_pkgs.extend(p for p in extra_pkgs if p not in ordered_pkgs)
        for pkg in ordered_pkgs:
            spec = pkg
            if pkg == "audio-separator":
                spec = "audio-separator[gpu]" if index_url and "/cu" in index_url else "audio-separator[cpu]"
            if uv:
                cmd = ["uv", "pip", "install", "--python", str(python)]
                if index_url and (pkg == "torch" or pkg.startswith("torch")):
                    cmd += ["--index-url", index_url]
                cmd.append(spec)
                _run(cmd)
            else:
                cmd = [str(python), "-m", "pip", "install"]
                if index_url and (pkg == "torch" or pkg.startswith("torch")):
                    cmd += ["--index-url", index_url]
                cmd.append(spec)
                _run(cmd)
    return {
        "installed": True,
        "group": extra,
        "path": str(root),
        "gpu": detected,
        "torch_index": index_url,
        "packages": ordered_pkgs,
    }


def remove_env(cfg: dict[str, Any], extra: str) -> dict[str, Any]:
    if extra not in ENV_GROUPS:
        raise SubhueError(
            "UNKNOWN_ENV",
            f"unknown environment group: {extra}",
            details={"available": list(ENV_GROUPS)},
        )
    base = expand_path(cfg["models"]["env_root"]).resolve()
    root = env_dir(cfg, extra)
    if not root.resolve().is_relative_to(base):
        raise SubhueError(
            "INVALID_ENV_PATH",
            f"refusing to remove path outside env_root: {root}",
        )
    base.mkdir(parents=True, exist_ok=True)
    with FileLock(str(base / f".env_{extra}.lock"), timeout=1800):
        if root.is_dir():
            shutil.rmtree(root)
            return {"removed": True, "path": str(root)}
        return {"removed": False, "path": str(root)}


def install_portable_ffmpeg(
    cfg: dict[str, Any],
    *,
    archive_path: str | Path | None = None,
    expected_sha256: str | None = None,
) -> dict[str, Any]:
    key = "win32" if os.name == "nt" else ("darwin" if sys.platform == "darwin" else "linux")
    spec = FFMPEG_DOWNLOADS[key]
    bins = managed_bin_dir(cfg)
    bins.mkdir(parents=True, exist_ok=True)
    url = spec["url"]
    downloaded = archive_path is None
    with FileLock(str(bins / ".ffmpeg.lock"), timeout=600):
        tmp_dl_ctx: tempfile.TemporaryDirectory[str] | None = None
        try:
            if downloaded:
                if not url:
                    raise SubhueError(
                        "FFMPEG_INSTALL_FAILED",
                        f"no download url configured for platform {key}",
                        exit_code=EXIT_DEPENDENCY,
                    )
                tmp_dl_ctx = tempfile.TemporaryDirectory(prefix=".ffmpeg_", dir=bins)
                archive = Path(tmp_dl_ctx.name) / ("ffmpeg" + (".zip" if url.endswith(".zip") else ".tar.xz"))
                log(f"downloading ffmpeg from {url}")
                try:
                    with httpx.stream("GET", url, follow_redirects=True, timeout=120.0) as resp:
                        resp.raise_for_status()
                        with archive.open("wb") as fh:
                            for chunk in resp.iter_bytes(1024 * 512):
                                fh.write(chunk)
                except httpx.HTTPError as exc:
                    archive.unlink(missing_ok=True)
                    raise SubhueError(
                        "FFMPEG_DOWNLOAD_FAILED",
                        f"failed to download ffmpeg from {url}: {exc}",
                        exit_code=EXIT_DEPENDENCY,
                    ) from exc
            else:
                archive = Path(archive_path).expanduser()
                if not archive.is_file():
                    raise SubhueError(
                        "FFMPEG_ARCHIVE_NOT_FOUND",
                        f"archive not found: {archive}",
                        exit_code=EXIT_DEPENDENCY,
                    )
            expected = _expected_ffmpeg_sha256(cfg, spec, explicit=expected_sha256, fetch_remote=downloaded)
            if not expected:
                sidecar = archive.with_name(archive.name + ".sha256")
                if sidecar.is_file():
                    expected = parse_checksum_text(sidecar.read_text(encoding="utf-8", errors="replace"))
            checksum_verified = False
            if expected:
                actual_sha = verify_sha256_file(archive, expected)
                checksum_verified = True
            else:
                actual_sha = sha256_file(archive)
                log(f"warning: no published checksum available; computed sha256={actual_sha}")
            extracted: list[Path] = []
            if archive.suffix == ".zip":
                with zipfile.ZipFile(archive) as zf:
                    for member in zf.namelist():
                        name = Path(member).name
                        if name in {spec["binary"], spec["probe"]}:
                            target = bins / name
                            tmp_bin = bins / f".{name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp"
                            try:
                                with zf.open(member) as src, tmp_bin.open("wb") as dst:
                                    shutil.copyfileobj(src, dst)
                                os.replace(tmp_bin, target)
                            except BaseException:
                                tmp_bin.unlink(missing_ok=True)
                                raise
                            extracted.append(target)
            else:
                import tarfile

                with tarfile.open(archive) as tf:
                    for member in tf.getmembers():
                        name = Path(member.name).name
                        if member.isfile() and name in {spec["binary"], spec["probe"]}:
                            target = bins / name
                            src_file = tf.extractfile(member)
                            if src_file is None:
                                continue
                            tmp_bin = bins / f".{name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp"
                            try:
                                with src_file as src, tmp_bin.open("wb") as dst:
                                    shutil.copyfileobj(src, dst)
                                tmp_bin.chmod(0o755)
                                os.replace(tmp_bin, target)
                            except BaseException:
                                tmp_bin.unlink(missing_ok=True)
                                raise
                            extracted.append(target)
            if len(extracted) < 2:
                raise SubhueError(
                    "FFMPEG_INSTALL_FAILED",
                    "archive did not contain ffmpeg and ffprobe",
                    exit_code=EXIT_DEPENDENCY,
                )
        finally:
            if tmp_dl_ctx is not None:
                tmp_dl_ctx.cleanup()
    return {
        "installed": True,
        "binaries": [str(p) for p in extracted],
        "dir": str(bins),
        "sha256": actual_sha,
        "checksum_verified": checksum_verified,
    }


from .workers.common import _snapshot_complete


def models_status(cfg: dict[str, Any]) -> dict[str, Any]:
    cache = model_cache_dir(cfg)
    out = {}
    for name, spec in MODEL_REGISTRY.items():
        repo_dir = cache / ("models--" + spec["repo_id"].replace("/", "--"))
        snaps = repo_dir / "snapshots"
        has_snapshot = snaps.is_dir() and any(_snapshot_complete(p) for p in snaps.iterdir())
        out[name] = {
            "repo_id": spec["repo_id"],
            "env": spec["env"],
            "kind": spec["kind"],
            "cached": has_snapshot,
            "path": str(repo_dir),
        }
    return {"cache_dir": str(cache), "hf_endpoint": cfg["models"].get("hf_endpoint"), "models": out}


def pull_model(cfg: dict[str, Any], name: str) -> dict[str, Any]:
    spec = MODEL_REGISTRY.get(name)
    if not spec:
        raise SubhueError(
            "UNKNOWN_MODEL",
            f"unknown model: {name}",
            details={"available": list(MODEL_REGISTRY)},
        )
    python = env_python(cfg, spec["env"])
    if not python.is_file():
        raise SubhueError(
            "DEPENDENCY_MISSING",
            f"model {name} requires environment {spec['env']}",
            exit_code=EXIT_DEPENDENCY,
            hint=f"subhue env install {spec['env']} --cuda auto",
        )
    script = (
        "import sys, json; from huggingface_hub import snapshot_download; "
        "kw = {'repo_id': sys.argv[1], 'cache_dir': sys.argv[2]}; "
        "patterns = json.loads(sys.argv[3]); "
        "if_p = kw.__setitem__('allow_patterns', patterns) if patterns else None; "
        "p = snapshot_download(**kw); "
        "print(json.dumps({'path': p}))"
    )
    cache = model_cache_dir(cfg)
    cache.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    hf_endpoint = str(cfg.get("models", {}).get("hf_endpoint") or "").strip()
    if hf_endpoint:
        env.setdefault("HF_ENDPOINT", hf_endpoint)
    env.setdefault("HF_HUB_DISABLE_XET", "1")
    env["HF_HOME"] = str(cache)
    env["HF_HUB_CACHE"] = str(cache)
    env["PYTHONIOENCODING"] = "utf-8"
    allow_patterns = list(spec.get("allow_patterns") or [])
    safe_name = "".join(ch if (ch.isalnum() or ch in "-_.") else "_" for ch in name)
    with FileLock(str(cache / f".pull_{safe_name}.lock"), timeout=1800):
        proc = subprocess.run(
            [str(python), "-c", script, spec["repo_id"], str(cache), json.dumps(allow_patterns)],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=env,
        )
    if proc.returncode != 0:
        raise SubhueError(
            "MODEL_PULL_FAILED",
            f"failed to pull {name}",
            exit_code=EXIT_DEPENDENCY,
            details={"stderr": proc.stderr[-1500:]},
        )
    path = None
    for line in reversed(proc.stdout.splitlines()):
        try:
            parsed = json.loads(line)
            if isinstance(parsed, dict):
                path = parsed.get("path")
                break
        except Exception:
            continue
    return {"model": name, "repo_id": spec["repo_id"], "path": path, "cached": True}
