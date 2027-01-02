from __future__ import annotations

import atexit
import json
import os
import subprocess
import threading
from pathlib import Path
from typing import Any

from ..schema.response import (
    EXIT_DEPENDENCY,
    EXIT_NETWORK,
    EXIT_POLICY,
    SubhueError,
    dependency_missing,
)
from .config import expand_path
from .sanitize import redact_text

WORKER_SCRIPT = Path(__file__).with_name("worker.py")

ENV_GROUPS: dict[str, dict[str, Any]] = {
    "align-qwen": {
        "packages": ["qwen-asr", "torch", "onnxruntime"],
        "size_mb": "2500",
        "extra_index": "torch",
        "degrade": "linear interpolation with coarse timestamps",
    },
    "align-ctc": {
        "packages": ["torch", "torchaudio", "soundfile", "numpy"],
        "size_mb": "1800",
        "extra_index": "torch",
        "degrade": "linear interpolation with coarse timestamps",
    },
    "local-asr": {
        "packages": [
            "torch",
            "torchaudio",
            "faster-whisper",
            "av<19",  # PyAV 19 removed metadata_errors used by faster-whisper <=1.2.1
            "funasr",
            "onnxruntime",
            "transformers>=5.27.0",
            "soundfile",
        ],
        "size_mb": "4000",
        "extra_index": "torch",
        "degrade": "cloud provider requiring an API key",
    },
    "vocal-sep": {
        "packages": ["torch", "torchaudio", "numpy", "soundfile", "audioread", "demucs", "audio-separator"],
        "size_mb": "3200",
        "extra_index": "torch",
        "python": "3.13",
        "degrade": "skip vocal separation and align the mixed track",
    },
}

MODEL_REGISTRY: dict[str, dict[str, Any]] = {
    "qwen3-aligner": {
        "repo_id": "Qwen/Qwen3-ForcedAligner-0.6B",
        "env": "align-qwen",
        "kind": "aligner",
    },
    "qwen3-asr": {"repo_id": "Qwen/Qwen3-ASR-0.6B", "env": "align-qwen", "kind": "asr"},
    "qwen3-asr-0.6b": {"repo_id": "Qwen/Qwen3-ASR-0.6B", "env": "align-qwen", "kind": "asr"},
    "qwen3-asr-1.7b": {"repo_id": "Qwen/Qwen3-ASR-1.7B", "env": "align-qwen", "kind": "asr"},
    "faster-whisper-small": {
        "repo_id": "Systran/faster-whisper-small",
        "env": "local-asr",
        "kind": "asr",
    },
    "faster-whisper-large-v3": {
        "repo_id": "Systran/faster-whisper-large-v3",
        "env": "local-asr",
        "kind": "asr",
    },
    "faster-whisper-large-v3-turbo": {
        "repo_id": "mobiuslabsgmbh/faster-whisper-large-v3-turbo",
        "env": "local-asr",
        "kind": "asr",
    },
    "funasr-paraformer-zh": {
        "repo_id": "funasr/paraformer-zh",
        "env": "local-asr",
        "kind": "asr",
    },
    "funasr-fsmn-vad": {
        "repo_id": "funasr/fsmn-vad",
        "env": "local-asr",
        "kind": "vad",
    },
    "funasr-campplus": {
        "repo_id": "funasr/campplus",
        "env": "local-asr",
        "kind": "diarize",
    },
    "wespeaker-resnet293": {
        "repo_id": "Wespeaker/wespeaker-voxceleb-resnet293-LM",
        "env": "local-asr",
        "kind": "diarize",
        "allow_patterns": ["config.yaml", "voxceleb_resnet293_LM.onnx"],
    },
    "nemotron-3-diarization": {
        "repo_id": "nvidia/Nemotron-3-Diarization",
        "env": "local-asr",
        "kind": "diarize",
    },
    "moss-transcribe-diarize": {
        "repo_id": "OpenMOSS-Team/MOSS-Transcribe-Diarize",
        "env": "local-asr",
        "kind": "asr",
    },
    "fun-asr-nano-2512": {
        "repo_id": "FunAudioLLM/Fun-ASR-Nano-2512-hf",
        "env": "local-asr",
        "kind": "asr",
    },
    "kanaria": {
        "repo_id": "Parakeet-Inc/kanaria",
        "env": "local-asr",
        "kind": "asr",
        "allow_patterns": [
            "onnx/v1_0/encoder.q8.onnx",
            "onnx/v1_0/decoder.onnx",
            "onnx/v1_0/joiner.onnx",
            "onnx/v1_0/model.json",
            "onnx/v1_0/tokens.txt",
        ],
    },
    "haas-ja-v1.5-int8": {
        "repo_id": "third-intelligence/Haas-ja-v1.5-ONNX",
        "env": "local-asr",
        "kind": "asr",
        "allow_patterns": ["Haas-ja-v1.5-int8/*"],
    },
    "cohere-transcribe-2.0": {
        "repo_id": "CohereLabs/cohere-transcribe-2.0",
        "env": "local-asr",
        "kind": "asr",
    },
    "cohere-transcribe-2.0-nano": {
        "repo_id": "CohereLabs/cohere-transcribe-2.0-nano",
        "env": "local-asr",
        "kind": "asr",
    },
    "silero-vad": {
        "repo_id": "onnx-community/silero-vad",
        "env": "align-qwen",
        "kind": "vad",
    },
    "punct-multilingual-small": {
        "repo_id": "Horizon-Labs/punctuation-restoration-small",
        "env": "align-qwen",
        "kind": "sbd",
        "allow_patterns": [
            "LICENSE",
            "NOTICE",
            "config.json",
            "special_tokens_map.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "onnx/model_quantized.onnx",
        ],
    },
    "punct-multilingual-base": {
        "repo_id": "Horizon-Labs/punctuation-restoration-base",
        "env": "align-qwen",
        "kind": "sbd",
        "allow_patterns": [
            "LICENSE",
            "NOTICE",
            "config.json",
            "special_tokens_map.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "onnx/model_quantized.onnx",
        ],
    },
}


def env_root(cfg: dict[str, Any]) -> Path:
    return expand_path(cfg["models"]["env_root"])


def env_dir(cfg: dict[str, Any], extra: str) -> Path:
    return env_root(cfg) / extra


def env_python(cfg: dict[str, Any], extra: str) -> Path:
    root = env_dir(cfg, extra)
    if os.name == "nt":
        return root / "Scripts" / "python.exe"
    return root / "bin" / "python"


def model_cache_dir(cfg: dict[str, Any]) -> Path:
    return expand_path(cfg["models"]["cache_dir"])


def extra_cuda_lib_dirs(python: Path) -> list[Path]:
    """Discover bundled CUDA library directories (nvidia/*/bin|lib and torch/lib) in a venv."""
    venv_root = python.parent.parent
    site_packages = [
        venv_root / "Lib" / "site-packages",
        *venv_root.glob("lib/python*/site-packages"),
    ]
    dirs: list[Path] = []
    seen: set[str] = set()
    for sp in site_packages:
        if not sp.is_dir():
            continue
        candidates = (
            (*sorted(sp.glob("nvidia/*/bin")), sp / "torch" / "lib")
            if os.name == "nt"
            else (*sorted(sp.glob("nvidia/*/lib")), sp / "torch" / "lib")
        )
        for d in candidates:
            if d.is_dir():
                key = os.path.normcase(str(d.resolve()))
                if key not in seen:
                    seen.add(key)
                    dirs.append(d)
    return dirs


def worker_env_vars(cfg: dict[str, Any], _extra: str, python: Path) -> dict[str, str]:
    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    models_cfg = cfg.get("models", {}) if isinstance(cfg, dict) else {}
    hf_endpoint = str(models_cfg.get("hf_endpoint") or "").strip()
    if hf_endpoint:
        env.setdefault("HF_ENDPOINT", hf_endpoint)
    if models_cfg.get("cache_dir"):
        cache_dir = str(model_cache_dir(cfg))
        env["HF_HOME"] = cache_dir
        env["HF_HUB_CACHE"] = cache_dir
        env["SUBHUE_MODEL_CACHE"] = cache_dir
    lib_dirs = [str(d) for d in extra_cuda_lib_dirs(python)]
    if lib_dirs:
        if os.name == "nt":
            existing = env.get("PATH", "")
            env["PATH"] = os.pathsep.join([*lib_dirs, existing]) if existing else os.pathsep.join(lib_dirs)
        else:
            existing = env.get("LD_LIBRARY_PATH", "")
            env["LD_LIBRARY_PATH"] = os.pathsep.join([*lib_dirs, existing]) if existing else os.pathsep.join(lib_dirs)
    return env


def _worker_keepalive_enabled(cfg: dict[str, Any]) -> bool:
    env_val = str(os.environ.get("SUBHUE_WORKER_KEEPALIVE") or "").strip().lower()
    if env_val in {"1", "true", "yes", "on"}:
        return True
    if env_val in {"0", "false", "no", "off"}:
        return False
    models_cfg = cfg.get("models", {}) if isinstance(cfg, dict) else {}
    return bool(models_cfg.get("worker_keepalive"))


_WORKER_POOL_LOCK = threading.Lock()
_WORKER_POOL: dict[tuple[str, str, str, str], subprocess.Popen[bytes]] = {}


def shutdown_workers() -> None:
    """Terminate any warm background worker subprocesses."""
    with _WORKER_POOL_LOCK:
        procs = list(_WORKER_POOL.values())
        _WORKER_POOL.clear()
    for proc in procs:
        try:
            if proc.stdin is not None and not proc.stdin.closed:
                proc.stdin.close()
        except Exception:
            pass
        try:
            if proc.poll() is None:
                proc.terminate()
                proc.wait(timeout=3)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass


atexit.register(shutdown_workers)


def _raise_worker_error(
    result: dict[str, Any],
    *,
    extra: str,
    task: str,
    python: Path,
    returncode: int | None,
    stderr_tail: str,
) -> None:
    code = result["error"].get("code", "WORKER_FAILED")
    exit_code = {
        "DEPENDENCY_MISSING": EXIT_DEPENDENCY,
        "POLICY_BLOCKED": EXIT_POLICY,
        "NETWORK_ERROR": EXIT_NETWORK,
    }.get(code, EXIT_DEPENDENCY)
    raise SubhueError(
        code,
        result["error"].get("message", "worker failed"),
        exit_code=exit_code,
        details={
            "extra": extra,
            "task": task,
            "python": str(python),
            "returncode": returncode,
            "stderr": stderr_tail,
        },
    )


def _run_worker_keepalive(
    extra: str,
    task: str,
    payload: dict[str, Any],
    python: Path,
    env: dict[str, str],
    *,
    timeout: float,
) -> dict[str, Any]:
    key = (extra, str(python), env.get("HF_HUB_CACHE", ""), env.get("HF_ENDPOINT", ""))
    creationflags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    with _WORKER_POOL_LOCK:
        proc = _WORKER_POOL.get(key)
        if proc is None or proc.poll() is not None:
            proc = subprocess.Popen(
                [str(python), str(WORKER_SCRIPT), extra, "--serve"],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                env=env,
                creationflags=creationflags,
            )
            _WORKER_POOL[key] = proc

    stdin = proc.stdin
    stdout = proc.stdout
    assert stdin is not None and stdout is not None
    req_line = (json.dumps({"task": task, "payload": payload}, ensure_ascii=False) + "\n").encode("utf-8")
    result_holder: dict[str, Any] = {}
    error_holder: list[BaseException] = []

    def _exchange() -> None:
        try:
            stdin.write(req_line)
            stdin.flush()
            while True:
                line = stdout.readline()
                if not line:
                    result_holder["eof"] = True
                    return
                text = line.decode("utf-8", errors="replace").strip()
                if not text:
                    continue
                try:
                    parsed = json.loads(text)
                except Exception:
                    continue
                if isinstance(parsed, dict):
                    result_holder["result"] = parsed
                    return
        except BaseException as exc:
            error_holder.append(exc)

    th = threading.Thread(target=_exchange, daemon=True)
    th.start()
    th.join(timeout=timeout)
    if th.is_alive() or error_holder or result_holder.get("eof") or "result" not in result_holder:
        with _WORKER_POOL_LOCK:
            if _WORKER_POOL.get(key) is proc:
                _WORKER_POOL.pop(key, None)
        try:
            proc.kill()
        except Exception:
            pass
        if th.is_alive():
            raise SubhueError(
                "WORKER_TIMEOUT",
                f"worker {extra}/{task} timed out after {timeout}s",
                exit_code=EXIT_DEPENDENCY,
                details={"extra": extra, "task": task, "python": str(python)},
            )
        raise SubhueError(
            "WORKER_FAILED",
            f"warm worker {extra}/{task} failed (exit {proc.poll()})",
            exit_code=EXIT_DEPENDENCY,
            hint="disable models.worker_keepalive or retry once",
            details={
                "extra": extra,
                "task": task,
                "python": str(python),
                "returncode": proc.poll(),
                "error": repr(error_holder[0]) if error_holder else "unexpected EOF",
            },
        )
    result = result_holder["result"]
    if result.get("error"):
        _raise_worker_error(
            result,
            extra=extra,
            task=task,
            python=python,
            returncode=proc.poll(),
            stderr_tail="",
        )
    return result


def run_worker(
    extra: str,
    task: str,
    payload: dict[str, Any],
    cfg: dict[str, Any],
    *,
    timeout: float = 3600.0,
) -> dict[str, Any]:
    python = env_python(cfg, extra)
    if not python.is_file():
        group = ENV_GROUPS.get(extra, {})
        raise dependency_missing(
            extra,
            size_mb=group.get("size_mb", "unknown"),
            install_cmd=["subhue", "env", "install", extra, "--cuda", "auto", "--async"],
            degrade=group.get("degrade", "unavailable"),
        )
    env = worker_env_vars(cfg, extra, python)
    if _worker_keepalive_enabled(cfg):
        return _run_worker_keepalive(extra, task, payload, python, env, timeout=timeout)
    request = {"task": task, "payload": payload}
    cmd = [str(python), str(WORKER_SCRIPT), extra]
    creationflags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    try:
        proc = subprocess.run(
            cmd,
            input=json.dumps(request, ensure_ascii=False).encode("utf-8"),
            capture_output=True,
            env=env,
            timeout=timeout,
            creationflags=creationflags,
        )
    except subprocess.TimeoutExpired as exc:
        raise SubhueError(
            "WORKER_TIMEOUT",
            f"worker {extra}/{task} timed out after {timeout}s",
            exit_code=EXIT_DEPENDENCY,
            details={"extra": extra, "task": task, "python": str(python)},
        ) from exc
    stdout_text = proc.stdout.decode("utf-8", errors="replace")
    stdout_tail = redact_text(stdout_text[-2000:])
    stderr_tail = redact_text(proc.stderr.decode("utf-8", errors="replace")[-2000:])
    lines = [ln for ln in stdout_text.splitlines() if ln.strip()]
    result: dict[str, Any] | None = None
    for line in reversed(lines):
        try:
            result = json.loads(line)
            break
        except Exception:
            continue
    if result is None:
        raise SubhueError(
            "WORKER_FAILED",
            f"worker {extra}/{task} produced no JSON output (exit {proc.returncode})",
            exit_code=EXIT_DEPENDENCY,
            hint="run `subhue doctor` to verify worker python executability, or retry without --async",
            details={
                "extra": extra,
                "task": task,
                "python": str(python),
                "returncode": proc.returncode,
                "stdout": stdout_tail,
                "stderr": stderr_tail,
            },
        )
    if result.get("error"):
        _raise_worker_error(
            result,
            extra=extra,
            task=task,
            python=python,
            returncode=proc.returncode,
            stderr_tail=stderr_tail,
        )
    return result
