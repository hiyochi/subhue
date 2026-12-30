from __future__ import annotations

import copy
import os
import sys
import types
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from subhue.cli import output
from subhue.core import env_manager, runner
from subhue.core.config import DEFAULTS
from subhue.core.workers import asr as asr_worker
from subhue.core.workers import common as worker_common
from subhue.providers.base import ProviderContext, inject_runtime_options
from subhue.schema.response import SubhueError


def test_install_env_local_asr_cu13_adds_cublas_cu12(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = copy.deepcopy(DEFAULTS)
    cfg["models"]["env_root"] = str(tmp_path / "envs")
    py_path = env_manager.env_python(cfg, "local-asr")
    py_path.parent.mkdir(parents=True, exist_ok=True)
    py_path.write_bytes(b"fake-python")

    cmds: list[list[str]] = []
    monkeypatch.setattr(env_manager.shutil, "which", lambda name: "uv" if name == "uv" else None)
    monkeypatch.setattr(
        env_manager, "detect_gpu", lambda: {"kind": "cuda", "cuda_version": "13.5", "mps": False}
    )
    monkeypatch.setattr(env_manager, "_run", lambda cmd, **_kw: cmds.append(list(cmd)))

    res = env_manager.install_env(cfg, "local-asr", cuda="auto")
    assert res["installed"] is True
    assert "nvidia-cublas-cu12" in res["packages"]
    assert any(cmd[-1] == "nvidia-cublas-cu12" for cmd in cmds)


def test_extra_cuda_lib_dirs_and_worker_env_vars(tmp_path: Path) -> None:
    venv = tmp_path / "envs" / "local-asr"
    py = venv / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    py.parent.mkdir(parents=True, exist_ok=True)
    py.write_bytes(b"")
    if os.name == "nt":
        sp = venv / "Lib" / "site-packages"
        cublas_dir = sp / "nvidia" / "cublas" / "bin"
    else:
        sp = venv / "lib" / "python3.12" / "site-packages"
        cublas_dir = sp / "nvidia" / "cublas" / "lib"
    torch_lib = sp / "torch" / "lib"
    cublas_dir.mkdir(parents=True, exist_ok=True)
    torch_lib.mkdir(parents=True, exist_ok=True)

    dirs = runner.extra_cuda_lib_dirs(py)
    assert cublas_dir in dirs
    assert torch_lib in dirs

    env = runner.worker_env_vars({"models": {"cache_dir": str(tmp_path / "cache")}}, "local-asr", py)
    path_key = "PATH" if os.name == "nt" else "LD_LIBRARY_PATH"
    parts = env[path_key].split(os.pathsep)
    assert str(cublas_dir) in parts[:2]
    assert str(torch_lib) in parts[:2]


def test_runtime_helpers_device_dtype_ct2_ort() -> None:
    fake_torch = SimpleNamespace(
        cuda=SimpleNamespace(is_available=lambda: True),
        bfloat16="bf16",
        float16="fp16",
        float32="fp32",
    )
    assert worker_common._resolve_torch_device(None, fake_torch) == "cuda"
    assert worker_common._resolve_torch_device("cpu", fake_torch) == "cpu"
    assert worker_common._resolve_torch_device("cuda:1", fake_torch) == "cuda:1"
    assert worker_common._resolve_torch_dtype(None, "cuda", fake_torch) == "bf16"
    assert worker_common._resolve_torch_dtype(None, "cpu", fake_torch) == "fp32"
    assert worker_common._resolve_torch_dtype("fp16", "cuda", fake_torch) == "fp16"
    assert worker_common._resolve_ct2_device_compute({}) == ("auto", "auto")
    assert worker_common._resolve_ct2_device_compute({"device": "cuda", "compute_type": "int8_float16"}) == (
        "cuda",
        "int8_float16",
    )

    fake_ort = SimpleNamespace(get_available_providers=lambda: ["CUDAExecutionProvider", "CPUExecutionProvider"])
    assert worker_common._ort_providers("cpu", fake_ort) == ["CPUExecutionProvider"]
    assert worker_common._ort_providers("cuda", fake_ort) == ["CUDAExecutionProvider", "CPUExecutionProvider"]
    assert worker_common._ort_providers("auto", fake_ort) == ["CUDAExecutionProvider", "CPUExecutionProvider"]
    cpu_ort = SimpleNamespace(get_available_providers=lambda: ["CPUExecutionProvider"])
    assert worker_common._ort_providers("cuda", cpu_ort) == ["CPUExecutionProvider"]


def test_inject_runtime_options_precedence(tmp_path: Path) -> None:
    cfg = copy.deepcopy(DEFAULTS)
    cfg["models"].update({"device": "cuda", "compute_type": "float16", "batch_size": 2, "onnx_provider": "cuda"})
    ctx = ProviderContext(
        cfg=cfg,
        profile={"asr_compute_type": "int8_float16", "asr_batch_size": 6, "attn_implementation": "sdpa"},
        workspace_dir=tmp_path,
        media_path=tmp_path / "a.wav",
        media={},
        profile_name="speech",
        project_dir=tmp_path,
    )
    payload = inject_runtime_options({"dtype": "fp16"}, ctx)
    assert payload == {
        "dtype": "fp16",
        "device": "cuda",
        "compute_type": "int8_float16",
        "attn_implementation": "sdpa",
        "onnx_provider": "cuda",
        "batch_size": 6,
    }


def test_qwen_asr_chunks_batches_and_falls_back(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[Any] = []
    fail_batch = {"flag": False}

    class FakeModel:
        def transcribe(self, audio: Any, context: str = "", language: str | None = None) -> Any:
            calls.append(audio)
            if isinstance(audio, list):
                if fail_batch["flag"]:
                    raise RuntimeError("CUDA out of memory")
                return [SimpleNamespace(text=f"seg_{i}") for i in range(len(audio))]
            return [SimpleNamespace(text="single")]

    fake_np = types.ModuleType("numpy")
    fake_np.mean = lambda arr, axis=None: arr  # type: ignore[attr-defined]
    fake_np.asarray = lambda arr, dtype=None: arr  # type: ignore[attr-defined]
    fake_np.sqrt = lambda arr: arr  # type: ignore[attr-defined]
    fake_qwen_mod = types.ModuleType("qwen_asr")
    fake_qwen_mod.Qwen3ASRModel = SimpleNamespace(from_pretrained=lambda *_a, **_kw: FakeModel())  # type: ignore[attr-defined]
    fake_sf = types.ModuleType("soundfile")
    fake_sf.read = lambda *_a, **_kw: ([0.0] * (16000 * 30), 16000)  # type: ignore[attr-defined]
    fake_torch = types.ModuleType("torch")
    fake_torch.bfloat16 = "bf16"  # type: ignore[attr-defined]
    fake_torch.float32 = "fp32"  # type: ignore[attr-defined]
    fake_torch.cuda = SimpleNamespace(is_available=lambda: True, empty_cache=lambda: None)  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "numpy", fake_np)
    monkeypatch.setitem(sys.modules, "qwen_asr", fake_qwen_mod)
    monkeypatch.setitem(sys.modules, "soundfile", fake_sf)
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setattr(asr_worker, "_resolve_hf_model_path", lambda *_a, **_kw: str(tmp_path))
    monkeypatch.setattr(
        asr_worker, "_plan_energy_valley_spans", lambda *_a, **_kw: [(0, 10_000), (10_000, 20_000), (20_000, 30_000)]
    )

    res = asr_worker._task_qwen_asr_chunks(
        {"audio_path": str(tmp_path / "a.wav"), "chunk_ms": 10_000, "batch_size": 2}
    )
    assert res["batch_size"] == 2
    assert len(res["chunks"]) == 3
    assert isinstance(calls[0], list) and len(calls[0]) == 2
    assert [c["text"] for c in res["chunks"]] == ["seg_0", "seg_1", "single"]

    # OOM fallback path
    calls.clear()
    fail_batch["flag"] = True
    res2 = asr_worker._task_qwen_asr_chunks(
        {"audio_path": str(tmp_path / "a.wav"), "chunk_ms": 10_000, "batch_size": 2}
    )
    assert [c["text"] for c in res2["chunks"]] == ["single", "single", "single"]


def test_funasr_explicitly_passes_device(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, Any] = {}

    class FakeAutoModel:
        def __init__(self, **kwargs: Any) -> None:
            captured.update(kwargs)

        def generate(self, **_kwargs: Any) -> list[dict[str, str]]:
            return [{"text": "你好"}]

    fake_funasr = types.ModuleType("funasr")
    fake_funasr.AutoModel = FakeAutoModel  # type: ignore[attr-defined]
    fake_torch = types.ModuleType("torch")
    fake_torch.cuda = SimpleNamespace(is_available=lambda: True)  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "funasr", fake_funasr)
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setattr(asr_worker, "_resolve_funasr_model", lambda name: name)

    asr_worker._task_asr_funasr({"audio_path": str(tmp_path / "a.wav")})
    assert captured["device"] == "cuda"

    asr_worker._task_asr_funasr({"audio_path": str(tmp_path / "a.wav"), "device": "cpu"})
    assert captured["device"] == "cpu"


def test_worker_keepalive_reuses_process_and_handles_fail(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Point run_worker at the current test Python so we can test --serve end-to-end without heavy deps.
    fake_worker = tmp_path / "mini_worker.py"
    fake_worker.write_text(
        "import json, os, sys\n"
        f"sys.path.insert(0, {str(Path(__file__).resolve().parents[2] / 'src')!r})\n"
        "from subhue.core.workers import common\n"
        "common.set_serve_mode(True)\n"
        "for line in sys.stdin:\n"
        "    req = json.loads(line)\n"
        "    try:\n"
        "        if req['task'] == 'fail':\n"
        "            common._fail('DEMO_ERR', 'boom')\n"
        "        resp = {'ok': True, 'pid': os.getpid(), 'echo': req['payload']}\n"
        "    except common._TaskFailed as exc:\n"
        "        resp = {'error': {'code': exc.code, 'message': exc.message}}\n"
        "    sys.stdout.write(json.dumps(resp) + '\\n')\n"
        "    sys.stdout.flush()\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(runner, "WORKER_SCRIPT", fake_worker)
    monkeypatch.setattr(runner, "env_python", lambda *_a, **_kw: Path(sys.executable))
    cfg = copy.deepcopy(DEFAULTS)
    cfg["models"]["env_root"] = str(tmp_path / "envs")
    cfg["models"]["cache_dir"] = str(tmp_path / "cache")
    cfg["models"]["worker_keepalive"] = True

    try:
        r1 = runner.run_worker("local-asr", "ping", {"n": 1}, cfg, timeout=10)
        r2 = runner.run_worker("local-asr", "ping", {"n": 2}, cfg, timeout=10)
        assert r1["pid"] == r2["pid"]
        assert r2["echo"] == {"n": 2}
        with pytest.raises(SubhueError) as exc:
            runner.run_worker("local-asr", "fail", {}, cfg, timeout=10)
        assert exc.value.error_code == "DEMO_ERR"
        r3 = runner.run_worker("local-asr", "ping", {"n": 3}, cfg, timeout=10)
        assert r3["pid"] == r1["pid"]
    finally:
        runner.shutdown_workers()


def test_doctor_human_warns_missing_cublas12() -> None:
    text = output.format_payload(
        {
            "ok": True,
            "version": "0.1.9",
            "ffmpeg": {"ok": True, "filters": {}},
            "gpu": {"name": "RTX 3060 Ti", "cuda_version": "13.5"},
            "envs": {
                "groups": {
                    "local-asr": {
                        "installed": True,
                        "size_mb": "4000",
                        "cuda_libs": {"cublas13_bundled": True, "cublas12_bundled": False},
                    }
                }
            },
        },
        "human",
    )
    assert "missing cublas64_12" in text
