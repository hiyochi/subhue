from __future__ import annotations

import faulthandler
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

_DLL_DIR_HANDLES: list[object] = []


def _register_cuda_dll_dirs() -> None:
    """Register venv CUDA DLL directories on Windows so CTranslate2 finds cublas64_12.dll."""
    if os.name != "nt" or not hasattr(os, "add_dll_directory"):
        return
    venv_root = Path(sys.executable).resolve().parent.parent
    site_packages = [venv_root / "Lib" / "site-packages"]
    existing_path = os.environ.get("PATH", "")
    added_path: list[str] = []
    for sp in site_packages:
        if not sp.is_dir():
            continue
        for d in (*sorted(sp.glob("nvidia/*/bin")), sp / "torch" / "lib"):
            if d.is_dir():
                try:
                    _DLL_DIR_HANDLES.append(os.add_dll_directory(str(d)))
                except OSError:
                    pass
                added_path.append(str(d))
    if added_path:
        os.environ["PATH"] = (
            os.pathsep.join([*added_path, existing_path]) if existing_path else os.pathsep.join(added_path)
        )


_register_cuda_dll_dirs()

try:
    faulthandler.enable(file=sys.stderr, all_threads=False)
except Exception:
    pass

_SRC_ROOT = Path(__file__).resolve().parents[2]
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))


def _emit_fatal_json(code: str, message: str) -> None:
    try:
        sys.stdout.write(
            json.dumps({"ok": False, "error": {"code": code, "message": message}}, ensure_ascii=False) + "\n"
        )
        sys.stdout.flush()
    except Exception:
        pass
    raise SystemExit(1)


try:
    from subhue.core.workers.align_media import (  # noqa: F401
        _align_items_to_dicts,
        _normalize_vocal_sep_engine,
        _task_align_cohere,
        _task_align_qwen,
        _task_ctc_align,
        _task_silero_vad,
        _task_vocal_sep,
    )
    from subhue.core.workers.asr import (  # noqa: F401
        _chunk_active_stats,
        _count_meaningful_chars,
        _find_energy_valley_ms,
        _is_collapsed_asr_chunk,
        _plan_energy_valley_spans,
        _rms_frames,
        _task_asr_funasr,
        _task_qwen_asr,
        _task_qwen_asr_chunks,
        _task_transcribe_cohere_asr,
        _task_transcribe_faster_whisper,
        _task_transcribe_funasr_nano,
        _task_transcribe_kanaria,
        _task_transcribe_moss_local,
    )
    from subhue.core.workers.common import (  # noqa: F401
        _COHERE_ASR_REPOS,
        _FASTER_WHISPER_REPOS,
        _FUNASR_HF_REPOS,
        _FUNASR_NANO_REPOS,
        _HAAS_JA_REPOS,
        _KANARIA_REPOS,
        _MODEL_PULL_NAMES,
        _MOSS_LOCAL_REPOS,
        _QWEN_ASR_REPOS,
        _QWEN_LANG_MAP,
        _fail,
        _load_wav_mono16,
        _qwen_language_name,
        _resolve_cohere_asr_repo,
        _resolve_faster_whisper_model,
        _resolve_funasr_model,
        _resolve_funasr_nano_repo,
        _resolve_haas_ja_repo,
        _resolve_hf_model_path,
        _resolve_kanaria_repo,
        _resolve_moss_local_repo,
        _resolve_qwen_asr_repo,
        _snapshot_complete,
        _TaskFailed,
        set_serve_mode,
    )
    from subhue.core.workers.diarize import (
        _task_diarize_campplus,
        _task_diarize_nemotron,
        _task_extract_speaker_embeddings,
    )
    from subhue.core.workers.sbd import _task_score_boundaries
    from subhue.core.workers.whisper_dtw import _task_align_whisper_dtw
except BaseException as _exc:
    _emit_fatal_json("WORKER_IMPORT_ERROR", f"{type(_exc).__name__}: {_exc}")

TASKS = {
    "transcribe_faster_whisper": _task_transcribe_faster_whisper,
    "transcribe_cohere_asr": _task_transcribe_cohere_asr,
    "transcribe_moss_local": _task_transcribe_moss_local,
    "transcribe_funasr_nano": _task_transcribe_funasr_nano,
    "transcribe_kanaria": _task_transcribe_kanaria,
    "align_qwen": _task_align_qwen,
    "align_cohere": _task_align_cohere,
    "align_whisper_dtw": _task_align_whisper_dtw,
    "vocal_sep": _task_vocal_sep,
    "asr_funasr": _task_asr_funasr,
    "align_ctc": _task_ctc_align,
    "transcribe_qwen_asr": _task_qwen_asr,
    "transcribe_qwen_asr_chunks": _task_qwen_asr_chunks,
    "silero_vad": _task_silero_vad,
    "score_boundaries": _task_score_boundaries,
    "diarize_campplus": _task_diarize_campplus,
    "diarize_nemotron": _task_diarize_nemotron,
    "diarize_speakers": _task_diarize_campplus,
    "extract_speaker_embeddings": _task_extract_speaker_embeddings,
}


def _reset_cuda_peak_if_loaded() -> bool:
    torch = sys.modules.get("torch")
    if torch is None:
        return False
    try:
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
            return True
    except Exception:
        pass
    return False


def _read_cuda_peak_mb_if_loaded() -> float | None:
    torch = sys.modules.get("torch")
    if torch is None:
        return None
    try:
        if torch.cuda.is_available():
            peak_bytes = int(torch.cuda.max_memory_allocated())
            if peak_bytes > 0:
                return round(peak_bytes / (1024.0 * 1024.0), 1)
    except Exception:
        pass
    return None


def _execute_request(extra: str, raw: str) -> tuple[dict[str, Any], bool]:
    try:
        request = json.loads(raw or "{}")
    except Exception as exc:
        return {"error": {"code": "WORKER_BAD_REQUEST", "message": f"invalid JSON request: {exc}"}}, False
    task = request.get("task")
    fn = TASKS.get(task)
    if fn is None:
        return {"error": {"code": "WORKER_UNKNOWN_TASK", "message": f"unknown task: {task} for env {extra}"}}, False
    t0 = time.perf_counter()
    _reset_cuda_peak_if_loaded()
    try:
        result = fn(request.get("payload", {}))
    except _TaskFailed as exc:
        return {"error": {"code": exc.code, "message": exc.message}}, False
    except SystemExit:
        raise
    except BaseException as exc:
        return {"error": {"code": "WORKER_FAILED", "message": f"{type(exc).__name__}: {exc}"}}, False
    worker_ms = round((time.perf_counter() - t0) * 1000)
    merged_metrics: dict[str, Any] = dict(result.get("worker_metrics") or {})
    merged_metrics.setdefault("worker_ms", worker_ms)
    peak_vram = _read_cuda_peak_mb_if_loaded()
    if peak_vram is not None:
        merged_metrics["peak_vram_mb"] = peak_vram
    out = dict(result)
    out["worker_metrics"] = merged_metrics
    return {"ok": True, **out}, True


def main() -> None:
    if len(sys.argv) < 2:
        _fail("WORKER_USAGE", "usage: worker.py EXTRA [--serve]")
    extra = sys.argv[1]
    serve = "--serve" in sys.argv[2:]
    if not serve:
        resp, _ok = _execute_request(extra, sys.stdin.read())
        print(json.dumps(resp, ensure_ascii=False), flush=True)
        return
    set_serve_mode(True)
    try:
        for line in sys.stdin:
            text = line.strip()
            if not text:
                continue
            try:
                resp, _ok = _execute_request(extra, text)
            except SystemExit:
                resp = {"error": {"code": "WORKER_FAILED", "message": "worker task exited unexpectedly"}}
            sys.stdout.write(json.dumps(resp, ensure_ascii=False) + "\n")
            sys.stdout.flush()
    finally:
        set_serve_mode(False)


if __name__ == "__main__":
    main()
