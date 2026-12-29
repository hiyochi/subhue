from __future__ import annotations

import faulthandler
import json
import sys
from pathlib import Path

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
    )
    from subhue.core.workers.diarize import (
        _task_diarize_campplus,
        _task_diarize_nemotron,
        _task_extract_speaker_embeddings,
    )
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
    "diarize_campplus": _task_diarize_campplus,
    "diarize_nemotron": _task_diarize_nemotron,
    "diarize_speakers": _task_diarize_campplus,
    "extract_speaker_embeddings": _task_extract_speaker_embeddings,
}


def main() -> None:
    if len(sys.argv) < 2:
        _fail("WORKER_USAGE", "usage: worker.py EXTRA")
    extra = sys.argv[1]
    try:
        request = json.loads(sys.stdin.read() or "{}")
    except Exception as exc:
        _fail("WORKER_BAD_REQUEST", f"invalid JSON request: {exc}")
    task = request.get("task")
    fn = TASKS.get(task)
    if fn is None:
        _fail("WORKER_UNKNOWN_TASK", f"unknown task: {task} for env {extra}")
    try:
        result = fn(request.get("payload", {}))
    except SystemExit:
        raise
    except BaseException as exc:
        _fail("WORKER_FAILED", f"{type(exc).__name__}: {exc}")
    print(json.dumps({"ok": True, **result}, ensure_ascii=False))


if __name__ == "__main__":
    main()
