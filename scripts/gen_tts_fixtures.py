"""Generate multilingual TTS test fixtures outside Git using Qwen3-TTS.

Run this script with an isolated Python environment that has `torch`,
`torchaudio`, and `qwen-tts` installed (kept out of subhue's dependencies).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import tarfile
import wave
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

DEFAULT_MANIFEST = Path(__file__).resolve().with_name("fixtures_manifest.json")
DEFAULT_OUT_DIR = Path.home() / ".cache" / "subhue" / "fixtures"
DEFAULT_TARGET_SR = 16000


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _to_mono_float32(wav: Any) -> Any:
    import numpy as np  # ty: ignore[import-not-found]

    arr = np.asarray(wav, dtype=np.float32)
    if arr.ndim == 2:
        arr = arr.mean(axis=0) if arr.shape[0] <= arr.shape[1] else arr.mean(axis=1)
    if arr.ndim != 1:
        raise ValueError(f"Expected 1D/2D waveform, got shape {arr.shape}")
    return arr


def _resample_to_sr(arr: Any, orig_sr: int, target_sr: int) -> Any:
    import numpy as np  # ty: ignore[import-not-found]

    if orig_sr == target_sr or arr.size == 0:
        return arr
    import torch  # ty: ignore[import-not-found]
    import torchaudio.functional as af  # ty: ignore[import-not-found]

    tensor = torch.from_numpy(arr).unsqueeze(0)
    resampled = af.resample(tensor, orig_sr, target_sr)
    return resampled.squeeze(0).cpu().numpy().astype(np.float32)


def _normalize_peak(arr: Any, peak: float = 0.9) -> Any:
    import numpy as np  # ty: ignore[import-not-found]

    max_abs = float(np.max(np.abs(arr))) if arr.size else 0.0
    if max_abs > 1e-6:
        arr = arr * (peak / max_abs)
    return np.clip(arr, -1.0, 1.0)


def _write_pcm16_wav(path: Path, arr: Any, sample_rate: int) -> None:
    import numpy as np  # ty: ignore[import-not-found]

    pcm = np.round(np.clip(arr, -1.0, 1.0) * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())


def _pack_archive(out_dir: Path, archive_path: Path, files: list[Path]) -> str:
    with tarfile.open(archive_path, "w:gz") as tf:
        for file_path in files:
            tf.add(file_path, arcname=file_path.name)
    digest = _sha256_file(archive_path)
    sha_path = archive_path.with_suffix(archive_path.suffix + ".sha256")
    sha_path.write_text(f"{digest}  {archive_path.name}\n", encoding="utf-8")
    return digest


def _pick_device_and_dtype(device_arg: str) -> tuple[str, Any]:
    import torch  # ty: ignore[import-not-found]

    if device_arg == "auto":
        if torch.cuda.is_available():
            dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
            return "cuda:0", dtype
        return "cpu", torch.float32
    if device_arg.startswith("cuda"):
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        return device_arg, dtype
    return device_arg, torch.float32


def generate_fixtures(
    manifest_path: Path,
    out_dir: Path,
    *,
    model_override: str | None = None,
    only_ids: set[str] | None = None,
    device: str = "auto",
    seed: int = 42,
    pack_path: Path | None = None,
) -> dict[str, Any]:
    import numpy as np  # ty: ignore[import-not-found]
    import torch  # ty: ignore[import-not-found]
    from qwen_tts import Qwen3TTSModel  # ty: ignore[import-not-found]

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    model_id = str(model_override or manifest["model"])
    target_sr = int(manifest.get("sample_rate") or DEFAULT_TARGET_SR)
    fixtures = list(manifest.get("fixtures") or [])
    if only_ids:
        fixtures = [f for f in fixtures if f["id"] in only_ids]
    if not fixtures:
        raise SystemExit("No fixtures matched the selection.")

    out_dir.mkdir(parents=True, exist_ok=True)
    device_map, dtype = _pick_device_and_dtype(device)
    print(f"Loading {model_id} on {device_map} ({dtype})...")
    model = Qwen3TTSModel.from_pretrained(model_id, device_map=device_map, dtype=dtype)

    generated_entries: list[dict[str, Any]] = []
    written_files: list[Path] = []
    for item in fixtures:
        fid = str(item["id"])
        filename = str(item["file"])
        tts_lang = str(item["tts_language"])
        gap_ms = int(item.get("silence_gap_ms") or 0)
        gap_samples = round(target_sr * (gap_ms / 1000.0))
        parts: list[Any] = []
        turn_records: list[dict[str, Any]] = []
        cursor_samples = 0

        for idx, turn in enumerate(item["turns"]):
            torch.manual_seed(seed + idx)
            speaker = str(turn["speaker"])
            text = str(turn["text"])
            instruct = str(turn.get("instruct") or "").strip()
            kwargs: dict[str, Any] = {
                "text": text,
                "language": tts_lang,
                "speaker": speaker,
            }
            if instruct:
                kwargs["instruct"] = instruct
            wavs, sr = model.generate_custom_voice(**kwargs)
            mono = _resample_to_sr(_to_mono_float32(wavs[0]), int(sr), target_sr)
            mono = _normalize_peak(mono, peak=0.88)
            start_ms = round(cursor_samples * 1000.0 / target_sr)
            cursor_samples += int(mono.size)
            end_ms = round(cursor_samples * 1000.0 / target_sr)
            parts.append(mono)
            turn_records.append(
                {
                    "speaker": speaker,
                    "speaker_label": turn.get("speaker_label"),
                    "start_ms": start_ms,
                    "end_ms": end_ms,
                    "text": text,
                }
            )
            if gap_samples > 0 and idx < len(item["turns"]) - 1:
                parts.append(np.zeros(gap_samples, dtype=np.float32))
                cursor_samples += gap_samples

        combined = np.concatenate(parts) if parts else np.zeros(0, dtype=np.float32)
        dest = out_dir / filename
        _write_pcm16_wav(dest, combined, target_sr)
        duration_ms = math.ceil(combined.size * 1000.0 / target_sr) if combined.size else 0
        sha256 = _sha256_file(dest)
        written_files.append(dest)
        entry = {
            "id": fid,
            "file": filename,
            "language": item["language"],
            "keyterms": list(item.get("keyterms") or []),
            "duration_ms": duration_ms,
            "sample_rate": target_sr,
            "channels": 1,
            "size_bytes": dest.stat().st_size,
            "sha256": sha256,
            "turns": turn_records,
        }
        generated_entries.append(entry)
        print(f"Generated {filename}: {duration_ms} ms, {entry['size_bytes']} bytes, sha256={sha256[:12]}...")

    meta = {
        "version": manifest.get("version", "1.0.0"),
        "generated_at": datetime.now(UTC).isoformat(),
        "model": model_id,
        "license": manifest.get("license", "Apache-2.0"),
        "sample_rate": target_sr,
        "channels": 1,
        "files": generated_entries,
    }
    meta_path = out_dir / "manifest.generated.json"
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    written_files.append(meta_path)

    result: dict[str, Any] = {"out_dir": str(out_dir), "manifest": str(meta_path), "count": len(generated_entries)}
    if pack_path is not None:
        pack_path.parent.mkdir(parents=True, exist_ok=True)
        archive_sha = _pack_archive(out_dir, pack_path, written_files)
        result["archive"] = str(pack_path)
        result["archive_sha256"] = archive_sha
        result["archive_bytes"] = pack_path.stat().st_size
        print(f"Packed {pack_path}: {result['archive_bytes']} bytes, sha256={archive_sha}")
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--model", help="Override Hugging Face model ID.")
    parser.add_argument("--only", action="append", help="Generate only specific fixture ID(s); repeatable.")
    parser.add_argument("--device", default="auto", help="auto | cuda:0 | cpu")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--pack", action="store_true", help="Also pack output files into a .tar.gz + .sha256 archive.")
    parser.add_argument("--archive-path", type=Path, help="Custom archive output path (implies --pack).")
    args = parser.parse_args()

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    pack_path: Path | None = None
    if args.archive_path is not None:
        pack_path = args.archive_path.resolve()
    elif args.pack:
        archive_name = str(manifest.get("archive_name") or "subhue-tts-fixtures.tar.gz")
        pack_path = args.out.resolve() / archive_name

    result = generate_fixtures(
        args.manifest.resolve(),
        args.out.resolve(),
        model_override=args.model,
        only_ids=set(args.only) if args.only else None,
        device=args.device,
        seed=args.seed,
        pack_path=pack_path,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
