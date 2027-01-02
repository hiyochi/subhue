from __future__ import annotations

import os
import re
import subprocess
import tempfile
import wave
from pathlib import Path
from typing import Any

from ..schema.ir import TranscriptIR, Word
from ..schema.response import EXIT_DEPENDENCY, SubhueError
from .helpers import group_by_track, mark_overlapping_tracks, repair_collapsed_segments

_TG_ITEM_SPLIT_RE = re.compile(r"item\s*\[\d+\]\s*:", re.IGNORECASE)
_TG_NAME_RE = re.compile(r'name\s*=\s*"([^"]*)"', re.IGNORECASE)
_TG_INTERVAL_RE = re.compile(
    r"xmin\s*=\s*([0-9eE.+-]+)\s*xmax\s*=\s*([0-9eE.+-]+)\s*text\s*=\s*\"([^\"]*)\"",
    re.IGNORECASE | re.DOTALL,
)
_SILENCE_LABELS = frozenset({"", "sp", "sil", "ap", "pau", "<eps>", "[sil]"})


def parse_textgrid(content: str, *, preferred_tier: str = "words") -> list[dict[str, Any]]:
    """Parse Praat TextGrid interval tiers into word dicts without external dependencies."""
    blocks = _TG_ITEM_SPLIT_RE.split(content)
    tiers: list[tuple[str, list[dict[str, Any]]]] = []
    for block in blocks[1:]:
        name_match = _TG_NAME_RE.search(block)
        tier_name = (name_match.group(1) if name_match else "").strip().lower()
        entries: list[dict[str, Any]] = []
        for match in _TG_INTERVAL_RE.finditer(block):
            label = match.group(3).strip()
            if label.lower() in _SILENCE_LABELS:
                continue
            start_ms = max(0, round(float(match.group(1)) * 1000.0))
            end_ms = max(start_ms, round(float(match.group(2)) * 1000.0))
            entries.append({"text": label, "start_ms": start_ms, "end_ms": end_ms})
        if entries:
            tiers.append((tier_name, entries))
    if not tiers:
        return []
    pref = preferred_tier.strip().lower()
    for tier_name, entries in tiers:
        if tier_name == pref or pref in tier_name:
            return entries
    return tiers[0][1]


def parse_htk_lab(content: str) -> list[dict[str, Any]]:
    """Parse HTK .lab lines (100-ns ticks: `start end label`) into word dicts."""
    out: list[dict[str, Any]] = []
    for raw in content.splitlines():
        parts = raw.strip().split()
        if len(parts) < 3:
            continue
        label = " ".join(parts[2:]).strip()
        if label.lower() in _SILENCE_LABELS:
            continue
        try:
            start_ms = max(0, round(float(parts[0]) / 10_000.0))
            end_ms = max(start_ms, round(float(parts[1]) / 10_000.0))
        except ValueError:
            continue
        out.append({"text": label, "start_ms": start_ms, "end_ms": end_ms})
    return out


def _resolve_sofa_config(cfg: dict[str, Any]) -> tuple[Path, Path, str, Path | None]:
    models_cfg = cfg.get("models") if isinstance(cfg, dict) else {}
    raw_dir = str((models_cfg or {}).get("sofa_dir") or os.environ.get("SUBHUE_SOFA_DIR") or "").strip()
    raw_model = str((models_cfg or {}).get("sofa_model") or os.environ.get("SUBHUE_SOFA_MODEL") or "").strip()
    python_bin = str((models_cfg or {}).get("sofa_python") or os.environ.get("SUBHUE_SOFA_PYTHON") or "").strip()
    raw_dict = str((models_cfg or {}).get("sofa_dictionary") or os.environ.get("SUBHUE_SOFA_DICTIONARY") or "").strip()
    if not raw_dir or not raw_model:
        raise SubhueError(
            "DEPENDENCY_MISSING",
            "SOFA singing aligner requires sofa_dir and sofa_model (ONNX or checkpoint)",
            exit_code=EXIT_DEPENDENCY,
            hint=(
                "clone https://github.com/qiuqiao/SOFA and set SUBHUE_SOFA_DIR + SUBHUE_SOFA_MODEL "
                "(or [models] sofa_dir / sofa_model in config.toml), or use --aligner ctc / --degrade"
            ),
        )
    sofa_dir = Path(raw_dir).expanduser()
    sofa_model = Path(raw_model).expanduser()
    if not sofa_dir.is_dir():
        raise SubhueError(
            "DEPENDENCY_MISSING",
            f"SOFA directory not found: {sofa_dir}",
            exit_code=EXIT_DEPENDENCY,
            hint="verify SUBHUE_SOFA_DIR points to a valid qiuqiao/SOFA checkout",
        )
    if not sofa_model.is_file():
        raise SubhueError(
            "DEPENDENCY_MISSING",
            f"SOFA model file not found: {sofa_model}",
            exit_code=EXIT_DEPENDENCY,
            hint="verify SUBHUE_SOFA_MODEL points to a valid .onnx or .ckpt model file",
        )
    sofa_dictionary: Path | None = None
    if raw_dict:
        sofa_dictionary = Path(raw_dict).expanduser()
        if not sofa_dictionary.is_file():
            raise SubhueError(
                "DEPENDENCY_MISSING",
                f"SOFA dictionary file not found: {sofa_dictionary}",
                exit_code=EXIT_DEPENDENCY,
                hint="verify SUBHUE_SOFA_DICTIONARY (or [models] sofa_dictionary) points to a valid dictionary file",
            )
    if not python_bin:
        python_bin = "python"
    return sofa_dir, sofa_model, python_bin, sofa_dictionary


def _slice_wav_pcm(src_wav: Path, dst_wav: Path, start_ms: int, end_ms: int) -> bool:
    with wave.open(str(src_wav), "rb") as wf:
        rate = wf.getframerate()
        channels = wf.getnchannels()
        width = wf.getsampwidth()
        nframes = wf.getnframes()
        if rate <= 0 or nframes <= 0:
            return False
        s_frame = max(0, min(nframes - 1, int(start_ms / 1000.0 * rate)))
        e_frame = max(s_frame + 1, min(nframes, int(end_ms / 1000.0 * rate)))
        wf.setpos(s_frame)
        raw = wf.readframes(e_frame - s_frame)
    with wave.open(str(dst_wav), "wb") as out:
        out.setnchannels(channels)
        out.setsampwidth(width)
        out.setframerate(rate)
        out.writeframes(raw)
    return True


def _build_sofa_cmd(
    python_bin: str,
    sofa_dir: Path,
    sofa_model: Path,
    folder: Path,
    *,
    g2p: str = "Dictionary",
    dictionary: str | Path | None = None,
) -> list[str]:
    if sofa_model.suffix.lower() == ".onnx":
        script = sofa_dir / "onnx_infer.py"
        cmd = [
            python_bin,
            str(script),
            "--onnx",
            str(sofa_model),
            "--folder",
            str(folder),
            "--g2p",
            g2p,
            "--ap_detector",
            "LoudnessSpectralcentroidAPDetector",
            "--out_formats",
            "textgrid,htk",
        ]
    else:
        script = sofa_dir / "infer.py"
        cmd = [
            python_bin,
            str(script),
            "--ckpt",
            str(sofa_model),
            "--folder",
            str(folder),
            "--g2p",
            g2p,
            "--out_formats",
            "textgrid,htk",
        ]
    if dictionary is not None and str(dictionary).strip():
        cmd.extend(["--dictionary", str(dictionary)])
    return cmd


def align_with_sofa(
    ir: TranscriptIR,
    cfg: dict[str, Any],
    *,
    audio_path: str | Path | None,
    section: str | None = None,
    g2p: str = "Dictionary",
    dictionary: str | Path | None = None,
) -> dict[str, Any]:
    """Optional singing-oriented forced alignment via external qiuqiao/SOFA (code MIT; verify weight license)."""
    sofa_dir, sofa_model, python_bin, cfg_dictionary = _resolve_sofa_config(cfg)
    effective_dictionary: Path | None
    if dictionary is not None and str(dictionary).strip():
        effective_dictionary = Path(dictionary).expanduser()
        if not effective_dictionary.is_file():
            raise SubhueError(
                "DEPENDENCY_MISSING",
                f"SOFA dictionary file not found: {effective_dictionary}",
                exit_code=EXIT_DEPENDENCY,
                hint="verify --dictionary points to a valid SOFA dictionary file",
            )
    else:
        effective_dictionary = cfg_dictionary
    targets = [seg for seg in ir.segments if seg.text.strip() and (section is None or seg.chapter_id == section)]
    if not targets:
        return {"aligned": 0, "interpolated": 0, "aligner": "sofa", "tracks": 0, "overlapping_tracks": 0}
    if not audio_path or not Path(audio_path).is_file():
        raise SubhueError(
            "AUDIO_MISSING",
            "SOFA alignment requires an extracted 16 kHz vocal WAV file",
            exit_code=EXIT_DEPENDENCY,
            hint="run with --vocal-sep on a singing source before invoking --aligner sofa",
        )
    wav_src = Path(audio_path)
    tracks = group_by_track(targets)
    aligned = 0
    interpolated = 0
    collapsed_ids: set[str] = set()
    warnings: list[str] = []

    with tempfile.TemporaryDirectory(prefix="subhue_sofa_") as tmp:
        folder = Path(tmp)
        seg_by_stem: dict[str, Any] = {}
        for idx, seg in enumerate(targets):
            stem = f"seg_{idx:05d}"
            seg_wav = folder / f"{stem}.wav"
            seg_lab = folder / f"{stem}.lab"
            if not _slice_wav_pcm(wav_src, seg_wav, seg.start_ms, max(seg.start_ms + 200, seg.end_ms)):
                collapsed_ids.add(seg.id)
                interpolated += 1
                continue
            seg_lab.write_text(seg.text.strip() + "\n", encoding="utf-8")
            seg_by_stem[stem] = seg

        if seg_by_stem:
            cmd = _build_sofa_cmd(
                python_bin,
                sofa_dir,
                sofa_model,
                folder,
                g2p=g2p,
                dictionary=effective_dictionary,
            )
            proc = subprocess.run(
                cmd,
                cwd=str(sofa_dir),
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=3600,
            )
            if proc.returncode != 0:
                raise SubhueError(
                    "SOFA_FAILED",
                    f"SOFA alignment exited with code {proc.returncode}",
                    exit_code=EXIT_DEPENDENCY,
                    details={"stderr": (proc.stderr or "")[-2000:]},
                )

            for stem, seg in seg_by_stem.items():
                tg_path = folder / f"{stem}.TextGrid"
                if not tg_path.is_file():
                    candidates = list(folder.rglob(f"{stem}.TextGrid"))
                    tg_path = candidates[0] if candidates else tg_path
                htk_path = folder / f"{stem}.htk"
                if not htk_path.is_file():
                    candidates = list(folder.rglob(f"{stem}.htk"))
                    htk_path = candidates[0] if candidates else htk_path

                parsed: list[dict[str, Any]] = []
                if tg_path.is_file():
                    parsed = parse_textgrid(tg_path.read_text(encoding="utf-8", errors="replace"))
                elif htk_path.is_file():
                    parsed = parse_htk_lab(htk_path.read_text(encoding="utf-8", errors="replace"))
                if not parsed:
                    collapsed_ids.add(seg.id)
                    interpolated += 1
                    warnings.append(f"segment {seg.id}: no SOFA alignment output")
                    continue

                words = [
                    Word(
                        text=str(w["text"]),
                        start_ms=seg.start_ms + int(w["start_ms"]),
                        end_ms=seg.start_ms + max(int(w["start_ms"]), int(w["end_ms"])),
                        is_punctuation=False,
                    )
                    for w in parsed
                ]
                seg.words = words
                seg.ext["alignment_status"] = "aligned"
                seg.ext["aligner"] = "sofa"
                aligned += 1

    media_duration_ms = int(ir.media.duration_ms or 0)
    for track_segs in tracks.values():
        track_collapsed = [i for i, s in enumerate(track_segs) if s.id in collapsed_ids]
        if track_collapsed:
            repair_collapsed_segments(track_segs, track_collapsed, media_duration_ms=media_duration_ms)

    overlapping = mark_overlapping_tracks(ir)
    report: dict[str, Any] = {
        "aligned": aligned,
        "interpolated": interpolated,
        "aligner": "sofa",
        "model": sofa_model.name,
        **({"dictionary": str(effective_dictionary)} if effective_dictionary is not None else {}),
        "tracks": len(tracks),
        "overlapping_tracks": overlapping,
    }
    if warnings:
        report["warnings"] = warnings
    return report
