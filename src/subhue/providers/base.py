from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, ClassVar

from pydantic import BaseModel, ConfigDict, Field

from ..core.cache import atomic_media_output
from ..media.ffmpeg import extract_audio


class ProviderSegment(BaseModel):
    model_config = ConfigDict(extra="allow")
    start_ms: int = Field(ge=0)
    end_ms: int = Field(ge=0)
    text: str
    raw_text: str | None = None
    language: str | None = None
    kind: str = "speech"
    text_source: str = "asr"
    speaker_ids: list[str] = Field(default_factory=list)
    track: int = 0
    confidence: float | None = None
    words: list[dict[str, Any]] = Field(default_factory=list)


class ProviderOutput(BaseModel):
    model_config = ConfigDict(extra="allow")
    provider: str
    model: str = ""
    modality: str = "audio"
    primary_language: str | None = None
    segments: list[ProviderSegment] = Field(default_factory=list)
    speakers: dict[str, Any] = Field(default_factory=dict)
    chapters: list[dict[str, Any]] = Field(default_factory=list)
    capabilities: dict[str, bool] = Field(
        default_factory=lambda: {
            "has_word_timestamps": False,
            "has_diarization": False,
            "has_confidence": False,
        }
    )
    report: dict[str, Any] = Field(default_factory=dict)


@dataclass
class ProviderContext:
    cfg: dict[str, Any]
    profile: dict[str, Any]
    workspace_dir: Path
    media_path: Path
    media: dict[str, Any]
    profile_name: str
    project_dir: Path
    resume: bool = False
    extra: dict[str, Any] = field(default_factory=dict)

    def media_input(self) -> tuple[str, str | None, int | None, int, bool]:
        return (
            str(self.media_path.resolve()),
            self.media.get("fingerprint"),
            self.media.get("audio_stream_index"),
            int(self.media.get("audio_start_offset_ms") or 0),
            bool(self.extra.get("center_channel")),
        )


def ensure_wav_16k(source: str | Path, out_wav: Path, cfg: dict[str, Any]) -> Path:
    src = Path(source)
    if src.suffix.lower() == ".wav" and not out_wav.is_file():
        return src
    if (
        not out_wav.is_file()
        or out_wav.stat().st_size == 0
        or (src.is_file() and out_wav.stat().st_mtime < src.stat().st_mtime)
    ):
        with atomic_media_output(out_wav) as staged:
            extract_audio(
                src,
                staged,
                cfg,
                sample_rate=16000,
                mono=True,
                dynaudnorm=True,
            )
    return out_wav


def _audio_cache_sig_path(wav: Path) -> Path:
    return wav.with_name(wav.name + ".meta.json")


def _audio_cache_matches(wav: Path, sig: dict[str, Any], *, require_newer_than_source: bool = False) -> bool:
    if not wav.is_file() or wav.stat().st_size == 0:
        return False
    meta_path = _audio_cache_sig_path(wav)
    if not meta_path.is_file():
        return not (require_newer_than_source and int(sig.get("mtime_ns") or 0) > wav.stat().st_mtime_ns)
    try:
        import json

        saved = json.loads(meta_path.read_text(encoding="utf-8"))
        return saved == sig
    except Exception:
        return False


def _write_audio_cache_sig(wav: Path, sig: dict[str, Any]) -> None:
    from ..core.workspace import write_json_atomic

    write_json_atomic(_audio_cache_sig_path(wav), sig)


def prepare_analysis_audio(
    ctx: ProviderContext,
    *,
    prefix: str = "analysis",
    dynaudnorm: bool = True,
) -> tuple[Path, bool]:
    override = ctx.extra.get("audio_path_override")
    if override:
        ov_path = Path(str(override))
        if ov_path.is_file():
            return ov_path, False
    stems = ctx.workspace_dir / "stems" / "vocals_stereo.wav"
    use_center = bool(ctx.extra.get("center_channel"))
    using_stems = bool(ctx.profile.get("vocal_sep") and stems.is_file())
    source_path = ctx.media_path
    offset_ms = int(ctx.media.get("audio_start_offset_ms") or 0)
    stream_index = ctx.media.get("audio_stream_index") or 0
    if using_stems:
        source_path = stems
        use_center = False
        offset_ms = 0
        stream_index = None
    if using_stems:
        wav_name = f"{prefix}_16k_vocals.wav"
    elif use_center:
        wav_name = f"{prefix}_16k_center.wav"
    else:
        wav_name = f"{prefix}_16k.wav"
    import time

    from ..core.cache import find_media_chunk_file, media_chunks_dir, path_lock

    audio = media_chunks_dir(ctx.workspace_dir) / wav_name
    st = source_path.stat() if source_path.is_file() else None
    sig = {
        "source": str(source_path.resolve()),
        "size": st.st_size if st else 0,
        "mtime_ns": st.st_mtime_ns if st else 0,
        "audio_stream_index": stream_index,
        "offset_ms": offset_ms,
        "center": use_center,
        "dynaudnorm": dynaudnorm,
    }
    audio_extract_ms = 0
    audio_reused = False
    existing = find_media_chunk_file(ctx.workspace_dir, wav_name)
    if existing is not None and _audio_cache_matches(existing, sig, require_newer_than_source=using_stems):
        audio = existing
        audio_reused = True
    elif not _audio_cache_matches(audio, sig, require_newer_than_source=using_stems):
        with path_lock(audio, timeout=1800):
            existing = find_media_chunk_file(ctx.workspace_dir, wav_name)
            if existing is not None and _audio_cache_matches(existing, sig, require_newer_than_source=using_stems):
                audio = existing
                audio_reused = True
            elif not _audio_cache_matches(audio, sig, require_newer_than_source=using_stems):
                t_extract = time.perf_counter()
                with atomic_media_output(audio) as staged:
                    extract_audio(
                        source_path,
                        staged,
                        ctx.cfg,
                        sample_rate=16000,
                        mono=True,
                        audio_stream_index=stream_index,
                        offset_ms=offset_ms,
                        center=use_center,
                        dynaudnorm=dynaudnorm,
                    )
                audio_extract_ms = round((time.perf_counter() - t_extract) * 1000)
                _write_audio_cache_sig(audio, sig)
            else:
                audio_reused = True
    else:
        audio_reused = True
    ctx.extra["_audio_extract_ms"] = audio_extract_ms
    ctx.extra["_audio_reused"] = audio_reused
    return audio, using_stems


def resolve_keyterms(ctx: ProviderContext) -> list[str]:
    """Return deduplicated non-empty keyterms from ctx.extra or ctx.profile."""
    raw = ctx.extra.get("keyterms")
    if raw is None:
        raw = ctx.profile.get("keyterms")
    if not raw or not isinstance(raw, list):
        return []
    out: list[str] = []
    seen: set[str] = set()
    for item in raw:
        term = str(item).strip()
        if not term:
            continue
        low = term.lower()
        if low not in seen:
            seen.add(low)
            out.append(term)
    return out


def _best_phonetic_suspect(
    term: str,
    segments: list[tuple[str, str]],
    *,
    phonetic_threshold: float,
) -> dict[str, Any] | None:
    import regex as rex
    from rapidfuzz import fuzz

    from ..align.phonetic import phonetic_tokens

    term_tokens = [t.phonetic for t in phonetic_tokens(term) if t.phonetic]
    if not term_tokens:
        return None
    term_spaced = " ".join(term_tokens)
    term_joined = "".join(term_tokens)
    if len(term_joined) < 3:
        return None
    term_low = term.strip().lower()
    win_sizes = (
        sorted({max(1, len(term_tokens) - 1), len(term_tokens), len(term_tokens) + 1})
        if len(term_tokens) >= 2
        else [1, 2]
    )
    best_score = 0.0
    best_entry: dict[str, Any] | None = None
    for seg_id, text in segments:
        if not text:
            continue
        seg_tokens = [t for t in phonetic_tokens(text) if t.phonetic]
        if not seg_tokens:
            continue
        graphemes = rex.findall(r"\X", text)
        n_tok = len(seg_tokens)
        for win in win_sizes:
            if win > n_tok:
                continue
            for start in range(n_tok - win + 1):
                chunk = seg_tokens[start : start + win]
                cand_spaced = " ".join(t.phonetic for t in chunk)
                cand_joined = "".join(t.phonetic for t in chunk)
                score = max(
                    float(fuzz.ratio(term_spaced, cand_spaced)),
                    float(fuzz.ratio(term_joined, cand_joined)),
                )
                if score >= phonetic_threshold and score > best_score:
                    g_start = chunk[0].start_grapheme
                    g_end = chunk[-1].end_grapheme
                    candidate = "".join(graphemes[g_start:g_end]).strip()
                    if candidate and candidate.lower() != term_low:
                        best_score = score
                        best_entry = {
                            "term": term,
                            "candidate": candidate,
                            "score": round(score, 1),
                            "seg_id": seg_id,
                            "match_type": "phonetic",
                        }
    return best_entry


def evaluate_keyterms(
    keyterms: list[str],
    segments: list[tuple[str, str]],
    *,
    suspect_threshold: float = 70.0,
    phonetic_threshold: float = 80.0,
) -> dict[str, Any]:
    """Compare requested keyterms against transcribed (seg_id, text) pairs using char + phonetic matching."""
    import re

    from rapidfuzz import fuzz

    deduped: list[str] = []
    seen: set[str] = set()
    for raw in keyterms:
        term = str(raw).strip()
        if not term:
            continue
        low = term.lower()
        if low not in seen:
            seen.add(low)
            deduped.append(term)

    hit: list[str] = []
    missed: list[str] = []
    suspects: list[dict[str, Any]] = []
    for term in deduped:
        is_simple_ascii_word = bool(re.fullmatch(r"[A-Za-z0-9]+", term))
        pattern = (
            re.compile(rf"\b{re.escape(term)}\b", re.IGNORECASE)
            if is_simple_ascii_word
            else re.compile(re.escape(term), re.IGNORECASE)
        )
        if any(pattern.search(text) for _seg_id, text in segments if text):
            hit.append(term)
            continue
        missed.append(term)
        best_entry: dict[str, Any] | None = None
        term_low = term.lower()
        if len(term) >= 4:
            best_score = 0.0
            for seg_id, text in segments:
                if not text:
                    continue
                aligned = fuzz.partial_ratio_alignment(term_low, text.lower())
                if aligned is None:
                    continue
                score = float(aligned.score)
                if score >= suspect_threshold and score > best_score:
                    candidate = text[aligned.dest_start : aligned.dest_end].strip()
                    if candidate and candidate.lower() != term_low:
                        best_score = score
                        best_entry = {
                            "term": term,
                            "candidate": candidate,
                            "score": round(score, 1),
                            "seg_id": seg_id,
                            "match_type": "char",
                        }
        if len(term) >= 2:
            ph_entry = _best_phonetic_suspect(term, segments, phonetic_threshold=phonetic_threshold)
            if ph_entry is not None and (best_entry is None or ph_entry["score"] > best_entry["score"]):
                best_entry = ph_entry
        if best_entry is not None:
            suspects.append(best_entry)
    return {
        "keyterms_hit": hit,
        "keyterms_missed": missed,
        "keyterms_suspects": suspects,
    }


def detect_keyterm_echoes(
    keyterms: list[str],
    segments: Sequence[tuple[str, str, int, int, float | None]],
    *,
    media_duration_ms: int | None = None,
    min_hits: int = 4,
    min_ratio: float = 0.35,
    silence_gap_ms: int = 2000,
) -> list[dict[str, Any]]:
    """Detect segments that appear to echo the ASR hotword/keyterm prompt list."""
    import re

    deduped: list[str] = []
    seen: set[str] = set()
    for raw in keyterms:
        term = str(raw).strip()
        if len(term) < 2:
            continue
        low = term.lower()
        if low not in seen:
            seen.add(low)
            deduped.append(term)
    if len(deduped) < min_hits or not segments:
        return []

    patterns: list[tuple[str, re.Pattern[str]]] = []
    for term in deduped:
        is_simple = bool(re.fullmatch(r"[A-Za-z0-9]+", term))
        pat = (
            re.compile(rf"\b{re.escape(term)}\b", re.IGNORECASE)
            if is_simple
            else re.compile(re.escape(term), re.IGNORECASE)
        )
        patterns.append((term, pat))

    echoes: list[dict[str, Any]] = []
    prev_end_ms = 0
    for idx, (seg_id, text, start_ms, end_ms, confidence) in enumerate(segments):
        cleaned = (text or "").strip()
        gap_before = max(0, int(start_ms) - prev_end_ms) if idx > 0 else 0
        prev_end_ms = max(prev_end_ms, int(end_ms))
        if not cleaned:
            continue
        matched = [term for term, pat in patterns if pat.search(cleaned)]
        if len(matched) < min_hits:
            continue
        ratio = len(matched) / len(deduped)
        # Estimate how much of the segment text is covered by matched keyterms.
        matched_chars = sum(len(t) for t in matched)
        alnum_chars = sum(1 for ch in cleaned if ch.isalnum()) or 1
        coverage = min(1.0, matched_chars / alnum_chars)
        is_tail = idx >= len(segments) - 2 or (
            media_duration_ms is not None and media_duration_ms > 0 and start_ms >= media_duration_ms * 0.92
        )
        reasons: list[str] = []
        if ratio >= min_ratio:
            reasons.append(f"matched {len(matched)}/{len(deduped)} keyterms ({ratio:.0%})")
        if coverage >= 0.65:
            reasons.append(f"high keyterm density ({coverage:.0%})")
        if is_tail:
            reasons.append("tail_segment")
        if gap_before >= silence_gap_ms:
            reasons.append(f"after_{gap_before}ms_silence")
        if confidence is not None and confidence < 0.55:
            reasons.append(f"low_confidence({confidence:.2f})")
        if ratio >= min_ratio or coverage >= 0.65 or (is_tail and len(matched) >= min_hits):
            echoes.append(
                {
                    "seg_id": seg_id,
                    "start_ms": int(start_ms),
                    "end_ms": int(end_ms),
                    "hit_count": len(matched),
                    "total_keyterms": len(deduped),
                    "hit_ratio": round(ratio, 3),
                    "density": round(coverage, 3),
                    "matched_keyterms": matched[:20],
                    "reasons": reasons,
                    "text_preview": cleaned[:160],
                }
            )
    return echoes


def find_glossary_variant_hits(
    glossary: dict[str, Any],
    segments: list[tuple[str, str]],
) -> list[dict[str, Any]]:
    """Scan segments for known misspellings/aliases declared in glossary dict entries.

    Supports glossary entries like::

        {"Kain": {"translation": "凯恩", "variants": ["Kaim", "Kayne"]}}
    """
    import re

    hits: list[dict[str, Any]] = []
    if not isinstance(glossary, dict):
        return hits
    for canonical, meta in glossary.items():
        if not isinstance(meta, dict):
            continue
        raw_variants = meta.get("variants") or meta.get("aliases") or []
        if not isinstance(raw_variants, list):
            continue
        for raw_var in raw_variants:
            variant = str(raw_var).strip()
            if not variant or variant.lower() == str(canonical).strip().lower():
                continue
            is_simple = bool(re.fullmatch(r"[A-Za-z0-9]+", variant))
            pat = (
                re.compile(rf"\b{re.escape(variant)}\b", re.IGNORECASE)
                if is_simple
                else re.compile(re.escape(variant), re.IGNORECASE)
            )
            for seg_id, text in segments:
                if text and pat.search(text):
                    hits.append(
                        {
                            "seg_id": seg_id,
                            "canonical": str(canonical),
                            "variant": variant,
                            "text": text,
                        }
                    )
    return hits


def inject_runtime_options(payload: dict[str, Any], ctx: ProviderContext) -> dict[str, Any]:
    """Copy optional local ASR runtime knobs (device/compute_type/dtype/batch/attn/onnx) into worker payload."""
    models_cfg = ctx.cfg.get("models") if isinstance(ctx.cfg, dict) else {}
    if not isinstance(models_cfg, dict):
        models_cfg = {}
    profile = ctx.profile if isinstance(ctx.profile, dict) else {}
    mappings = (
        ("device", ("asr_device", "device")),
        ("compute_type", ("asr_compute_type", "compute_type")),
        ("dtype", ("asr_dtype", "dtype")),
        ("attn_implementation", ("attn_implementation",)),
        ("onnx_provider", ("onnx_provider",)),
    )
    for target_key, source_keys in mappings:
        if payload.get(target_key):
            continue
        for src_key in source_keys:
            val = profile.get(src_key) or models_cfg.get(src_key)
            if val is not None and str(val).strip():
                payload[target_key] = str(val).strip()
                break
    if not payload.get("batch_size"):
        for src_key in ("asr_batch_size", "batch_size"):
            val = profile.get(src_key) or models_cfg.get(src_key)
            if val is not None and str(val).strip() not in {"", "0"}:
                try:
                    bs = int(val)
                except (TypeError, ValueError):
                    continue
                if bs > 0:
                    payload["batch_size"] = bs
                    break
    return payload


class Provider:
    name = "base"
    capabilities: ClassVar[dict[str, bool]] = {
        "has_word_timestamps": False,
        "has_diarization": False,
        "has_confidence": False,
    }

    def transcribe(self, ctx: ProviderContext) -> ProviderOutput:
        raise NotImplementedError
