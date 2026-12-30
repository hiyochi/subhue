from __future__ import annotations

import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, ClassVar

import httpx

from ..core.cache import cache_id, get_cached, put_cached
from ..core.sanitize import redact_text
from ..schema.response import (
    EXIT_BUDGET,
    EXIT_DEPENDENCY,
    EXIT_NETWORK,
    EXIT_POLICY,
    SubhueError,
)
from .base import ProviderContext, ProviderOutput, ProviderSegment
from .gemini import (
    API_BASE,
    GeminiPolicyBlock,
    GeminiProvider,
    raise_gemini_http_error,
)
from .gemini_prompts import COPYRIGHT_MARKERS

DEFAULT_GEMINI_TRANSCRIBE_MODEL = "gemini-transcribe-1"
MAX_GEMINI_TRANSCRIBE_KEYTERMS = 1000
_SEGMENT_GAP_MS = 700
_SEGMENT_MAX_DURATION_MS = 8_000
_SENTENCE_ENDINGS = (".", "!", "?", "。", "！", "？")


def _parse_offset_ms(value: Any) -> int | None:
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return max(0, round(float(value) * 1000))
    raw = str(value).strip()
    if not raw:
        return None
    raw = raw.removesuffix("s")
    try:
        return max(0, round(float(raw) * 1000))
    except ValueError:
        return None


def _is_cjk_char(ch: str) -> bool:
    code = ord(ch)
    return (
        0x3000 <= code <= 0x303F  # CJK symbols and punctuation
        or 0x3040 <= code <= 0x309F  # Hiragana
        or 0x30A0 <= code <= 0x30FF  # Katakana
        or 0x3400 <= code <= 0x4DBF  # CJK Extension A
        or 0x4E00 <= code <= 0x9FFF  # CJK Unified Ideographs
        or 0xAC00 <= code <= 0xD7AF  # Hangul
        or 0xF900 <= code <= 0xFAFF  # CJK Compatibility Ideographs
        or 0xFF00 <= code <= 0xFFEF  # Fullwidth forms
    )


def _join_tokens(tokens: list[str]) -> str:
    """Join word or part strings without inserting spaces between CJK tokens or before punctuation."""
    parts = [str(t).strip() for t in tokens if str(t).strip()]
    if not parts:
        return ""
    out = parts[0]
    for tok in parts[1:]:
        prev_ch = out[-1]
        next_ch = tok[0]
        if next_ch in ".,!?;:)]}" or _is_cjk_char(prev_ch) or _is_cjk_char(next_ch):
            out += tok
        else:
            out += " " + tok
    return out


def _normalize_speaker_label(raw: str | None) -> str | None:
    label = str(raw or "").strip()
    if not label:
        return None
    # Normalize `spk:0` / `spk_0` to `spk_0` so chunk prefixing produces `cN_spk_0`.
    return label.replace(":", "_")


def build_transcribe_request_body(
    file_uri: str,
    mime_type: str,
    *,
    language: str | None = None,
    keyterms: list[str] | None = None,
    diarize: bool = True,
) -> dict[str, Any]:
    """Build a `generateContent` body for `gemini-transcribe-1` (`v1beta`).

    Always requests `VERBATIM` mode so filler/ad-lib speech, word timestamps,
    and speaker diarization remain enabled.
    """
    cfg: dict[str, Any] = {
        "mode": "VERBATIM",
        "wordTimestamp": True,
    }
    if diarize:
        cfg["diarizationMode"] = "SPEAKER"
    if language:
        cfg["languageCodes"] = [str(language).strip()]
    if keyterms:
        cleaned = [str(t).strip() for t in keyterms if str(t).strip()][:MAX_GEMINI_TRANSCRIBE_KEYTERMS]
        if cleaned:
            cfg["customVocabulary"] = cleaned
    return {
        "contents": [
            {
                "parts": [
                    {
                        "fileData": {
                            "mimeType": mime_type,
                            "fileUri": file_uri,
                        }
                    }
                ]
            }
        ],
        "generationConfig": {
            "audioTranscriptionConfig": cfg,
        },
    }


def extract_transcription_parts(response: dict[str, Any]) -> dict[str, Any]:
    """Parse multi-part `audioTranscription` responses from `generateContent`."""
    candidates = response.get("candidates") or []
    if not candidates:
        prompt_feedback = response.get("promptFeedback", {})
        reason = prompt_feedback.get("blockReason")
        if reason:
            raise GeminiPolicyBlock(reason, prompt_feedback)
        raise SubhueError(
            "GEMINI_EMPTY_RESPONSE",
            "Gemini Transcribe returned no candidates",
            exit_code=EXIT_NETWORK,
        )
    cand = candidates[0]
    finish = cand.get("finishReason", "STOP")
    if finish in COPYRIGHT_MARKERS:
        raise GeminiPolicyBlock(finish, cand.get("safetyRatings", {}))
    parts = (cand.get("content") or {}).get("parts") or []
    text_pieces: list[str] = []
    words: list[dict[str, Any]] = []
    primary_language: str | None = None
    for part in parts:
        tr = part.get("audioTranscription") or part.get("audio_transcription")
        if not isinstance(tr, dict):
            continue
        p_text = str(tr.get("text") or "").strip()
        if p_text:
            text_pieces.append(p_text)
        p_lang = str(tr.get("languageCode") or tr.get("language_code") or "").strip()
        if p_lang and not primary_language:
            primary_language = p_lang
        p_speaker = _normalize_speaker_label(tr.get("speakerLabel") or tr.get("speaker_label"))
        for w in tr.get("words") or []:
            if not isinstance(w, dict):
                continue
            token = str(w.get("word") or w.get("text") or "").strip()
            if not token:
                continue
            start_ms = _parse_offset_ms(w.get("startOffset") if "startOffset" in w else w.get("start_offset"))
            end_ms = _parse_offset_ms(w.get("endOffset") if "endOffset" in w else w.get("end_offset"))
            if start_ms is None or end_ms is None:
                continue
            w_speaker = _normalize_speaker_label(w.get("speakerLabel") or w.get("speaker_label")) or p_speaker
            entry: dict[str, Any] = {
                "text": token,
                "start_ms": start_ms,
                "end_ms": max(start_ms + 1, end_ms),
            }
            if w_speaker:
                entry["speaker"] = w_speaker
            if p_lang:
                entry["language"] = p_lang
            words.append(entry)
    return {
        "text": _join_tokens(text_pieces),
        "language": primary_language,
        "words": words,
    }


def _group_words_into_segments(
    words: list[dict[str, Any]],
    *,
    chunk_index: int,
    start_offset_ms: int,
    end_limit_ms: int,
    primary_language: str | None,
) -> tuple[list[ProviderSegment], list[str]]:
    segments: list[ProviderSegment] = []
    discovered_speakers: list[str] = []
    bucket: list[dict[str, Any]] = []

    def flush() -> None:
        if not bucket:
            return
        seg_start = start_offset_ms + int(bucket[0]["start_ms"])
        seg_end = start_offset_ms + int(bucket[-1]["end_ms"])
        if seg_start >= end_limit_ms:
            bucket.clear()
            return
        raw_spk = bucket[0].get("speaker")
        spk_ids: list[str] = []
        if raw_spk:
            local_id = raw_spk if str(raw_spk).startswith(f"c{chunk_index}_") else f"c{chunk_index}_{raw_spk}"
            spk_ids.append(local_id)
            if local_id not in discovered_speakers:
                discovered_speakers.append(local_id)
        lang = str(bucket[0].get("language") or primary_language or "") or None
        text = _join_tokens([str(w["text"]) for w in bucket])
        abs_words = [
            {
                "text": str(w["text"]),
                "start_ms": start_offset_ms + int(w["start_ms"]),
                "end_ms": start_offset_ms + int(w["end_ms"]),
            }
            for w in bucket
        ]
        if text:
            segments.append(
                ProviderSegment(
                    start_ms=max(0, seg_start),
                    end_ms=max(seg_start + 1, seg_end),
                    text=text,
                    language=lang,
                    kind="speech",
                    speaker_ids=spk_ids,
                    track=0,
                    words=abs_words,
                )
            )
        bucket.clear()

    for w in words:
        if bucket:
            prev = bucket[-1]
            spk_changed = w.get("speaker") != prev.get("speaker")
            gap = int(w["start_ms"]) - int(prev["end_ms"])
            dur = int(w["end_ms"]) - int(bucket[0]["start_ms"])
            prev_text = str(prev["text"])
            ends_sentence = prev_text.endswith(_SENTENCE_ENDINGS)
            if (
                spk_changed
                or gap > _SEGMENT_GAP_MS
                or dur > _SEGMENT_MAX_DURATION_MS
                or (ends_sentence and dur >= 1500)
            ):
                flush()
        bucket.append(w)
    flush()
    return segments, discovered_speakers


class GeminiTranscribeProvider(GeminiProvider):
    """Dedicated Google Gemini audio-only transcription provider (`gemini-transcribe-1`)."""

    name = "gemini-transcribe"
    capabilities: ClassVar[dict[str, bool]] = {
        "has_word_timestamps": True,
        "has_diarization": True,
        "has_confidence": False,
    }

    def _tr_cache_key(
        self,
        ctx: ProviderContext,
        chunk: dict[str, Any],
        model: str,
        language: str | None,
        keyterms: list[str],
    ) -> str:
        return "gemini_transcribe_chunk:" + cache_id(
            "gemini-transcribe-v1",
            ctx.media_input(),
            chunk.get("input_id"),
            chunk.get("index"),
            chunk.get("mime_type"),
            chunk.get("start_ms"),
            chunk.get("end_ms"),
            chunk.get("overlap_ms", 0),
            model,
            language or "",
            tuple(keyterms),
        )

    def _call_transcribe_chunk(
        self,
        client: httpx.Client,
        key: str,
        ctx: ProviderContext,
        chunk: dict[str, Any],
        *,
        model: str,
        language: str | None,
        keyterms: list[str],
        budget: dict[str, Any],
    ) -> dict[str, Any]:
        cache_key = self._tr_cache_key(ctx, chunk, model, language, keyterms)
        if ctx.resume:
            cached = get_cached(ctx.workspace_dir, cache_key)
            if cached is not None:
                return cached
        lock = budget.get("lock")
        if lock is not None:
            with lock:
                if budget["tokens"] > budget["limit"]:
                    raise SubhueError(
                        "CLOUD_BUDGET_EXCEEDED",
                        f"cloud token budget exceeded: {budget['tokens']} > {budget['limit']}",
                        exit_code=EXIT_BUDGET,
                        details={"tokens_used": budget["tokens"], "limit": budget["limit"]},
                    )
        upload = self.upload_file(client, key, Path(chunk["path"]), chunk["mime_type"], ctx)
        body = build_transcribe_request_body(
            upload["uri"],
            chunk["mime_type"],
            language=language,
            keyterms=keyterms,
            diarize=True,
        )
        max_retries = int(ctx.cfg["policies"].get("max_retries_per_chunk", 3))
        last_error: Exception | None = None
        try:
            for attempt in range(max_retries + 1):
                try:
                    resp = client.post(
                        f"{API_BASE}/models/{model}:generateContent",
                        headers={"x-goog-api-key": key},
                        json=body,
                        timeout=600.0,
                    )
                    if resp.status_code >= 400:
                        raise_gemini_http_error(resp, provider=self.name)
                    data = resp.json()
                    usage = data.get("usageMetadata", {})
                    tokens = int(usage.get("totalTokenCount", 0) or 0)
                    if lock is not None:
                        with lock:
                            budget["tokens"] += tokens
                            budget["chunks_done"] += 1
                            used = budget["tokens"]
                    else:
                        budget["tokens"] += tokens
                        budget["chunks_done"] += 1
                        used = budget["tokens"]
                    if used > budget["limit"]:
                        raise SubhueError(
                            "CLOUD_BUDGET_EXCEEDED",
                            f"cloud token budget exceeded: {used} > {budget['limit']}",
                            exit_code=EXIT_BUDGET,
                            details={"tokens_used": used, "limit": budget["limit"]},
                        )
                    payload = extract_transcription_parts(data)
                    result = {
                        "chunk_index": chunk["index"],
                        "start_ms": chunk["start_ms"],
                        "end_ms": chunk["end_ms"],
                        "overlap_ms": chunk.get("overlap_ms", 0),
                        "payload": payload,
                        "tokens": tokens,
                    }
                    put_cached(ctx.workspace_dir, cache_key, result)
                    return result
                except GeminiPolicyBlock:
                    raise
                except httpx.HTTPError as exc:
                    last_error = SubhueError(
                        "GEMINI_NETWORK_ERROR",
                        f"request failed: {redact_text(str(exc)[:300])}",
                        exit_code=EXIT_NETWORK,
                    )
                    if attempt >= max_retries:
                        raise last_error from exc
                    time.sleep(min(2**attempt, 8))
                except SubhueError as exc:
                    last_error = exc
                    if exc.exit_code in {EXIT_BUDGET, EXIT_POLICY, EXIT_DEPENDENCY}:
                        raise
                    if attempt >= max_retries:
                        raise
                    time.sleep(min(2**attempt, 8))
        finally:
            self.delete_file(client, key, upload.get("name"))
        if last_error:
            raise last_error
        raise SubhueError("GEMINI_ERROR", "chunk failed without error detail", exit_code=EXIT_NETWORK)

    def transcribe(self, ctx: ProviderContext) -> ProviderOutput:
        key = self._key(ctx)
        if not ctx.cfg["policies"].get("allow_cloud_upload", True):
            raise SubhueError(
                "CLOUD_UPLOAD_DISABLED",
                "allow_cloud_upload is false in config; use an offline profile or enable upload",
                exit_code=EXIT_POLICY,
            )
        model = str(
            ctx.profile.get("gemini_transcribe_model") or ctx.profile.get("model") or DEFAULT_GEMINI_TRANSCRIBE_MODEL
        )
        language = ctx.extra.get("language")
        keyterms = [str(t).strip() for t in (ctx.extra.get("keyterms") or []) if str(t).strip()][
            :MAX_GEMINI_TRANSCRIBE_KEYTERMS
        ]
        audio_ctx = ProviderContext(
            cfg=ctx.cfg,
            profile={**ctx.profile, "modality": "audio"},
            workspace_dir=ctx.workspace_dir,
            media_path=ctx.media_path,
            media=ctx.media,
            profile_name=ctx.profile_name,
            project_dir=ctx.project_dir,
            resume=ctx.resume,
            extra=ctx.extra,
        )
        chunks = self._prepare_chunks(audio_ctx)
        budget: dict[str, Any] = {
            "tokens": 0,
            "limit": int(ctx.cfg["policies"].get("max_cloud_tokens_per_run", 2_000_000)),
            "chunks_done": 0,
            "lock": threading.Lock(),
        }
        client, own_client = self._client_or_new()
        results: list[dict[str, Any]] = []
        failures: list[dict[str, Any]] = []
        errors: list[SubhueError] = []

        def run_chunk(chunk: dict[str, Any]) -> tuple[str, Any]:
            try:
                return (
                    "ok",
                    self._call_transcribe_chunk(
                        client,
                        key,
                        audio_ctx,
                        chunk,
                        model=model,
                        language=str(language) if language else None,
                        keyterms=keyterms,
                        budget=budget,
                    ),
                )
            except GeminiPolicyBlock as block:
                return ("blocked", {"chunk_index": chunk["index"], "reason": block.reason})
            except SubhueError as exc:
                return ("error", exc)

        try:
            if chunks:
                workers = max(1, min(3, len(chunks)))
                pool = ThreadPoolExecutor(max_workers=workers)
                try:
                    futures = {pool.submit(run_chunk, chunk): chunk for chunk in chunks}
                    for fut in as_completed(futures):
                        status, value = fut.result()
                        if status == "ok":
                            results.append(value)
                        elif status == "blocked":
                            failures.append(value)
                        else:
                            errors.append(value)
                finally:
                    pool.shutdown(wait=True, cancel_futures=True)
        finally:
            if own_client:
                client.close()
        if errors:
            raise errors[0]
        if failures:
            raise SubhueError(
                "CHUNK_BLOCKED_BY_POLICY",
                f"{len(failures)} chunk(s) blocked by provider policy",
                exit_code=EXIT_POLICY,
                details={"blocked_chunks": failures, "model": model},
            )
        results.sort(key=lambda r: r["chunk_index"])
        speakers: dict[str, Any] = {}
        per_chunk_segments: list[list[ProviderSegment]] = []
        local_speakers: list[dict[str, Any]] = []
        primary_language: str | None = ctx.media.get("language")
        any_words = False
        for res in results:
            idx = res["chunk_index"]
            payload = res["payload"]
            if payload.get("language") and not primary_language:
                primary_language = payload["language"]
            words = payload.get("words") or []
            if words:
                any_words = True
                segs, spks = _group_words_into_segments(
                    words,
                    chunk_index=idx,
                    start_offset_ms=res["start_ms"],
                    end_limit_ms=res["end_ms"],
                    primary_language=primary_language,
                )
                for sid in spks:
                    if sid not in speakers:
                        speakers[sid] = {
                            "name": f"Speaker (chunk {idx})",
                            "style": {"color": "#FFFFFF"},
                            "local": True,
                            "chunk_index": idx,
                        }
                        local_speakers.append({"id": sid, "chunk_index": idx})
            else:
                text = str(payload.get("text") or "").strip()
                segs = (
                    [
                        ProviderSegment(
                            start_ms=max(0, int(res["start_ms"])),
                            end_ms=max(int(res["start_ms"]) + 1, int(res["end_ms"])),
                            text=text,
                            language=primary_language,
                            kind="speech",
                        )
                    ]
                    if text
                    else []
                )
            per_chunk_segments.append(segs)
        segments: list[ProviderSegment] = []
        for i, res in enumerate(results):
            segs = per_chunk_segments[i]
            next_res = results[i + 1] if i + 1 < len(results) else None
            prev_res = results[i - 1] if i > 0 else None
            if prev_res is not None and res["start_ms"] < prev_res["end_ms"]:
                mid = (res["start_ms"] + prev_res["end_ms"]) // 2
                segs = [s for s in segs if s.start_ms >= mid]
            if next_res is not None and next_res["start_ms"] < res["end_ms"]:
                mid = (next_res["start_ms"] + res["end_ms"]) // 2
                segs = [s for s in segs if s.start_ms < mid]
            segments.extend(segs)
        segments.sort(key=lambda s: (s.start_ms, s.end_ms))
        merged = self._dedupe_overlap(segments)
        return ProviderOutput(
            provider=self.name,
            model=model,
            modality="audio",
            primary_language=primary_language,
            segments=merged,
            speakers=speakers,
            capabilities={
                "has_word_timestamps": any_words,
                "has_diarization": bool(speakers),
                "has_confidence": False,
            },
            report={
                "chunks_total": len(chunks),
                "chunks_ok": len(results),
                "tokens_used": budget["tokens"],
                "local_speakers": local_speakers,
                "keyterms_applied": len(keyterms),
            },
        )
