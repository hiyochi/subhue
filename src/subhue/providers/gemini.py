from __future__ import annotations

import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, ClassVar

import httpx
from rapidfuzz import fuzz

from ..core.cache import (
    atomic_media_output,
    cache_id,
    find_gemini_state_path,
    gemini_state_path,
    get_cached,
    media_chunks_dir,
    put_cached,
)
from ..core.config import get_secret
from ..core.sanitize import redact_text
from ..core.workspace import read_json, write_json_atomic
from ..media.chunker import (
    chunk_ranges,
    detect_speech_intervals_auto,
    encode_audio_chunk_capped,
    encode_proxy_chunk_capped,
)
from ..media.ffmpeg import extract_audio
from ..schema.response import (
    EXIT_BUDGET,
    EXIT_DEPENDENCY,
    EXIT_NETWORK,
    EXIT_POLICY,
    SubhueError,
)
from .base import Provider, ProviderContext, ProviderOutput, ProviderSegment
from .gemini_prompts import (
    COPYRIGHT_MARKERS,
    DEFAULT_GEMINI_MODEL,
    TIME_RE,
    GeminiPolicyBlock,
    build_request_body,
    build_response_schema,
    build_system_prompt,
    extract_response_payload,
    known_speakers_from_palette,
    load_palette,
    parse_timestamp_ms,
)

API_BASE = "https://generativelanguage.googleapis.com/v1beta"
__all__ = [
    "API_BASE",
    "COPYRIGHT_MARKERS",
    "DEFAULT_GEMINI_MODEL",
    "TIME_RE",
    "GeminiPolicyBlock",
    "GeminiProvider",
    "build_request_body",
    "build_response_schema",
    "build_system_prompt",
    "extract_response_payload",
    "fill_blocked_chunks",
    "known_speakers_from_palette",
    "load_palette",
    "parse_timestamp_ms",
]


_AUTH_ERROR_MARKERS = (
    "api_key_invalid",
    "api key not valid",
    "api key expired",
    "unauthenticated",
    "permission_denied",
)


def raise_gemini_http_error(
    resp: httpx.Response,
    *,
    provider: str = "gemini",
    error_code: str = "GEMINI_ERROR",
    prefix: str = "",
) -> None:
    """Raise a structured SubhueError for Gemini HTTP >= 400 responses.

    Classifies invalid/revoked/unauthorized API keys as EXIT_DEPENDENCY so callers
    fail fast without retrying.
    """
    status = resp.status_code
    body_snippet = redact_text((resp.text or "")[:300])
    lower = body_snippet.lower()
    is_auth = status in {401, 403} or (status == 400 and any(m in lower for m in _AUTH_ERROR_MARKERS))
    label = f"{prefix}: " if prefix else ""
    if is_auth:
        raise SubhueError(
            "API_KEY_INVALID",
            f"{label}Gemini API authentication failed (HTTP {status}): {body_snippet}",
            exit_code=EXIT_DEPENDENCY,
            hint="verify GEMINI_API_KEY in env / .env, or switch to another provider",
            details={"provider": provider, "status_code": status, "env_var": "GEMINI_API_KEY"},
        )
    if status in {429, 500, 502, 503, 504}:
        raise SubhueError(
            "GEMINI_RETRYABLE",
            f"{label}HTTP {status}",
            exit_code=EXIT_NETWORK,
            details={"provider": provider, "status_code": status},
        )
    raise SubhueError(
        error_code,
        f"{label}HTTP {status}: {body_snippet}",
        exit_code=EXIT_NETWORK,
        details={"provider": provider, "status_code": status},
    )


def _chunk_cache_key(ctx: ProviderContext, chunk: dict[str, Any], model: str, system_prompt: str) -> str:
    return "gemini_chunk:" + cache_id(
        "gemini-response-v2",
        ctx.media_input(),
        chunk.get("input_id"),
        chunk.get("index"),
        chunk.get("mime_type"),
        chunk.get("start_ms"),
        chunk.get("end_ms"),
        chunk.get("overlap_ms", 0),
        model,
        system_prompt,
    )


class GeminiProvider(Provider):
    name = "gemini"
    capabilities: ClassVar[dict[str, bool]] = {
        "has_word_timestamps": False,
        "has_diarization": True,
        "has_confidence": False,
    }

    def __init__(self, api_key: str | None = None, client: httpx.Client | None = None) -> None:
        self._api_key = api_key
        self._client = client
        self._remote_lock = threading.Lock()

    def _key(self, ctx: ProviderContext) -> str:
        key = self._api_key or get_secret("GEMINI_API_KEY", ctx.project_dir)
        if not key:
            raise SubhueError(
                "API_KEY_MISSING",
                "GEMINI_API_KEY is not set",
                exit_code=10,
                hint="export GEMINI_API_KEY=... or add it to project .env",
                options=[
                    {
                        "id": "local",
                        "label": "use offline profile live_concert_local",
                        "command": ["--profile", "live_concert_local"],
                    }
                ],
            )
        return key

    def _client_or_new(self) -> tuple[httpx.Client, bool]:
        if self._client is not None:
            return self._client, False
        return httpx.Client(timeout=httpx.Timeout(300.0, connect=30.0)), True

    def _register_remote(self, ctx: ProviderContext, file_uri: str, name: str) -> None:
        path = ctx.workspace_dir / "remote_files.json"
        with self._remote_lock:
            entries = read_json(path) if path.is_file() else []
            entries.append(
                {
                    "name": name,
                    "uri": file_uri,
                    "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                }
            )
            write_json_atomic(path, entries)

    def upload_file(
        self, client: httpx.Client, key: str, path: Path, mime_type: str, ctx: ProviderContext
    ) -> dict[str, Any]:
        size = path.stat().st_size
        headers = {
            "X-Goog-Upload-Protocol": "resumable",
            "X-Goog-Upload-Command": "start",
            "X-Goog-Upload-Header-Content-Length": str(size),
            "X-Goog-Upload-Header-Content-Type": mime_type,
            "Content-Type": "application/json",
        }
        start = client.post(
            f"{API_BASE.replace('/v1beta', '')}/upload/v1beta/files",
            headers={**headers, "x-goog-api-key": key},
            json={"file": {"display_name": path.name}},
            timeout=120.0,
        )
        upload_url = start.headers.get("x-goog-upload-url") or start.headers.get("X-Goog-Upload-URL")
        if start.status_code >= 400:
            raise_gemini_http_error(
                start, provider=self.name, error_code="GEMINI_UPLOAD_FAILED", prefix="upload start failed"
            )
        if not upload_url:
            raise SubhueError(
                "GEMINI_UPLOAD_FAILED",
                f"upload start failed ({start.status_code})",
                exit_code=EXIT_NETWORK,
                details={"body": redact_text(start.text[:400])},
            )
        with path.open("rb") as fh:
            finish = client.post(
                upload_url,
                headers={
                    "X-Goog-Upload-Offset": "0",
                    "X-Goog-Upload-Command": "upload, finalize",
                    "Content-Type": mime_type,
                },
                content=fh,
                timeout=300.0,
            )
        if finish.status_code >= 400:
            raise_gemini_http_error(
                finish, provider=self.name, error_code="GEMINI_UPLOAD_FAILED", prefix="upload failed"
            )
        info = (finish.json() or {}).get("file") or {}
        name = info.get("name")
        uri = info.get("uri")
        state = info.get("state", "ACTIVE")
        deadline = time.monotonic() + 180
        try:
            while state != "ACTIVE" and name and time.monotonic() < deadline:
                if state == "FAILED":
                    raise SubhueError(
                        "GEMINI_UPLOAD_FAILED",
                        f"uploaded file processing failed: {name}",
                        exit_code=EXIT_NETWORK,
                    )
                time.sleep(1.0)
                poll = client.get(f"{API_BASE}/{name}", headers={"x-goog-api-key": key})
                if poll.status_code >= 400:
                    raise_gemini_http_error(
                        poll, provider=self.name, error_code="GEMINI_UPLOAD_FAILED", prefix="upload status poll failed"
                    )
                info = poll.json()
                state = info.get("state", "ACTIVE")
            if state != "ACTIVE":
                raise SubhueError(
                    "GEMINI_UPLOAD_FAILED",
                    f"uploaded file did not become active in time (state={state})",
                    exit_code=EXIT_NETWORK,
                )
            if not uri:
                raise SubhueError("GEMINI_UPLOAD_FAILED", "upload returned no file uri", exit_code=EXIT_NETWORK)
        except Exception:
            self.delete_file(client, key, name)
            raise
        self._register_remote(ctx, uri, str(name or path.name))
        return {"uri": uri, "name": name, "mime_type": info.get("mimeType", mime_type)}

    def delete_file(self, client: httpx.Client, key: str, name: str | None) -> None:
        if not name:
            return
        try:
            client.delete(f"{API_BASE}/{name}", headers={"x-goog-api-key": key}, timeout=30.0)
        except Exception:
            pass

    def _prepare_chunks(self, ctx: ProviderContext) -> list[dict[str, Any]]:
        media = ctx.media
        media_input = ctx.media_input()
        _, _, audio_stream_index, audio_offset_ms, use_center = media_input
        existing_stem = ctx.workspace_dir / "stems" / "vocals_stereo.wav"
        vocal_stem_path: Path | None = (
            existing_stem
            if ctx.profile.get("vocal_sep") and existing_stem.is_file() and existing_stem.stat().st_size > 0
            else None
        )
        if vocal_stem_path is not None:
            audio_source = vocal_stem_path
            eff_offset_ms = 0
            eff_stream_index = None
            eff_center = False
            st = vocal_stem_path.stat()
            stem_sig: tuple[str, int, int] | None = (str(vocal_stem_path.resolve()), st.st_size, st.st_mtime_ns)
        else:
            audio_source = ctx.media_path
            eff_offset_ms = audio_offset_ms
            eff_stream_index = audio_stream_index
            eff_center = use_center
            stem_sig = None
        analysis_id = cache_id("gemini-analysis-v1", media_input, stem_sig)
        media_dir = media_chunks_dir(ctx.workspace_dir)
        fallback_wav = media_dir / f"gemini_analysis_{analysis_id}.wav"
        if not fallback_wav.is_file():
            with atomic_media_output(fallback_wav) as staged:
                extract_audio(
                    audio_source,
                    staged,
                    ctx.cfg,
                    sample_rate=16000,
                    mono=True,
                    audio_stream_index=(eff_stream_index or 0) if vocal_stem_path is None else None,
                    offset_ms=eff_offset_ms,
                    center=eff_center,
                    dynaudnorm=vocal_stem_path is None,
                )
        speech = detect_speech_intervals_auto(fallback_wav, ctx.cfg)
        use_video = ctx.profile.get("modality", "audio") == "video" and media.get("has_video")
        shot_cuts: list[int] | None = None
        if use_video and not media.get("is_vfr") and int(media.get("duration_ms") or 0) > 480_000:
            from ..media.ffmpeg import detect_shots

            try:
                shot_cuts = detect_shots(ctx.media_path, ctx.cfg)
            except SubhueError:
                shot_cuts = None
        if shot_cuts:
            ranges = chunk_ranges(int(media.get("duration_ms") or 0), speech, shot_cuts=shot_cuts)
        else:
            ranges = chunk_ranges(int(media.get("duration_ms") or 0), speech)
        chunks: list[dict[str, Any]] = []
        fps = float(ctx.profile.get("fps", 1))
        max_mb = float(ctx.profile.get("max_chunk_mb") or (18.0 if use_video else 12.0))
        for rng in ranges:
            idx = rng["index"]
            start, end = rng["start_ms"], rng["end_ms"]
            input_id = cache_id(
                "gemini-chunk-v1",
                media_input,
                start,
                end,
                bool(use_video),
                fps if use_video else None,
                stem_sig,
            )
            overlap_ms = (
                end - ranges[idx + 1]["start_ms"] if idx + 1 < len(ranges) and ranges[idx + 1]["start_ms"] < end else 0
            )
            if use_video:
                clip_src = media_dir / f"clip_{idx:03d}_{input_id}.mp4"
                if not clip_src.is_file() or clip_src.stat().st_size == 0:
                    with atomic_media_output(clip_src) as staged:
                        encode_proxy_chunk_capped(
                            ctx.media_path,
                            staged,
                            ctx.cfg,
                            start_ms=start,
                            end_ms=end,
                            max_chunk_mb=max_mb,
                            fps=fps,
                            center=eff_center,
                            offset_ms=eff_offset_ms,
                            audio_stream_index=eff_stream_index,
                            audio_src=vocal_stem_path,
                        )
                chunks.append(
                    {
                        **rng,
                        "input_id": input_id,
                        "path": str(clip_src),
                        "mime_type": "video/mp4",
                        "overlap_ms": overlap_ms,
                    }
                )
            else:
                audio = media_dir / f"audio_chunk_{idx:03d}_{input_id}.m4a"
                if not audio.is_file() or audio.stat().st_size == 0:
                    with atomic_media_output(audio) as staged:
                        encode_audio_chunk_capped(
                            audio_source,
                            staged,
                            ctx.cfg,
                            start_ms=start,
                            end_ms=end,
                            max_chunk_mb=max_mb,
                            center=eff_center,
                            offset_ms=eff_offset_ms,
                            audio_stream_index=eff_stream_index,
                        )
                chunks.append(
                    {
                        **rng,
                        "input_id": input_id,
                        "path": str(audio),
                        "mime_type": "audio/mp4",
                        "overlap_ms": overlap_ms,
                    }
                )
        return chunks

    def _call_chunk(
        self,
        client: httpx.Client,
        key: str,
        ctx: ProviderContext,
        chunk: dict[str, Any],
        system_prompt: str,
        model: str,
        budget: dict[str, Any],
    ) -> dict[str, Any]:
        idx = chunk["index"]
        cache_key = _chunk_cache_key(ctx, chunk, model, system_prompt)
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
        body = build_request_body(upload["uri"], chunk["mime_type"], system_prompt, idx, model=model)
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
                    payload = extract_response_payload(data)
                    result = {
                        "chunk_index": idx,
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

    def _stitch(
        self,
        ctx: ProviderContext,
        results: list[dict[str, Any]],
        known_speakers: dict[str, Any],
    ) -> tuple[list[ProviderSegment], dict[str, Any], dict[str, Any], str | None, list[dict[str, Any]]]:
        results.sort(key=lambda r: r["chunk_index"])
        speakers: dict[str, Any] = dict(known_speakers)
        per_chunk_segments: list[list[ProviderSegment]] = []
        local_speakers: list[dict[str, Any]] = []
        primary_language: str | None = ctx.media.get("language")
        for res in results:
            idx = res["chunk_index"]
            start_offset = res["start_ms"]
            end_limit = res["end_ms"]
            payload = res["payload"]
            if payload.get("language") and not primary_language:
                primary_language = payload["language"]
            chunk_speaker_map: dict[str, str] = {}
            for sp in payload.get("speakers") or []:
                raw_id = str(sp.get("id", ""))
                if not raw_id:
                    continue
                if raw_id in speakers:
                    chunk_speaker_map[raw_id] = raw_id
                    continue
                local_id = raw_id if raw_id.startswith(f"c{idx}_") else f"c{idx}_{raw_id}"
                chunk_speaker_map[raw_id] = local_id
                if local_id not in speakers:
                    speakers[local_id] = {
                        "name": sp.get("name") or f"Speaker (chunk {idx})",
                        "visual_cue": sp.get("visual_cue"),
                        "style": {"color": "#FFFFFF"},
                        "local": True,
                        "chunk_index": idx,
                    }
                    local_speakers.append(
                        {"id": local_id, "name": sp.get("name"), "visual_cue": sp.get("visual_cue"), "chunk_index": idx}
                    )
            chunk_segments: list[ProviderSegment] = []
            for item in payload.get("segments") or []:
                start = parse_timestamp_ms(item.get("start")) + start_offset
                end = parse_timestamp_ms(item.get("end")) + start_offset
                text = str(item.get("text", "")).strip()
                if not text:
                    continue
                if end <= start:
                    end = start + 500
                spk_ids: list[str] = []
                for raw in item.get("speaker_ids") or []:
                    raw_id = str(raw)
                    mapped = chunk_speaker_map.get(raw_id)
                    if mapped is None:
                        if raw_id in speakers or raw_id.startswith(f"c{idx}_"):
                            mapped = raw_id
                        else:
                            mapped = f"c{idx}_{raw_id}"
                        if mapped not in speakers:
                            speakers[mapped] = {
                                "name": f"Speaker (chunk {idx})",
                                "visual_cue": None,
                                "style": {"color": "#FFFFFF"},
                                "local": True,
                                "chunk_index": idx,
                            }
                            local_speakers.append({"id": mapped, "chunk_index": idx})
                    if mapped not in spk_ids:
                        spk_ids.append(mapped)
                chunk_segments.append(
                    ProviderSegment(
                        start_ms=max(0, start),
                        end_ms=max(start + 1, end),
                        text=text,
                        language=item.get("language") or primary_language,
                        kind=item.get("kind")
                        if item.get("kind") in {"speech", "singing", "sound_event", "music"}
                        else "speech",
                        speaker_ids=spk_ids,
                        track=int(item.get("track") or 0),
                    )
                )
            chunk_segments = [seg for seg in chunk_segments if seg.start_ms < end_limit]
            per_chunk_segments.append(chunk_segments)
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
        return merged, speakers, {"local_speakers": local_speakers}, primary_language, results

    def _dedupe_overlap(self, segments: list[ProviderSegment]) -> list[ProviderSegment]:
        out: list[ProviderSegment] = []
        for seg in segments:
            duplicate = False
            for prev in out[-3:]:
                overlap = min(prev.end_ms, seg.end_ms) - max(prev.start_ms, seg.start_ms)
                shorter = min(prev.end_ms - prev.start_ms, seg.end_ms - seg.start_ms)
                if shorter > 0 and overlap / shorter > 0.5:
                    sim = fuzz.ratio(prev.text, seg.text) / 100.0
                    if sim >= 0.75:
                        if seg.end_ms - seg.start_ms > prev.end_ms - prev.start_ms:
                            out[out.index(prev)] = seg
                        duplicate = True
                        break
            if not duplicate:
                out.append(seg)
        return out

    def transcribe(self, ctx: ProviderContext) -> ProviderOutput:
        key = self._key(ctx)
        if not ctx.cfg["policies"].get("allow_cloud_upload", True):
            raise SubhueError(
                "CLOUD_UPLOAD_DISABLED",
                "allow_cloud_upload is false in config; use live_concert_local or enable upload",
                exit_code=EXIT_POLICY,
            )
        model = ctx.profile.get("model") or DEFAULT_GEMINI_MODEL
        palette = load_palette(ctx.project_dir)
        known = known_speakers_from_palette(palette)
        system_prompt = build_system_prompt(palette, known)
        chunks = self._prepare_chunks(ctx)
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
                return ("ok", self._call_chunk(client, key, ctx, chunk, system_prompt, model, budget))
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
            budget_errors = [e for e in errors if e.exit_code == EXIT_BUDGET]
            raise (budget_errors or errors)[0]
        failures.sort(key=lambda f: f["chunk_index"])
        results.sort(key=lambda r: r["chunk_index"])
        if failures:
            state = {
                "chunks": [
                    {
                        "index": c["index"],
                        "start_ms": c["start_ms"],
                        "end_ms": c["end_ms"],
                        "path": c["path"],
                        "mime_type": c.get("mime_type"),
                        "input_id": c.get("input_id"),
                        "cache_key": _chunk_cache_key(ctx, c, model, system_prompt),
                    }
                    for c in chunks
                ],
                "completed_chunks": [r["chunk_index"] for r in results],
                "blocked_chunks": failures,
                "model": model,
            }
            write_json_atomic(gemini_state_path(ctx.workspace_dir), state)
            raise SubhueError(
                "CHUNK_BLOCKED_BY_POLICY",
                f"chunks blocked by provider policy: {failures}",
                exit_code=EXIT_POLICY,
                hint="re-run transcribe with --fill-blocked-chunks to fill blocked chunks locally",
                details={"failures": failures, "completed_chunks": [r["chunk_index"] for r in results]},
            )
        segments, speakers, report_extra, lang, _ = self._stitch(ctx, results, known)
        report = {
            "chunks": len(chunks),
            "tokens_used": budget["tokens"],
            "deduped_segments": len(segments),
            **report_extra,
        }
        return ProviderOutput(
            provider="gemini",
            model=model,
            modality=ctx.profile.get("modality", "video"),
            primary_language=lang,
            segments=segments,
            speakers=speakers,
            capabilities=self.capabilities,
            report=report,
        )


def fill_blocked_chunks(ctx: ProviderContext) -> ProviderOutput:
    state_path = find_gemini_state_path(ctx.workspace_dir)
    if state_path is None:
        raise SubhueError(
            "NO_BLOCKED_STATE",
            "no gemini_state.json found; run transcribe first to capture blocked chunks",
        )
    state = read_json(state_path)
    model = state.get("model", DEFAULT_GEMINI_MODEL)
    provider = GeminiProvider()
    chunk_paths = {int(c["index"]): c for c in state.get("chunks", [])}
    fingerprint = ctx.media.get("fingerprint")
    results: list[dict[str, Any]] = []
    for idx in state.get("completed_chunks", []):
        meta = chunk_paths.get(int(idx), {})
        cache_key = meta.get("cache_key")
        cached = get_cached(ctx.workspace_dir, cache_key) if cache_key else None
        if not cache_key:
            cached = get_cached(ctx.workspace_dir, f"gemini_chunk:{fingerprint}:{idx}:{model}")
        if cached is not None:
            results.append(cached)
    segments: list[ProviderSegment] = []
    speakers: dict[str, Any] = {}
    lang: str | None = None
    local_filled: list[int] = []
    palette = load_palette(ctx.project_dir)
    known = known_speakers_from_palette(palette)
    ordered_chunks = sorted(chunk_paths.values(), key=lambda c: int(c["index"]))
    chunk_bounds: dict[int, tuple[int | None, int | None]] = {}
    for pos, ch in enumerate(ordered_chunks):
        c_idx = int(ch["index"])
        c_start = int(ch["start_ms"])
        c_end = int(ch["end_ms"])
        prev_ch = ordered_chunks[pos - 1] if pos > 0 else None
        next_ch = ordered_chunks[pos + 1] if pos + 1 < len(ordered_chunks) else None
        keep_start = (
            (c_start + int(prev_ch["end_ms"])) // 2
            if prev_ch is not None and c_start < int(prev_ch["end_ms"])
            else None
        )
        keep_end = (
            (int(next_ch["start_ms"]) + c_end) // 2
            if next_ch is not None and int(next_ch["start_ms"]) < c_end
            else None
        )
        chunk_bounds[c_idx] = (keep_start, keep_end)

    def _in_chunk_window(seg_start: int, seg_end: int, c_idx: int) -> bool:
        keep_start, keep_end = chunk_bounds.get(c_idx, (None, None))
        mid = (seg_start + seg_end) // 2
        if keep_start is not None and mid < keep_start:
            return False
        return keep_end is None or mid < keep_end

    if results:
        for res in results:
            c_idx = int(res["chunk_index"])
            segments_raw, speakers_chunk, _, res_lang, _ = provider._stitch(ctx, [res], known)
            for sid, sp in speakers_chunk.items():
                speakers.setdefault(sid, sp)
            if not lang and res_lang:
                lang = res_lang
            for seg in segments_raw:
                if _in_chunk_window(seg.start_ms, seg.end_ms, c_idx):
                    segments.append(seg)
    from ..core.runner import run_worker
    from .base import ensure_wav_16k

    for blocked in state.get("blocked_chunks", []):
        idx = int(blocked.get("chunk_index", blocked.get("index")))
        chunk = chunk_paths.get(idx)
        if not chunk:
            continue
        input_suffix = f"_{chunk['input_id']}" if chunk.get("input_id") else ""
        wav_path = ensure_wav_16k(
            chunk["path"],
            media_chunks_dir(ctx.workspace_dir) / f"gemini_fallback_{idx:03d}{input_suffix}_16k.wav",
            ctx.cfg,
        )
        proc = run_worker(
            "local-asr",
            "transcribe_faster_whisper",
            {
                "audio_path": str(wav_path),
                "language": ctx.extra.get("language"),
                "model": "small",
            },
            ctx.cfg,
            timeout=3600,
        )
        offset = int(chunk["start_ms"])
        end_limit = int(chunk["end_ms"])
        for seg in proc.get("segments", []):
            text = str(seg.get("text", "")).strip()
            if not text:
                continue
            start = int(seg.get("start_ms", 0)) + offset
            end = max(start + 1, int(seg.get("end_ms", seg.get("start_ms", 0))) + offset)
            if start >= end_limit and idx < max(chunk_paths):
                continue
            if not _in_chunk_window(start, end, idx):
                continue
            words = [
                {
                    "text": w.get("text", ""),
                    "start_ms": int(w.get("start_ms", 0)) + offset,
                    "end_ms": int(w.get("end_ms", 0)) + offset,
                    "confidence": w.get("confidence"),
                }
                for w in seg.get("words") or []
            ]
            segments.append(
                ProviderSegment(
                    start_ms=start,
                    end_ms=end,
                    text=text,
                    language=proc.get("language") or lang,
                    words=words,
                )
            )
        local_filled.append(idx)
        if not lang:
            lang = proc.get("language")
    segments.sort(key=lambda s: (s.start_ms, s.end_ms))
    segments = provider._dedupe_overlap(segments)
    report: dict[str, Any] = {"local_filled_chunks": local_filled, "blocks_filled": len(local_filled)}
    if local_filled and speakers and bool(ctx.profile.get("relink_speakers", True)):
        from .diarize import relink_chunk_speakers, resolve_diarize_audio

        try:
            diarize_audio = resolve_diarize_audio(
                ctx.workspace_dir / "chunks",
                ctx.media_path,
                ctx.media,
                ctx.cfg,
            )
            report["speaker_relink"] = relink_chunk_speakers(
                segments,
                speakers,
                diarize_audio,
                ctx.cfg,
                model=str(ctx.profile.get("relink_model") or "wespeaker-resnet293"),
                apply=True,
            )
        except SubhueError as exc:
            report["speaker_relink"] = {"status": "skipped", "reason": f"{exc.error_code}: {exc.message}"}
    return ProviderOutput(
        provider="gemini",
        model=model,
        modality=ctx.profile.get("modality", "video"),
        primary_language=lang,
        segments=segments,
        speakers=speakers,
        capabilities=provider.capabilities,
        report=report,
    )
