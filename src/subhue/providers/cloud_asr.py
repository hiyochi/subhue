from __future__ import annotations

import json
import re
import time
from typing import Any, ClassVar

import httpx

from ..core.config import get_secret
from ..core.sanitize import redact_text
from ..schema.response import EXIT_DEPENDENCY, EXIT_HARDWARE, EXIT_NETWORK, EXIT_USAGE, SubhueError
from .base import Provider, ProviderContext, ProviderOutput, ProviderSegment

MOSS_API_URL = "https://api.mosi.cn/v1/audio/transcriptions"
MOSS_DEFAULT_MODEL = "moss-transcribe-diarize-pro"
MOSS_MAX_FILE_BYTES = 512 * 1024 * 1024
MOSS_MAX_KEYTERMS = 20
MOSS_MAX_KEYTERM_LEN = 30
MOSS_MAX_NEW_TOKENS_LIMIT = 40000

_COLOR_TAG_RE = re.compile(r"\[/?color[^\]]*\]")
_KEYTERM_TOKEN_RE = re.compile(r"[A-Za-z][A-Za-z0-9'!&+\-]{2,}")
_KEYTERM_STOPWORDS = {
    "the",
    "and",
    "for",
    "you",
    "are",
    "was",
    "were",
    "with",
    "that",
    "this",
    "from",
    "your",
    "have",
    "has",
    "had",
    "not",
    "but",
    "all",
    "can",
    "will",
    "lalala",
}


def extract_keyterms_from_ref(
    text: str,
    *,
    limit: int = MOSS_MAX_KEYTERMS,
    max_len: int = MOSS_MAX_KEYTERM_LEN,
) -> list[str]:
    """Extract distinctive ASCII/mixed terms from reference lyrics for ASR keyterms."""
    cleaned = _COLOR_TAG_RE.sub(" ", text)
    seen: set[str] = set()
    terms: list[str] = []
    for match in _KEYTERM_TOKEN_RE.finditer(cleaned):
        token = match.group(0).strip("'-")
        if len(token) < 3 or len(token) > max_len:
            continue
        low = token.lower()
        if low in _KEYTERM_STOPWORDS or low.startswith("lala"):
            continue
        if low in seen:
            continue
        seen.add(low)
        terms.append(token)
        if len(terms) >= limit:
            break
    return terms


def _raise_auth_if_needed(resp: httpx.Response, *, provider: str, env_var: str, prefix: str = "") -> None:
    if resp.status_code not in {401, 403}:
        return
    label = f"{prefix}: " if prefix else ""
    raise SubhueError(
        "API_KEY_INVALID",
        f"{label}{provider} API authentication failed (HTTP {resp.status_code}): {redact_text((resp.text or '')[:300])}",
        exit_code=EXIT_DEPENDENCY,
        hint=f"verify {env_var} in env / .env, or switch to another provider",
        details={"provider": provider, "status_code": resp.status_code, "env_var": env_var},
    )


_CAPABILITIES_BY_PROVIDER: dict[str, dict[str, bool]] = {
    "deepgram": {"has_word_timestamps": True, "has_diarization": True, "has_confidence": True},
    "assemblyai": {"has_word_timestamps": True, "has_diarization": True, "has_confidence": True},
    "moss": {"has_word_timestamps": False, "has_diarization": True, "has_confidence": False},
}


class CloudAsrProvider(Provider):
    capabilities: ClassVar[dict[str, bool]] = {
        "has_word_timestamps": False,
        "has_diarization": True,
        "has_confidence": False,
    }

    def __new__(cls, name: str, client: httpx.Client | None = None):
        if cls is CloudAsrProvider:
            subclasses: dict[str, type[CloudAsrProvider]] = {
                "deepgram": DeepgramProvider,
                "assemblyai": AssemblyAIProvider,
                "moss": MossProvider,
            }
            if name not in subclasses:
                raise ValueError(name)
            return super().__new__(subclasses[name])
        return super().__new__(cls)

    def __init__(self, name: str, client: httpx.Client | None = None) -> None:
        if name not in _CAPABILITIES_BY_PROVIDER:
            raise ValueError(name)
        self.name = name
        self._capabilities = dict(_CAPABILITIES_BY_PROVIDER[name])
        self._client = client

    def _ensure_audio(self, ctx: ProviderContext):
        from .base import prepare_analysis_audio

        audio, _ = prepare_analysis_audio(ctx, prefix="cloud", dynaudnorm=False)
        return audio

    def transcribe(self, ctx: ProviderContext) -> ProviderOutput:
        if not ctx.cfg["policies"].get("allow_cloud_upload", True):
            raise SubhueError("CLOUD_UPLOAD_DISABLED", "allow_cloud_upload is false", exit_code=25)
        if self.name == "deepgram":
            return self._deepgram(ctx)
        if self.name == "moss":
            return self._moss(ctx)
        return self._assemblyai(ctx)

    def _deepgram(self, ctx: ProviderContext) -> ProviderOutput:
        key = get_secret("DEEPGRAM_API_KEY", ctx.project_dir)
        if not key:
            raise SubhueError(
                "API_KEY_MISSING",
                "DEEPGRAM_API_KEY is not set",
                exit_code=10,
                hint="export DEEPGRAM_API_KEY=...",
            )
        audio = self._ensure_audio(ctx)
        model = str(ctx.profile.get("model") or "nova-2")
        from .base import resolve_keyterms

        keyterms = resolve_keyterms(ctx)
        params: dict[str, str | list[str]] = {
            "model": model,
            "punctuate": "true",
            "utterances": "true",
            "smart_format": "true",
            "diarize": "true",
            "detect_language": "true",
        }
        if keyterms:
            dg_param = "keyterm" if model.lower().startswith("nova-3") else "keywords"
            params[dg_param] = keyterms
        client = self._client or httpx.Client(timeout=300.0)
        try:
            with audio.open("rb") as fh:
                resp = client.post(
                    "https://api.deepgram.com/v1/listen",
                    params=params,
                    headers={"Authorization": f"Token {key}", "Content-Type": "audio/wav"},
                    content=fh,
                )
            if resp.status_code >= 400:
                _raise_auth_if_needed(resp, provider="deepgram", env_var="DEEPGRAM_API_KEY")
                raise SubhueError(
                    "DEEPGRAM_ERROR",
                    f"HTTP {resp.status_code}: {redact_text(resp.text[:300])}",
                    exit_code=EXIT_NETWORK if resp.status_code in {429, 500, 502, 503} else EXIT_DEPENDENCY,
                )
            data = resp.json()
        except httpx.HTTPError as exc:
            raise SubhueError(
                "DEEPGRAM_NETWORK_ERROR",
                f"request failed: {redact_text(str(exc)[:300])}",
                exit_code=EXIT_NETWORK,
            ) from exc
        except ValueError as exc:
            raise SubhueError(
                "DEEPGRAM_ERROR",
                f"invalid JSON response: {redact_text(str(exc)[:200])}",
                exit_code=EXIT_NETWORK,
            ) from exc
        finally:
            if self._client is None:
                client.close()
        segments: list[ProviderSegment] = []
        speakers: dict[str, Any] = {}
        results = data.get("results", {})
        utterances = results.get("utterances") or []
        if utterances:
            for utt in utterances:
                spk = utt.get("speaker")
                spk_id = f"spk_{spk}" if spk is not None else None
                words = [
                    {
                        "text": w.get("punctuated_word") or w.get("word", ""),
                        "start_ms": round(float(w.get("start", 0)) * 1000),
                        "end_ms": round(float(w.get("end", 0)) * 1000),
                        "confidence": w.get("confidence"),
                        "speaker_id": f"spk_{w.get('speaker')}" if w.get("speaker") is not None else None,
                    }
                    for w in utt.get("words") or []
                ]
                start_ms = round(float(utt.get("start", 0)) * 1000)
                end_ms = round(float(utt.get("end", 0)) * 1000)
                if spk_id:
                    speakers.setdefault(spk_id, {"name": f"Speaker {spk}", "style": {"color": "#FFFFFF"}})
                segments.append(
                    ProviderSegment(
                        start_ms=start_ms,
                        end_ms=end_ms,
                        text=str(utt.get("transcript", "")).strip(),
                        language=(results.get("channels") or [{}])[0].get("detected_language"),
                        speaker_ids=[spk_id] if spk_id else [],
                        words=words,
                    )
                )
        else:
            alt = (results.get("channels") or [{}])[0].get("alternatives") or [{}]
            for alt_item in alt[:1]:
                text = str(alt_item.get("transcript", "")).strip()
                if text:
                    segments.append(
                        ProviderSegment(
                            start_ms=0,
                            end_ms=int(ctx.media.get("duration_ms") or 1000),
                            text=text,
                            language=(results.get("channels") or [{}])[0].get("detected_language"),
                        )
                    )
        return ProviderOutput(
            provider="deepgram",
            model=model,
            modality="audio",
            primary_language=(results.get("channels") or [{}])[0].get("detected_language"),
            segments=[s for s in segments if s.text],
            speakers=speakers,
            capabilities=self.capabilities,
            report={"utterances": len(utterances), "keyterms_applied": len(keyterms)},
        )

    def _assemblyai(self, ctx: ProviderContext) -> ProviderOutput:
        key = get_secret("ASSEMBLYAI_API_KEY", ctx.project_dir)
        if not key:
            raise SubhueError(
                "API_KEY_MISSING",
                "ASSEMBLYAI_API_KEY is not set",
                exit_code=10,
                hint="export ASSEMBLYAI_API_KEY=...",
            )
        audio = self._ensure_audio(ctx)
        headers = {"authorization": key}
        client = self._client or httpx.Client(timeout=300.0)
        try:
            with audio.open("rb") as fh:
                upload = client.post(
                    "https://api.assemblyai.com/v2/upload",
                    headers=headers,
                    content=fh,
                )
            if upload.status_code >= 400:
                _raise_auth_if_needed(
                    upload, provider="assemblyai", env_var="ASSEMBLYAI_API_KEY", prefix="upload failed"
                )
                raise SubhueError(
                    "ASSEMBLYAI_ERROR",
                    f"upload failed ({upload.status_code}): {redact_text(upload.text[:200])}",
                    exit_code=EXIT_NETWORK,
                )
            audio_url = upload.json().get("upload_url")
            if not audio_url:
                raise SubhueError("ASSEMBLYAI_ERROR", "missing upload_url in response", exit_code=EXIT_NETWORK)
            body: dict[str, Any] = {"audio_url": audio_url, "speaker_labels": True}
            if ctx.extra.get("language"):
                body["language_code"] = ctx.extra["language"]
            from .base import resolve_keyterms

            keyterms = resolve_keyterms(ctx)
            if keyterms:
                body["word_boost"] = keyterms
            created = client.post("https://api.assemblyai.com/v2/transcript", headers=headers, json=body)
            if created.status_code >= 400:
                _raise_auth_if_needed(
                    created, provider="assemblyai", env_var="ASSEMBLYAI_API_KEY", prefix="transcript create failed"
                )
                raise SubhueError(
                    "ASSEMBLYAI_ERROR",
                    f"transcript create failed ({created.status_code})",
                    exit_code=EXIT_NETWORK,
                )
            tid = created.json().get("id")
            if not tid:
                raise SubhueError("ASSEMBLYAI_ERROR", "missing transcript id in response", exit_code=EXIT_NETWORK)
            deadline = time.monotonic() + 1800
            data: dict[str, Any] = {}
            transient_errors = 0
            while time.monotonic() < deadline:
                poll = client.get(f"https://api.assemblyai.com/v2/transcript/{tid}", headers=headers)
                if poll.status_code in {429, 500, 502, 503, 504}:
                    transient_errors += 1
                    if transient_errors > 5:
                        raise SubhueError(
                            "ASSEMBLYAI_ERROR",
                            f"poll failed ({poll.status_code}) after retries",
                            exit_code=EXIT_NETWORK,
                        )
                    time.sleep(3.0)
                    continue
                if poll.status_code >= 400:
                    _raise_auth_if_needed(
                        poll, provider="assemblyai", env_var="ASSEMBLYAI_API_KEY", prefix="poll failed"
                    )
                    raise SubhueError(
                        "ASSEMBLYAI_ERROR",
                        f"poll failed ({poll.status_code}): {redact_text(poll.text[:200])}",
                        exit_code=EXIT_DEPENDENCY,
                    )
                transient_errors = 0
                data = poll.json()
                if data.get("status") in {"completed", "error"}:
                    break
                time.sleep(3.0)
            if data.get("status") != "completed":
                raise SubhueError(
                    "ASSEMBLYAI_ERROR",
                    f"transcription failed: {data.get('error')}",
                    exit_code=EXIT_NETWORK,
                )
        except httpx.HTTPError as exc:
            raise SubhueError(
                "ASSEMBLYAI_NETWORK_ERROR",
                f"request failed: {redact_text(str(exc)[:300])}",
                exit_code=EXIT_NETWORK,
            ) from exc
        except ValueError as exc:
            raise SubhueError(
                "ASSEMBLYAI_ERROR",
                f"invalid JSON response: {redact_text(str(exc)[:200])}",
                exit_code=EXIT_NETWORK,
            ) from exc
        finally:
            if self._client is None:
                client.close()
        segments: list[ProviderSegment] = []
        speakers: dict[str, Any] = {}
        for utt in data.get("utterances") or []:
            spk = utt.get("speaker")
            spk_id = f"spk_{spk}" if spk is not None else None
            if spk_id:
                speakers.setdefault(spk_id, {"name": f"Speaker {spk}", "style": {"color": "#FFFFFF"}})
            words = [
                {
                    "text": w.get("text", ""),
                    "start_ms": int(w.get("start", 0)),
                    "end_ms": int(w.get("end", 0)),
                    "confidence": w.get("confidence"),
                    "speaker_id": f"spk_{w.get('speaker')}" if w.get("speaker") is not None else None,
                }
                for w in utt.get("words") or []
            ]
            segments.append(
                ProviderSegment(
                    start_ms=int(utt.get("start", 0)),
                    end_ms=int(utt.get("end", 0)),
                    text=str(utt.get("text", "")).strip(),
                    language=data.get("language_code"),
                    speaker_ids=[spk_id] if spk_id else [],
                    words=words,
                )
            )
        return ProviderOutput(
            provider="assemblyai",
            model="best",
            modality="audio",
            primary_language=data.get("language_code"),
            segments=[s for s in segments if s.text],
            speakers=speakers,
            capabilities=self.capabilities,
            report={"utterances": len(segments), "keyterms_applied": len(keyterms)},
        )

    def _moss(self, ctx: ProviderContext) -> ProviderOutput:
        key = get_secret("MOSS_API_KEY", ctx.project_dir)
        if not key:
            raise SubhueError(
                "API_KEY_MISSING",
                "MOSS_API_KEY is not set",
                exit_code=10,
                hint="export MOSS_API_KEY=...",
            )
        keyterms_raw = ctx.extra.get("keyterms")
        if keyterms_raw is None:
            keyterms_raw = ctx.profile.get("keyterms")
        keyterms: list[str] | None = None
        if keyterms_raw is not None:
            if not isinstance(keyterms_raw, list) or len(keyterms_raw) > MOSS_MAX_KEYTERMS:
                raise SubhueError(
                    "INVALID_KEYTERMS",
                    f"MOSS keyterms must be a list of at most {MOSS_MAX_KEYTERMS} strings",
                    exit_code=EXIT_USAGE,
                )
            keyterms = []
            for item in keyterms_raw:
                term = str(item).strip()
                if not term or len(term) > MOSS_MAX_KEYTERM_LEN:
                    raise SubhueError(
                        "INVALID_KEYTERMS",
                        f"MOSS keyterm must be 1-{MOSS_MAX_KEYTERM_LEN} characters: {item!r}",
                        exit_code=EXIT_USAGE,
                    )
                keyterms.append(term)
        max_new_tokens_raw = ctx.extra.get("max_new_tokens")
        if max_new_tokens_raw is None:
            max_new_tokens_raw = ctx.profile.get("max_new_tokens")
        max_new_tokens: int | None = None
        if max_new_tokens_raw is not None:
            if isinstance(max_new_tokens_raw, bool):
                raise SubhueError(
                    "INVALID_MAX_NEW_TOKENS",
                    "MOSS max_new_tokens must be an integer, not bool",
                    exit_code=EXIT_USAGE,
                )
            try:
                max_new_tokens = int(max_new_tokens_raw)
            except (TypeError, ValueError) as exc:
                raise SubhueError(
                    "INVALID_MAX_NEW_TOKENS",
                    f"invalid MOSS max_new_tokens: {max_new_tokens_raw!r}",
                    exit_code=EXIT_USAGE,
                ) from exc
            if not (1 <= max_new_tokens <= MOSS_MAX_NEW_TOKENS_LIMIT):
                raise SubhueError(
                    "INVALID_MAX_NEW_TOKENS",
                    f"MOSS max_new_tokens must be between 1 and {MOSS_MAX_NEW_TOKENS_LIMIT}",
                    exit_code=EXIT_USAGE,
                )

        audio = self._ensure_audio(ctx)
        if audio.stat().st_size > MOSS_MAX_FILE_BYTES:
            raise SubhueError(
                "MOSS_FILE_TOO_LARGE",
                f"audio file exceeds MOSS 512 MB limit: {audio.stat().st_size} bytes",
                exit_code=EXIT_HARDWARE,
            )
        model = str(ctx.profile.get("model") or MOSS_DEFAULT_MODEL)
        form_data: dict[str, str] = {
            "model": model,
            "response_format": "json",
            "diarize": "true",
        }
        if keyterms:
            form_data["keyterms"] = json.dumps(keyterms, ensure_ascii=False)
        if max_new_tokens is not None:
            form_data["max_new_tokens"] = str(max_new_tokens)

        client = self._client or httpx.Client(timeout=600.0)
        try:
            with audio.open("rb") as fh:
                resp = client.post(
                    MOSS_API_URL,
                    headers={"Authorization": f"Bearer {key}"},
                    data=form_data,
                    files={"file": (audio.name, fh, "audio/wav")},
                )
            if resp.status_code >= 400:
                _raise_auth_if_needed(resp, provider="moss", env_var="MOSS_API_KEY")
                if resp.status_code in {429, 500, 502, 503, 504}:
                    code = EXIT_NETWORK
                elif resp.status_code == 400:
                    code = EXIT_USAGE
                else:
                    code = EXIT_DEPENDENCY
                raise SubhueError(
                    "MOSS_ERROR",
                    f"HTTP {resp.status_code}: {redact_text(resp.text[:300])}",
                    exit_code=code,
                )
            try:
                data = resp.json()
            except ValueError as exc:
                raise SubhueError(
                    "MOSS_ERROR",
                    f"invalid JSON response: {redact_text(resp.text[:200])}",
                    exit_code=EXIT_NETWORK,
                ) from exc
        except httpx.HTTPError as exc:
            raise SubhueError(
                "MOSS_NETWORK_ERROR",
                f"request failed: {redact_text(str(exc)[:300])}",
                exit_code=EXIT_NETWORK,
            ) from exc
        finally:
            if self._client is None:
                client.close()

        lang = ctx.extra.get("language")
        segments: list[ProviderSegment] = []
        speakers: dict[str, Any] = {}
        warnings: list[str] = []
        raw_segments = data.get("segments") or []
        for seg in raw_segments:
            text = str(seg.get("text", "")).strip()
            if not text:
                continue
            start_ms = max(0, round(float(seg.get("start", 0)) * 1000))
            end_ms = max(start_ms, round(float(seg.get("end", 0)) * 1000))
            spk = seg.get("speaker")
            spk_id = str(spk).strip() if spk is not None and str(spk).strip() else None
            if spk_id:
                speakers.setdefault(spk_id, {"name": f"Speaker {spk_id}", "style": {"color": "#FFFFFF"}})
            segments.append(
                ProviderSegment(
                    start_ms=start_ms,
                    end_ms=end_ms,
                    text=text,
                    language=lang,
                    speaker_ids=[spk_id] if spk_id else [],
                )
            )
        if not segments:
            flat_text = str(data.get("text", "")).strip()
            if flat_text:
                dur_ms = (
                    round(float(data["duration"]) * 1000)
                    if data.get("duration") is not None
                    else int(ctx.media.get("duration_ms") or 1000)
                )
                segments.append(
                    ProviderSegment(
                        start_ms=0,
                        end_ms=max(1, dur_ms),
                        text=flat_text,
                        language=lang,
                    )
                )
                warnings.append("MOSS returned no timestamped segments; fell back to single full-duration segment")

        report: dict[str, Any] = {
            "segments": len(segments),
            "duration_s": data.get("duration"),
            "usage": data.get("usage") or {},
            "keyterms_applied": len(keyterms or []),
        }
        if warnings:
            report["warnings"] = warnings
        return ProviderOutput(
            provider="moss",
            model=model,
            modality="audio",
            primary_language=lang,
            segments=segments,
            speakers=speakers,
            capabilities=dict(self._capabilities),
            report=report,
        )


class DeepgramProvider(CloudAsrProvider):
    capabilities: ClassVar[dict[str, bool]] = _CAPABILITIES_BY_PROVIDER["deepgram"]


class AssemblyAIProvider(CloudAsrProvider):
    capabilities: ClassVar[dict[str, bool]] = _CAPABILITIES_BY_PROVIDER["assemblyai"]


class MossProvider(CloudAsrProvider):
    capabilities: ClassVar[dict[str, bool]] = _CAPABILITIES_BY_PROVIDER["moss"]
