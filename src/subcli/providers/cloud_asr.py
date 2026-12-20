from __future__ import annotations

import time
from typing import Any, ClassVar

import httpx

from ..core.config import get_secret
from ..core.sanitize import redact_text
from ..media.ffmpeg import extract_audio
from ..schema.response import EXIT_NETWORK, SubcliError
from .base import Provider, ProviderContext, ProviderOutput, ProviderSegment


class CloudAsrProvider(Provider):
    capabilities: ClassVar[dict[str, bool]] = {
        "has_word_timestamps": True,
        "has_diarization": True,
        "has_confidence": True,
    }

    def __init__(self, name: str, client: httpx.Client | None = None) -> None:
        if name not in {"deepgram", "assemblyai"}:
            raise ValueError(name)
        self.name = name
        self._client = client

    def _ensure_audio(self, ctx: ProviderContext):
        audio = ctx.workspace_dir / "chunks" / "cloud_16k.wav"
        if not audio.is_file():
            extract_audio(
                ctx.media_path,
                audio,
                ctx.cfg,
                sample_rate=16000,
                mono=True,
                audio_stream_index=ctx.media.get("audio_stream_index") or 0,
                offset_ms=ctx.media.get("audio_start_offset_ms") or 0,
            )
        return audio

    def transcribe(self, ctx: ProviderContext) -> ProviderOutput:
        if not ctx.cfg["policies"].get("allow_cloud_upload", True):
            raise SubcliError(
                "CLOUD_UPLOAD_DISABLED", "allow_cloud_upload is false", exit_code=25
            )
        if self.name == "deepgram":
            return self._deepgram(ctx)
        return self._assemblyai(ctx)

    def _deepgram(self, ctx: ProviderContext) -> ProviderOutput:
        key = get_secret("DEEPGRAM_API_KEY", ctx.project_dir)
        if not key:
            raise SubcliError(
                "API_KEY_MISSING",
                "DEEPGRAM_API_KEY is not set",
                exit_code=10,
                hint="export DEEPGRAM_API_KEY=...",
            )
        audio = self._ensure_audio(ctx)
        model = ctx.profile.get("model") or "nova-2"
        client = self._client or httpx.Client(timeout=300.0)
        try:
            resp = client.post(
                "https://api.deepgram.com/v1/listen",
                params={
                    "model": model,
                    "punctuate": "true",
                    "utterances": "true",
                    "smart_format": "true",
                    "diarize": "true",
                    "detect_language": "true",
                },
                headers={"Authorization": f"Token {key}", "Content-Type": "audio/wav"},
                content=audio.read_bytes(),
            )
            if resp.status_code >= 400:
                raise SubcliError(
                    "DEEPGRAM_ERROR",
                    f"HTTP {resp.status_code}: {redact_text(resp.text[:300])}",
                    exit_code=EXIT_NETWORK if resp.status_code in {429, 500, 502, 503} else 10,
                )
            data = resp.json()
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
                    speakers.setdefault(spk_id, {"name": f"Speaker {spk}", "style": {"color": "#CCCCCC"}})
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
            report={"utterances": len(utterances)},
        )

    def _assemblyai(self, ctx: ProviderContext) -> ProviderOutput:
        key = get_secret("ASSEMBLYAI_API_KEY", ctx.project_dir)
        if not key:
            raise SubcliError(
                "API_KEY_MISSING",
                "ASSEMBLYAI_API_KEY is not set",
                exit_code=10,
                hint="export ASSEMBLYAI_API_KEY=...",
            )
        audio = self._ensure_audio(ctx)
        headers = {"authorization": key}
        client = self._client or httpx.Client(timeout=300.0)
        try:
            upload = client.post(
                "https://api.assemblyai.com/v2/upload",
                headers=headers,
                content=audio.read_bytes(),
            )
            if upload.status_code >= 400:
                raise SubcliError(
                    "ASSEMBLYAI_ERROR",
                    f"upload failed ({upload.status_code}): {redact_text(upload.text[:200])}",
                    exit_code=EXIT_NETWORK,
                )
            audio_url = upload.json()["upload_url"]
            body: dict[str, Any] = {"audio_url": audio_url, "speaker_labels": True}
            if ctx.extra.get("language"):
                body["language_code"] = ctx.extra["language"]
            created = client.post(
                "https://api.assemblyai.com/v2/transcript", headers=headers, json=body
            )
            if created.status_code >= 400:
                raise SubcliError(
                    "ASSEMBLYAI_ERROR",
                    f"transcript create failed ({created.status_code})",
                    exit_code=EXIT_NETWORK,
                )
            tid = created.json()["id"]
            deadline = time.monotonic() + 1800
            data: dict[str, Any] = {}
            while time.monotonic() < deadline:
                poll = client.get(
                    f"https://api.assemblyai.com/v2/transcript/{tid}", headers=headers
                )
                data = poll.json()
                if data.get("status") in {"completed", "error"}:
                    break
                time.sleep(3.0)
            if data.get("status") != "completed":
                raise SubcliError(
                    "ASSEMBLYAI_ERROR",
                    f"transcription failed: {data.get('error')}",
                    exit_code=EXIT_NETWORK,
                )
        finally:
            if self._client is None:
                client.close()
        segments: list[ProviderSegment] = []
        speakers: dict[str, Any] = {}
        for utt in data.get("utterances") or []:
            spk = utt.get("speaker")
            spk_id = f"spk_{spk}" if spk is not None else None
            if spk_id:
                speakers.setdefault(spk_id, {"name": f"Speaker {spk}", "style": {"color": "#CCCCCC"}})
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
            report={"utterances": len(segments)},
        )
