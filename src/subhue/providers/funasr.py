from __future__ import annotations

import re
from typing import Any, ClassVar

from ..core.runner import run_worker
from .base import (
    Provider,
    ProviderContext,
    ProviderOutput,
    ProviderSegment,
    inject_runtime_options,
    prepare_analysis_audio,
    resolve_keyterms,
)
from .diarize import (
    assign_default_speaker_colors,
    diarize_provider_output,
    requested_diarize_model,
    requested_num_speakers,
    should_auto_color,
    should_diarize,
)

_CJK = r"\u3400-\u4dbf\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af"


def _normalize_funasr_text(text: str) -> str:
    text = re.sub(rf"(?<=[{_CJK}])\s+(?=[{_CJK}0-9])", "", text)
    text = re.sub(rf"(?<=[0-9])\s+(?=[{_CJK}])", "", text)
    return text.strip()


def _timestamp_pairs(raw: Any) -> list[tuple[int, int]]:
    if not isinstance(raw, list) or not raw:
        return []
    if all(isinstance(v, (int, float)) for v in raw[:2]):
        return [(round(float(raw[0])), round(float(raw[1])))]
    pairs: list[tuple[int, int]] = []
    for entry in raw:
        if isinstance(entry, (list, tuple)) and len(entry) >= 2:
            pairs.append((round(float(entry[0])), round(float(entry[1]))))
    return pairs


def _build_words(raw_text: str, pairs: list[tuple[int, int]], spk_id: str | None = None) -> list[dict[str, Any]]:
    tokens = raw_text.split()
    if not pairs or len(tokens) != len(pairs):
        return []
    words: list[dict[str, Any]] = []
    for token, pair in zip(tokens, pairs):
        word: dict[str, Any] = {
            "text": token,
            "start_ms": max(0, pair[0]),
            "end_ms": max(0, max(pair[0], pair[1])),
        }
        if spk_id:
            word["speaker_id"] = spk_id
        words.append(word)
    return words


def _parse_funasr_sentence_info(
    sentence_info: list[Any],
    speakers: dict[str, Any],
) -> list[ProviderSegment]:
    segments: list[ProviderSegment] = []
    for entry in sentence_info:
        if not isinstance(entry, dict):
            continue
        raw_text = str(entry.get("text") or entry.get("sentence") or "").strip()
        text = _normalize_funasr_text(raw_text)
        if not text:
            continue
        pairs = _timestamp_pairs(entry.get("timestamp"))
        if entry.get("start") is not None:
            start = max(0, round(float(entry["start"])))
        elif pairs:
            start = max(0, pairs[0][0])
        else:
            start = 0
        if entry.get("end") is not None:
            end = max(start, round(float(entry["end"])))
        elif pairs:
            end = max(start, pairs[-1][1])
        else:
            end = start + 1000
        raw_spk = entry.get("spk")
        spk_id = f"spk_{raw_spk}" if raw_spk is not None else None
        if spk_id:
            speakers.setdefault(spk_id, {"name": f"Speaker {raw_spk}", "style": {"color": "#FFFFFF"}})
        words = _build_words(raw_text, pairs, spk_id)
        segments.append(
            ProviderSegment(
                start_ms=start,
                end_ms=end,
                text=text,
                speaker_ids=[spk_id] if spk_id else [],
                words=words,
            )
        )
    return segments


class FunAsrProvider(Provider):
    name = "funasr"
    capabilities: ClassVar[dict[str, bool]] = {
        "has_word_timestamps": False,
        "has_diarization": False,
        "has_confidence": False,
    }

    def transcribe(self, ctx: ProviderContext) -> ProviderOutput:
        audio, _using_stems = prepare_analysis_audio(ctx)
        want_diarize = should_diarize(ctx)
        diarize_model = requested_diarize_model(ctx) if want_diarize else "cam++"
        use_native_spk = want_diarize and diarize_model == "cam++"
        num_speakers = requested_num_speakers(ctx)
        payload: dict[str, Any] = {
            "audio_path": str(audio),
            "model": ctx.profile.get("model", "paraformer-zh"),
        }
        keyterms = resolve_keyterms(ctx)
        if use_native_spk:
            payload["diarize"] = True
            if num_speakers is not None:
                payload["num_speakers"] = num_speakers
        if keyterms:
            payload["hotword"] = " ".join(keyterms)
        inject_runtime_options(payload, ctx)
        result = run_worker("local-asr", "asr_funasr", payload, ctx.cfg, timeout=7200)
        segments: list[ProviderSegment] = []
        speakers: dict[str, Any] = {}
        raw = result.get("raw") or []
        items = raw if isinstance(raw, list) else [raw]
        has_native_diarization = False
        for item in items:
            if not isinstance(item, dict):
                continue
            sentence_info = item.get("sentence_info")
            if isinstance(sentence_info, list) and sentence_info:
                parsed = _parse_funasr_sentence_info(sentence_info, speakers)
                if parsed:
                    segments.extend(parsed)
                    if any(s.speaker_ids for s in parsed):
                        has_native_diarization = True
                    continue
            raw_text = str(item.get("text", "")).strip()
            text = _normalize_funasr_text(raw_text)
            if not text:
                continue
            pairs = _timestamp_pairs(item.get("timestamp"))
            start = pairs[0][0] if pairs else 0
            end = max(pairs[-1][1], start) if pairs else 1000
            words = _build_words(raw_text, pairs)
            segments.append(
                ProviderSegment(
                    start_ms=max(0, start),
                    end_ms=max(0, end),
                    text=text,
                    words=words,
                )
            )
        report: dict[str, Any] = {"raw_segments": len(items), "keyterms_applied": len(keyterms)}
        if has_native_diarization:
            report["diarization"] = {
                "engine": "funasr-campplus",
                "model": "cam++",
                "speakers": len(speakers),
            }
        output = ProviderOutput(
            provider="funasr",
            model=ctx.profile.get("model", "paraformer-zh"),
            modality="audio",
            segments=segments,
            speakers=speakers,
            capabilities={
                **self.capabilities,
                "has_word_timestamps": any(s.words for s in segments),
                "has_diarization": has_native_diarization,
            },
            report=report,
        )
        # FunASR's ClusterBackend short-circuits to all speaker 0 when < 20 chunks and oracle_num is unset.
        if (
            want_diarize
            and segments
            and (not has_native_diarization or (len(segments) >= 2 and len(speakers) <= 1 and num_speakers is None))
        ):
            output = diarize_provider_output(ctx, audio, output)
        elif has_native_diarization and should_auto_color(ctx):
            assign_default_speaker_colors(output.speakers, preserve_existing=True)
        return output
