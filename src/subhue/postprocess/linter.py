from __future__ import annotations

import itertools
import re
from typing import Any

from ..schema.ir import TranscriptIR, grapheme_len

HALLUCINATION_PATTERNS = [
    r"请不吝点赞",
    r"字幕由.{0,10}(制作|提供|翻译)",
    r"谢谢观看",
    r"感谢观看",
    r"Thanks for watching",
    r"Subtitles? by",
    r"Amara\.org",
    r"下集更精彩",
]

MIN_DURATION_MS = 600
FLICKER_MS = 400
SPEECH_LONG_CUE_MS = 7000
LOW_CONFIDENCE_SEG_THRESHOLD = 0.55
LOW_CONFIDENCE_WORD_THRESHOLD = 0.40


def _issue(severity: str, code: str, message: str, seg_id: str | None = None, **extra: Any) -> dict[str, Any]:
    out = {"severity": severity, "code": code, "message": message, "seg_id": seg_id}
    out.update(extra)
    return out


_CJK_CHAR_RE = re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7af]")
_DANGLING_PERIOD_RE = re.compile(
    r"\b(?:and|but|or|because|the|a|an|of|with|was|were|is|are|which|who|if|while|my|your|his|her|its|our|their)\.$",
    re.IGNORECASE,
)
_BALANCED_QUOTE_PAIRS = (("“", "”"), ("‘", "’"), ("《", "》"), ("「", "」"), ("『", "』"))
_CROSS_CUE_BRACKET_PAIRS = (
    ("(", ")"),
    ("[", "]"),
    ("（", "）"),
    ("【", "】"),
    ("《", "》"),
    ("〈", "〉"),
    ("「", "」"),
    ("『", "』"),
    ("“", "”"),
    ("‘", "’"),
    ("«", "»"),
)
_SYSTEM_DEFAULT_FONTS = frozenset({"segoe ui", "microsoft yahei", "microsoft yahei ui", "simsun", "simhei", "arial"})


def has_repetition_loop(text: str) -> bool:
    """Detect repeated short character runs or 3+ consecutive repeated word phrases."""
    cleaned = " ".join((text or "").split())
    if len(cleaned) < 12:
        return False
    if re.search(r"(.{2,8})\1{3,}", cleaned):
        return True
    words = [re.sub(r"^[^\w]+|[^\w]+$", "", w.lower()) for w in cleaned.split()]
    words = [w for w in words if w]
    if len(words) >= 6:
        for size in range(2, min(10, len(words) // 3) + 1):
            for idx in range(len(words) - size * 3 + 1):
                phrase = words[idx : idx + size]
                if words[idx + size : idx + size * 2] == phrase and words[idx + size * 2 : idx + size * 3] == phrase:
                    return True
    return False


def _find_unbalanced_quotes(text: str) -> list[str]:
    bad: list[str] = []
    for open_ch, close_ch in _BALANCED_QUOTE_PAIRS:
        if text.count(open_ch) != text.count(close_ch):
            bad.append(f"{open_ch}{close_ch}")
    return bad


def _fx_summary_for_diff(plan: Any) -> dict[str, Any]:
    orig_style = getattr(plan, "orig_style", None)
    tr_style = getattr(plan, "translation_style", None)
    safe_zones = getattr(plan, "safe_zones", None)
    return {
        "display_mode": getattr(plan, "display_mode", None),
        "bilingual_order": getattr(plan, "bilingual_order", None),
        "font": getattr(plan, "font", None),
        "translation_font": getattr(plan, "translation_font", None),
        "strip_trailing_punct": bool(getattr(plan, "strip_trailing_punct", True)),
        "replace_inner_cjk_punct": bool(getattr(plan, "replace_inner_cjk_punct", True)),
        "translation_color_mode": getattr(tr_style, "color_mode", None),
        "translation_fallback_color": getattr(tr_style, "fallback_color", None),
        "glow_fx": bool(getattr(plan, "glow_fx", False)),
        "karaoke": bool(getattr(plan, "karaoke", False)),
        "safe_zones.bottom": int(getattr(safe_zones, "bottom", 0) or 0),
        "orig_style.margin_v": int(getattr(orig_style, "margin_v", 0) or 0),
        "translation_style.margin_v": int(getattr(tr_style, "margin_v", 0) or 0),
        "orig_style.font_size": int(getattr(orig_style, "font_size", 0) or 0),
        "translation_style.font_size": int(getattr(tr_style, "font_size", 0) or 0),
        "fade_in_ms": int(getattr(plan, "fade_in_ms", 0) or 0),
        "fade_out_ms": int(getattr(plan, "fade_out_ms", 0) or 0),
    }


def _fx_values_equal(field: str, a: Any, b: Any) -> bool:
    if field in {"font", "translation_font", "translation_fallback_color"}:
        return str(a or "").strip().lower() == str(b or "").strip().lower()
    return a == b


def lint_fx_plan(
    ir: TranscriptIR,
    plan: Any,
    *,
    baseline: dict[str, Any] | None = None,
    ignore_fields: set[str] | frozenset[str] | None = None,
) -> list[dict[str, Any]]:
    """Emit style advisories for risky overrides, elevated margins, or drift from suggest-fx baseline."""
    issues: list[dict[str, Any]] = []
    has_singing = any(s.kind == "singing" for s in ir.segments)
    tr_style = getattr(plan, "translation_style", None)
    if not has_singing:
        tr_lang_cfg = str(getattr(plan, "translation_language", "") or "").strip().lower()
        if (
            getattr(plan, "display_mode", None) == "bilingual"
            and getattr(plan, "bilingual_order", None) == "orig_top"
            and tr_lang_cfg.startswith("zh")
        ):
            issues.append(
                _issue(
                    "info",
                    "FX_ORIG_TOP_NON_SINGING",
                    "non-singing Chinese bilingual project uses bilingual_order='orig_top' (source ABOVE translation); confirm intentional or switch to 'tr_top'",
                )
            )
        if getattr(plan, "glow_fx", False):
            issues.append(
                _issue(
                    "info",
                    "FX_SPEECH_GLOW",
                    "speech-only project enables glow_fx=true; built-in non-singing presets keep glow_fx=false",
                )
            )
        color_mode = getattr(tr_style, "color_mode", None)
        fallback_color = str(getattr(tr_style, "fallback_color", "") or "").upper()
        if color_mode == "solid" and fallback_color and fallback_color != "#FFFFFF":
            issues.append(
                _issue(
                    "info",
                    "FX_TRANSLATION_COLOR",
                    f"speech-only translation uses non-white color {fallback_color}; presets default to #FFFFFF",
                )
            )
        elif color_mode == "mirror":
            issues.append(
                _issue(
                    "info",
                    "FX_TRANSLATION_MIRROR",
                    "speech-only project uses translation_style.color_mode='mirror'; presets default to 'solid' white",
                )
            )
    for field_name in ("font", "translation_font"):
        fam = str(getattr(plan, field_name, "") or "").strip()
        if fam and fam.lower() in _SYSTEM_DEFAULT_FONTS:
            issues.append(
                _issue(
                    "info",
                    "FX_SYSTEM_DEFAULT_FONT",
                    f"{field_name}={fam!r} is a generic OS font; prefer `subhue suggest-fx` (e.g. WenYuan Rounded SC / Poppins)",
                )
            )
    if not getattr(plan, "strip_trailing_punct", True) and not getattr(plan, "replace_inner_cjk_punct", True):
        issues.append(
            _issue(
                "info",
                "FX_PUNCT_CLEANUP_OFF",
                "both strip_trailing_punct and replace_inner_cjk_punct are false; verify this was intentional",
            )
        )

    baseline_summary: dict[str, Any] | None = None
    if isinstance(baseline, dict):
        inner = baseline.get("summary")
        baseline_summary = inner if isinstance(inner, dict) else baseline
    current_summary = _fx_summary_for_diff(plan)

    if baseline_summary:
        ignored = ignore_fields or frozenset()
        diffs: list[dict[str, Any]] = []
        for field, base_val in baseline_summary.items():
            if field in ignored or field not in current_summary:
                continue
            cur_val = current_summary[field]
            if not _fx_values_equal(field, base_val, cur_val):
                diffs.append({"field": field, "baseline": base_val, "actual": cur_val})
        if diffs:
            summary_txt = ", ".join(f"{d['field']}: {d['baseline']!r} -> {d['actual']!r}" for d in diffs)
            issues.append(
                _issue(
                    "warning",
                    "FX_BASELINE_DRIFT",
                    f"fx_plan deviates from suggest-fx baseline ({summary_txt}); confirm user request or rendering defect",
                    diffs=diffs,
                )
            )

    media = getattr(ir, "media", None)
    display_h = int(getattr(media, "display_height", 0) or 1080)
    aspect = str(getattr(media, "aspect_profile", "") or "landscape").lower()
    scale = max(0.4, min(4.0, float(display_h) / 1080.0))
    orig_mv = current_summary["orig_style.margin_v"]
    tr_mv = current_summary["translation_style.margin_v"]
    orig_limit = round(140 * scale)
    tr_limit = round(70 * scale)
    elevated: list[str] = []
    base_orig_mv = baseline_summary.get("orig_style.margin_v") if baseline_summary else None
    base_tr_mv = baseline_summary.get("translation_style.margin_v") if baseline_summary else None
    if tr_mv > tr_limit and tr_mv != base_tr_mv:
        elevated.append(f"translation_style.margin_v={tr_mv}px (> {tr_limit}px)")
    if aspect == "landscape" and orig_mv > orig_limit and orig_mv != base_orig_mv:
        elevated.append(f"orig_style.margin_v={orig_mv}px (> {orig_limit}px)")
    if elevated:
        issues.append(
            _issue(
                "warning",
                "FX_ELEVATED_MARGIN",
                f"unusually high subtitle margin ({', '.join(elevated)}); confirm explicit user request or hard occlusion",
                elevated=elevated,
            )
        )
    return issues


def _is_cjk_speech(text: str, language: str | None) -> bool:
    lang = (language or "").strip().lower()
    if lang.startswith(("zh", "ja", "ko")):
        return True
    if lang and not lang.startswith(("und", "auto", "mul")):
        return False
    chars = [ch for ch in text if not ch.isspace()]
    if not chars:
        return True
    cjk_count = sum(1 for ch in chars if _CJK_CHAR_RE.match(ch))
    return (cjk_count / len(chars)) >= 0.35


def _default_speech_cps(text: str, language: str | None) -> float:
    return 10.0 if _is_cjk_speech(text, language) else 20.0


def _is_delivery_excluded(seg) -> bool:
    return seg.kind in {"sound_event", "music"} or bool(seg.ext.get("exclude_from_delivery"))


def compute_translation_coverage(
    ir: TranscriptIR,
    *,
    display_mode: str | None = None,
    target_language: str | None = None,
) -> dict[str, Any]:
    eligible = [s for s in ir.segments if s.text.strip() and not _is_delivery_excluded(s)]
    all_langs = sorted({lang for s in ir.segments for lang, val in s.translations.items() if val and val.strip()})
    eff_lang = target_language or (
        all_langs[0] if len(all_langs) == 1 else ("zh-CN" if display_mode == "translated_only" else None)
    )
    missing_ids: list[str] = []
    present = 0
    for seg in eligible:
        if eff_lang:
            val = seg.translations.get(eff_lang)
        else:
            val = next((v for v in seg.translations.values() if v and v.strip()), None)
        if val and val.strip():
            present += 1
        else:
            missing_ids.append(seg.id)
    total = len(eligible)
    ratio = round(present / total, 4) if total > 0 else 1.0
    return {
        "display_mode": display_mode or "bilingual",
        "target_language": eff_lang,
        "available_languages": all_langs,
        "total_segments": total,
        "translated_segments": present,
        "missing_segments": len(missing_ids),
        "missing_seg_ids": missing_ids,
        "coverage_ratio": ratio,
    }


def _is_tail_keyword_list(text: str) -> bool:
    """Detect tail ASR prompt-echo lists like 'Elden Ring, FromSoftware, Hidetaka Miyazaki.'."""
    cleaned = (text or "").strip().rstrip(".")
    if not cleaned or any(ch in cleaned for ch in "?!？！;；:："):
        return False
    parts = [p.strip() for p in re.split(r"[,，、]", cleaned) if p.strip()]
    if len(parts) < 3:
        return False
    capitalized_or_acronym = 0
    for part in parts:
        words = part.split()
        if not (1 <= len(words) <= 4):
            return False
        if any(w[0].isupper() for w in words if w and w[0].isalpha()):
            capitalized_or_acronym += 1
    return capitalized_or_acronym == len(parts)


def lint_ir(
    ir: TranscriptIR,
    *,
    manifest_stages: dict[str, Any] | None = None,
    font_check: dict[str, Any] | None = None,
    max_cps_speech: float | None = None,
    max_cps_singing: float = 16.0,
    display_mode: str | None = None,
    target_language: str | None = None,
    low_confidence_threshold: float = LOW_CONFIDENCE_SEG_THRESHOLD,
    low_word_confidence_threshold: float = LOW_CONFIDENCE_WORD_THRESHOLD,
    strip_trailing_punct: bool = True,
    replace_inner_cjk_punct: bool = True,
    glossary_terms: list[str] | set[str] | None = None,
    echo_seg_ids: set[str] | frozenset[str] | None = None,
) -> dict[str, Any]:
    from ..export.ass_renderer import _clean_render_text

    issues: list[dict[str, Any]] = []
    norm_glossary_terms = {
        str(t).strip().lower()
        for t in (glossary_terms or [])
        if isinstance(t, str) and len(t.strip()) >= 3 and re.search(r"[A-Za-z]", t)
    }
    seen_translations = any(seg.translations for seg in ir.segments)
    translation_langs = {lang for seg in ir.segments for lang in seg.translations}
    coverage = compute_translation_coverage(ir, display_mode=display_mode, target_language=target_language)
    strict_tr_only = display_mode == "translated_only"
    eff_tr_lang = coverage["target_language"] if strict_tr_only else None
    by_track: dict[int, list] = {}
    total_segs = len(ir.segments)
    known_echo_ids = echo_seg_ids or frozenset()
    for seg_idx, seg in enumerate(ir.segments):
        by_track.setdefault(seg.track, []).append(seg)
        if not seg.text.strip():
            issues.append(_issue("error", "EMPTY_TEXT", "segment has empty text", seg.id))
            continue
        if seg.id in known_echo_ids:
            issues.append(
                _issue(
                    "warning",
                    "KEYTERMS_ECHO",
                    f"segment flagged as ASR keyterm prompt-echo: {seg.text[:60]}",
                    seg.id,
                    hint="inspect and delete via `proofread` `delete_segment`, or waive if spoken",
                )
            )
        elif total_segs >= 4 and seg_idx >= total_segs - 3 and _is_tail_keyword_list(seg.text):
            issues.append(
                _issue(
                    "warning",
                    "KEYTERMS_ECHO",
                    f"possible tail ASR keyword-list hallucination: {seg.text[:60]}",
                    seg.id,
                    hint="inspect and delete via `proofread` `delete_segment`, or waive if spoken",
                )
            )
        for pattern in HALLUCINATION_PATTERNS:
            if re.search(pattern, seg.text, re.IGNORECASE):
                issues.append(
                    _issue("warning", "HALLUCINATION", f"possible ASR hallucination: {seg.text[:40]}", seg.id)
                )
                break
        duration = seg.end_ms - seg.start_ms
        if duration <= 0:
            if not _is_delivery_excluded(seg):
                issues.append(
                    _issue(
                        "error",
                        "ZERO_DURATION",
                        f"segment has non-positive duration ({duration}ms); invisible in ASS output",
                        seg.id,
                        duration_ms=duration,
                    )
                )
        elif duration < FLICKER_MS:
            issues.append(
                _issue("warning", "FLICKER", f"segment too short ({duration}ms)", seg.id, duration_ms=duration)
            )
        elif duration < MIN_DURATION_MS:
            issues.append(
                _issue("info", "SHORT_SEGMENT", f"segment shorter than {MIN_DURATION_MS}ms ({duration}ms)", seg.id)
            )
        chars = grapheme_len(seg.text)
        if duration > 0:
            dur_s = duration / 1000
            orig_cps = chars / dur_s
            orig_speech_limit = (
                max_cps_speech
                if max_cps_speech is not None
                else _default_speech_cps(seg.text, seg.language or ir.source.primary_language)
            )
            orig_limit = max_cps_singing if seg.kind == "singing" else orig_speech_limit

            tr_lang_for_cps: str | None = None
            tr_text_for_cps: str | None = None
            if display_mode in {"bilingual", "translated_only"}:
                cand_lang = target_language or coverage["target_language"]
                if cand_lang and seg.translations.get(cand_lang, "").strip():
                    tr_lang_for_cps = cand_lang
                    tr_text_for_cps = seg.translations[cand_lang]
                elif not cand_lang:
                    for lg, val in seg.translations.items():
                        if val and val.strip():
                            tr_lang_for_cps = lg
                            tr_text_for_cps = val
                            break

            if tr_text_for_cps is not None:
                tr_is_cjk = _is_cjk_speech(tr_text_for_cps, tr_lang_for_cps)
                tr_raw_chars = grapheme_len(tr_text_for_cps)
                tr_rendered_text = _clean_render_text(
                    tr_text_for_cps,
                    is_cjk_target=tr_is_cjk,
                    strip_trailing=strip_trailing_punct,
                    replace_inner_cjk=replace_inner_cjk_punct,
                )
                tr_rendered_chars = grapheme_len(tr_rendered_text)
                tr_raw_cps = tr_raw_chars / dur_s
                tr_cps = tr_rendered_chars / dur_s
                tr_speech_limit = (
                    max_cps_speech
                    if max_cps_speech is not None
                    else _default_speech_cps(tr_text_for_cps, tr_lang_for_cps)
                )
                tr_limit = max_cps_singing if seg.kind == "singing" else tr_speech_limit
                if tr_cps > tr_limit:
                    max_chars_allowed = max(1, int(tr_limit * dur_s))
                    raw_note = (
                        f", raw {tr_raw_chars} chars ({tr_raw_cps:.1f} CPS)"
                        if tr_raw_chars != tr_rendered_chars
                        else ""
                    )
                    issues.append(
                        _issue(
                            "warning",
                            "HIGH_CPS",
                            (
                                f"translation CPS {tr_cps:.1f} exceeds limit {tr_limit} [{tr_lang_for_cps}] "
                                f"({tr_rendered_chars}/{max_chars_allowed} rendered chars in {dur_s:.2f}s{raw_note})"
                            ),
                            seg.id,
                            cps=round(tr_cps, 2),
                            tr_cps=round(tr_cps, 2),
                            raw_cps=round(tr_raw_cps, 2),
                            rendered_cps=round(tr_cps, 2),
                            rendered_chars=tr_rendered_chars,
                            raw_chars=tr_raw_chars,
                            max_chars=max_chars_allowed,
                            duration_s=round(dur_s, 3),
                            orig_cps=round(orig_cps, 2),
                            lang=tr_lang_for_cps,
                        )
                    )
                if orig_cps > orig_limit and display_mode == "bilingual":
                    issues.append(
                        _issue(
                            "info",
                            "ORIG_HIGH_CPS",
                            f"source CPS {orig_cps:.1f} exceeds limit {orig_limit}",
                            seg.id,
                            orig_cps=round(orig_cps, 2),
                            tr_cps=round(tr_cps, 2),
                        )
                    )
            elif orig_cps > orig_limit:
                max_chars_allowed = max(1, int(orig_limit * dur_s))
                issues.append(
                    _issue(
                        "warning",
                        "HIGH_CPS",
                        f"CPS {orig_cps:.1f} exceeds limit {orig_limit} ({chars}/{max_chars_allowed} chars in {dur_s:.2f}s)",
                        seg.id,
                        cps=round(orig_cps, 2),
                        orig_cps=round(orig_cps, 2),
                        chars=chars,
                        max_chars=max_chars_allowed,
                        duration_s=round(dur_s, 3),
                    )
                )
        if len(seg.text) >= 8 and re.search(r"(.{2,6})\1{2,}", seg.text):
            issues.append(_issue("warning", "REPEAT_LOOP", "possible repeated-loop text", seg.id))
        if (
            seg.kind == "speech"
            and not _is_cjk_speech(seg.text, seg.language or ir.source.primary_language)
            and _DANGLING_PERIOD_RE.search(seg.text.strip())
        ):
            issues.append(
                _issue(
                    "info",
                    "DANGLING_PERIOD",
                    f"speech cue ends with a dangling connector/function word and period: {seg.text.strip()[-25:]!r}",
                    seg.id,
                )
            )
        unbalanced = _find_unbalanced_quotes(seg.text)
        if unbalanced:
            issues.append(
                _issue(
                    "info",
                    "UNBALANCED_QUOTES",
                    f"unbalanced quote pair(s) in original text: {' '.join(unbalanced)}",
                    seg.id,
                    pairs=unbalanced,
                )
            )
        for tr_lang, tr_val in seg.translations.items():
            tr_unbalanced = _find_unbalanced_quotes(tr_val) if tr_val else []
            if tr_unbalanced:
                issues.append(
                    _issue(
                        "info",
                        "UNBALANCED_QUOTES",
                        f"unbalanced quote pair(s) in {tr_lang} translation: {' '.join(tr_unbalanced)}",
                        seg.id,
                        lang=tr_lang,
                        pairs=tr_unbalanced,
                    )
                )
            if (
                tr_val
                and not _is_delivery_excluded(seg)
                and tr_val.strip() == seg.text.strip()
                and sum(1 for ch in seg.text if ch.isalnum()) >= 2
            ):
                issues.append(
                    _issue(
                        "info",
                        "TRANSLATION_EQUALS_SOURCE",
                        f"translation [{tr_lang}] matches source text verbatim; confirm intentional",
                        seg.id,
                        lang=tr_lang,
                    )
                )
        if seg.ext.get("color_spans_dirty") and (seg.color_spans or any(seg.translation_color_spans.values())):
            issues.append(
                _issue("warning", "COLOR_SPANS_DIRTY", "color spans need re-alignment after text edit", seg.id)
            )
        if seg.ext.get("alignment_status") == "stale":
            issues.append(_issue("warning", "ALIGNMENT_STALE", "alignment marked stale", seg.id))
        if seg.ext.get("align_note") == "collapsed_span":
            fallback_aligner = "ctc" if seg.kind == "singing" else "cohere"
            issues.append(
                _issue(
                    "warning",
                    "ALIGN_COLLAPSED",
                    "segment alignment collapsed and was interpolated; verify timing",
                    seg.id,
                    duration_ms=duration,
                    hint=f"retry local alignment with `subhue align --scoped --seg-ids {seg.id} --aligner {fallback_aligner}` or confirm and waive via `accept_review`",
                    suggested_command=f"subhue align --scoped --seg-ids {seg.id} --aligner {fallback_aligner}",
                )
            )
        if seg.kind == "singing" and duration > 6000:
            issues.append(
                _issue(
                    "warning",
                    "ALIGN_LONG_CUE",
                    f"singing segment unusually long ({duration}ms); check trailing drift",
                    seg.id,
                    duration_ms=duration,
                )
            )
        elif seg.kind == "speech" and duration > SPEECH_LONG_CUE_MS:
            issues.append(
                _issue(
                    "warning",
                    "SPEECH_LONG_CUE",
                    f"speech segment exceeds {SPEECH_LONG_CUE_MS}ms ({duration}ms); consider running `subhue resegment`",
                    seg.id,
                    duration_ms=duration,
                )
            )
        if seg.kind == "speech" and seg.words and duration >= 3500:
            longest_w = max(seg.words, key=lambda w: w.end_ms - w.start_ms)
            longest_dur = longest_w.end_ms - longest_w.start_ms
            if longest_dur >= 3000 and longest_dur / duration >= 0.65:
                issues.append(
                    _issue(
                        "warning",
                        "STRETCHED_WORD",
                        f"word {longest_w.text!r} spans {longest_dur}ms ({longest_dur / duration:.0%} of {duration}ms segment); verify alignment",
                        seg.id,
                        word=longest_w.text,
                        word_duration_ms=longest_dur,
                        duration_ms=duration,
                        share=round(longest_dur / duration, 3),
                        hint=f"retry local alignment with `subhue align --scoped --seg-ids {seg.id} --aligner cohere` or confirm intentional pause via `accept_review`",
                        suggested_command=f"subhue align --scoped --seg-ids {seg.id} --aligner cohere",
                    )
                )
            elif duration >= SPEECH_LONG_CUE_MS and len(seg.words) <= 4:
                issues.append(
                    _issue(
                        "warning",
                        "STRETCHED_WORD",
                        f"segment spans {duration}ms with only {len(seg.words)} word(s) (large internal word gap); verify alignment",
                        seg.id,
                        word_count=len(seg.words),
                        duration_ms=duration,
                        hint=f"retry local alignment with `subhue align --scoped --seg-ids {seg.id} --aligner cohere` or confirm intentional pause via `accept_review`",
                        suggested_command=f"subhue align --scoped --seg-ids {seg.id} --aligner cohere",
                    )
                )
        if seg.kind == "speech" and len(seg.words) >= 2:
            ordered_w = sorted(seg.words, key=lambda w: (w.start_ms, w.end_ms))
            max_gap = 0
            gap_pair: tuple[str, str] = ("", "")
            for w1, w2 in itertools.pairwise(ordered_w):
                gap = w2.start_ms - w1.end_ms
                if gap > max_gap:
                    max_gap = gap
                    gap_pair = (w1.text, w2.text)
            if max_gap >= 2000:
                issues.append(
                    _issue(
                        "warning",
                        "INTERNAL_WORD_GAP",
                        f"internal word gap of {max_gap}ms between {gap_pair[0]!r} and {gap_pair[1]!r}; verify alignment or split cue",
                        seg.id,
                        gap_ms=max_gap,
                        duration_ms=duration,
                        hint=f"check audio around {seg.id} or retry `subhue align --scoped --seg-ids {seg.id} --aligner cohere`",
                        suggested_command=f"subhue align --scoped --seg-ids {seg.id} --aligner cohere",
                    )
                )
        if norm_glossary_terms:
            for tr_lang, tr_val in seg.translations.items():
                if not tr_val or not str(tr_lang).lower().startswith("zh"):
                    continue
                latin_toks = re.findall(r"[A-Za-z][A-Za-z0-9'-]{3,}", tr_val)
                leaked: list[str] = []
                for tok in latin_toks:
                    tok_low = tok.lower()
                    if any(gt == tok_low or (len(gt) >= 4 and gt in tok_low) for gt in norm_glossary_terms):
                        leaked.append(tok)
                if leaked:
                    issues.append(
                        _issue(
                            "info",
                            "GLOSSARY_TERM_LEAK",
                            f"translation [{tr_lang}] retains untranslated term(s): {', '.join(dict.fromkeys(leaked))}",
                            seg.id,
                            lang=tr_lang,
                            terms=list(dict.fromkeys(leaked)),
                        )
                    )
        elif duration > 2500 and (chars / (duration / 1000)) < 1.2:
            issues.append(
                _issue(
                    "info",
                    "LOW_CPS",
                    f"unusually slow CPS {chars / (duration / 1000):.2f}; check stretched boundary",
                    seg.id,
                    cps=round(chars / (duration / 1000), 2),
                )
            )
        if seg.ext.get("alignment_status") is None and seg.text.strip() and not seg.words:
            issues.append(_issue("info", "NO_ALIGNMENT", "segment has no word alignment", seg.id))
        zero_words = [w.text for w in seg.words if not w.is_punctuation and w.text.strip() and w.end_ms <= w.start_ms]
        if zero_words:
            fallback_aligner = "ctc" if seg.kind == "singing" else "cohere"
            issues.append(
                _issue(
                    "warning",
                    "ZERO_DURATION_WORD",
                    f"{len(zero_words)} zero-duration word(s): {', '.join(zero_words[:5])}; verify alignment",
                    seg.id,
                    zero_words=zero_words[:10],
                    zero_word_count=len(zero_words),
                    hint=f"re-align with `subhue align --scoped --seg-ids {seg.id} --aligner {fallback_aligner}`",
                    suggested_command=f"subhue align --scoped --seg-ids {seg.id} --aligner {fallback_aligner}",
                )
            )
        if seg.confidence is not None and seg.confidence < low_confidence_threshold:
            issues.append(
                _issue(
                    "warning",
                    "LOW_CONFIDENCE",
                    f"segment confidence {seg.confidence:.2f} below {low_confidence_threshold:.2f}; verify wording",
                    seg.id,
                    confidence=round(float(seg.confidence), 3),
                )
            )
        else:
            low_words = [
                w for w in seg.words if w.confidence is not None and w.confidence < low_word_confidence_threshold
            ]
            if low_words:
                min_conf = min(float(w.confidence) for w in low_words if w.confidence is not None)
                sample_words = [w.text for w in low_words[:8] if w.text]
                issues.append(
                    _issue(
                        "warning",
                        "LOW_CONFIDENCE",
                        f"{len(low_words)} word(s) below confidence {low_word_confidence_threshold:.2f} "
                        f"(min={min_conf:.2f}); verify wording",
                        seg.id,
                        min_confidence=round(min_conf, 3),
                        low_confidence_words=sample_words,
                    )
                )
        orig_len = grapheme_len(seg.text)
        for span in seg.color_spans:
            if span.end_grapheme > orig_len:
                issues.append(_issue("error", "COLOR_SPAN_OUT_OF_RANGE", "color span exceeds text length", seg.id))
        if strict_tr_only and not _is_delivery_excluded(seg):
            assert eff_tr_lang is not None
            tr = seg.translations.get(eff_tr_lang)
            if not tr or not tr.strip():
                issues.append(
                    _issue(
                        "error",
                        "MISSING_TRANSLATION",
                        f"missing required translation [{eff_tr_lang}] for translated_only delivery",
                        seg.id,
                    )
                )
            else:
                tr_spans = seg.translation_color_spans.get(eff_tr_lang, [])
                for span in tr_spans:
                    if span.end_grapheme > grapheme_len(tr):
                        issues.append(
                            _issue(
                                "error",
                                "TRANSLATION_COLOR_SPAN_OUT_OF_RANGE",
                                f"translation color span exceeds text length [{eff_tr_lang}]",
                                seg.id,
                            )
                        )
        elif seen_translations and display_mode != "original_only":
            langs_to_check = set(translation_langs)
            if target_language:
                langs_to_check.add(target_language)
            for lang in sorted(langs_to_check):
                tr = seg.translations.get(lang)
                if not tr or not tr.strip():
                    issues.append(_issue("warning", "MISSING_TRANSLATION", f"missing translation [{lang}]", seg.id))
                else:
                    tr_spans = seg.translation_color_spans.get(lang, [])
                    for span in tr_spans:
                        if span.end_grapheme > grapheme_len(tr):
                            issues.append(
                                _issue(
                                    "error",
                                    "TRANSLATION_COLOR_SPAN_OUT_OF_RANGE",
                                    f"translation color span exceeds text length [{lang}]",
                                    seg.id,
                                )
                            )
                    if not tr_spans and len(seg.color_spans) > 1:
                        distinct_span_colors = {c.upper() for sp in seg.color_spans for c in sp.colors}
                        if len(distinct_span_colors) > 1:
                            issues.append(
                                _issue(
                                    "info",
                                    "RELAY_COLOR_NO_TR_SPANS",
                                    f"source has multi-span relay colors but translation [{lang}] has no translation_color_spans; mirror will fall back to a whole-line gradient",
                                    seg.id,
                                )
                            )
        if seg.ext.get("overlapping_tracks"):
            issues.append(_issue("info", "OVERLAPPING_TRACKS", "segment overlaps another track", seg.id))
    for track, segs in by_track.items():
        segs.sort(key=lambda s: (s.start_ms, s.end_ms))
        repeat_runs = 0
        prev_text = None
        for seg in segs:
            if seg.text == prev_text and seg.text.strip():
                repeat_runs += 1
            else:
                repeat_runs = 0
                prev_text = seg.text
            if repeat_runs >= 2:
                issues.append(_issue("warning", "REPEAT_LOOP", "three or more identical consecutive segments", seg.id))
        for prev, cur in itertools.pairwise(segs):
            if prev.end_ms > cur.start_ms:
                issues.append(
                    _issue(
                        "error",
                        "SAME_TRACK_OVERLAP",
                        f"{prev.id} overlaps {cur.id} on track {track}",
                        cur.id,
                        overlap_ms=prev.end_ms - cur.start_ms,
                    )
                )
            for op, cl in _CROSS_CUE_BRACKET_PAIRS:
                if prev.text.count(op) > prev.text.count(cl) and cur.text.count(cl) > cur.text.count(op):
                    issues.append(
                        _issue(
                            "info",
                            "CROSS_CUE_BRACKET_SPLIT",
                            f"paired delimiter {op}{cl} split across {prev.id} and {cur.id}; consider shifting boundary or merging",
                            cur.id,
                            prev_seg_id=prev.id,
                            pair=f"{op}{cl}",
                        )
                    )
                    break
            prev_dur = max(0, prev.end_ms - prev.start_ms)
            cur_dur = max(0, cur.end_ms - cur.start_ms)
            gap = cur.start_ms - prev.end_ms
            if gap <= 1500 and prev_dur >= 4000 and 0 < cur_dur < 1200:
                eff_lang = target_language or coverage["target_language"]
                prev_tr = (
                    prev.translations.get(eff_lang) if eff_lang else next(iter(prev.translations.values()), "")
                ) or ""
                cur_tr = (
                    cur.translations.get(eff_lang) if eff_lang else next(iter(cur.translations.values()), "")
                ) or ""
                if (
                    prev_tr.strip()
                    and cur_tr.strip()
                    and grapheme_len(prev_tr.strip()) <= 4
                    and (grapheme_len(cur_tr.strip()) / (cur_dur / 1000.0)) > 10.0
                ):
                    issues.append(
                        _issue(
                            "info",
                            "SPLIT_TR_IMBALANCE",
                            f"short translation on {prev.id} ({prev_dur}ms) followed by rushed {cur.id} ({cur_dur}ms); consider rebalancing or merging",
                            cur.id,
                            prev_seg_id=prev.id,
                            prev_duration_ms=prev_dur,
                            duration_ms=cur_dur,
                        )
                    )

    # Detect short segments squeezed to extreme CPS directly adjacent to stretched/collapsed cues.
    anomaly_seg_ids = {
        str(i["seg_id"]) for i in issues if i.get("seg_id") and i.get("code") in {"STRETCHED_WORD", "ALIGN_COLLAPSED"}
    }
    if anomaly_seg_ids:
        for segs in by_track.values():
            for idx, seg in enumerate(segs):
                if seg.id in anomaly_seg_ids or not seg.text.strip():
                    continue
                dur = max(0, seg.end_ms - seg.start_ms)
                if not (0 < dur < 1200):
                    continue
                orig_cps = grapheme_len(seg.text) / (dur / 1000.0)
                if orig_cps < 35.0:
                    continue
                prev_id = segs[idx - 1].id if idx > 0 else None
                next_id = segs[idx + 1].id if idx + 1 < len(segs) else None
                if (prev_id and prev_id in anomaly_seg_ids) or (next_id and next_id in anomaly_seg_ids):
                    anchor = prev_id if (prev_id and prev_id in anomaly_seg_ids) else next_id
                    issues.append(
                        _issue(
                            "warning",
                            "TIMING_SQUEEZE",
                            f"segment squeezed to {dur}ms ({orig_cps:.1f} CPS) adjacent to misaligned {anchor}; check timing",
                            seg.id,
                            duration_ms=dur,
                            orig_cps=round(orig_cps, 2),
                            adjacent_seg_id=anchor,
                            hint=f"re-align {anchor},{seg.id} together or adjust boundaries manually with `set_timing`",
                            suggested_command=f"subhue align --scoped --seg-ids {anchor},{seg.id} --aligner cohere",
                        )
                    )
    if manifest_stages:
        for stage, info in manifest_stages.items():
            if info.get("stale"):
                issues.append(
                    _issue("warning", "STALE_STAGE", f"stage {stage} is stale relative to upstream", None, stage=stage)
                )
    if font_check:
        for missing in font_check.get("missing_fonts") or []:
            hint = None
            try:
                from ..core.font_manager import find_catalog_suggestions_for_family

                suggestions = find_catalog_suggestions_for_family(str(missing))
                if suggestions:
                    first = suggestions[0]
                    if first.get("source_mode") == "direct":
                        hint = f"run `subhue fonts pull {first['id']}` (add --install-system for OS apps)"
                    elif first.get("homepage_url"):
                        hint = f"download manually from {first['homepage_url']}"
            except Exception:
                hint = None
            extra = {"hint": hint} if hint else {}
            issues.append(_issue("warning", "MISSING_FONT", f"font not found: {missing}", None, **extra))
        if font_check.get("missing_glyphs"):
            issues.append(
                _issue(
                    "warning",
                    "FONT_FALLBACK",
                    f"font lacks {len(font_check['missing_glyphs'])} required glyphs",
                    None,
                    glyphs=font_check["missing_glyphs"][:20],
                )
            )
    waiver_map: dict[str, dict[str, str]] = {}
    for seg in ir.segments:
        raw_waivers = seg.ext.get("accepted_reviews")
        if not isinstance(raw_waivers, list):
            continue
        code_map: dict[str, str] = {}
        for entry in raw_waivers:
            if isinstance(entry, dict) and entry.get("code"):
                code_map[str(entry["code"])] = str(entry.get("reason") or "").strip()
        if code_map:
            waiver_map[seg.id] = code_map

    accepted_count = 0
    if waiver_map:
        for item in issues:
            if item.get("severity") != "warning":
                continue
            sid = item.get("seg_id")
            if not sid or sid not in waiver_map:
                continue
            code_map = waiver_map[sid]
            code = str(item.get("code") or "")
            matched_reason = code_map.get(code) if code in code_map else code_map.get("*")
            if matched_reason is not None:
                item["severity"] = "info"
                item["accepted"] = True
                item["waived_code"] = code
                item["accepted_reason"] = matched_reason
                accepted_count += 1

    counts = {"error": 0, "warning": 0, "info": 0}
    for item in issues:
        counts[item["severity"]] = counts.get(item["severity"], 0) + 1
    out_lint: dict[str, Any] = {"ok": counts["error"] == 0, "counts": counts, "issues": issues, "coverage": coverage}
    if accepted_count > 0:
        out_lint["accepted_reviews"] = accepted_count
    return out_lint
