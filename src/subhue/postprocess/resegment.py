from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from ..schema.ir import Segment, TranscriptIR, Word
from .sbd import (
    SbdRunner,
    detect_sentence_boundaries,
    needs_sbd_split,
    resolve_sbd_model_path,
    split_text_by_indices,
)

_HARD_PUNCT_RE = re.compile(r"[。！？!?；;]+[\"”’」』）】\)]*$|\.(?![0-9])[\"”’\)]*$")
_SOFT_PUNCT_RE = re.compile(r"[,，、：:]+[\"”’」』）】\)]*$")
_ABBREV_RE = re.compile(r"\b(?:Mr|Mrs|Ms|Dr|Prof|St|Jr|Sr|vs|etc|e\.g|i\.e)\.$", re.IGNORECASE)
_CJK_CHAR_RE = re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7af]")


def _is_cjk_text(text: str, language: str | None) -> bool:
    lang = (language or "").strip().lower()
    if lang.startswith(("zh", "ja", "ko")):
        return True
    if lang and not lang.startswith(("und", "auto", "mul")):
        return False
    chars = [ch for ch in text if not ch.isspace()]
    if not chars:
        return True
    return sum(1 for ch in chars if _CJK_CHAR_RE.match(ch)) / len(chars) >= 0.35


def _new_segment_id(existing: set[str], start: int) -> str:
    nums = [int(m.group(1)) for s in existing if (m := re.match(r"seg_(\d+)$", s))]
    num = max(nums + [start - 1]) + 1
    while f"seg_{num:04d}" in existing:
        num += 1
    existing.add(f"seg_{num:04d}")
    return f"seg_{num:04d}"


def _norm_alnum_spans(text: str) -> tuple[str, list[int]]:
    chars: list[str] = []
    positions: list[int] = []
    for idx, ch in enumerate(text):
        if ch.isalnum():
            chars.append(ch.lower())
            positions.append(idx)
    return "".join(chars), positions


def _slice_text_by_words(
    seg_text: str,
    all_words: list[Word],
    groups: list[list[Word]],
) -> list[str] | None:
    """Slice original seg.text for each word group, preserving spaces and trailing punctuation."""
    src_norm, src_pos = _norm_alnum_spans(seg_text)
    if not src_norm:
        return None
    word_norms = ["".join(ch.lower() for ch in w.text if ch.isalnum()) for w in all_words]
    if "".join(word_norms) != src_norm:
        return None
    word_char_end: list[int] = []
    cursor = 0
    for wn in word_norms:
        cursor += len(wn)
        word_char_end.append(cursor)
    group_end_indices: list[int] = []
    w_cursor = 0
    for grp in groups:
        w_cursor += len(grp)
        group_end_indices.append(word_char_end[w_cursor - 1])
    out: list[str] = []
    start_char = 0
    for gi, alnum_end in enumerate(group_end_indices):
        if gi == len(group_end_indices) - 1:
            end_char = len(seg_text)
        else:
            last_pos = src_pos[alnum_end - 1]
            nxt_pos = src_pos[alnum_end]
            # Keep trailing punctuation attached to the ending sentence; stop before next token whitespace.
            end_char = last_pos + 1
            while end_char < nxt_pos and not seg_text[end_char].isspace():
                end_char += 1
        chunk = seg_text[start_char:end_char].strip()
        out.append(chunk)
        start_char = end_char
        while start_char < len(seg_text) and seg_text[start_char].isspace():
            start_char += 1
    return out


def _join_words_fallback(group: list[Word], *, cjk: bool) -> str:
    if cjk:
        return "".join(w.text for w in group).strip()
    parts = [w.text.strip() for w in group if w.text.strip()]
    return " ".join(parts)


def _ends_hard_punct(token: str) -> bool:
    t = token.strip()
    if not t:
        return False
    if _ABBREV_RE.search(t):
        return False
    return bool(_HARD_PUNCT_RE.search(t))


def _ends_soft_punct(token: str) -> bool:
    t = token.strip()
    return bool(t and _SOFT_PUNCT_RE.search(t))


def _split_text_sentences(text: str) -> list[str]:
    """Split raw text into sentence-like chunks when no word timestamps are available."""
    if not text.strip():
        return []
    # Split on CJK/Latin sentence endings followed by optional closing quotes and whitespace or next char.
    pattern = re.compile(r"([。！？!?；;]+[\"”’」』）】\)]*|\.(?![0-9])[\"”’\)]*(?=\s|$))")
    pieces: list[str] = []
    pos = 0
    for m in pattern.finditer(text):
        end = m.end()
        chunk = text[pos:end].strip()
        if chunk and not _ABBREV_RE.search(chunk):
            pieces.append(chunk)
            pos = end
    tail = text[pos:].strip()
    if tail:
        pieces.append(tail)
    return pieces if len(pieces) > 1 else [text.strip()]


def _split_segment_by_words(
    seg: Segment,
    *,
    max_duration_ms: int,
    pause_ms: int,
    min_duration_ms: int,
    max_chars: int,
    cjk: bool,
    existing_ids: set[str],
) -> list[Segment]:
    words = sorted(seg.words, key=lambda w: (w.start_ms, w.end_ms))
    if len(words) <= 1:
        return [seg]
    # Also attach punctuation context from seg.text if aligner stripped punctuation.
    src_norm, src_pos = _norm_alnum_spans(seg.text)
    word_norms = ["".join(ch.lower() for ch in w.text if ch.isalnum()) for w in words]
    word_display_tokens: list[str] = [w.text for w in words]
    if src_norm and "".join(word_norms) == src_norm:
        pos_cursor = 0
        rebuilt_toks: list[str] = []
        for idx, wn in enumerate(word_norms):
            if not wn:
                rebuilt_toks.append(words[idx].text)
                continue
            end_alnum = pos_cursor + len(wn)
            last_ch = src_pos[end_alnum - 1]
            limit = src_pos[end_alnum] if end_alnum < len(src_pos) else len(seg.text)
            tok_end = last_ch + 1
            while tok_end < limit and not seg.text[tok_end].isspace():
                tok_end += 1
            rebuilt_toks.append(seg.text[src_pos[pos_cursor] : tok_end])
            pos_cursor = end_alnum
        word_display_tokens = rebuilt_toks

    groups: list[list[Word]] = []
    cur: list[Word] = []
    cur_chars = 0
    last_soft_idx: int | None = None
    last_gap_idx: int | None = None
    last_gap_ms = 0

    def _flush(split_idx: int | None = None) -> None:
        nonlocal cur_chars, last_soft_idx, last_gap_idx, last_gap_ms
        if not cur:
            return
        if split_idx is None or split_idx <= 0 or split_idx >= len(cur):
            groups.append(cur.copy())
            cur.clear()
            cur_chars = 0
            last_soft_idx = None
            last_gap_idx = None
            last_gap_ms = 0
        else:
            groups.append(cur[:split_idx])
            rest = cur[split_idx:]
            cur.clear()
            cur.extend(rest)
            cur_chars = sum(len(w.text.strip()) + (0 if cjk else 1) for w in cur)
            last_soft_idx = None
            last_gap_idx = None
            last_gap_ms = 0

    for idx, word in enumerate(words):
        tok = word_display_tokens[idx]
        if cur:
            prev = cur[-1]
            gap = word.start_ms - prev.end_ms
            if gap >= pause_ms and prev.end_ms > cur[0].start_ms:
                _flush()
            elif gap > last_gap_ms and len(cur) >= 2:
                last_gap_ms = gap
                last_gap_idx = len(cur)
        cur.append(word)
        cur_chars += len(tok.strip()) + (0 if cjk else 1)
        dur = cur[-1].end_ms - cur[0].start_ms
        if _ends_hard_punct(tok) and (dur >= min_duration_ms or len(cur) >= 2):
            _flush()
            continue
        if _ends_soft_punct(tok) and len(cur) >= 2:
            last_soft_idx = len(cur)
        if dur >= max_duration_ms or cur_chars >= max_chars:
            if last_soft_idx is not None and last_soft_idx >= 2:
                _flush(last_soft_idx)
            elif last_gap_idx is not None and last_gap_ms >= 150 and last_gap_idx >= 2:
                _flush(last_gap_idx)
            elif len(cur) >= 2:
                _flush()
    _flush()

    if len(groups) <= 1:
        return [seg]
    texts = _slice_text_by_words(seg.text, words, groups)
    if texts is None:
        texts = [_join_words_fallback(g, cjk=cjk) for g in groups]

    out: list[Segment] = []
    for grp, txt in zip(groups, texts, strict=True):
        if not txt.strip():
            continue
        start = min(w.start_ms for w in grp)
        end = max(w.end_ms for w in grp)
        if not out:
            clone = seg.model_copy(deep=True)
            clone.text = txt
            clone.raw_text = txt
            clone.words = grp
            clone.start_ms = start
            clone.end_ms = end
            clone.color_spans = []
            clone.layout.orig_breaks = []
            if clone.translations:
                clone.ext["translations_dirty"] = True
            clone.ext["resegmented"] = True
            out.append(clone)
        else:
            new_id = _new_segment_id(existing_ids, len(existing_ids) + 1)
            out.append(
                Segment(
                    id=new_id,
                    chapter_id=seg.chapter_id,
                    start_ms=start,
                    end_ms=end,
                    text=txt,
                    raw_text=txt,
                    language=seg.language,
                    kind=seg.kind,
                    text_source=seg.text_source,
                    speaker_ids=list(seg.speaker_ids),
                    track=seg.track,
                    words=grp,
                    ext={
                        **dict(seg.ext),
                        "resegmented": True,
                        "translations_dirty": bool(seg.translations),
                    },
                )
            )
    return out if out else [seg]


def _split_segment_by_text(
    seg: Segment,
    *,
    existing_ids: set[str],
    pieces: list[str] | None = None,
    note_key: str | None = None,
) -> list[Segment]:
    resolved_pieces = pieces if pieces is not None else _split_text_sentences(seg.text)
    if len(resolved_pieces) <= 1:
        return [seg]
    total_chars = sum(max(len(p), 1) for p in resolved_pieces)
    span = max(0, seg.end_ms - seg.start_ms)
    cursor_ms = seg.start_ms
    acc_chars = 0
    out: list[Segment] = []
    for idx, piece in enumerate(resolved_pieces):
        acc_chars += max(len(piece), 1)
        end_ms = seg.end_ms if idx == len(resolved_pieces) - 1 else seg.start_ms + round(span * acc_chars / total_chars)
        end_ms = max(cursor_ms, min(seg.end_ms, end_ms))
        if not out:
            clone = seg.model_copy(deep=True)
            clone.text = piece
            clone.raw_text = piece
            clone.start_ms = cursor_ms
            clone.end_ms = end_ms
            clone.words = []
            clone.color_spans = []
            clone.layout.orig_breaks = []
            clone.ext["resegmented"] = True
            clone.ext["alignment_status"] = "interpolated"
            if note_key:
                clone.ext["resegment_source"] = note_key
            if clone.translations:
                clone.ext["translations_dirty"] = True
            out.append(clone)
        else:
            new_id = _new_segment_id(existing_ids, len(existing_ids) + 1)
            extra = {
                **dict(seg.ext),
                "resegmented": True,
                "alignment_status": "interpolated",
                "translations_dirty": bool(seg.translations),
            }
            if note_key:
                extra["resegment_source"] = note_key
            out.append(
                Segment(
                    id=new_id,
                    chapter_id=seg.chapter_id,
                    start_ms=cursor_ms,
                    end_ms=end_ms,
                    text=piece,
                    raw_text=piece,
                    language=seg.language,
                    kind=seg.kind,
                    text_source=seg.text_source,
                    speaker_ids=list(seg.speaker_ids),
                    track=seg.track,
                    words=[],
                    ext=extra,
                )
            )
        cursor_ms = end_ms
    return out


def _split_segment_with_sbd(
    seg: Segment,
    *,
    boundaries: list[int],
    cjk: bool,
    existing_ids: set[str],
) -> list[Segment]:
    pieces = split_text_by_indices(seg.text, boundaries)
    if len(pieces) <= 1:
        return [seg]
    if seg.words:
        words = sorted(seg.words, key=lambda w: (w.start_ms, w.end_ms))
        src_norm, src_pos = _norm_alnum_spans(seg.text)
        word_norms = ["".join(ch.lower() for ch in w.text if ch.isalnum()) for w in words]
        if src_norm and "".join(word_norms) == src_norm:
            # Map each word to the piece containing its starting character position.
            piece_ranges: list[tuple[int, int]] = []
            cursor = 0
            for piece in pieces:
                idx = seg.text.find(piece, cursor)
                if idx < 0:
                    piece_ranges = []
                    break
                piece_ranges.append((idx, idx + len(piece)))
                cursor = idx + len(piece)
            if len(piece_ranges) == len(pieces):
                groups: list[list[Word]] = [[] for _ in pieces]
                alnum_cursor = 0
                for w, wn in zip(words, word_norms, strict=True):
                    if not wn:
                        continue
                    char_pos = src_pos[alnum_cursor]
                    alnum_cursor += len(wn)
                    assigned_idx = len(pieces) - 1
                    for pi, (_ps, pe) in enumerate(piece_ranges):
                        if char_pos < pe:
                            assigned_idx = pi
                            break
                    groups[assigned_idx].append(w)
                if all(groups):
                    out: list[Segment] = []
                    for grp, txt in zip(groups, pieces, strict=True):
                        start = min(w.start_ms for w in grp)
                        end = max(w.end_ms for w in grp)
                        if not out:
                            clone = seg.model_copy(deep=True)
                            clone.text = txt
                            clone.raw_text = txt
                            clone.words = grp
                            clone.start_ms = start
                            clone.end_ms = end
                            clone.color_spans = []
                            clone.layout.orig_breaks = []
                            clone.ext["resegmented"] = True
                            clone.ext["resegment_source"] = "sbd"
                            if clone.translations:
                                clone.ext["translations_dirty"] = True
                            out.append(clone)
                        else:
                            new_id = _new_segment_id(existing_ids, len(existing_ids) + 1)
                            out.append(
                                Segment(
                                    id=new_id,
                                    chapter_id=seg.chapter_id,
                                    start_ms=start,
                                    end_ms=end,
                                    text=txt,
                                    raw_text=txt,
                                    language=seg.language,
                                    kind=seg.kind,
                                    text_source=seg.text_source,
                                    speaker_ids=list(seg.speaker_ids),
                                    track=seg.track,
                                    words=grp,
                                    ext={
                                        **dict(seg.ext),
                                        "resegmented": True,
                                        "resegment_source": "sbd",
                                        "translations_dirty": bool(seg.translations),
                                    },
                                )
                            )
                    return out
    return _split_segment_by_text(seg, existing_ids=existing_ids, pieces=pieces, note_key="sbd")


def resegment_ir(
    ir: TranscriptIR,
    *,
    max_duration_ms: int = 5500,
    pause_ms: int = 450,
    min_duration_ms: int = 600,
    max_chars: int = 0,
    include_singing: bool = False,
    use_sbd: bool = False,
    sbd_model: str | Path | None = None,
    sbd_threshold: float = 0.5,
    sbd_runner: SbdRunner | None = None,
    cfg: dict[str, Any] | None = None,
) -> dict[str, Any]:
    existing_ids = {s.id for s in ir.segments}
    new_segments: list[Segment] = []
    before_count = len(ir.segments)
    split_count = 0
    sbd_splits = 0
    sbd_model_path = resolve_sbd_model_path(sbd_model, cfg) if (use_sbd and sbd_runner is None) else None
    sbd_active = bool(use_sbd and (sbd_runner is not None or sbd_model_path is not None))
    sbd_status = "disabled"
    if use_sbd:
        sbd_status = "active" if sbd_active else "skipped_no_model"
    for seg in ir.segments:
        if not include_singing and seg.kind == "singing":
            new_segments.append(seg)
            continue
        cjk = _is_cjk_text(seg.text, seg.language or ir.source.primary_language)
        effective_max_chars = max_chars if max_chars > 0 else (24 if cjk else 68)
        initial_parts = [seg]
        if sbd_active and needs_sbd_split(seg, max_duration_ms=max_duration_ms, max_chars=effective_max_chars):
            boundaries = detect_sentence_boundaries(
                seg.text,
                model_path=sbd_model_path,
                threshold=sbd_threshold,
                runner=sbd_runner,
            )
            if boundaries:
                sbd_parts = _split_segment_with_sbd(seg, boundaries=boundaries, cjk=cjk, existing_ids=existing_ids)
                if len(sbd_parts) > 1:
                    sbd_splits += len(sbd_parts) - 1
                    initial_parts = sbd_parts
        parts: list[Segment] = []
        for cand in initial_parts:
            if cand.words:
                sub = _split_segment_by_words(
                    cand,
                    max_duration_ms=max_duration_ms,
                    pause_ms=pause_ms,
                    min_duration_ms=min_duration_ms,
                    max_chars=effective_max_chars,
                    cjk=cjk,
                    existing_ids=existing_ids,
                )
            else:
                sub = _split_segment_by_text(cand, existing_ids=existing_ids)
            parts.extend(sub)
        if len(parts) > 1:
            split_count += len(parts) - 1
        new_segments.extend(parts)
    ir.segments = sorted(new_segments, key=lambda s: (s.start_ms, s.track, s.id))
    report: dict[str, Any] = {
        "before_segments": before_count,
        "after_segments": len(ir.segments),
        "split_segments": split_count,
        "max_duration_ms": max_duration_ms,
        "pause_ms": pause_ms,
    }
    if use_sbd:
        report["sbd_status"] = sbd_status
        report["sbd_splits"] = sbd_splits
    return report
