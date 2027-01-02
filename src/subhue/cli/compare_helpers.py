"""Text normalization and time-aligned diff helpers for ASR comparison."""

from __future__ import annotations

import difflib
import re
from typing import Any

from ..schema.ir import TranscriptIR

_COMPARE_CONTRACTIONS: dict[str, str] = {
    "don't": "do not",
    "doesn't": "does not",
    "didn't": "did not",
    "can't": "can not",
    "cannot": "can not",
    "won't": "will not",
    "isn't": "is not",
    "aren't": "are not",
    "wasn't": "was not",
    "weren't": "were not",
    "i'm": "i am",
    "you're": "you are",
    "we're": "we are",
    "they're": "they are",
    "it's": "it is",
    "that's": "that is",
    "there's": "there is",
    "gonna": "going to",
    "wanna": "want to",
    "gotta": "got to",
    "kinda": "kind of",
}
_COMPARE_NUM_WORDS: dict[str, str] = {
    "zero": "0",
    "one": "1",
    "two": "2",
    "three": "3",
    "four": "4",
    "five": "5",
    "six": "6",
    "seven": "7",
    "eight": "8",
    "nine": "9",
    "ten": "10",
    "eleven": "11",
    "twelve": "12",
    "thirteen": "13",
    "fourteen": "14",
    "fifteen": "15",
    "sixteen": "16",
    "seventeen": "17",
    "eighteen": "18",
    "nineteen": "19",
    "twenty": "20",
    "thirty": "30",
    "forty": "40",
    "fifty": "50",
    "sixty": "60",
    "seventy": "70",
    "eighty": "80",
    "ninety": "90",
}


def _normalize_compare_text(text: str) -> str:
    """Normalize punctuation, thousands commas, contractions, and simple number words for ASR comparison."""

    s = (text or "").lower().replace("’", "'")
    s = re.sub(r"(?<=\d),(?=\d{3}\b)", "", s)
    raw_toks = s.split()
    out: list[str] = []
    for tok in raw_toks:
        clean = tok.strip('.,!?;:"()[]{}—–-')
        if not clean:
            continue
        if clean in _COMPARE_CONTRACTIONS:
            out.extend(_COMPARE_CONTRACTIONS[clean].split())
            continue
        alnum = "".join(ch for ch in clean if ch.isalnum())
        if not alnum:
            continue
        out.append(_COMPARE_NUM_WORDS.get(alnum, alnum))
    return " ".join(out)


def _is_proper_noun_variant(left: str, right: str) -> bool:
    """Detect likely proper-noun or spelling variants (e.g. SoreMachi vs Sorimachi)."""

    l_clean = left.strip()
    r_clean = right.strip()
    if not l_clean or not r_clean:
        return False
    if len(l_clean.split()) > 3 or len(r_clean.split()) > 3:
        return False
    if not (any(ch.isupper() for ch in l_clean) or any(ch.isupper() for ch in r_clean)):
        return False
    l_norm = "".join(ch.lower() for ch in l_clean if ch.isalnum())
    r_norm = "".join(ch.lower() for ch in r_clean if ch.isalnum())
    if not l_norm or not r_norm or len(l_norm) < 4 or len(r_norm) < 4:
        return False
    if l_norm == r_norm:
        return True
    return difflib.SequenceMatcher(None, l_norm, r_norm).ratio() >= 0.72


def _build_compare_windows(
    base_ir: TranscriptIR,
    cmp_ir: TranscriptIR,
    *,
    final_ir: TranscriptIR | None = None,
) -> list[dict[str, Any]]:
    """Build time-aligned baseline / candidate / final comparison rows."""

    final_by_id: dict[str, str] = {}
    if final_ir is not None:
        final_by_id = {s.id: s.text for s in final_ir.segments if s.text.strip()}
    cmp_segs = [s for s in cmp_ir.segments if s.text.strip()]
    rows: list[dict[str, Any]] = []
    for bseg in base_ir.segments:
        if not bseg.text.strip():
            continue
        overlapping = [cseg for cseg in cmp_segs if min(bseg.end_ms, cseg.end_ms) > max(bseg.start_ms, cseg.start_ms)]
        if not overlapping:
            overlapping = [
                cseg for cseg in cmp_segs if cseg.end_ms >= bseg.start_ms - 500 and cseg.start_ms <= bseg.end_ms + 500
            ]
        cand_text = " ".join(c.text.strip() for c in overlapping if c.text.strip())
        b_norm = _normalize_compare_text(bseg.text)
        c_norm = _normalize_compare_text(cand_text)
        if b_norm == c_norm:
            continue
        b_joined = "".join(ch for ch in b_norm if ch.isalnum())
        c_joined = "".join(ch for ch in c_norm if ch.isalnum())
        if b_joined == c_joined:
            diff_kind = "formatting"
        else:
            b_toks = bseg.text.split()
            c_toks = cand_text.split()
            b_n = ["".join(ch.lower() for ch in t if ch.isalnum()) for t in b_toks]
            c_n = ["".join(ch.lower() for ch in t if ch.isalnum()) for t in c_toks]
            op_pairs = [
                (" ".join(b_toks[i1:i2]), " ".join(c_toks[j1:j2]))
                for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, b_n, c_n).get_opcodes()
                if tag != "equal" and b_n[i1:i2] != c_n[j1:j2]
            ]
            if op_pairs and all(_is_proper_noun_variant(bl, cl) for bl, cl in op_pairs):
                diff_kind = "proper_noun_variant"
            else:
                diff_kind = "content"
        row: dict[str, Any] = {
            "seg_id": bseg.id,
            "start_ms": bseg.start_ms,
            "end_ms": bseg.end_ms,
            "baseline": bseg.text,
            "candidate": cand_text,
            "diff_kind": diff_kind,
        }
        if bseg.id in final_by_id:
            row["final_text"] = final_by_id[bseg.id]
        rows.append(row)
    return rows
