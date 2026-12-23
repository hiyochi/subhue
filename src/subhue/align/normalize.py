from __future__ import annotations

import unicodedata

import regex as rex

from ..schema.ir import split_graphemes


def normalize_for_ctc(text: str) -> tuple[str, list[int]]:
    graphemes = split_graphemes(text)
    out_chars: list[str] = []
    mapping: list[int] = []
    for index, grapheme in enumerate(graphemes):
        normalized = unicodedata.normalize("NFKC", grapheme).lower().strip()
        if not normalized:
            continue
        for ch in normalized:
            if ch.isspace() or ch in ".,!?;:'\"()[]{}<>~-—…、。！？「」『』（）":
                continue
            out_chars.append(ch)
            mapping.append(index)
    return "".join(out_chars), mapping


def map_ctc_indices_to_graphemes(spans: list[tuple[int, int]], mapping: list[int]) -> list[tuple[int, int]]:
    out: list[tuple[int, int]] = []
    if not mapping:
        return out
    for start, end in spans:
        s = mapping[min(max(start, 0), len(mapping) - 1)]
        e_idx = mapping[min(max(end - 1, 0), len(mapping) - 1)] + 1
        out.append((s, max(e_idx, s + 1)))
    return out


def strip_punctuation(text: str) -> str:
    return rex.sub(r"[\s\p{P}\p{S}]", "", text)
