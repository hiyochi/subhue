from __future__ import annotations

import re
from dataclasses import dataclass

import regex as rex
from pykakasi import kakasi
from pypinyin import Style, lazy_pinyin

_kakasi = kakasi()

_HAN_RE = rex.compile(r"\p{Han}")
_KANA_RE = rex.compile(r"[\p{Hiragana}\p{Katakana}ー]")
_ASCII_ALNUM_RE = re.compile(r"^[A-Za-z0-9]$")

LOANWORD_ALIASES = {
    "ラヴ": "love",
    "ラブ": "love",
    "チェケラ": "checkitout",
    "キス": "kiss",
    "ハート": "heart",
    "ドリーム": "dream",
    "ロック": "rock",
    "ソウル": "soul",
    "ステージ": "stage",
    "キャンディ": "candy",
    "サンバ": "samba",
    "ダンス": "dance",
    "ミュージック": "music",
    "メロディ": "melody",
}

_ROMAJI_ALIASES = {
    "rabu": "love",
    "ravu": "love",
    "kisu": "kiss",
    "hato": "heart",
    "haato": "heart",
    "dorimu": "dream",
    "chekera": "checkitout",
    "suteji": "stage",
    "kyandi": "candy",
    "myujikku": "music",
    "merodi": "melody",
}


@dataclass
class PhoneticToken:
    start_grapheme: int
    end_grapheme: int
    phonetic: str


def normalize_phonetic(value: str) -> str:
    text = re.sub(r"[^a-z0-9]", "", value.lower())
    return _ROMAJI_ALIASES.get(text, text)


def _is_han(ch: str) -> bool:
    return bool(_HAN_RE.fullmatch(ch))


def _is_kana(ch: str) -> bool:
    return bool(_KANA_RE.fullmatch(ch))


def _kakasi_romaji(text: str) -> str:
    res = _kakasi.convert(text)
    parts: list[str] = []
    for item in res:
        value = (
            item.get("hepburn")
            or item.get("romaji")
            or item.get("kunrei")
            or item.get("hira")
            or ""
        )
        parts.append(value)
    return "".join(parts)


def _han_phonetic(ch: str, japanese: bool) -> str:
    if japanese:
        return _kakasi_romaji(ch)
    parts = lazy_pinyin(ch, style=Style.NORMAL)
    return "".join(parts)


def _kana_phonetic(run: str) -> str:
    if run in LOANWORD_ALIASES:
        return LOANWORD_ALIASES[run]
    for kana, alias in sorted(LOANWORD_ALIASES.items(), key=lambda kv: -len(kv[0])):
        if run.startswith(kana):
            return alias
    return _kakasi_romaji(run)


def phonetic_tokens(text: str, language: str | None = None) -> list[PhoneticToken]:
    graphemes = rex.findall(r"\X", text)
    if not graphemes:
        return []
    lang = (language or "").lower()
    japanese = lang.startswith("ja") or any(_is_kana(g) for g in graphemes)
    tokens: list[PhoneticToken] = []
    i = 0
    n = len(graphemes)
    while i < n:
        g = graphemes[i]
        if _is_han(g):
            ph = normalize_phonetic(_han_phonetic(g, japanese))
            if ph:
                tokens.append(PhoneticToken(i, i + 1, ph))
            i += 1
        elif _is_kana(g):
            j = i
            while j < n and _is_kana(graphemes[j]):
                j += 1
            run = "".join(graphemes[i:j])
            matched = False
            for kana, alias in sorted(LOANWORD_ALIASES.items(), key=lambda kv: -len(kv[0])):
                if run.startswith(kana):
                    tokens.append(PhoneticToken(i, i + len(kana), alias))
                    i += len(kana)
                    matched = True
                    break
            if matched:
                continue
            ph = normalize_phonetic(_kana_phonetic(run))
            if ph:
                tokens.append(PhoneticToken(i, j, ph))
            i = j
        elif _ASCII_ALNUM_RE.match(g):
            j = i
            while j < n and _ASCII_ALNUM_RE.match(graphemes[j]):
                j += 1
            word = "".join(graphemes[i:j])
            tokens.append(PhoneticToken(i, j, normalize_phonetic(word)))
            i = j
        else:
            i += 1
    return tokens


def phonetic_string(text: str, language: str | None = None) -> str:
    return " ".join(t.phonetic for t in phonetic_tokens(text, language) if t.phonetic)
