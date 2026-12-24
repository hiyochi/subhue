from __future__ import annotations

import re
import unicodedata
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
    "ハッピー": "happy",
    "メモリー": "memory",
    "メモリ": "memory",
    "ソング": "song",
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
        value = item.get("hepburn") or item.get("romaji") or item.get("kunrei") or item.get("hira") or ""
        parts.append(value)
    return "".join(parts)


def _han_phonetic(ch: str, japanese: bool) -> str:
    if japanese:
        return _kakasi_romaji(ch)
    parts = lazy_pinyin(ch, style=Style.NORMAL)
    return "".join(parts)


_SORTED_LOANWORDS = sorted(LOANWORD_ALIASES.items(), key=lambda kv: -len(kv[0]))


def _emit_japanese_run(run: str, base_idx: int, out: list[PhoneticToken]) -> None:
    if not run:
        return
    offset = 0
    for item in _kakasi.convert(run):
        orig = str(item.get("orig") or "")
        span = len(rex.findall(r"\X", orig)) if orig else 0
        raw_ph = item.get("hepburn") or item.get("romaji") or item.get("kunrei") or item.get("hira") or ""
        ph = normalize_phonetic(raw_ph)
        if ph:
            out.append(PhoneticToken(base_idx + offset, base_idx + offset + span, ph))
        offset += span


def _is_katakana_or_prolong(ch: str) -> bool:
    code = ord(ch)
    return 0x30A0 <= code <= 0x30FF or ch == "ー"


def _emit_japanese_segment(graphemes: list[str], start: int, end: int, out: list[PhoneticToken]) -> None:
    text = "".join(graphemes[start:end])
    pos = 0
    buf_start = 0
    while pos < len(text):
        matched = None
        for kana, alias in _SORTED_LOANWORDS:
            if not text.startswith(kana, pos):
                continue
            if len(kana) <= 2 or (len(kana) == 3 and "ー" not in kana and kana not in {"メモリ"}):
                prev_ch = text[pos - 1] if pos > 0 else ""
                next_idx = pos + len(kana)
                next_ch = text[next_idx] if next_idx < len(text) else ""
                if (prev_ch and _is_katakana_or_prolong(prev_ch)) or (next_ch and _is_katakana_or_prolong(next_ch)):
                    continue
            matched = (kana, alias)
            break
        if matched is not None:
            kana, alias = matched
            if pos > buf_start:
                pre = text[buf_start:pos]
                _emit_japanese_run(pre, start + len(rex.findall(r"\X", text[:buf_start])), out)
            g_start = start + len(rex.findall(r"\X", text[:pos]))
            g_len = len(rex.findall(r"\X", kana))
            out.append(PhoneticToken(g_start, g_start + g_len, alias))
            pos += len(kana)
            buf_start = pos
        else:
            pos += 1
    if buf_start < len(text):
        _emit_japanese_run(text[buf_start:], start + len(rex.findall(r"\X", text[:buf_start])), out)


_HANGUL_INITIALS = ("g", "kk", "n", "d", "tt", "r", "m", "b", "pp", "s", "ss", "", "j", "jj", "ch", "k", "t", "p", "h")
_HANGUL_MEDIALS = (
    "a",
    "ae",
    "ya",
    "yae",
    "eo",
    "e",
    "yeo",
    "ye",
    "o",
    "wa",
    "wae",
    "oe",
    "yo",
    "u",
    "wo",
    "we",
    "wi",
    "yu",
    "eu",
    "ui",
    "i",
)
_HANGUL_FINALS = (
    "",
    "k",
    "k",
    "k",
    "n",
    "n",
    "n",
    "t",
    "l",
    "k",
    "m",
    "l",
    "l",
    "l",
    "p",
    "l",
    "m",
    "p",
    "p",
    "t",
    "t",
    "ng",
    "t",
    "t",
    "k",
    "t",
    "p",
    "t",
)
_CYRILLIC_MAP: dict[str, str] = {
    "а": "a",
    "б": "b",
    "в": "v",
    "г": "g",
    "д": "d",
    "е": "e",
    "ё": "yo",
    "ж": "zh",
    "з": "z",
    "и": "i",
    "й": "y",
    "к": "k",
    "л": "l",
    "м": "m",
    "н": "n",
    "о": "o",
    "п": "p",
    "р": "r",
    "с": "s",
    "т": "t",
    "у": "u",
    "ф": "f",
    "х": "kh",
    "ц": "ts",
    "ч": "ch",
    "ш": "sh",
    "щ": "shch",
    "ъ": "",
    "ы": "y",
    "ь": "",
    "э": "e",
    "ю": "yu",
    "я": "ya",
    "і": "i",
    "ї": "yi",
    "є": "ye",
    "ґ": "g",
}
_ARABIC_MAP: dict[str, str] = {
    "ا": "a",
    "أ": "a",
    "إ": "i",
    "آ": "aa",
    "ء": "",
    "ؤ": "u",
    "ئ": "i",
    "ب": "b",
    "ت": "t",
    "ث": "th",
    "ج": "j",
    "ح": "h",
    "خ": "kh",
    "د": "d",
    "ذ": "dh",
    "ر": "r",
    "ز": "z",
    "س": "s",
    "ش": "sh",
    "ص": "s",
    "ض": "d",
    "ط": "t",
    "ظ": "z",
    "ع": "a",
    "غ": "gh",
    "ف": "f",
    "ق": "q",
    "ك": "k",
    "ل": "l",
    "م": "m",
    "ن": "n",
    "ه": "h",
    "ة": "a",
    "و": "w",
    "ي": "y",
    "ى": "a",
    "ـ": "",
}
_ARABIC_DIACRITICS_RE = rex.compile(r"[\u064B-\u065F\u0670]")


def _is_hangul_syllable(ch: str) -> bool:
    if len(ch) != 1:
        return False
    code = ord(ch)
    return 0xAC00 <= code <= 0xD7A3


def _hangul_to_romaji(ch: str) -> str:
    idx = ord(ch) - 0xAC00
    initial = idx // 588
    medial = (idx % 588) // 28
    final = idx % 28
    return f"{_HANGUL_INITIALS[initial]}{_HANGUL_MEDIALS[medial]}{_HANGUL_FINALS[final]}"


def _is_cyrillic(ch: str) -> bool:
    return len(ch) == 1 and ch.lower() in _CYRILLIC_MAP


def _is_arabic(ch: str) -> bool:
    if not ch:
        return False
    base = _ARABIC_DIACRITICS_RE.sub("", ch)
    return bool(base) and all(c in _ARABIC_MAP for c in base)


def _arabic_to_romaji(text: str) -> str:
    clean = _ARABIC_DIACRITICS_RE.sub("", text)
    return "".join(_ARABIC_MAP.get(c, "") for c in clean)


def _latin_ascii_fold(ch: str) -> str:
    decomposed = unicodedata.normalize("NFKD", ch)
    return "".join(c for c in decomposed if ord(c) < 128 and c.isalnum())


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
        if japanese and (_is_han(g) or _is_kana(g)):
            j = i
            while j < n and (_is_han(graphemes[j]) or _is_kana(graphemes[j])):
                j += 1
            _emit_japanese_segment(graphemes, i, j, tokens)
            i = j
        elif _is_han(g):
            ph = normalize_phonetic(_han_phonetic(g, False))
            if ph:
                tokens.append(PhoneticToken(i, i + 1, ph))
            i += 1
        elif _is_hangul_syllable(g):
            ph = normalize_phonetic(_hangul_to_romaji(g))
            if ph:
                tokens.append(PhoneticToken(i, i + 1, ph))
            i += 1
        elif _is_cyrillic(g):
            j = i
            while j < n and _is_cyrillic(graphemes[j]):
                j += 1
            word = "".join(_CYRILLIC_MAP.get(ch.lower(), "") for ch in graphemes[i:j])
            if word:
                tokens.append(PhoneticToken(i, j, normalize_phonetic(word)))
            i = j
        elif _is_arabic(g):
            j = i
            while j < n and _is_arabic(graphemes[j]):
                j += 1
            word = _arabic_to_romaji("".join(graphemes[i:j]))
            if word:
                tokens.append(PhoneticToken(i, j, normalize_phonetic(word)))
            i = j
        elif _ASCII_ALNUM_RE.match(g) or _latin_ascii_fold(g):
            j = i
            while j < n and (_ASCII_ALNUM_RE.match(graphemes[j]) or _latin_ascii_fold(graphemes[j])):
                j += 1
            word = "".join(_latin_ascii_fold(ch) for ch in graphemes[i:j])
            if word:
                tokens.append(PhoneticToken(i, j, normalize_phonetic(word)))
            i = j
        else:
            i += 1
    return tokens


def phonetic_string(text: str, language: str | None = None) -> str:
    return " ".join(t.phonetic for t in phonetic_tokens(text, language) if t.phonetic)
