from __future__ import annotations

import pytest

from subhue.align.color_markup import interleaved_hint, parse_color_markup, parse_reference
from subhue.align.phonetic import phonetic_string, phonetic_tokens


def test_parse_single_color():
    plain, spans = parse_color_markup("[color=#ffee22]你好[/color]世界")
    assert plain == "你好世界"
    assert len(spans) == 1
    assert spans[0].start_grapheme == 0
    assert spans[0].end_grapheme == 2
    assert spans[0].colors == ["#FFEE22"]


def test_parse_multi_color_gradient_and_relay():
    plain, spans = parse_color_markup("[color=#FFEE22,#FFEE55]AB[/color][color=#44DDFF]CD[/color]")
    assert plain == "ABCD"
    assert [s.colors for s in spans] == [["#FFEE22", "#FFEE55"], ["#44DDFF"]]
    assert spans[1].start_grapheme == 2
    assert spans[1].end_grapheme == 4


def test_adjacent_same_color_merged():
    plain, spans = parse_color_markup("[color=#FFEE22]A[/color][color=#FFEE22]B[/color]")
    assert plain == "AB"
    assert len(spans) == 1
    assert spans[0].end_grapheme == 2


def test_grapheme_cluster_indices():
    plain, spans = parse_color_markup("[color=#FFEE22]❤️A[/color]")
    assert plain == "❤️A"
    assert spans[0].end_grapheme == 2


@pytest.mark.parametrize(
    "bad",
    [
        "[color=#FFEE22]open",
        "close[/color]",
        "[color=nope]x[/color]",
        "[color=#FFEE22]n[color=#FFEE55]x[/color][/color]",
    ],
)
def test_malformed_raises(bad):
    with pytest.raises(ValueError):
        parse_color_markup(bad)


def test_parse_reference_pairs_and_timing():
    text = """
# comment
[00:01.50] [color=#FFEE22,#FFEE55]キラキラ[/color] || [color=#FFEE22,#FFEE55]闪闪发光[/color]
>> 第二行注释
[color=#44DDFF]夜空へ[/color]
tr: 向着夜空
最終行 | 最后一行
"""
    entries = parse_reference(text)
    assert len(entries) == 3
    first = entries[0]
    assert first["start_ms"] == 1500
    assert first["text"] == "キラキラ"
    assert first["translation"] == "闪闪发光"
    assert len(first["translation_color_spans"]) == 1
    assert first["translation_color_spans"][0]["colors"] == ["#FFEE22", "#FFEE55"]
    assert entries[1]["translation"] == "向着夜空"
    assert entries[2]["text"] == "最終行"
    assert entries[2]["translation"] == "最后一行"


def test_phonetic_tokens_loanword_and_scripts():
    tokens = phonetic_tokens("ラヴを歌う", language="ja")
    assert tokens
    joined = " ".join(t.phonetic for t in tokens)
    assert "love" in joined
    assert phonetic_string("你好世界", language="zh")
    latin = phonetic_tokens("Hello World 123", language="en")
    assert [t.phonetic for t in latin] == ["hello", "world", "123"]


def test_parse_reference_interleaved_and_monolingual():
    text = """
# verse 1
[color=#FFEE55]せーので、できた！[/color]
说完一二三、就做到了！

[color=#AA33CC,#FF9922,#44DDFF,#DD33CC](キラキラ)[/color]
（闪闪发光）
"""
    # Default inline never guesses or merges plain adjacent lines, but emits a hint
    inline_entries = parse_reference(text)
    assert len(inline_entries) == 4
    assert inline_entries[0]["translation"] is None
    assert interleaved_hint(text) is not None

    # Explicit interleaved pairs lines accurately while preserving comments/blank lines
    interleaved = parse_reference(text, ref_format="interleaved")
    assert len(interleaved) == 2
    assert interleaved[0]["text"] == "せーので、できた！"
    assert interleaved[0]["translation"] == "说完一二三、就做到了！"
    assert interleaved[0]["color_spans"][0]["colors"] == ["#FFEE55"]
    assert interleaved[0]["translation_color_spans"] is None
    assert interleaved[1]["color_spans"][0]["colors"] == ["#AA33CC", "#FF9922", "#44DDFF", "#DD33CC"]
    assert interleaved[1]["translation"] == "（闪闪发光）"

    # Colored translation line in interleaved mode keeps its color spans
    colored_tr = "[color=#FFEE22]君へ[/color]\n[color=#44DDFF]致你[/color]\n"
    paired = parse_reference(colored_tr, ref_format="interleaved")
    assert paired[0]["translation_color_spans"][0]["colors"] == ["#44DDFF"]

    # Odd content line count in interleaved mode raises ValueError
    with pytest.raises(ValueError, match="even"):
        parse_reference("line 1\nline 2\nline 3\n", ref_format="interleaved")

    # Monolingual never merges even if explicit separators exist
    mono = parse_reference("A || B\nC\n", ref_format="monolingual")
    assert len(mono) == 2
    assert mono[0]["text"] == "A || B"
    assert mono[0]["translation"] is None

    # Unknown ref_format fails cleanly
    with pytest.raises(ValueError, match="unsupported ref_format"):
        parse_reference("A\n", ref_format="magic")

    # Hint stays quiet on explicit inline syntax or monolingual lyrics
    assert interleaved_hint("A || B\nC || D\n") is None
    assert interleaved_hint("第一行\n第二行\n第三行\n第四行\n") is None
