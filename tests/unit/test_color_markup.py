from __future__ import annotations

import pytest

from subcli.align.color_markup import parse_color_markup, parse_reference
from subcli.align.phonetic import phonetic_tokens, phonetic_string


def test_parse_single_color():
    plain, spans = parse_color_markup("[color=#ffee22]你好[/color]世界")
    assert plain == "你好世界"
    assert len(spans) == 1
    assert spans[0].start_grapheme == 0
    assert spans[0].end_grapheme == 2
    assert spans[0].colors == ["#FFEE22"]


def test_parse_multi_color_gradient_and_relay():
    plain, spans = parse_color_markup(
        "[color=#FFEE22,#FFEE55]AB[/color][color=#44DDFF]CD[/color]"
    )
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


@pytest.mark.parametrize("bad", ["[color=#FFEE22]open", "close[/color]", "[color=nope]x[/color]", "[color=#FFEE22]n[color=#FFEE55]x[/color][/color]"])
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
