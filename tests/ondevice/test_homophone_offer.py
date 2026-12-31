import json
from pathlib import Path

import pytest

from ondevice.homophone_offer import main, offers


def _by(words: str):  # noqa: ANN202
    return lambda _text: words.split()


def test_ordinary_word_that_sounds_like_a_name() -> None:
    d = offers("问一下，真诚到哪了", ["甄诚"], _by("问 一下 真诚 到 哪 了"), set())
    assert d == [
        {"at": 3, "names": ["甄诚"], "heard": "真诚", "undone": "问一下，甄诚到哪了"}
    ]


@pytest.mark.parametrize(
    ("text", "words", "cut"),
    [
        ("甄诚来了", ["甄诚"], "甄诚 来 了"),  # already written
        ("真程来了", ["甄承业"], "真程 来 了"),  # other length
        ("认真诚恳", ["甄诚"], "认真 诚恳"),  # cuts two words apart
        ("阵城来了", ["甄诚"], "阵城 来 了"),  # other tone
        ("真诚来了", ["甄诚", "甄成"], "真诚 来 了"),  # two names sound alike
    ],
)
def test_no_offer(text: str, words: list[str], cut: str) -> None:
    assert offers(text, words, _by(cut), set()) == []


def test_listed_dictionary_word_is_never_offered() -> None:
    cut = _by("及时 处理")
    assert len(offers("及时处理", ["即时"], cut, set())) == 1
    assert offers("及时处理", ["即时"], cut, {"即时"}) == []


def test_main(tmp_path: Path) -> None:
    r, lists, out = tmp_path / "r", tmp_path / "l", tmp_path / "o"
    r.write_text('{"uttid": "a", "text": "真诚来了"}\n', "utf-8")
    lists.write_text('{"uttid": "a", "hotwords": ["甄诚"]}\n', "utf-8")
    main(["--results", str(r), "--lists", str(lists), "--out", str(out)])
    row = json.loads(out.read_text("utf-8"))
    assert row["text"] == "真诚来了" and row["disputed"][0]["undone"] == "甄诚来了"
    lists.write_text('{"uttid": "b", "hotwords": []}\n', "utf-8")
    with pytest.raises(ValueError, match="lacks 1"):
        main(["--results", str(r), "--lists", str(lists), "--out", str(out)])


def test_main_keeps_earlier_disputes_in_text_order(tmp_path: Path) -> None:
    r, lists, out = tmp_path / "r", tmp_path / "l", tmp_path / "o"
    old = {"at": 3, "names": ["刘宠"], "heard": "刘处", "undone": "真诚和刘处"}
    row = {"uttid": "a", "text": "真诚和刘宠", "disputed": [old]}
    r.write_text(json.dumps(row, ensure_ascii=False) + "\n", "utf-8")
    lists.write_text('{"uttid": "a", "hotwords": ["甄诚", "刘宠"]}\n', "utf-8")
    main(["--results", str(r), "--lists", str(lists), "--out", str(out)])
    got = json.loads(out.read_text("utf-8"))["disputed"]
    assert [x["at"] for x in got] == [0, 3]
