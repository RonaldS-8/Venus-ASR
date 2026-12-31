import json
from pathlib import Path

import pytest

from ondevice.cross_offer import differences, main

LIST = ["computer", "captain", "王明"]


def test_different_words_are_offered_with_the_listed_ones() -> None:
    d = differences("在念 captain的课", "在念computer的课", LIST)
    assert d == [
        {
            "at": 2,
            "names": ["captain", "computer"],
            "ours": "captain",
            "heard": "computer",
            "undone": "在念 computer的课",
            "other": "在念computer的课",
            "other_swapped": "在念captain的课",
        }
    ]


def test_ordinary_words_are_offered_too() -> None:
    d = differences("我想练书", "我想念书", LIST)
    assert d[0]["undone"] == "我想念书" and d[0]["names"] == []


@pytest.mark.parametrize(
    ("text", "other"),
    [
        ("嗯他来了", "呃它来了"),
        ("用 smart phone玩", "用smartphone玩"),
        ("找王明谈", "找王鸣谈"),  # settled before
        ("一样的话", "一样的话。"),
    ],
)
def test_not_offered(text: str, other: str) -> None:
    assert differences(text, other, LIST) == []


def test_main(tmp_path: Path) -> None:
    def write(name: str, row: dict) -> str:
        (tmp_path / name).write_text(json.dumps(row) + "\n", "utf-8")
        return str(tmp_path / name)

    r = write("r", {"uttid": "a", "text": "我想练书"})
    o = write("o", {"uttid": "a", "text": "我想念书"})
    lists = write("l", {"uttid": "a", "hotwords": []})
    out = tmp_path / "out"
    main(["--results", r, "--other", o, "--lists", lists, "--out", str(out)])
    assert len(json.loads(out.read_text("utf-8"))["disputed"]) == 1
    bad = write("b", {"uttid": "z", "text": ""})
    with pytest.raises(ValueError, match="--other lacks"):
        main(["--results", r, "--other", bad, "--lists", lists, "--out", str(out)])
