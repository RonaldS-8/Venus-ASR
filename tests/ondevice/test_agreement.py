import json
from pathlib import Path

import pytest

from ondevice.agreement import disputed, main
from post_common.text_norm import tokenize

LIST = ["韩曦", "陈兴桂", "刘家良", "deadline"]


def test_agreed_word_is_not_disputed() -> None:
    assert disputed("找刘家良谈", "找刘家班谈", "找刘家良谈", LIST) == []


def test_word_the_other_lacks_is_disputed_and_can_be_undone() -> None:
    d = disputed("后因韩曦造假，被辞退", "后因汉芯造假被辞退", "后因汉芯造假", LIST)
    assert d == [
        {"at": 2, "names": ["韩曦"], "heard": "汉芯", "undone": "后因汉芯造假，被辞退"}
    ]


@pytest.mark.parametrize(
    ("other", "mode", "expected"),
    [
        ("陈兴贵来了", "kept", 1),  # stayed with the ordinary spelling
        ("陈新归来了", "kept", 0),  # heard something else: no evidence
        ("陈兴桂来了", "kept", 0),
        ("陈兴桂来了", "all", 1),
        ("陈兴贵来了", "none", 0),
    ],
)
def test_same_sound(other: str, mode: str, expected: int) -> None:
    d = disputed("陈兴桂来了", "陈兴贵来了", other, LIST, homophones=mode)
    assert len(d) == expected


def test_dictionary_word_is_disputed_even_if_both_agree() -> None:
    args = ("高校的工作", "高效的工作", "高校的工作", ["高校"])
    assert disputed(*args) == []
    d = disputed(*args, lexicon={"高效"})
    assert d[0]["undone"] == "高效的工作"


def test_repeated_name_is_disputed_even_if_both_agree() -> None:
    names = ["江泽民"]
    text = "江泽民是江泽民胞妹"
    d = disputed(text, "江泽南是江泽民胞妹", text, names)
    assert [x["undone"] for x in d] == ["江泽南是江泽民胞妹"]


def test_unknown_mode_raises() -> None:
    with pytest.raises(ValueError, match="homophones"):
        disputed("", "", "", LIST, homophones="some")


def test_word_already_in_draft_is_not_disputed() -> None:
    assert disputed("韩曦来了", "韩曦来了", "汉西来了", LIST) == []


def test_english_word() -> None:
    args = ("赶 deadline", "赶灯 light", "赶灯", LIST)
    assert disputed(*args) == []
    d = disputed(*args, english=True)
    assert d[0]["names"] == ["deadline"]
    assert tokenize(str(d[0]["undone"])) == tokenize("赶灯 light")


def _write(path: Path, rows: list[dict]) -> str:
    path.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), "utf-8"
    )
    return str(path)


def test_main_keeps_text_and_checks_coverage(tmp_path: Path) -> None:
    r = _write(tmp_path / "r", [{"uttid": "a", "text": "因韩曦造假"}])
    b = _write(tmp_path / "b", [{"uttid": "a", "text": "因汉芯造假"}])
    lists = _write(tmp_path / "l", [{"uttid": "a", "hotwords": LIST}])
    out = tmp_path / "o"
    args = ["--results", r, "--base", b, "--lists", lists, "--out", str(out)]
    main([*args, "--other", b])
    row = json.loads(out.read_text("utf-8"))
    assert row["text"] == "因韩曦造假" and len(row["disputed"]) == 1
    other = _write(tmp_path / "x", [{"uttid": "z", "text": ""}])
    with pytest.raises(ValueError, match="--other lacks 1"):
        main([*args, "--other", other])
