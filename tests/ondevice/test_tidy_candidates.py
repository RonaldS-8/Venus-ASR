import json
from pathlib import Path

import pytest

from ondevice.tidy_candidates import candidates, main
from post_common.han_text import jieba_segmenter
from post_common.text_norm import tokenize

SEG = jieba_segmenter()


def _undone(text: str, words: list[str] | None = None) -> list[str]:
    return ["".join(tokenize(c["undone"])) for c in candidates(text, words or [], SEG)]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("哎，但是收获很大", "但是收获很大"),
        ("外国人吃饭是用两只是用两只手", "外国人吃饭是用两只手"),
        ("资金来源为为自有资金", "资金来源为自有资金"),
        ("谁说谁说长得高就要打篮球", "谁说长得高就要打篮球"),
        ("他说怎么说呢不太好", "他说不太好"),
        ("去买个佳洁时牙刷不对是买个电动牙刷", "去买个电动牙刷"),
    ],
)
def test_clutter_is_found(text: str, expected: str) -> None:
    assert expected in _undone(text)


def test_clean_sentence_has_no_candidate() -> None:
    assert candidates("下周三开产品评审会", [], SEG) == []


def test_a_word_said_twice_far_apart_is_no_restart() -> None:
    assert _undone("资金来源为自有资金") == []


def test_numbers_are_never_a_restart() -> None:
    assert _undone("电话是 1 1 0") == []


def test_listed_word_is_never_lost() -> None:
    assert _undone("找王明王明来了", ["王明"]) == ["找王明来了"]


def test_places_do_not_overlap() -> None:
    text = "啊这个这个方案就是就是不太行"
    at = [
        (c["at"], c["at"] + len(tokenize(c["heard"])))
        for c in candidates(text, [], SEG)
    ]
    assert len(at) >= 3
    assert all(a[1] <= b[0] for a, b in zip(at, at[1:], strict=False))


def test_main(tmp_path: Path) -> None:
    r, lists, out = tmp_path / "r", tmp_path / "l", tmp_path / "o"
    r.write_text('{"uttid": "a", "text": "哎好的"}\n', "utf-8")
    lists.write_text('{"uttid": "a", "hotwords": []}\n', "utf-8")
    main(["--results", str(r), "--lists", str(lists), "--out", str(out)])
    row = json.loads(out.read_text("utf-8"))
    assert row["text"] == "哎好的" and len(row["disputed"]) == 1
