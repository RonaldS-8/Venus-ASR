import json
from pathlib import Path

import pytest

from ondevice.fill_in import fill_in, main
from post_common.text_norm import tokenize

LIST = ["胡红玉", "韦载", "schedule", "hardware", "software", "王适娴"]


def test_word_heard_without_the_list_is_taken_over() -> None:
    text, filled = fill_in(
        "找韦惠，谈谈", "找韦载谈谈", "找韦载谈谈", LIST, chinese=True
    )
    assert text == "找韦载，谈谈"
    assert filled == [{"names": ["韦载"], "replaced": "韦惠"}]


def test_word_written_only_with_the_list_is_ignored() -> None:
    main_text = "冠军王氏瑕"
    assert fill_in(main_text, "冠军王适娴", "冠军王世贤", LIST) == (main_text, [])


def test_a_listed_word_of_the_main_text_is_never_lost() -> None:
    main_text = "我们的 hardware很好"
    other = "我们的 software很好"
    assert fill_in(main_text, other, other, LIST) == (main_text, [])


def test_two_words_in_one_sentence() -> None:
    other = "韦载的 schedule和胡红玉"
    text, filled = fill_in("韦惠的四开就和红玉", other, other, LIST, chinese=True)
    assert tokenize(text) == tokenize(other) and len(filled) >= 2


def test_only_english_words_by_default() -> None:
    other = "韦载的 schedule"
    text, filled = fill_in("韦惠的四开就", other, other, LIST)
    assert "韦载" not in text and "schedule" not in str(filled[1:])
    text, _ = fill_in("他的四开就", "他的 schedule", "他的 schedule", LIST)
    assert tokenize(text) == tokenize("他的 schedule")


def test_same_text_is_untouched() -> None:
    assert fill_in("韦载来了。", "韦载来了", "韦载来了", LIST) == ("韦载来了。", [])


def _write(path: Path, row: dict) -> str:
    path.write_text(json.dumps(row, ensure_ascii=False) + "\n", "utf-8")
    return str(path)


def test_main(tmp_path: Path) -> None:
    r = _write(tmp_path / "r", {"uttid": "a", "text": "找韦惠"})
    o = _write(tmp_path / "o", {"uttid": "a", "text": "找韦载"})
    lists = _write(tmp_path / "l", {"uttid": "a", "hotwords": LIST})
    args = ["--results", r, "--other", o, "--lists", lists]
    out = tmp_path / "out"
    main([*args, "--other-draft", o, "--chinese", "--out", str(out)])
    assert json.loads(out.read_text("utf-8"))["text"] == "找韦载"
    bad = _write(tmp_path / "b", {"uttid": "z", "text": ""})
    with pytest.raises(ValueError, match="--other-draft lacks 1"):
        main([*args, "--other-draft", bad, "--out", str(out)])
