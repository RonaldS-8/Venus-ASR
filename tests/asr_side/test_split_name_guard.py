import json
from pathlib import Path

import pytest

import asr_side.split_name_guard as stage
from asr_side.split_name_guard import undo_split_names


def tag(text: str) -> list[tuple[int, int]]:
    names = ("宋卫平", "祖名为", "天安门", "吴建")
    return [(text.find(n), text.find(n) + len(n)) for n in names if n in text]


def run(text: str, draft: str, words: list[str]) -> str:
    return undo_split_names(text, draft, words, tag)[0]


def test_half_a_name_is_put_back() -> None:
    assert run("和宋飞平分手", "和宋卫平分手", ["宋飞"]) == "和宋卫平分手"


def test_other_swaps_stay() -> None:
    # the whole name was replaced
    assert run("和宋飞分手", "和宋卫平分手", ["宋飞"]) == "和宋飞分手"
    # same sound: the third character may be the next word
    assert run("祖明为她", "祖名为她", ["祖明"]) == "祖明为她"
    # not a name of three characters, or no surname in front
    assert run("吴京说", "吴建说", ["吴京"]) == "吴京说"
    assert run("田安门", "天安门", ["田安"]) == "田安门"
    assert run("宋卫平分手", "宋卫平分手", ["宋飞"]) == "宋卫平分手"


def test_cli(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(stage, "person_tagger", lambda: tag)
    res, base, lists, out = (tmp_path / n for n in ("r", "b", "l", "o"))
    row = {"uttid": "a", "text": "宋飞平说"}
    res.write_text(json.dumps(row), encoding="utf-8")
    base.write_text(json.dumps({"uttid": "a", "text": "宋卫平说"}), "utf-8")
    lists.write_text(json.dumps({"uttid": "a", "hotwords": ["宋飞"]}), "utf-8")
    args = ["--results", str(res), "--base", str(base)]
    args += ["--lists", str(lists), "--out", str(out)]
    stage.main(args)
    got = json.loads(out.read_text(encoding="utf-8"))
    assert got == {**row, "text": "宋卫平说", "split_undone": [["宋卫平", "宋飞"]]}
    lists.write_text(json.dumps({"uttid": "b", "hotwords": []}), "utf-8")
    with pytest.raises(KeyError, match="lack a hotword list"):
        stage.main(args)
