import json
from pathlib import Path

import pytest

import asr_side.simplify as stage
from asr_side.simplify import load_table, simplify


def test_traditional_text_is_simplified() -> None:
    table = load_table()
    assert simplify("臺灣後來發現", table) == "台湾后来发现"
    assert simplify("著名的乾坤", table) == "著名的乾坤"  # used in simplified text
    assert simplify("普通话 hello", table) == "普通话 hello"


def test_listed_words_keep_their_script() -> None:
    table = load_table()
    assert simplify("請畢昇說畢昇", table, ["畢昇", ""]) == "请畢昇说畢昇"


def test_table_only_maps_to_characters_it_does_not_map_again() -> None:
    table = load_table()
    assert not set(table) & set(table.values())


def test_bad_table(tmp_path: Path) -> None:
    (tmp_path / "t").write_text("# note\n臺台\n臺\n", encoding="utf-8")
    with pytest.raises(ValueError, match="not a character pair"):
        load_table(tmp_path / "t")


def test_cli(tmp_path: Path) -> None:
    res, lists, out = (tmp_path / n for n in ("r", "l", "o"))
    rows = [{"uttid": "a", "text": "臺灣"}, {"uttid": "b", "text": "你好"}]
    res.write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
    stage.main(["--results", str(res), "--out", str(out)])
    got = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    assert got[0]["text"] == "台湾" and got[0]["before_simplify"] == "臺灣"
    assert got[1] == rows[1]
    lists.write_text(json.dumps({"uttid": "a", "hotwords": []}), encoding="utf-8")
    with pytest.raises(KeyError, match="lack a hotword list"):
        stage.main(["--results", str(res), "--lists", str(lists), "--out", str(out)])
