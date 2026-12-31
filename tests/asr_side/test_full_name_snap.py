import json
from pathlib import Path

import pytest

import asr_side.full_name_snap as stage
from asr_side.full_name_snap import full_name_snap

LEX = {"小静", "一百年"}


def run(text: str, words: list[str]) -> str:
    return full_name_snap(text, words, LEX)[0]


def test_same_sound_full_name_is_swapped_in() -> None:
    assert run("看梁小静说", ["粱小静"]) == "看粱小静说"  # 小静 is a word
    assert run("找 tony 和梁小静", ["粱小静"]).endswith("粱小静")


def test_when_nothing_is_changed() -> None:
    assert run("王中山", ["王忠善"]) == "王中山"  # other tones
    assert run("一百年", ["易百年"]) == "一百年"  # a dictionary word
    assert run("一人", ["伊人"]) == "一人"  # two characters
    assert run("马塞洛特", ["马塞落特"]) == "马塞洛特"  # four characters
    assert run("梁小静", ["粱小静", "粱晓静"]) == "梁小静"  # two names fit
    assert run("梁小静", ["梁小静", "粱小静"]) == "梁小静"  # already listed


def test_cli(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(stage, "jieba_lexicon", lambda: LEX)
    res, lists, out = (tmp_path / n for n in ("r", "l", "o"))
    row = {"uttid": "a", "text": "梁小静"}
    res.write_text(json.dumps(row), encoding="utf-8")
    lists.write_text(json.dumps({"uttid": "a", "hotwords": ["粱小静"]}), "utf-8")
    args = ["--results", str(res), "--lists", str(lists), "--out", str(out)]
    stage.main(args)
    got = json.loads(out.read_text(encoding="utf-8"))
    assert got == {**row, "text": "粱小静", "full_name_snap": [["梁小静", "粱小静"]]}
    lists.write_text(json.dumps({"uttid": "b", "hotwords": []}), "utf-8")
    with pytest.raises(KeyError, match="lack a hotword list"):
        stage.main(args)
