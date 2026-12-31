import json
from pathlib import Path

import pytest

from ondevice.drop_sounds import drop_sounds, main
from post_common.han_text import jieba_segmenter

SEG = jieba_segmenter()


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("嗯，但是收获很大。", "但是收获很大。"),
        ("我觉得呃可以", "我觉得可以"),
        ("这个金额不对", "这个金额不对"),
        ("嗯", "嗯"),
        ("嗯嗯", "嗯嗯"),
        ("嗯 ok", "ok"),
        ("找额尔敦谈", "找额尔敦谈"),
        ("没有口头语", "没有口头语"),
    ],
)
def test_drop_sounds(text: str, expected: str) -> None:
    got, gone = drop_sounds(text, ["额尔敦"], SEG)
    assert got == expected and (gone > 0) == (got != text)


def test_main(tmp_path: Path) -> None:
    r, lists, out = tmp_path / "r", tmp_path / "l", tmp_path / "o"
    r.write_text('{"uttid": "a", "text": "嗯好的"}\n', "utf-8")
    lists.write_text('{"uttid": "a", "hotwords": []}\n', "utf-8")
    main(["--results", str(r), "--lists", str(lists), "--out", str(out)])
    assert json.loads(out.read_text("utf-8")) == {
        "uttid": "a",
        "text": "好的",
        "dropped": 1,
    }
