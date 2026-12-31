import json
from pathlib import Path

import pytest

from ondevice.punctuate import main, punctuate
from post_common.text_norm import tokenize


@pytest.mark.parametrize(
    ("text", "other", "expected"),
    [
        ("你好请坐", "你好，请坐。", "你好，请坐。"),
        ("找袁洵问一下", "找袁绪，问一下。", "找袁洵问一下。"),  # word before differs
        ("那个 project很好", "那个project，很好！", "那个 project，很好！"),
        ("好的 thank you", "好的。Thank you.", "好的。thank you"),
        ("你好", "", "你好"),
        ("", "你好。", ""),
    ],
)
def test_punctuate(text: str, other: str, expected: str) -> None:
    got = punctuate(text, other)
    assert got == expected
    assert tokenize(got) == tokenize(text)


def test_marks_are_not_doubled() -> None:
    with pytest.raises(ValueError, match="already"):
        punctuate("你好。", "你好。")


def test_main(tmp_path: Path) -> None:
    r, o, out = tmp_path / "r", tmp_path / "o", tmp_path / "out"
    r.write_text('{"uttid": "a", "text": "你好请坐"}\n', "utf-8")
    o.write_text('{"uttid": "a", "text": "你好，请坐。"}\n', "utf-8")
    main(["--results", str(r), "--other", str(o), "--out", str(out)])
    assert json.loads(out.read_text("utf-8"))["text"] == "你好，请坐。"
