import random

import pytest

from post_common.text_norm import tokenize
from post_common.write_back import write_back


@pytest.mark.parametrize(
    ("text", "old", "new", "want"),
    [
        ("王中山说，约1.6公里。", "中", "忠", "王忠山说，约1.6公里。"),
        ("王中山：增长95.5%！", "中", "忠", "王忠山：增长95.5%！"),
        ("4:1，王中山胜。", "中", "忠", "4:1，王忠山胜。"),
        ("Use OK 键，王中山", "中", "忠", "Use OK 键，王忠山"),
    ],
)
def test_only_the_edit_changes(text: str, old: str, new: str, want: str) -> None:
    assert write_back(text, [new if t == old else t for t in tokenize(text)]) == want


def test_nothing_to_change_returns_the_text() -> None:
    assert write_back("“好”，100%。", ["好", "100"]) == "“好”，100%。"
    assert write_back("", []) == ""


def test_undone_part_is_spelled_as_in_the_draft() -> None:
    draft, text = "涨了1.6倍。", "涨了王中山。"
    assert write_back(text, tokenize(draft), draft) == draft


def test_words_and_numbers_never_fuse() -> None:
    assert write_back("学 python", ["学", "smart", "phone"]) == "学 smart phone"
    assert write_back("第3名", ["第", "3", "4", "名"]) == "第3 4名"
    assert write_back("a，b", ["a", "c", "b"]) == "a c，b"


def test_always_tokenizes_to_the_given_tokens() -> None:
    rng = random.Random(0)
    parts = ["王", "山", "说", "ok", "Go", "1.6", "95%", "，", "。", " ", "4:1"]
    for _ in range(3000):
        text, source = ("".join(rng.choices(parts, k=8)) for _ in range(2))
        a, b = tokenize(text), tokenize(source)
        cut, other = rng.randint(0, len(a)), rng.randint(0, len(b))
        want = a[:cut] + b[other:]
        assert tokenize(write_back(text, want, source)) == want
