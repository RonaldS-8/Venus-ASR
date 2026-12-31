from post_common.name_edits import name_edits, occurrences, sounds_same, undo_blocks
from post_common.text_norm import tokenize


def _edits(base: str, hyp: str, words: list[str]) -> list[tuple[str, str]]:
    return [(e.heard, e.name) for e in name_edits(tokenize(base), tokenize(hyp), words)]


def test_edit_covers_whole_name_when_one_character_changed() -> None:
    assert _edits("由潘振东出战", "由樊振东出战", ["樊振东"]) == [("潘振东", "樊振东")]


def test_name_already_in_first_pass_is_no_edit() -> None:
    assert _edits("樊振东赢了", "樊振东赢啦", ["樊振东"]) == []


def test_edit_with_other_length_and_english() -> None:
    assert _edits("和诗佳说", "和张思佳说", ["张思佳"]) == [("诗佳", "张思佳")]
    assert _edits("问 title 吗", "问 tutor 吗", ["tutor"]) == [("title", "tutor")]


def test_inserted_name_has_nothing_heard() -> None:
    assert _edits("今天来了", "今天张琳来了", ["张琳"]) == [("", "张琳")]


def test_longest_name_wins() -> None:
    assert occurrences(tokenize("张林峰到"), ["张林", "张林峰"]) == [(0, 3, "张林峰")]


def test_sounds_same_needs_equal_tones_and_han() -> None:
    assert sounds_same("张林", "张琳")
    assert not sounds_same("王嫣", "王妍")
    assert not sounds_same("诗佳", "张思佳")
    assert not sounds_same("", "")
    assert not sounds_same("Tom", "Tom")


def test_undo_blocks() -> None:
    def ranges(base: str, hyp: str, words: list[str]) -> list[tuple[int, ...]]:
        b, h = tokenize(base), tokenize(hyp)
        blocks = undo_blocks(b, h, name_edits(b, h, words))
        return [(x.start, x.end, x.base_start, x.base_end) for x in blocks]

    # equal lengths: each name on its own
    assert ranges("甲乙丙丁", "张三李四", ["张三", "李四"]) == [
        (0, 2, 0, 2),
        (2, 4, 2, 4),
    ]
    # unequal lengths: one block, also around a single name
    assert ranges("请甲乙丙来", "请张三李四来", ["张三", "李四"]) == [(1, 5, 1, 4)]
    assert ranges("请甲乙丙来", "请张三先生来", ["张三"]) == [(1, 5, 1, 4)]
    # a pure insertion takes nothing else with it
    assert ranges("今天见了", "今天见了林琳吧", ["林琳"]) == [(4, 6, 4, 4)]
