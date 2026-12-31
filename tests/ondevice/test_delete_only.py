import json
from pathlib import Path

import pytest

from ondevice.delete_only import grammar, in_clean_text, left_out, main, places


def test_grammar_only_offers_the_words_of_the_sentence() -> None:
    assert grammar('去KFC"吧') == 'root ::= "去"? "KFC"? "\\""? "吧"?'
    with pytest.raises(ValueError, match="empty"):
        grammar("")


@pytest.mark.parametrize(
    ("before", "after", "spans"),
    [
        ("今天吃肯德基哦不麦当劳", "今天吃麦当劳", [(3, 8)]),
        ("嗯我明天呃到", "我明天到", [(0, 1), (4, 5)]),
        ("我我去", "我去", [(0, 1)]),
        ("去北京不对去南京", "去南京", [(0, 5)]),
        ("不动", "不动", []),
    ],
)
def test_left_out(before: str, after: str, spans: list) -> None:
    assert left_out(list(before), list(after)) == spans


def test_anything_but_leaving_out_raises() -> None:
    for wrong in ("今天喝茶", "吃今天", "今天吃了"):
        with pytest.raises(ValueError, match="not made by"):
            left_out(list("今天吃"), list(wrong))


def test_places_carry_the_sentence_without_each_piece() -> None:
    got = places("嗯今天吃肯德基，哦不，麦当劳。", "今天吃麦当劳。")
    assert [p["heard"] for p in got] == ["嗯", "肯德基哦不"]
    assert got[0]["undone"].startswith("今天吃肯德基")
    assert got[1]["undone"].replace("，", "") == "嗯今天吃麦当劳。"


def test_a_piece_with_a_word_of_taking_back_is_a_repair() -> None:
    got = places("那个去东门哦不西门", "去西门")
    assert [(p["heard"], p["kind"]) for p in got] == [
        ("那个", "clutter"),
        ("东门哦不", "repair"),
    ]


def test_in_clean_text_the_other_pieces_are_gone_from_both() -> None:
    text = "嗯我去东门不对西门西门见"
    found = places(text, "我去西门见")
    assert [d["heard"] for d in found] == ["嗯", "东门不对西门"]
    assert in_clean_text(text, found) == [
        ["嗯我去西门见", "我去西门见"],
        ["我去东门不对西门西门见", "我去西门见"],
    ]


def test_leaving_out_everything_is_no_place() -> None:
    assert places("嗯", "") == []


def test_command_line(tmp_path: Path) -> None:
    def write(name: str, text: str) -> str:
        (tmp_path / name).write_text(text, encoding="utf-8")
        return str(tmp_path / name)

    row = {"uttid": "u", "text": "去东门不对西门", "decode_s": 0.1, "audio_s": 1.0}
    results = write("r", json.dumps(row, ensure_ascii=False))
    out = tmp_path / "out"
    argv = ["--results", results, "--out", str(out)]
    main(["jobs", *argv, "--prompt", write("p", "整理：{text}")])
    job = json.loads(out.read_text(encoding="utf-8"))
    assert job["prompt"] == "整理：去东门不对西门"
    assert job["grammar"].startswith("root ::= ")
    answer = json.dumps({"uttid": "u", "answer": "去西门"}, ensure_ascii=False)
    main(["places", *argv, "--answers", write("a", answer)])
    place = json.loads(out.read_text(encoding="utf-8"))["disputed"][0]
    assert (place["heard"], place["undone"]) == ("东门不对", "去西门")
    argv += ["--answers", str(tmp_path / "a")]
    for only, n in (("repair", 1), ("clutter", 0)):
        main(["places", *argv, "--only", only])
        kept = json.loads(out.read_text(encoding="utf-8"))["disputed"]
        assert len(kept) == n
    main(["places", *argv, "--in-clean-text"])
    place = json.loads(out.read_text(encoding="utf-8"))["disputed"][0]
    assert place["asked"] == ["去东门不对西门", "去西门"]
