import json
from pathlib import Path

import pytest

from asr_side.base_guard import guard, main


def test_restores_dropped_english_hotword() -> None:
    text, words = guard(
        "然后每个班会有一个 title", "然后每个班会有一个 tutor", ["tutor"]
    )
    assert text == "然后每个班会有一个 tutor"
    assert words == ["tutor"]


def test_restores_whole_replaced_block() -> None:
    text, words = guard(
        "就是 kax等啊之类的", "就是 car accident啊之类的", ["car", "accident"]
    )
    assert text == "就是 car accident啊之类的"
    assert words == ["car|accident"]


def test_keeps_hyp_when_hotword_survives() -> None:
    text, words = guard("我跟闫旭吃饭了", "我跟闫旭吃饭", ["闫旭"])
    assert (text, words) == ("我跟闫旭吃饭了", [])


def test_keeps_hyp_when_hotword_moves_inside_edit() -> None:
    text, words = guard("给闫旭老师打电话", "给闫旭打电话", ["闫旭"])
    assert words == []
    assert text == "给闫旭老师打电话"


def test_hotword_vs_hotword_first_pass_wins_by_default() -> None:
    text, words = guard("工程师邬雄表示", "工程师吴雄表示", ["吴雄", "邬雄"])
    assert (text, words) == ("工程师吴雄表示", ["吴雄"])


def test_hotword_vs_hotword_kept_on_request() -> None:
    text, words = guard("工程师邬雄表示", "工程师吴雄表示", ["吴雄", "邬雄"], True)
    assert (text, words) == ("工程师邬雄表示", [])


def test_hotword_elsewhere_in_hyp_does_not_block() -> None:
    text, words = guard("邬雄说 title", "邬雄说 tutor", ["邬雄", "tutor"], True)
    assert (text, words) == ("邬雄说 tutor", ["tutor"])


def test_no_hotword_in_base_changes_nothing() -> None:
    assert guard("我跟闫旭吃饭", "我跟延续吃饭", ["闫旭"]) == ("我跟闫旭吃饭", [])


def test_hotword_at_end_of_base() -> None:
    text, words = guard("shout的非常大 short", "的非常大 shout", ["shout"])
    assert text == "shout的非常大 shout"
    assert words == ["shout"]


def test_empty_hotwords_ignored() -> None:
    assert guard("abc", "abd", ["", "  "]) == ("abc", [])


def test_cli_counts_and_rejects_missing_base(tmp_path: Path) -> None:
    res = tmp_path / "r.jsonl"
    base = tmp_path / "b.jsonl"
    lists = tmp_path / "l.jsonl"
    out = tmp_path / "o.jsonl"
    rows = [{"uttid": "a", "text": "一个 title"}, {"uttid": "b", "text": "好"}]
    res.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    base.write_text(
        json.dumps({"uttid": "a", "text": "一个 tutor"})
        + "\n"
        + json.dumps({"uttid": "b", "text": "好"}),
        encoding="utf-8",
    )
    lists.write_text(json.dumps({"uttid": "a", "hotwords": ["tutor"]}), "utf-8")
    main(
        [
            "--results",
            str(res),
            "--base",
            str(base),
            "--lists",
            str(lists),
            "--out",
            str(out),
        ]
    )
    got = [json.loads(x) for x in out.read_text(encoding="utf-8").splitlines()]
    assert got[0]["text"] == "一个 tutor" and got[0]["guard_restored"] == ["tutor"]
    assert got[1]["text"] == "好"
    base.write_text(json.dumps({"uttid": "a", "text": "x"}), encoding="utf-8")
    with pytest.raises(KeyError):
        main(
            [
                "--results",
                str(res),
                "--base",
                str(base),
                "--lists",
                str(lists),
                "--out",
                str(out),
            ]
        )


def test_loop_falls_back_to_first_pass() -> None:
    from asr_side.base_guard import is_loop

    assert is_loop("沃尔达沃尔达沃尔达沃尔达")
    assert not is_loop("沃尔达沃尔达沃尔达")
    assert not is_loop("哈哈哈")
    assert guard("沃尔达" * 8, "我跟白云约了", ["白芸"]) == ("我跟白云约了", ["<loop>"])
    assert guard("哈" * 8, "哈" * 6, []) == ("哈" * 8, [])


def test_recited_hotword_list_falls_back_to_first_pass() -> None:
    words = ["一加", "世嘉", "中捷", "丰巢", "付豪", "何欣"]
    base = "一加和世嘉上线"
    assert guard("、".join(words[:5]), "我跟余磊约了", words) == (
        "我跟余磊约了",
        ["<list-echo>"],
    )
    assert guard("、".join(words), base, words)[1] != ["<list-echo>"]


def test_speaker_who_lists_many_names_is_not_a_recital() -> None:
    names = ["杨丽音", "周晓涵", "周孝安", "林昀希", "邱昊奇"]
    base = "由蔡振南、杨丽英、周小涵、周小安、林君熙、邱皓麒、许腾介领衔主演"
    hyp = "由蔡振南、杨丽音、周晓涵、周孝安、林昀希、邱昊奇、许腾介领衔主演"
    assert guard(hyp, base, names) == (hyp, [])


def test_short_name_inside_a_misheard_longer_one_is_not_restored() -> None:
    hot = ["陈建", "陈健佳"]
    assert guard("陈健佳来了", "陈建佳来了", hot) == ("陈健佳来了", [])
    assert guard("陈健来了", "陈建来了", ["陈建", "陈健"])[1] == ["陈建"]


def test_names_recited_after_the_real_words_are_a_recital() -> None:
    names = ["姜贞宇", "钟欣", "周鑫", "佟欣", "周峰", "姜文"]
    base = "北京十月二十六日电江真雨上周末"
    hyp = "北京十月二十六日电姜贞宇、钟欣、周鑫、佟欣、周峰、姜文。"
    assert guard(hyp, base, names) == (base, ["<list-echo>"])


def test_longer_name_of_another_length_does_not_replace_a_draft_name() -> None:
    assert guard("女儿赵华林打工", "女儿卓林打工", ["卓林", "赵华林"])[1] == ["卓林"]
