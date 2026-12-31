import json
from pathlib import Path

import pytest

from ondevice.dispute_pick import apply, main, question, undo_score

TEXT = "韩曦和刘宠来了"
RESULT = {
    "uttid": "u",
    "text": TEXT,
    "disputed": [
        {"at": 0, "names": ["韩曦"], "heard": "汉芯片", "undone": "汉芯片和刘宠来了"},
        {"at": 1, "names": ["刘宠"], "heard": "刘处", "undone": "韩曦和刘处来了"},
    ],
}


def _answers(i: int, undo: float) -> dict[str, dict]:
    """Both orders say ``undo`` beats keeping by this much."""
    return {
        f"u#{i}#keep-first": {"letter_logprobs": {"A": 0.0, "B": undo}},
        f"u#{i}#undo-first": {"letter_logprobs": {"A": undo, "B": 0.0}},
    }


def test_question_asks_both_orders_and_names_the_word() -> None:
    q = question("[{hotwords}]\n{candidates}", "u", 0, "甲", "乙", "韩曦")
    assert [x["options"] for x in q] == [["甲", "乙"], ["乙", "甲"]]
    assert q[0]["prompt"] == "[韩曦]\nA. 甲\nB. 乙"
    assert len({x["uttid"] for x in q}) == 2


def test_position_bias_cancels() -> None:
    always_a = {
        "u#0#keep-first": {"letter_logprobs": {"A": 0.0, "B": -5.0}},
        "u#0#undo-first": {"letter_logprobs": {"A": 0.0, "B": -5.0}},
    }
    assert undo_score(always_a, "u#0") == 0.0
    one = {**RESULT, "disputed": RESULT["disputed"][:1]}
    assert apply(one, always_a, 0.0)["text"] == TEXT  # a draw keeps the text


@pytest.mark.parametrize(
    ("first", "second", "expected"),
    [
        (-3.0, -3.0, TEXT),
        (3.0, -3.0, "汉芯片和刘宠来了"),
        (-3.0, 3.0, "韩曦和刘处来了"),
        (3.0, 3.0, "汉芯片和刘处来了"),  # the first undo moves the second
    ],
)
def test_apply(first: float, second: float, expected: str) -> None:
    out = apply(RESULT, {**_answers(0, first), **_answers(1, second)}, 0.0)
    assert out["text"] == expected and "disputed" not in out
    assert len(out["taken_back"]) == (first > 0) + (second > 0)


def test_margin_and_missing_answers() -> None:
    answers = {**_answers(0, 1.0), **_answers(1, 1.0)}
    assert apply(RESULT, answers, 2.0)["text"] == TEXT
    with pytest.raises(KeyError):
        apply(RESULT, _answers(0, 1.0), 0.0)


def test_main_round_trip(tmp_path: Path) -> None:
    res, prompt = tmp_path / "r", tmp_path / "p"
    res.write_text(json.dumps(RESULT, ensure_ascii=False) + "\n", "utf-8")
    prompt.write_text("{hotwords}{candidates}", "utf-8")
    jobs, ans, out = tmp_path / "j", tmp_path / "a", tmp_path / "o"
    main(["jobs", "--results", str(res), "--prompt", str(prompt), "--out", str(jobs)])
    ids = [json.loads(x)["uttid"] for x in jobs.read_text("utf-8").splitlines()]
    a = {**_answers(0, 2.0), **_answers(1, -2.0)}
    assert set(ids) == set(a)
    ans.write_text("".join(json.dumps({"uttid": k, **a[k]}) + "\n" for k in ids))
    main(["apply", "--results", str(res), "--answers", str(ans), "--out", str(out)])
    assert json.loads(out.read_text("utf-8"))["text"] == "汉芯片和刘宠来了"


def test_a_piece_can_bring_its_own_two_sentences(tmp_path: Path) -> None:
    piece = {"at": 0, "names": [], "heard": "嗯", "undone": "我我去"}
    row = {"uttid": "u", "text": "嗯我我去", "disputed": [piece]}
    results, prompt, out = (tmp_path / n for n in ("r", "p", "o"))
    prompt.write_text("{candidates}", encoding="utf-8")
    argv = ["jobs", "--results", str(results), "--prompt", str(prompt)]
    for extra, want in (({}, "嗯我我去"), ({"asked": ["嗯我去", "我去"]}, "嗯我去")):
        piece = {**piece, **extra}
        results.write_text(json.dumps({**row, "disputed": [piece]}), encoding="utf-8")
        main([*argv, "--out", str(out)])
        first = json.loads(out.read_text(encoding="utf-8").splitlines()[0])
        assert first["options"][0] == want
