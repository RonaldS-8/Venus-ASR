import json
from pathlib import Path

import pytest

from ondevice.cross_offer import differences
from ondevice.hear_pick import apply, main, versions

TEXT, OTHER = "我在念captain的课", "我在念 computer 的课。"


def _result() -> dict:
    return {"uttid": "u", "text": TEXT, "disputed": differences(TEXT, OTHER, [])}


def _scores(field: str, pair: list[str], gain: float) -> dict:
    return {"u#3": {pair[0]: {field: -10.0}, pair[1]: {field: -10.0 + gain}}}


def _pairs() -> tuple[list[str], list[str]]:
    d = _result()["disputed"][0]
    return [TEXT, d["undone"]], [d["other_swapped"], d["other"]]


@pytest.mark.parametrize(
    ("ours", "theirs", "switched"), [(-2, 5, True), (-5, 2, False)]
)
def test_the_surer_recogniser_wins(ours: float, theirs: float, switched: bool) -> None:
    a, b = _pairs()
    out = apply(
        _result(), _scores("aed", a, ours), _scores("lm", b, theirs), 1.0, 0.0, True
    )
    assert ("computer" in out["text"]) is switched
    assert bool(out["switched"]) is switched
    assert "disputed" not in out


def test_only_chinese_against_chinese_is_settled_by_default() -> None:
    assert apply(_result(), {}, {}, 1.0, 0.0)["text"] == TEXT
    text, other = "他骑蓝马。", "他骑烂马。"
    d = differences(text, other, [])
    r = {"uttid": "u", "text": text, "disputed": d}
    key, v = f"u#{d[0]['at']}", versions(r, d[0])
    a = {key: {v["main"][0]: {"aed": -3.0}, v["main"][1]: {"aed": -4.0}}}
    b = {key: {v["other"][0]: {"lm": -9.0}, v["other"][1]: {"lm": -1.0}}}
    assert apply(r, a, b, 0.5, 2.0)["text"] == "他骑烂马。"
    assert apply(r, a, b, 0.5, 4.0)["text"] == text


def test_missing_scores_raise() -> None:
    a, _ = _pairs()
    with pytest.raises(KeyError):
        apply(_result(), _scores("aed", a, 1), {}, 1.0, 0.0, True)


def test_jobs_keep_each_writing_and_the_context(tmp_path: Path) -> None:
    files = {k: tmp_path / k for k in ("res", "lists", "m", "o")}
    files["res"].write_text(json.dumps(_result()), encoding="utf-8")
    lists = {"uttid": "u", "hotwords": ["computer", "captain"]}
    files["lists"].write_text(json.dumps(lists), encoding="utf-8")
    argv = f"jobs --all-places --results {files['res']} --audio-dir wavs --lists "
    argv += f"{files['lists']} --main-jobs {files['m']} --other-jobs {files['o']}"
    main(argv.split())
    ours = json.loads(files["m"].read_text(encoding="utf-8"))
    theirs = json.loads(files["o"].read_text(encoding="utf-8"))
    assert ours["wav"] == "wavs/u.wav"
    assert ours["candidates"][0] == TEXT and "context" not in ours
    assert theirs["candidates"][1] == OTHER
    assert theirs["context"] == "computer captain"
