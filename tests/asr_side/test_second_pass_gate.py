import json
from pathlib import Path

import pytest

from asr_side.second_pass_gate import main, writes_listed_word


def test_only_a_new_listed_word_counts() -> None:
    assert writes_listed_word("请马琳来", "请马林来", ["马琳"])
    assert not writes_listed_word("请马琳来", "请马琳来", ["马琳"])
    assert not writes_listed_word("天宇江县奇观", "天宇将现奇观", ["马琳"])
    assert not writes_listed_word("请马琳来了", "请马林来", [])


def _write(path: Path, rows: list[dict]) -> str:
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return str(path)


def test_draft_is_used_unless_the_second_pass_wrote_a_name(tmp_path: Path) -> None:
    rows = [("a", "请马琳来"), ("b", "天宇江县奇观")]
    res = _write(tmp_path / "r", [{"uttid": u, "text": t} for u, t in rows])
    drafts = [("a", "请马林来"), ("b", "天宇将现奇观")]
    base = _write(tmp_path / "b", [{"uttid": u, "text": t} for u, t in drafts])
    lists = _write(tmp_path / "l", [{"uttid": u, "hotwords": ["马琳"]} for u in "ab"])
    out = tmp_path / "o"
    args = ["--results", res, "--lists", lists, "--out", str(out), "--base"]
    main([*args, base])
    got = [json.loads(x) for x in out.read_text(encoding="utf-8").splitlines()]
    assert [r["text"] for r in got] == ["请马琳来", "天宇将现奇观"]
    assert [r["pass_used"] for r in got] == ["second", "draft"]
    short = _write(tmp_path / "s", [{"uttid": "a", "text": "请马林来"}])
    with pytest.raises(KeyError, match="lack a draft"):
        main([*args, short])
