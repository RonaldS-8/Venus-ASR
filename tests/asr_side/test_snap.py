import json
from pathlib import Path

import pytest

import asr_side.snap as snap
from asr_side.snap import (
    HotwordIndex,
    snap_homophones,
    suppress_near_forms,
    word_key,
)
from post_common.han_text import detokenize
from post_common.text_norm import tokenize

LEX = {"李家", "延续", "中新社", "网友"}


def run(text: str, words: list[str], mode: str = "exact") -> tuple[str, list]:
    toks, edits = snap_homophones(tokenize(text), HotwordIndex(words, mode, {}), LEX)
    return detokenize(toks), edits


def test_snap_exact_homophone_to_single_hotword() -> None:
    out, edits = run("记者许玮宁报道", ["许玮甯", "张三"])
    assert out == "记者许玮甯报道" and edits == [("许玮宁", "许玮甯")]


def test_snap_guards() -> None:
    # Lexicon word is protected: 李家 is not turned into the hotword 李佳.
    assert run("网友李家每人", ["李佳"])[1] == []
    # Span inside a longer lexicon word: 中新 of 中新社 is not 钟欣.
    assert run("中新社报道", ["钟欣"])[1] == []
    # Both are hotwords: nothing to decide acoustically.
    assert run("范跃鸿说", ["范跃红", "范跃鸿"])[1] == []
    assert run("范跃宏说", ["范跃红", "范跃鸿"])[1] == []
    # Different tone: only the tone mode snaps.
    assert run("找吴迪", ["邬迪"])[1] == []
    assert run("找吴迪", ["邬迪"], mode="tone")[0] == "找邬迪"


def test_snap_ignores_english_and_short_words() -> None:
    out, edits = run("和 tony 一起", ["托尼", "汤"])
    assert edits == [] and out == "和 tony一起"
    with pytest.raises(ValueError, match="unknown mode"):
        word_key("张三", "x")


def test_suppress_near_forms() -> None:
    vocab = {"electric", "smart", "phone", "python", "projects"}
    base = tokenize("学 electric engineering")
    hot = tokenize("学 electronic engineering")
    out, edits = suppress_near_forms(base, hot, {"electronic"}, vocab)
    assert detokenize(out) == "学 electric engineering"
    assert edits == [("electric", "electronic")]
    out, edits = suppress_near_forms(
        tokenize("买 smart phone 了"),
        tokenize("买 smartphones 了"),
        {"smartphones"},
        vocab,
    )
    assert detokenize(out) == "买 smart phone了" and edits == [
        ("smartphone", "smartphones")
    ]
    # Not a real word in the base pass, or not listed: keep the hot output.
    out, _ = suppress_near_forms(
        tokenize("学 pyth"), tokenize("学 python"), {"python"}, vocab
    )
    assert detokenize(out) == "学 python"
    out, _ = suppress_near_forms(
        tokenize("学 electric"), tokenize("学 electronic"), set(), vocab
    )
    assert detokenize(out) == "学 electronic"


def _write(path: Path, rows: list[dict]) -> Path:
    path.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), "utf-8"
    )
    return path


def test_main(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(snap, "jieba_lexicon", lambda: LEX)
    monkeypatch.setattr(snap, "load_cmudict", lambda: {"electric"})
    row = {"decode_s": 0.1, "audio_s": 1.0}
    res = _write(tmp_path / "r.jsonl", [
        {"uttid": "U1", "text": "记者许玮宁说 electronic", **row},
        {"uttid": "U2", "text": "你好", **row},
    ])  # fmt: skip
    base = _write(tmp_path / "b.jsonl", [
        {"uttid": "U1", "text": "记者许玮宁说 electric", **row},
        {"uttid": "U2", "text": "你好", **row},
    ])  # fmt: skip
    lists = _write(tmp_path / "l.jsonl", [
        {"uttid": "U1", "hotwords": ["许玮甯", "electronic"]},
        {"uttid": "U2", "hotwords": []},
    ])  # fmt: skip
    out = tmp_path / "o.jsonl"
    snap.main(["--results", str(res), "--lists", str(lists), "--snap",
               "exact", "--base", str(base), "--injected", str(lists),
               "--out", str(out)])  # fmt: skip
    rows = [json.loads(x) for x in out.read_text(encoding="utf-8").splitlines()]
    assert rows[0]["text"] == "记者许玮甯说 electric"
    assert rows[0]["fix_edits"]["snap"] == [["许玮宁", "许玮甯"]]
    assert rows[1]["text"] == "你好" and "fix_edits" not in rows[1]
    with pytest.raises(SystemExit):
        snap.main(["--results", str(res), "--out", str(out)])
    l2 = _write(tmp_path / "l2.jsonl", [{"uttid": "U1", "hotwords": []}])
    with pytest.raises(ValueError, match="no hotword list"):
        snap.main(["--results", str(res), "--lists", str(l2), "--snap",
                   "exact", "--out", str(out)])  # fmt: skip


def test_related() -> None:
    from asr_side.snap import _related

    assert _related("electric", "electronic") and _related("apply", "applied")
    assert _related("smart", "smartphones") and _related("project", "projects")
    assert not _related("tutor", "title") and not _related("company", "completely")
    assert not _related("same", "same")


def test_snap_word_bounds() -> None:
    def seg(text: str) -> list[str]:
        return {"还田和收集": ["还田", "和", "收集"]}.get(text, list(text))

    index = HotwordIndex(["田禾"], "exact", {})
    toks, edits = snap_homophones(tokenize("还田和收集"), index, set())
    assert edits == [("田和", "田禾")]
    toks, edits = snap_homophones(tokenize("还田和收集"), index, set(), seg)
    assert edits == []
