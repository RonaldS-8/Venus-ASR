import json
from pathlib import Path

import pytest

from post_common.runio import (
    Hotwords,
    Result,
    ResultWriter,
    Stopwatch,
    StreamClock,
    read_hotword_lists,
    read_hotwords,
    read_manifest,
    read_results,
    runner_args,
)


def _manifest(tmp_path: Path, n: int) -> Path:
    p = tmp_path / "m.jsonl"
    lines = [
        json.dumps({"uttid": f"U{i}", "wav": f"{i}.wav", "text": "好", "duration": 1})
        for i in range(n)
    ]
    p.write_text("\n".join(lines) + "\n\n", encoding="utf-8")
    return p


def test_read_manifest_and_limit(tmp_path: Path) -> None:
    items = read_manifest(_manifest(tmp_path, 3), limit=2)
    assert [i.uttid for i in items] == ["U0", "U1"]
    assert items[0].duration == 1.0


def test_read_manifest_empty(tmp_path: Path) -> None:
    p = tmp_path / "e.jsonl"
    p.write_text("", encoding="utf-8")
    with pytest.raises(ValueError):
        read_manifest(p)


def test_read_hotwords(tmp_path: Path) -> None:
    assert read_hotwords(None) == []
    p = tmp_path / "h.txt"
    p.write_text("王颖春\n\n 邓郁松 \n", encoding="utf-8")
    assert read_hotwords(p) == ["王颖春", "邓郁松"]
    p.write_text("\n", encoding="utf-8")
    with pytest.raises(ValueError):
        read_hotwords(p)


def _lists(tmp_path: Path, records: list[dict]) -> Path:
    p = tmp_path / "lists.jsonl"
    lines = [json.dumps(r, ensure_ascii=False) for r in records]
    p.write_text("\n".join(lines) + "\n\n", encoding="utf-8")
    return p


def test_read_hotword_lists(tmp_path: Path) -> None:
    p = _lists(tmp_path, [{"uttid": "U0", "hotwords": ["王颖春", " "]}])
    assert read_hotword_lists(p) == {"U0": ["王颖春"]}
    dup = [{"uttid": "U0", "hotwords": ["a"]}, {"uttid": "U0", "hotwords": ["b"]}]
    with pytest.raises(ValueError, match="duplicate"):
        read_hotword_lists(_lists(tmp_path, dup))
    assert read_hotword_lists(_lists(tmp_path, [{"uttid": "U0", "hotwords": []}])) == {
        "U0": []
    }
    with pytest.raises(ValueError, match="is empty"):
        read_hotword_lists(_lists(tmp_path, []))


def test_hotwords_conditions(tmp_path: Path) -> None:
    items = read_manifest(_manifest(tmp_path, 2))
    none = Hotwords()
    assert not none.active and none.for_utt("U0") == []
    none.check(items)
    g = tmp_path / "h.txt"
    g.write_text("王颖春\n", encoding="utf-8")
    assert Hotwords(g).active and Hotwords(g).for_utt("U1") == ["王颖春"]
    lists = _lists(
        tmp_path,
        [{"uttid": "U0", "hotwords": ["甲"]}, {"uttid": "U1", "hotwords": ["乙"]}],
    )
    per = Hotwords(lists=lists)
    per.check(items)
    assert per.active and per.for_utt("U1") == ["乙"]
    with pytest.raises(KeyError):
        per.for_utt("U9")
    with pytest.raises(ValueError, match="exclusive"):
        Hotwords(g, lists)


def test_hotwords_check_reports_missing(tmp_path: Path) -> None:
    items = read_manifest(_manifest(tmp_path, 2))
    per = Hotwords(lists=_lists(tmp_path, [{"uttid": "U0", "hotwords": ["甲"]}]))
    with pytest.raises(KeyError, match="1 uttids"):
        per.check(items)


def test_writer_resumes_and_rejects_duplicates(tmp_path: Path) -> None:
    out = tmp_path / "r" / "out.jsonl"
    items = read_manifest(_manifest(tmp_path, 2))
    w = ResultWriter(out)
    w.write(Result("U0", "好", 0.1, 1.0, {"nbest": ["好"]}))
    w2 = ResultWriter(out)
    assert [i.uttid for i in w2.pending(items)] == ["U1"]
    assert read_results(out)["U0"]["nbest"] == ["好"]
    with out.open("a", encoding="utf-8") as f:
        f.write(Result("U0", "坏", 0.1, 1.0).to_json() + "\n")
    with pytest.raises(ValueError, match="duplicate"):
        read_results(out)


def test_runner_args_defaults() -> None:
    args = runner_args("x").parse_args(["--manifest", "m", "--out", "o"])
    assert args.hotwords is None
    assert args.hotword_lists is None
    assert args.threads == 8


def test_stopwatch_and_stream_clock() -> None:
    with Stopwatch() as sw:
        pass
    assert sw.elapsed >= 0
    clock = StreamClock()
    assert clock.process(0.6, 0.1) == pytest.approx(0.7)
    assert clock.process(0.65, 0.1) == pytest.approx(0.8)
    assert clock.process(1.2, 0.05) == pytest.approx(1.25)
