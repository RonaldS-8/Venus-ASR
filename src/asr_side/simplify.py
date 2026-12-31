"""Write traditional characters as simplified ones (臺灣 -> 台湾).

The ASR sometimes answers a Mandarin clip in traditional script. The table
``t2s.txt`` holds one pair per line and only characters that simplified text
does not use, so 著 and 乾 stay. Words of the user's list are kept as the user
wrote them.

Reads results (and optionally hotword lists), writes results.
"""

import argparse
import json
import sys
from collections.abc import Iterable, Mapping
from pathlib import Path

from post_common.runio import read_hotword_lists, read_results

TABLE = Path(__file__).with_name("t2s.txt")


def load_table(path: Path = TABLE) -> dict[str, str]:
    lines = path.read_text(encoding="utf-8").splitlines()
    pairs = [line for line in lines if line and not line.startswith("#")]
    bad = [line for line in pairs if len(line) != 2]
    if bad:
        raise ValueError(f"{path}: not a character pair: {bad[0]!r}")
    return {p[0]: p[1] for p in pairs}


def simplify(text: str, table: Mapping[str, str], keep: Iterable[str] = ()) -> str:
    """``text`` in simplified script, except where it writes a word of ``keep``."""
    if not any(c in table for c in text):
        return text
    kept: set[int] = set()
    for word in keep:
        at = text.find(word) if word else -1
        while at >= 0:
            kept.update(range(at, at + len(word)))
            at = text.find(word, at + 1)
    return "".join(c if i in kept else table.get(c, c) for i, c in enumerate(text))


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--results", type=Path, required=True)
    p.add_argument("--lists", type=Path, help="hotword lists, kept as written")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args(argv)
    results = read_results(args.results)
    lists = read_hotword_lists(args.lists) if args.lists else {}
    missing = sorted(set(results) - set(lists)) if args.lists else []
    if missing:
        raise KeyError(f"{len(missing)} uttids lack a hotword list, e.g. {missing[0]}")
    table = load_table()
    changed = 0
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as f:
        for uttid, row in results.items():
            text = simplify(row["text"], table, lists.get(uttid, ()))
            if text != row["text"]:
                changed += 1
                row = {**row, "text": text, "before_simplify": row["text"]}
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(json.dumps({"utterances": len(results), "changed": changed}))


if __name__ == "__main__":
    main(sys.argv[1:])
