"""Undo a swap that overwrites half of a full name (宋卫平 -> 宋飞平).

With 宋飞 on the list the biased pass may write it over the first two
characters of 宋卫平, a person the user has not listed. Where the draft has a
three-character person name and the later text replaces only its first two
characters by a listed name of another sound, the draft is put back. A name
of the same sound stays: there the third character may just be the next word
(祖名|为 -> 祖明为).

Reads results, the draft and the hotword lists, writes results.
"""

import argparse
import json
import sys
from collections.abc import Iterable
from pathlib import Path

from post_common.han_text import han_runs
from post_common.long_names import FULL_NAME, SURNAMES
from post_common.name_edits import name_edits, sounds_same
from post_common.runio import read_hotword_lists, read_results
from post_common.tagger import Tagger, person_tagger
from post_common.text_norm import tokenize
from post_common.write_back import write_back


def full_names(tokens: list[str], tagger: Tagger) -> dict[int, int]:
    """Start -> end of the three-character person names in ``tokens``."""
    out = {}
    for start, end in han_runs(tokens):
        run = "".join(tokens[start:end])
        for a, b in tagger(run):
            if b - a == FULL_NAME and run[a] in SURNAMES:
                out[start + a] = start + b
    return out


def undo_split_names(
    text: str, draft: str, hotwords: Iterable[str], tagger: Tagger
) -> tuple[str, list[tuple[str, str]]]:
    """``text`` without swaps that split a name, and those (name, listed)."""
    base, hyp = tokenize(draft), tokenize(text)
    edits = name_edits(base, hyp, hotwords)
    names = full_names(base, tagger) if edits else {}
    undone = []
    for e in sorted(edits, key=lambda e: -e.start):
        end = names.get(e.base_start)
        if end is None or e.base_end != end - 1 or len(e.name) != len(e.heard):
            continue
        if hyp[e.end : e.end + 1] != base[e.base_end : end]:
            continue
        if sounds_same("".join(e.heard), "".join(e.name)):
            continue
        hyp[e.start : e.end] = base[e.base_start : e.base_end]
        undone.append(("".join(base[e.base_start : end]), "".join(e.name)))
    return (write_back(text, hyp, draft), undone[::-1]) if undone else (text, [])


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--results", type=Path, required=True)
    p.add_argument("--base", type=Path, required=True, help="draft")
    p.add_argument("--lists", type=Path, required=True, help="hotword lists")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args(argv)
    results, base = read_results(args.results), read_results(args.base)
    lists = read_hotword_lists(args.lists)
    for name, rows in (("draft", base), ("hotword list", lists)):
        missing = sorted(set(results) - set(rows))
        if missing:
            raise KeyError(f"{len(missing)} uttids lack a {name}, e.g. {missing[0]}")
    tagger = person_tagger()
    changed = 0
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as f:
        for uttid, row in results.items():
            text, undone = undo_split_names(
                row["text"], base[uttid]["text"], lists[uttid], tagger
            )
            if undone:
                changed += 1
                row = {**row, "text": text, "split_undone": undone}
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(json.dumps({"utterances": len(results), "changed": changed}))


if __name__ == "__main__":
    main(sys.argv[1:])
