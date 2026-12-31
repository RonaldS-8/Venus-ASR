"""Swap in a three-character listed name written with other characters.

``snap`` wants clean word boundaries, which blocks many full names (梁小静 for
粱小静: 小静 is a dictionary word). Three syllables that all match, tones
included, are rarely anything but the name, so here boundaries and dictionary
words inside the span do not matter. Never over a hotword or a span that is
itself a dictionary word, and only when a single listed name fits.

Reads results and hotword lists, writes results.
"""

import argparse
import json
import sys
from collections.abc import Iterable
from pathlib import Path

from post_common.han_text import jieba_lexicon, word_key
from post_common.long_names import FULL_NAME, han_words, replace_long_names
from post_common.name_per import to_syllables
from post_common.runio import read_hotword_lists, read_results


def full_name_snap(
    text: str, hotwords: Iterable[str], lexicon: set[str]
) -> tuple[str, list[tuple[str, str]]]:
    """``text`` with same-sound full names replaced, and the edits made."""
    words = han_words(hotwords)
    names = {w: word_key(w, "exact") for w in words if len(w) == FULL_NAME}

    def choose(run: str, i: int, n: int) -> list[str]:
        if n != FULL_NAME:
            return []
        sound = tuple(to_syllables(list(run), is_name=False)[i : i + n])
        return [w for w, key in names.items() if key == sound]

    return replace_long_names(text, words, lexicon, choose)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--results", type=Path, required=True)
    p.add_argument("--lists", type=Path, required=True, help="hotword lists")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args(argv)
    results = read_results(args.results)
    lists = read_hotword_lists(args.lists)
    missing = sorted(set(results) - set(lists))
    if missing:
        raise KeyError(f"{len(missing)} uttids lack a hotword list, e.g. {missing[0]}")
    lexicon = jieba_lexicon()
    changed = 0
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as f:
        for uttid, row in results.items():
            text, edits = full_name_snap(row["text"], lists[uttid], lexicon)
            if edits:
                changed += 1
                row = {**row, "text": text, "full_name_snap": edits}
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(json.dumps({"utterances": len(results), "changed": changed}))


if __name__ == "__main__":
    main(sys.argv[1:])
