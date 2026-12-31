"""Point at the places where the two recognisers wrote different things.

With a long word list the main recogniser often settles on the wrong one of
two words that sound alike (computer, captain) while the other one has it
right; the same goes for ordinary words. This stage only lists the places: the
alternative (``undone``) is the sentence with the other recogniser's wording
there. ``dispute_pick`` (from the sentence) or ``hear_pick`` (from the audio)
decides; for the latter ``other`` is the other recogniser's sentence and
``other_swapped`` the same with the main wording there.

Not offered, because nobody can tell from the sentence:

* interjections and particles (嗯/呃, 吗/嘛) and 他/她/它;
* places where the main text has a listed Chinese word: those were settled by
  ``agreement`` already;
* the same words split differently (smart phone, smartphone).

Input: a result file, the other recogniser's and the short lists. Output: the
results with ``disputed``.
"""

import argparse
import json
import sys
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

from post_common.name_edits import occurrences, opcodes
from post_common.runio import read_hotword_lists, read_results
from post_common.text_norm import tokenize
from post_common.write_back import write_back

PARTICLES = frozenset("嗯呃额啊哦噢呢吧嘛吗呀诶哎唉的得地了他她它")


def _listed(
    tokens: Sequence[str], words: Sequence[str], start: int, end: int
) -> list[str]:
    """Listed words of ``tokens`` that touch ``tokens[start:end]``."""
    return [w for s, e, w in occurrences(tokens, words) if s < end and start < e]


def differences(text: str, other: str, hotwords: Iterable[str]) -> list[dict[str, Any]]:
    """Pieces worth a question, in text order."""
    words, a, b = list(hotwords), tokenize(text), tokenize(other)
    out = []
    for tag, i1, i2, j1, j2 in opcodes(a, b):
        ours, theirs = "".join(a[i1:i2]), "".join(b[j1:j2])
        if tag == "equal" or ours == theirs or set(ours + theirs) <= PARTICLES:
            continue
        mine = _listed(a, words, i1, i2)
        if any(not w.isascii() for w in mine):
            continue
        out.append(
            {
                "at": i1,
                "names": list(dict.fromkeys([*mine, *_listed(b, words, j1, j2)])),
                "ours": ours,
                "heard": theirs,
                "undone": write_back(text, [*a[:i1], *b[j1:j2], *a[i2:]], other),
                "other": other,
                "other_swapped": write_back(other, [*b[:j1], *a[i1:i2], *b[j2:]], text),
            }
        )
    return out


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--results", type=Path, required=True, help="main text")
    p.add_argument("--other", type=Path, required=True, help="second recogniser")
    p.add_argument("--lists", type=Path, required=True, help="short lists")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args(argv)
    results, other = read_results(a.results), read_results(a.other)
    lists = read_hotword_lists(a.lists)
    for name, table in (("other", other), ("lists", lists)):
        if missing := results.keys() - table.keys():
            raise ValueError(f"--{name} lacks {len(missing)} utterances")
    count = 0
    with a.out.open("w", encoding="utf-8", newline="\n") as f:
        for u, r in results.items():
            found = differences(r["text"], other[u]["text"], lists[u])
            count += len(found)
            f.write(json.dumps({**r, "disputed": found}, ensure_ascii=False) + "\n")
    print(json.dumps({"utterances": len(results), "places": count}))


if __name__ == "__main__":
    main(sys.argv[1:])
