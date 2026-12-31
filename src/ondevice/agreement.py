"""Mark hotwords that a second, independent recogniser did not write.

A listed word the main recogniser wrote only once it had seen the list is
either a fix or damage. If the other recogniser wrote the word too, it is
trusted; otherwise it is *disputed*. The text itself is never changed.
A word that now stands twice in the sentence is disputed even if both agree:
both recognisers tend to write a listed name over another one that resembles
it (江泽南是江泽民胞妹 -> 江泽民是江泽民胞妹).
Spellings that sound exactly alike need their own rule, because the audio
cannot tell them apart (``--homophones``): ``kept`` disputes a swap when the
other recogniser stayed with the first spelling; ``words`` (default) also does
when the first spelling is a dictionary word, because both recognisers can be
carried away by the same list; ``all`` disputes every such swap, ``none`` never.
By default only words written in Chinese characters are disputed: on English
words the judge downstream was wrong too often (devlog 2026-12-30);
``--english`` includes them.

Input: result files of the main text, its draft (decoded without hotwords)
and the other recogniser, plus the short lists. Output: the main results with
``disputed``: ``[{"at", "names", "heard", "undone"}]``, one entry per piece
that can be taken back on its own: ``at`` is its first token in the text and
``undone`` the full text without it.
Consumer: ``dispute_pick``.
"""

import argparse
import json
import sys
from collections import Counter
from collections.abc import Iterable, Sequence, Set
from pathlib import Path
from typing import Any

from post_common.codeswitch import is_han
from post_common.han_text import jieba_lexicon
from post_common.name_edits import (
    NameEdit,
    name_edits,
    occurrences,
    sounds_same,
    undo_blocks,
)
from post_common.runio import read_hotword_lists, read_results
from post_common.text_norm import tokenize
from post_common.write_back import write_back

HOMOPHONES = ("none", "kept", "words", "all")


def disputed(
    text: str,
    draft: str,
    other: str,
    hotwords: Iterable[str],
    english: bool = False,
    homophones: str = "words",
    lexicon: Set[str] = frozenset(),
) -> list[dict[str, Any]]:
    """Pieces of ``text`` with a new listed word that is open to doubt."""
    if homophones not in HOMOPHONES:
        raise ValueError(f"homophones must be one of {HOMOPHONES}")
    words = list(hotwords)
    base, hyp, second = tokenize(draft), tokenize(text), tokenize(other)
    seen = {w for _, _, w in occurrences(second, words)}
    written = Counter(w for _, _, w in occurrences(hyp, words))

    def doubtful(e: NameEdit) -> bool:
        if not english and not all(is_han(c) for t in tokenize(e.name) for c in t):
            return False
        if not sounds_same(e.name, e.heard):
            return e.name not in seen or written[e.name] > 1
        if homophones in ("none", "all"):
            return homophones == "all"
        if homophones == "words" and e.heard in lexicon:
            return True
        return e.name not in seen and bool(occurrences(second, [e.heard]))

    out: list[dict[str, Any]] = []
    for block in undo_blocks(base, hyp, name_edits(base, hyp, words)):
        if not any(doubtful(e) for e in block.edits):
            continue
        old: Sequence[str] = base[block.base_start : block.base_end]
        undone = [*hyp[: block.start], *old, *hyp[block.end :]]
        out.append(
            {
                "at": block.start,
                "names": [e.name for e in block.edits],
                "heard": "".join(old),
                "undone": write_back(text, undone, draft),
            }
        )
    return out


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--results", type=Path, required=True, help="main recogniser")
    p.add_argument("--base", type=Path, required=True, help="its draft")
    p.add_argument("--other", type=Path, required=True, help="second recogniser")
    p.add_argument("--lists", type=Path, required=True, help="short lists")
    p.add_argument("--english", action="store_true", help="dispute English words too")
    p.add_argument("--homophones", choices=HOMOPHONES, default="words")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args(argv)
    results, base = read_results(a.results), read_results(a.base)
    other, lists = read_results(a.other), read_hotword_lists(a.lists)
    for name, table in (("base", base), ("other", other), ("lists", lists)):
        if missing := results.keys() - table.keys():
            raise ValueError(f"--{name} lacks {len(missing)} utterances")
    lexicon = jieba_lexicon() if a.homophones == "words" else frozenset()
    pieces = 0
    with a.out.open("w", encoding="utf-8", newline="\n") as f:
        for u, r in results.items():
            d = disputed(
                r["text"],
                base[u]["text"],
                other[u]["text"],
                lists[u],
                a.english,
                a.homophones,
                lexicon,
            )
            pieces += len(d)
            f.write(json.dumps({**r, "disputed": d}, ensure_ascii=False) + "\n")
    print(json.dumps({"utterances": len(results), "disputed": pieces}))


if __name__ == "__main__":
    main(sys.argv[1:])
