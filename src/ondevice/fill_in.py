"""Take over a listed word that only the second recogniser heard.

The word is copied when the second recogniser wrote it in its *draft*, before
it saw any list, and the main text has no listed word at that place. A word it
wrote only after seeing the list is no independent evidence and is ignored.
By default only English words are copied: on Chinese ones this brought back
ordinary words written as names that sound the same and no recall (devlog
2026-12-30); ``--chinese`` includes them.

Input: result files of the main text, of the second recogniser (final and
draft) and the short lists. Output: the main results with the new ``text`` and
``filled``: ``[{"names", "replaced"}]``.
"""

import argparse
import json
import sys
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from post_common.codeswitch import is_han
from post_common.name_edits import name_edits, occurrences, undo_blocks
from post_common.runio import read_hotword_lists, read_results
from post_common.text_norm import tokenize
from post_common.write_back import write_back


def fill_in(
    text: str,
    other: str,
    other_draft: str,
    hotwords: Iterable[str],
    chinese: bool = False,
) -> tuple[str, list[dict[str, Any]]]:
    """``text`` with the words only ``other`` heard, and what was replaced."""
    words = list(hotwords)
    main, second = tokenize(text), tokenize(other)
    heard = {w for _, _, w in occurrences(tokenize(other_draft), words)}
    listed = occurrences(main, words)
    tokens, filled = list(main), []
    # right to left, so that earlier positions stay valid
    for b in reversed(undo_blocks(main, second, name_edits(main, second, words))):
        s, e = b.base_start, b.base_end
        if any(a < e and s < z or s == e and a < s < z for a, z, _ in listed):
            continue
        if not all(x.name in heard for x in b.edits):
            continue
        if not chinese and any(is_han(c) for x in b.edits for c in x.name):
            continue
        filled.append(
            {"names": [x.name for x in b.edits], "replaced": "".join(main[s:e])}
        )
        tokens[s:e] = second[b.start : b.end]
    return write_back(text, tokens, other) if filled else text, filled[::-1]


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--results", type=Path, required=True, help="main text")
    p.add_argument("--other", type=Path, required=True, help="second recogniser")
    p.add_argument("--other-draft", type=Path, required=True, help="without hotwords")
    p.add_argument("--lists", type=Path, required=True, help="short lists")
    p.add_argument("--chinese", action="store_true", help="copy Chinese words too")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args(argv)
    results, lists = read_results(a.results), read_hotword_lists(a.lists)
    other, draft = read_results(a.other), read_results(a.other_draft)
    for name, table in (("other", other), ("other-draft", draft), ("lists", lists)):
        if missing := results.keys() - table.keys():
            raise ValueError(f"--{name} lacks {len(missing)} utterances")
    count = 0
    with a.out.open("w", encoding="utf-8", newline="\n") as f:
        for u, r in results.items():
            text, filled = fill_in(
                r["text"], other[u]["text"], draft[u]["text"], lists[u], a.chinese
            )
            count += len(filled)
            row = {**r, "text": text, "filled": filled}
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(json.dumps({"utterances": len(results), "filled": count}))


if __name__ == "__main__":
    main(sys.argv[1:])
