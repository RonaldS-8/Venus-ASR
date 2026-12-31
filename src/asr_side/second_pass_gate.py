"""Use the second recognition pass only where it did what it is for.

The biased pass exists to write listed words the draft missed. It also
changes unrelated words, and those changes hurt more often than they help
(天宇将现 -> 天宇江县). So a sentence keeps the biased text only when that
text writes a listed word the draft does not have at that place; otherwise
the draft is used whole. No threshold, no model, only the two passes.

Output: the result row with ``pass_used`` (``second`` or ``draft``).
"""

import argparse
import json
from collections import Counter
from collections.abc import Iterable
from pathlib import Path

from post_common.name_edits import name_edits
from post_common.runio import read_hotword_lists, read_results
from post_common.text_norm import tokenize


def writes_listed_word(text: str, draft: str, hotwords: Iterable[str]) -> bool:
    """True if ``text`` has a listed word where ``draft`` has something else."""
    return bool(name_edits(tokenize(draft), tokenize(text), hotwords))


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--results", type=Path, required=True, help="biased pass")
    p.add_argument("--base", type=Path, required=True, help="draft")
    p.add_argument("--lists", type=Path, required=True, help="retrieved lists")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args(argv)
    results, base = read_results(args.results), read_results(args.base)
    lists = read_hotword_lists(args.lists)
    for name, rows in (("draft", base), ("list", lists)):
        missing = sorted(set(results) - set(rows))
        if missing:
            raise KeyError(f"{len(missing)} uttids lack a {name}, e.g. {missing[0]}")
    counts: Counter[str] = Counter()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as f:
        for uttid, row in results.items():
            draft = base[uttid]["text"]
            second = writes_listed_word(row["text"], draft, lists[uttid])
            used = "second" if second else "draft"
            counts[used] += 1
            text = row["text"] if second else draft
            out = {**row, "text": text, "pass_used": used}
            f.write(json.dumps(out, ensure_ascii=False) + "\n")
    print(json.dumps({"utterances": len(results), **counts}))


if __name__ == "__main__":
    main()
