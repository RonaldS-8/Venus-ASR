"""Drop hesitation sounds (嗯, 呃, 额). A rule, no LLM.

Only these three: in 500 real and 200 constructed sentences they were never
meant when other words stood beside them, while an LLM asked about each kept
one in five (devlog 2026-12-30). 啊, 哦 and 那个 can carry meaning and go to
``tidy_candidates``. A sound counts only when it is a word of its own (not in
金额) and not part of a listed word; an utterance that is nothing but sounds
stays, since 嗯 can be the answer.

Input: a result file and the short lists. Output: the results with the new
``text`` and ``dropped`` (how many).
"""

import argparse
import json
import sys
from collections.abc import Callable, Iterable
from pathlib import Path

from post_common.codeswitch import is_han
from post_common.han_text import jieba_segmenter
from post_common.name_edits import occurrences
from post_common.runio import read_hotword_lists, read_results
from post_common.text_norm import tokenize
from post_common.write_back import write_back

SOUNDS = frozenset("嗯呃额")


def drop_sounds(
    text: str, hotwords: Iterable[str], segment: Callable[[str], Iterable[str]]
) -> tuple[str, int]:
    """``text`` without the sounds, and how many went."""
    tokens = tokenize(text)
    if not SOUNDS & set(tokens):
        return text, 0
    kept = {i for s, e, _ in occurrences(tokens, hotwords) for i in range(s, e)}
    i = 0
    while i < len(tokens):
        j = i
        while j < len(tokens) and is_han(tokens[j][0]):
            j += 1
        if j == i:
            i += 1
            continue
        for word in segment("".join(tokens[i:j])):
            if not set(word) <= SOUNDS:
                kept |= set(range(i, i + len(word)))
            i += len(word)
    rest = [t for k, t in enumerate(tokens) if k in kept or t not in SOUNDS]
    gone = len(tokens) - len(rest)
    if not gone or not rest:
        return text, 0
    return write_back(text, rest).lstrip("，、。；： "), gone


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--results", type=Path, required=True)
    p.add_argument("--lists", type=Path, required=True, help="short lists")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args(argv)
    results, lists = read_results(a.results), read_hotword_lists(a.lists)
    if missing := results.keys() - lists.keys():
        raise ValueError(f"--lists lacks {len(missing)} utterances")
    segment, total = jieba_segmenter(), 0
    with a.out.open("w", encoding="utf-8", newline="\n") as f:
        for u, r in results.items():
            text, gone = drop_sounds(r["text"], lists[u], segment)
            total += gone
            row = {**r, "text": text, "dropped": gone}
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(json.dumps({"utterances": len(results), "dropped": total}))


if __name__ == "__main__":
    main(sys.argv[1:])
