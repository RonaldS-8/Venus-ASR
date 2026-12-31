"""Find words that sound exactly like a listed word nobody wrote.

The audio cannot tell 真诚 from 甄诚, so a recogniser usually writes the
ordinary word even when the listed name was meant. This stage only points at
such places; the text is not changed.

A place counts when its characters have the same toned reading as a listed
word, start and end on word boundaries, and do not touch a listed word already
written there. Listed words that are dictionary words themselves are left out:
between two ordinary words (及时, 即时) the judge only did harm (devlog
2026-12-30).

Input: a result file and the short lists. Output: the results with
``disputed`` in the format ``dispute_pick`` reads, where the alternative
(``undone``) is the sentence *with* the listed word. Entries already in
``disputed`` (from ``agreement``) are kept, so one LLM round settles both; they
never overlap, because those sit on listed words.
"""

import argparse
import json
import sys
from collections.abc import Callable, Iterable, Set
from pathlib import Path
from typing import Any

from post_common.codeswitch import is_han
from post_common.han_text import jieba_lexicon, jieba_segmenter
from post_common.name_edits import occurrences, sounds_same
from post_common.runio import read_hotword_lists, read_results
from post_common.text_norm import tokenize
from post_common.write_back import write_back


def _boundaries(tokens: list[str], segment: Callable[[str], Iterable[str]]) -> set[int]:
    """Token positions where a word may start or end."""
    out, i = {0, len(tokens)}, 0
    while i < len(tokens):
        if not is_han(tokens[i][0]):
            out |= {i, i + 1}
            i += 1
            continue
        j = i
        while j < len(tokens) and is_han(tokens[j][0]):
            j += 1
        out.add(i)
        for word in segment("".join(tokens[i:j])):
            i += len(word)
            out.add(i)
    return out


def offers(
    text: str,
    hotwords: Iterable[str],
    segment: Callable[[str], Iterable[str]],
    lexicon: Set[str],
) -> list[dict[str, Any]]:
    """Places of ``text`` that could be a listed word, in text order."""
    words = list(hotwords)
    tokens = tokenize(text)
    taken = {i for s, e, _ in occurrences(tokens, words) for i in range(s, e)}
    cuts = _boundaries(tokens, segment)
    out = []
    for word in dict.fromkeys(words):
        if word in lexicon:
            continue
        new = tokenize(word)
        n = len(new)
        for s in range(len(tokens) - n + 1):
            e = s + n
            if s not in cuts or e not in cuts or taken & set(range(s, e)):
                continue
            heard = "".join(tokens[s:e])
            if not sounds_same(word, heard):
                continue
            swapped = write_back(text, [*tokens[:s], *new, *tokens[e:]])
            out.append({"at": s, "names": [word], "heard": heard, "undone": swapped})
    # one offer per place: two listed words that sound alike are not ours to settle
    places = [x["at"] for x in out]
    return sorted((x for x in out if places.count(x["at"]) == 1), key=lambda x: x["at"])


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--results", type=Path, required=True)
    p.add_argument("--lists", type=Path, required=True, help="short lists")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args(argv)
    results, lists = read_results(a.results), read_hotword_lists(a.lists)
    if missing := results.keys() - lists.keys():
        raise ValueError(f"--lists lacks {len(missing)} utterances")
    segment, lexicon, count = jieba_segmenter(), jieba_lexicon(), 0
    with a.out.open("w", encoding="utf-8", newline="\n") as f:
        for u, r in results.items():
            found = offers(r["text"], lists[u], segment, lexicon)
            count += len(found)
            both = sorted([*r.get("disputed", []), *found], key=lambda x: x["at"])
            f.write(json.dumps({**r, "disputed": both}, ensure_ascii=False) + "\n")
    print(json.dumps({"utterances": len(results), "offers": count}))


if __name__ == "__main__":
    main(sys.argv[1:])
