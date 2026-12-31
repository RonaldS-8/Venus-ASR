"""Point at spoken clutter that could be left out. Rules only; nothing changes.

Three kinds of places are found on the tokens of a sentence:

* ``filler``: 啊, 怎么说呢, 那个, 就是, 然后 ..., which may also be
  real words;
* ``restart``: the speaker begins again (用两只|用两只手). What was said before
  the second start is the candidate; two equal words in a row are the shortest
  case. What was given up may be at most as long as what is repeated, unless
  the speaker says so (不对, 说错了);
* a listed word is never lost: a place that holds one is only a candidate if
  the word is still there afterwards.

Input: a result file and the short lists. Output: the results with
``disputed`` in the format ``dispute_pick`` reads; ``undone`` is the sentence
without the clutter. An LLM decides each place, because every one of these
words can also be meant.
"""

import argparse
import json
import sys
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path
from typing import Any

from post_common.han_text import jieba_segmenter
from post_common.name_edits import occurrences
from post_common.runio import read_hotword_lists, read_results
from post_common.text_norm import tokenize
from post_common.write_back import write_back

SOUNDS = ("啊", "哎", "诶", "唉", "哦", "噢")
PHRASES = ("怎么说呢", "就是说", "那个", "这个", "就是", "然后")
CUES = ("不对", "不是", "错了")
MAX_BACK = 12
MAX_SAME = 8

Span = tuple[int, int, str]


def _cuts(tokens: Sequence[str], segment: Callable[[str], Iterable[str]]) -> set[int]:
    """Token positions on a word boundary."""
    ends, chars = {0}, 0
    for word in segment("".join(tokens)):
        chars += len(word)
        ends.add(chars)
    out, chars = {0}, 0
    for i, tok in enumerate(tokens):
        chars += len(tok)
        if chars in ends:
            out.add(i + 1)
    return out


def _restarts(tokens: Sequence[str]) -> list[Span]:
    """``[i, j)`` such that what follows ``j`` begins like what follows ``i``."""
    out: list[Span] = []
    i = 0
    while i < len(tokens):
        best = None
        for j in range(i + 1, min(i + MAX_BACK, len(tokens) - 1) + 1):
            n = 0
            while (
                n < MAX_SAME and j + n < len(tokens) and tokens[i + n] == tokens[j + n]
            ):
                n += 1
            # one equal token only counts when it follows at once
            dropped = "".join(tokens[i + n : j])
            near = j - i <= 2 * n or any(c in dropped for c in CUES)
            if (n >= 2 and near) or (n == 1 and j == i + 1):
                best = j
                break
        if best is None or any(t.isdigit() for t in tokens[i:best]):
            i += 1
            continue
        out.append((i, best, "restart"))
        i = best
    return out


def _fillers(tokens: Sequence[str], cuts: set[int]) -> list[Span]:
    out: list[Span] = []
    i = 0
    while i < len(tokens):
        for p in PHRASES:
            j = i + len(p)
            if "".join(tokens[i:j]) == p and i in cuts and j in cuts:
                out.append((i, j, "filler"))
                i = j
                break
        else:
            if tokens[i] in SOUNDS and i in cuts and i + 1 in cuts:
                out.append((i, i + 1, "filler"))
            i += 1
    return out


def candidates(
    text: str, hotwords: Iterable[str], segment: Callable[[str], Iterable[str]]
) -> list[dict[str, Any]]:
    """Places of ``text`` that could go, in text order, never overlapping."""
    words, tokens = list(hotwords), tokenize(text)
    listed = [w for _, _, w in occurrences(tokens, words)]
    spans: list[Span] = _restarts(tokens)
    for s, e, kind in _fillers(tokens, _cuts(tokens, segment)):
        if all(e <= a or s >= b for a, b, _ in spans):
            spans.append((s, e, kind))
    out = []
    for s, e, kind in sorted(spans):
        rest = [*tokens[:s], *tokens[e:]]
        if not rest:
            continue
        left = [w for _, _, w in occurrences(rest, words)]
        if any(w not in left for w in listed):
            continue
        heard = "".join(tokens[s:e])
        undone = write_back(text, rest)
        out.append(
            {"at": s, "names": [], "kind": kind, "heard": heard, "undone": undone}
        )
    return out


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--results", type=Path, required=True)
    p.add_argument("--lists", type=Path, required=True, help="short lists")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args(argv)
    results, lists = read_results(a.results), read_hotword_lists(a.lists)
    if missing := results.keys() - lists.keys():
        raise ValueError(f"--lists lacks {len(missing)} utterances")
    segment, count = jieba_segmenter(), 0
    with a.out.open("w", encoding="utf-8", newline="\n") as f:
        for u, r in results.items():
            found = candidates(r["text"], lists[u], segment)
            count += len(found)
            f.write(json.dumps({**r, "disputed": found}, ensure_ascii=False) + "\n")
    print(json.dumps({"utterances": len(results), "candidates": count}))


if __name__ == "__main__":
    main(sys.argv[1:])
