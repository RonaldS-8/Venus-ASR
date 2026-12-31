"""ASR-side fixes for "only one side is a hotword" errors (2026-12-17).

User policy: a confusion where neither word is a hotword is acceptable;
when exactly one side is a hotword it is not. Two post-processing fixes:

* ``snap_homophones``: a Han span of the output whose pinyin equals that
  of exactly one Han hotword is replaced by the hotword (``exact``: toned
  pinyin; ``tone``: toneless). Guards: the span is not itself a hotword, it
  is not a lexicon word (so 李家 is not turned into the hotword 李佳), and
  it does not overlap a longer lexicon word in the sentence. When two or
  more hotwords share the key (both are hotwords), nothing is changed.
* ``suppress_near_forms``: where the hotword pass replaced a real English
  word of the no-hotword pass by a listed English word of a related form
  (prefix, plural, or a shared stem, e.g. electric -> electronic, smart
  phone -> smartphones), the original word is kept.
"""

import argparse
import json
import sys
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path

from post_common.alignment import align
from post_common.codeswitch import is_english, is_han, lenient_key
from post_common.han_text import (
    MAX_SPAN,
    Key,
    han_runs,
    in_longer_word,
    jieba_lexicon,
    jieba_segmenter,
    toneless,
    word_key,
)
from post_common.name_per import to_syllables
from post_common.runio import read_hotword_lists, read_results
from post_common.text_norm import tokenize
from post_common.write_back import write_back


class HotwordIndex:
    """Han hotwords (2+ characters) indexed by pinyin key."""

    def __init__(self, words: Iterable[str], mode: str, cache: dict) -> None:
        self.mode = mode
        self.words: set[str] = set()
        self.by_key: dict[Key, set[str]] = {}
        for w in words:
            if len(w) < 2 or not all(is_han(c) for c in w):
                continue
            self.words.add(w)
            key = cache.get((w, mode))
            if key is None:
                key = cache[(w, mode)] = word_key(w, mode)
            self.by_key.setdefault(key, set()).add(w)


def snap_homophones(
    tokens: Sequence[str],
    index: HotwordIndex,
    lexicon: set[str],
    segment: Callable[[str], list[str]] | None = None,
) -> tuple[list[str], list[tuple[str, str]]]:
    """Tokens with homophone spans snapped to hotwords, and the edits made.

    With ``segment`` (a word segmenter such as jieba), a span must also start
    and end on word boundaries of the segmented run (``还田/和`` blocks 田和).
    """
    out = list(tokens)
    edits: list[tuple[str, str]] = []
    for s, e in han_runs(tokens):
        run = "".join(tokens[s:e])
        syl = to_syllables(list(run), is_name=False)
        keys = syl if index.mode == "exact" else list(toneless(syl))
        bounds: set[int] | None = None
        if segment is not None:
            bounds, pos = {0}, 0
            for w in segment(run):
                pos += len(w)
                bounds.add(pos)
        i = 0
        while i < len(run):
            done = False
            for n in range(min(MAX_SPAN, len(run) - i), 1, -1):
                span = run[i : i + n]
                if span in index.words:
                    i += n
                    done = True
                    break
                cands = index.by_key.get(tuple(keys[i : i + n]), set())
                if (
                    len(cands) != 1
                    or span in lexicon
                    or in_longer_word(run, i, i + n, lexicon)
                ):
                    continue
                if bounds is not None and not (i in bounds and i + n in bounds):
                    continue
                (word,) = cands
                for k, ch in enumerate(word):
                    out[s + i + k] = ch
                edits.append((span, word))
                i += n
                done = True
                break
            if not done:
                i += 1
    return out, edits


def _related(a: str, b: str) -> bool:
    """Near forms: one is a prefix of the other, same plural-free key, or a
    shared stem of 4+ letters covering 75% of the shorter word."""
    if a == b:
        return False
    if a.startswith(b) or b.startswith(a) or lenient_key(a) == lenient_key(b):
        return True
    n = 0
    while n < min(len(a), len(b)) and a[n] == b[n]:
        n += 1
    return n >= 4 and n >= 0.75 * min(len(a), len(b))


def suppress_near_forms(
    base: Sequence[str], hot: Sequence[str], listed: set[str], vocab: set[str]
) -> tuple[list[str], list[tuple[str, str]]]:
    """Hot tokens, with near-form replacements of real words reverted."""
    out: list[str] = []
    edits: list[tuple[str, str]] = []
    pairs = align(base, hot)
    i = 0
    while i < len(pairs):
        r, h = pairs[i]
        if (
            r is not None
            and h is not None
            and is_english(r)
            and is_english(h)
            and h in listed
            and r in vocab
            and _related(r, h)
        ):
            out.append(r)
            joined = r
            i += 1
            # smart phone -> smartphones: restore the swallowed base words.
            while i < len(pairs):
                r2, h2 = pairs[i]
                if r2 is not None and h2 is None and is_english(r2):
                    cand = joined + r2
                    if not (h.startswith(cand) or lenient_key(cand) == lenient_key(h)):
                        break
                    out.append(r2)
                    joined += r2
                    i += 1
                else:
                    break
            edits.append((joined, h))
            continue
        if h is not None:
            out.append(h)
        i += 1
    return out, edits


def load_cmudict() -> set[str]:
    from nltk.corpus import cmudict

    return set(cmudict.words())


def apply(
    hot: dict[str, dict],
    base: dict[str, dict] | None,
    lists: dict[str, list[str]],
    snap_mode: str | None,
    lexicon: Callable[[], set[str]],
    listed: dict[str, list[str]] | None,
    vocab: Callable[[], set[str]],
    segmenter: Callable[[], Callable[[str], list[str]]] | None = None,
) -> tuple[dict[str, dict], dict[str, int]]:
    """Fixed results and edit counts."""
    lex = lexicon() if snap_mode else set()
    seg = segmenter() if snap_mode and segmenter is not None else None
    voc = vocab() if base is not None else set()
    cache: dict = {}
    counts = {"snap_edits": 0, "near_form_edits": 0, "changed": 0}
    out = {}
    for uttid, row in hot.items():
        toks = tokenize(row["text"])
        notes: dict[str, list] = {}
        if base is not None:
            if listed is None or uttid not in listed or uttid not in base:
                raise ValueError(f"{uttid}: no base result or injected list")
            toks, e1 = suppress_near_forms(
                tokenize(base[uttid]["text"]), toks, set(listed[uttid]), voc
            )
            counts["near_form_edits"] += len(e1)
            if e1:
                notes["near_form"] = e1
        if snap_mode:
            if uttid not in lists:
                raise ValueError(f"{uttid}: no hotword list")
            index = HotwordIndex(lists[uttid], snap_mode, cache)
            toks, e2 = snap_homophones(toks, index, lex, seg)
            counts["snap_edits"] += len(e2)
            if e2:
                notes["snap"] = e2
        new = dict(row)
        if notes:
            source = "" if base is None else base[uttid]["text"]
            new["text"] = write_back(row["text"], toks, source)
            new["fix_edits"] = notes
            counts["changed"] += new["text"] != row["text"]
        out[uttid] = new
    return out, counts


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--results", type=Path, required=True, help="hotword pass")
    p.add_argument("--lists", type=Path, help="full user hotword list (snap)")
    p.add_argument("--snap", choices=["exact", "tone"])
    p.add_argument("--base", type=Path, help="no-hotword pass (near-form guard)")
    p.add_argument("--injected", type=Path, help="lists given to the hotword pass")
    p.add_argument(
        "--word-bounds",
        action="store_true",
        help="snap only spans on jieba word boundaries",
    )
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args(argv)
    if not args.snap and args.base is None:
        p.error("give --snap and/or --base")
    if args.snap and args.lists is None:
        p.error("--snap needs --lists")
    if args.base is not None and args.injected is None:
        p.error("--base needs --injected")
    out, counts = apply(
        read_results(args.results),
        read_results(args.base) if args.base else None,
        read_hotword_lists(args.lists) if args.lists else {},
        args.snap,
        jieba_lexicon,
        read_hotword_lists(args.injected) if args.injected else None,
        load_cmudict,
        jieba_segmenter if args.word_bounds else None,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as f:
        for row in out.values():
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(json.dumps(counts))


if __name__ == "__main__":
    main(sys.argv[1:])
