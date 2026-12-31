"""First-pass hotword guard: undo second-pass edits that drop a hotword.

The pipeline decodes twice: a first pass without hotwords (used for
retrieval) and a second, biased pass. When the first pass already wrote a
hotword of the utterance's retrieved list and the biased pass replaced it
with something else, the bias broke a word the model had right (T5:
tutor -> title, electric -> electronic). This step aligns the two passes
and puts the first-pass tokens back over every such edit.

A changed region is restored whole (the aligned non-equal block around the
hotword), so the result is never a mix of the two passes inside one edit.
With ``keep_hotword_edits`` an edit that writes another hotword of the
list over the region is kept (hotword vs hotword left to a later step);
by default the first pass wins there too, since both passes
saw the same list and only the first was free of the bias.

A biased pass caught in a decoding loop (one n-gram, n <= 5 tokens,
repeated four or more times in a row) is replaced by the first pass
whole, unless the first pass loops too. So is one that recites the hotword
list instead of the speech (five or more list words the first pass lacks;
seen on T9 with a 93-word list). A speaker who really lists many names is
spared: the biased pass then respells the first one, so it is about as long
and shares at least half of its text.

A first-pass hotword is not restored over a longer listed word written
into the same number of tokens: 陈建 inside a misheard 陈建佳 is no
evidence against 陈健佳.
"""

import argparse
import json
import re
from collections.abc import Iterable, Sequence
from difflib import SequenceMatcher
from pathlib import Path

from post_common.runio import read_hotword_lists, read_results
from post_common.text_norm import tokenize
from post_common.write_back import write_back

Opcode = tuple[str, int, int, int, int]
LOOP_RE = re.compile(r"((?:\S+ ){1,5}?)\1{3,}")
LIST_ECHO_MIN = 5
LIST_ECHO_MAX_SAME = 0.5


def is_loop(text: str) -> bool:
    """True if one 1-5 token n-gram repeats four or more times in a row."""
    return bool(LOOP_RE.search(" ".join(tokenize(text)) + " "))


def is_list_echo(hyp: str, base: str, hotwords: Iterable[str]) -> bool:
    """True if ``hyp`` holds ``LIST_ECHO_MIN`` list words ``base`` lacks."""
    keys = {tuple(tokenize(w)) for w in hotwords} - {()}
    h, b = tokenize(hyp), tokenize(base)
    new = [k for k in keys if _occurrences(h, [k]) and not _occurrences(b, [k])]
    if len(new) < LIST_ECHO_MIN:
        return False
    if len(h) - len(b) >= LIST_ECHO_MIN:
        return True
    return SequenceMatcher(None, b, h, autojunk=False).ratio() < LIST_ECHO_MAX_SAME


def _occurrences(
    tokens: Sequence[str], keys: Iterable[tuple[str, ...]]
) -> list[tuple[int, int]]:
    out = []
    for key in keys:
        n = len(key)
        for i in range(len(tokens) - n + 1):
            if tuple(tokens[i : i + n]) == key:
                out.append((i, i + n))
    return out


def _start(ops: Sequence[Opcode], s: int) -> tuple[int, int]:
    """Base and hyp start of the region covering base index ``s``."""
    for tag, i1, i2, j1, _ in ops:
        if i1 <= s < i2:
            return (s, j1 + s - i1) if tag == "equal" else (i1, j1)
    raise ValueError(f"base index {s} outside the alignment")


def _end(ops: Sequence[Opcode], e: int) -> tuple[int, int]:
    """Base and hyp end of the region covering base index ``e - 1``."""
    for tag, i1, i2, j1, j2 in ops:
        if i1 < e <= i2:
            return (e, j1 + e - i1) if tag == "equal" else (i2, j2)
    raise ValueError(f"base index {e} outside the alignment")


def guard(
    hyp: str,
    base: str,
    hotwords: Iterable[str],
    keep_hotword_edits: bool = False,
) -> tuple[str, list[str]]:
    """``hyp`` with dropped first-pass hotwords restored, and those hotwords."""
    if is_loop(hyp) and not is_loop(base):
        return base, ["<loop>"]
    hotwords = list(hotwords)
    if is_list_echo(hyp, base, hotwords):
        return base, ["<list-echo>"]
    h, b = tokenize(hyp), tokenize(base)
    keys = {tuple(tokenize(w)): w for w in hotwords}
    keys.pop((), None)
    occ = _occurrences(b, keys)
    if not occ:
        return hyp, []
    ops = SequenceMatcher(None, b, h, autojunk=False).get_opcodes()
    hyp_occ = _occurrences(h, keys)
    regions = []
    for s, e in occ:
        bs, hs = _start(ops, s)
        be, he = _end(ops, e)
        if h[hs:he] == b[bs:be]:
            continue
        over = [z - a for a, z in hyp_occ if a < he and hs < z]
        longer = bool(over) and max(over) > e - s and he - hs == be - bs
        if over and (keep_hotword_edits or longer):
            continue
        regions.append((bs, be, hs, he, keys[tuple(b[s:e])]))
    if not regions:
        return hyp, []
    regions.sort(key=lambda r: r[2])
    merged = [list(regions[0])]
    for bs, be, hs, he, w in regions[1:]:
        last = merged[-1]
        if hs < last[3]:
            last[1], last[3] = max(last[1], be), max(last[3], he)
            last[4] = f"{last[4]}|{w}"
        else:
            merged.append([bs, be, hs, he, w])
    out = list(h)
    for bs, be, hs, he, _ in reversed(merged):
        out[hs:he] = b[bs:be]
    return write_back(hyp, out, base), [str(m[4]) for m in merged]


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--results", type=Path, required=True, help="biased pass")
    p.add_argument("--base", type=Path, required=True, help="first pass")
    p.add_argument("--lists", type=Path, required=True, help="retrieved lists")
    p.add_argument(
        "--keep-hotword-edits",
        action="store_true",
        help="keep edits that write another hotword over the region",
    )
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args(argv)
    results = read_results(args.results)
    base = read_results(args.base)
    lists = read_hotword_lists(args.lists)
    missing = sorted(set(results) - set(base))
    if missing:
        raise KeyError(f"{len(missing)} uttids lack a first pass, e.g. {missing[0]}")
    restored = 0
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as f:
        for uttid, row in results.items():
            text, words = guard(
                row["text"],
                base[uttid]["text"],
                lists.get(uttid, []),
                args.keep_hotword_edits,
            )
            if words:
                restored += 1
                row = {**row, "text": text, "guard_restored": words}
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(json.dumps({"utterances": len(results), "restored": restored}))


if __name__ == "__main__":
    main()
