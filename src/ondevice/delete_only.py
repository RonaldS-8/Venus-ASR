"""Let an LLM tidy a sentence with a grammar that only lets it leave words out.

The model runs on our own machine, so its decoding can be constrained: at
every step it may copy the next word of the sentence or skip it, nothing
else. It therefore cannot add, change or reorder anything, by construction.
What it left out is only a proposal. ``places`` cuts it into separate places in
the format ``dispute_pick`` reads, which asks about each one on its own. The
``kind`` of a place says whether a word of taking back is in it (不对, 哦不).
With ``--in-clean-text`` a place also carries ``asked``, the two sentences to
compare: everything else left out, with and without this piece.

``jobs``: one question with its grammar per sentence. ``places``: the results
with ``disputed``. An answer that is not the sentence with words left out
raises.
"""

import argparse
import json
import re
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from post_common.runio import read_results
from post_common.text_norm import tokenize
from post_common.write_back import write_back

UNIT = re.compile(r"[A-Za-z0-9]+(?:['.\-][A-Za-z0-9]+)*|\s+|.")


# said when taking something back; such a piece needs another question than clutter
CUES = re.compile(r"不对|不是|错了|不不|[哦噢啊呃嗯]不|更正|我是说|算了|当我没说")


def grammar(text: str) -> str:
    """GBNF for ``text`` with any of its words left out."""
    units = UNIT.findall(text)
    if not units:
        raise ValueError("empty sentence")
    quoted = (u.replace("\\", "\\\\").replace('"', '\\"') for u in units)
    return "root ::= " + " ".join(f'"{u}"?' for u in quoted)


def left_out(before: Sequence[str], after: Sequence[str]) -> list[tuple[int, int]]:
    """Spans of ``before`` missing in ``after``, in as few pieces as possible.

    Of two equal readings the earlier span is taken, so a word said twice
    loses its first copy.
    """
    n, m, worst = len(before), len(after), len(before) + 1
    # cost[i][j][d]: pieces still needed from (i, j); d = already leaving out
    cost = [[[worst, worst] for _ in range(m + 1)] for _ in range(n + 1)]
    cost[n][m] = [0, 0]
    for i in range(n - 1, -1, -1):
        for j in range(m, -1, -1):
            keep = worst
            if j < m and before[i] == after[j]:
                keep = cost[i + 1][j + 1][0]
            drop = cost[i + 1][j][1]
            cost[i][j] = [min(keep, drop + 1), min(keep, drop)]
    if cost[0][0][0] >= worst:
        raise ValueError(f"{''.join(after)!r} is not made by leaving out words")
    spans: list[tuple[int, int]] = []
    i = j = dropping = 0
    while i < n:
        drop = cost[i + 1][j][1] + (0 if dropping else 1)
        if drop == cost[i][j][dropping]:
            if dropping:
                spans[-1] = (spans[-1][0], i + 1)
            else:
                spans.append((i, i + 1))
            dropping = 1
        else:
            j, dropping = j + 1, 0
        i += 1
    return spans


def places(text: str, answer: str) -> list[dict[str, Any]]:
    """What ``answer`` left out of ``text``, one entry per piece."""
    tokens = tokenize(text)
    out = []
    for s, e in left_out(tokens, tokenize(answer)):
        rest = [*tokens[:s], *tokens[e:]]
        if not rest:
            continue
        heard, undone = "".join(tokens[s:e]), write_back(text, rest)
        kind = "repair" if CUES.search(heard) else "clutter"
        place = {"at": s, "names": [], "kind": kind, "heard": heard}
        out.append({**place, "undone": undone})
    return out


def in_clean_text(text: str, found: Sequence[Mapping[str, Any]]) -> list[list[str]]:
    """Per place: the sentence with every other place gone, with and without it.

    Asked in the full sentence, the judge sees the rest of the clutter in both
    versions and becomes unsure (devlog 2026-12-31).
    """
    tokens = tokenize(text)
    spans = [(d["at"], d["at"] + len(tokenize(d["heard"]))) for d in found]
    out = []
    for i in range(len(spans)):
        others = {k for j, (s, e) in enumerate(spans) if j != i for k in range(s, e)}
        gone = others | set(range(*spans[i]))
        out.append(
            [
                write_back(text, [t for k, t in enumerate(tokens) if k not in drop])
                for drop in (others, gone)
            ]
        )
    return out


def question(prompt: str, result: Mapping[str, Any]) -> dict[str, Any]:
    """The job of one sentence."""
    text = result["text"]
    filled = prompt.replace("{text}", text)
    return {"uttid": result["uttid"], "prompt": filled, "grammar": grammar(text)}


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="command", required=True)
    j, q = sub.add_parser("jobs"), sub.add_parser("places")
    j.add_argument("--prompt", type=Path, required=True)
    q.add_argument("--answers", type=Path, required=True)
    q.add_argument("--in-clean-text", action="store_true", help="ask without clutter")
    q.add_argument("--only", choices=("repair", "clutter"), help="one kind only")
    for s in (j, q):
        s.add_argument("--results", type=Path, required=True)
        s.add_argument("--out", type=Path, required=True)
    a = p.parse_args(argv)
    results = read_results(a.results).values()
    if a.command == "jobs":
        prompt = a.prompt.read_text(encoding="utf-8")
        if "{text}" not in prompt:
            raise ValueError("the prompt lacks {text}")
        rows = [question(prompt, r) for r in results if tokenize(r["text"])]
    else:
        lines = a.answers.read_text(encoding="utf-8").splitlines()
        said = {r["uttid"]: r["answer"] for r in map(json.loads, lines)}
        rows = []
        for r in results:
            found = places(r["text"], said[r["uttid"]]) if tokenize(r["text"]) else []
            if a.in_clean_text:
                pairs = in_clean_text(r["text"], found)
                found = [{**d, "asked": x} for d, x in zip(found, pairs, strict=True)]
            wanted = [d for d in found if a.only in (None, d["kind"])]
            rows.append({**r, "disputed": wanted})
        print(json.dumps({"places": sum(len(r["disputed"]) for r in rows)}))
    with a.out.open("w", encoding="utf-8", newline="\n") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)


if __name__ == "__main__":
    main(sys.argv[1:])
