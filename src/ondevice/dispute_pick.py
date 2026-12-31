"""Let an LLM keep a disputed hotword or take it back. It picks, never writes.

1. ``jobs`` turns every ``disputed`` piece (from ``agreement``) into two
   questions with the same two full sentences in both orders.
2. ``apply`` adds up the letter log-probabilities of both orders. The piece is
   taken back only if the sentence without it wins by more than ``margin``;
   otherwise the text stays as it is.

A piece may carry ``asked``, the two sentences to compare instead of the full
text with and without it.

Answers: ``{"uttid", "letter_logprobs": {"A": .., "B": ..}}`` per question.
A missing question or letter raises; nothing is guessed. Output: results with
the final ``text`` and ``taken_back`` (what was undone).
"""

import argparse
import json
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from post_common.merge_change import merge_change
from post_common.runio import read_results

ORDERS = ("keep-first", "undo-first")


def question(
    prompt: str, uttid: str, at: int, keep: str, undone: str, names: str
) -> list[dict[str, Any]]:
    """The two orderings of one piece."""
    out = []
    for order in ORDERS:
        options = [keep, undone] if order == ORDERS[0] else [undone, keep]
        lines = "\n".join(f"{c}. {t}" for c, t in zip("AB", options, strict=True))
        text = prompt.replace("{hotwords}", names).replace("{candidates}", lines)
        out.append(
            {"uttid": f"{uttid}#{at}#{order}", "options": options, "prompt": text}
        )
    return out


def undo_score(answers: Mapping[str, Mapping[str, Any]], key: str) -> float:
    """Log-odds, averaged over both orders, that the piece should go."""
    total = 0.0
    for order in ORDERS:
        a = answers[f"{key}#{order}"]["letter_logprobs"]
        keep, undo = ("A", "B") if order == ORDERS[0] else ("B", "A")
        total += a[undo] - a[keep]
    return total / len(ORDERS)


def apply(
    result: Mapping[str, Any], answers: Mapping[str, Mapping[str, Any]], margin: float
) -> dict[str, Any]:
    """One result with the rejected pieces taken back."""
    text, gone = result["text"], []
    for d in result["disputed"]:
        score = undo_score(answers, f"{result['uttid']}#{d['at']}")
        if score <= margin:
            continue
        text = merge_change(result["text"], text, d["undone"])
        gone.append({"names": d["names"], "heard": d["heard"], "score": score})
    out = {k: v for k, v in result.items() if k != "disputed"}
    return {**out, "text": text, "taken_back": gone}


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    j = sub.add_parser("jobs")
    j.add_argument("--prompt", type=Path, required=True)
    y = sub.add_parser("apply")
    y.add_argument("--answers", type=Path, required=True)
    y.add_argument("--margin", type=float, default=0.0)
    for s in (j, y):
        s.add_argument("--results", type=Path, required=True, help="from agreement")
        s.add_argument("--out", type=Path, required=True)
    a = p.parse_args(argv)
    results = read_results(a.results)
    rows: list[dict[str, Any]] = []
    if a.cmd == "jobs":
        prompt = a.prompt.read_text(encoding="utf-8")
        for u, r in results.items():
            for d in r["disputed"]:
                names = "、".join(d["names"])
                keep, gone = d.get("asked", (r["text"], d["undone"]))
                rows += question(prompt, u, d["at"], keep, gone, names)
    else:
        answers = read_results(a.answers)
        rows = [apply(r, answers, a.margin) for r in results.values()]
    with a.out.open("w", encoding="utf-8", newline="\n") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    print(json.dumps({"rows": len(rows)}))


if __name__ == "__main__":
    main(sys.argv[1:])
