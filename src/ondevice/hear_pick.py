"""Settle the places of ``cross_offer`` by asking both recognisers to listen.

Each recogniser is given the recording and two versions of a sentence that
differ in one place, and says how likely each is. It scores the versions in
its own style of writing (the main one in the main text, the other one in its
own sentence), so that style does not count. A recogniser always leans to its
own wording; the change is made when the other one is surer of it than the
main one is of the present wording:

    main(theirs) - main(ours) + weight * (other(theirs) - other(ours)) > margin

Only Chinese wording against Chinese wording is settled. Where English is
involved, or one side has nothing, the scores were wrong more often than right
(devlog 2026-12-31); ``--all-places`` includes those. The default weight and
margin come from the same tuning sets.

``jobs`` writes one job file per recogniser: ``{"uttid": "<uttid>#<at>",
"wav", "candidates": [ours, theirs], "context"}``. ``apply`` reads both score
files (``{"uttid", "scores": {text: {field: logprob}}}``) and writes the
results with the new ``text`` and ``switched``.
"""

import argparse
import json
import re
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from post_common.codeswitch import is_han
from post_common.merge_change import merge_change
from post_common.runio import read_hotword_lists, read_results

PUNCTUATION = re.compile(r"[，。、！？；：…“”‘《》（）,.!?;:()\"]")


def versions(result: Mapping[str, Any], place: Mapping[str, Any]) -> dict[str, Any]:
    """``[ours, theirs]`` in the writing of each recogniser.

    The main one writes no punctuation and cannot score any.
    """
    main = [PUNCTUATION.sub("", t) for t in (result["text"], place["undone"])]
    return {
        "main": main,
        "other": [place["other_swapped"], place["other"]],
    }


def settles(place: Mapping[str, Any]) -> bool:
    """Whether both wordings are Chinese characters only."""
    pair = (place["ours"], place["heard"])
    return all(s and all(is_han(c) for c in s) for s in pair)


def lean(scores: Mapping[str, Mapping[str, float]], pair: Sequence[str]) -> float:
    """How much surer one recogniser is of ``theirs`` than of ``ours``."""
    ours, theirs = (scores[t] for t in pair)
    field = "aed" if "aed" in ours else "lm"
    return theirs[field] - ours[field]


def apply(
    result: Mapping[str, Any],
    main: Mapping[str, Mapping[str, Any]],
    other: Mapping[str, Mapping[str, Any]],
    weight: float,
    margin: float,
    all_places: bool = False,
) -> dict[str, Any]:
    """One result with the places changed that both together prefer changed."""
    text, switched = result["text"], []
    for d in result["disputed"]:
        if not (all_places or settles(d)):
            continue
        key, v = f"{result['uttid']}#{d['at']}", versions(result, d)
        score = lean(main[key], v["main"]) + weight * lean(other[key], v["other"])
        if score <= margin:
            continue
        text = merge_change(result["text"], text, d["undone"])
        switched.append({"names": d["names"], "to": d["heard"], "score": score})
    out = {k: v for k, v in result.items() if k != "disputed"}
    return {**out, "text": text, "switched": switched}


def _dump(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)


def _scores(path: Path) -> dict[str, dict[str, Any]]:
    rows = map(json.loads, path.read_text(encoding="utf-8").splitlines())
    return {r["uttid"]: r["scores"] for r in rows}


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="command", required=True)
    j = sub.add_parser("jobs")
    j.add_argument("--audio-dir", required=True, help="holds <uttid>.wav")
    j.add_argument("--lists", type=Path, help="context for the other recogniser")
    j.add_argument("--main-jobs", type=Path, required=True)
    j.add_argument("--other-jobs", type=Path, required=True)
    a = sub.add_parser("apply")
    a.add_argument("--main-scores", type=Path, required=True)
    a.add_argument("--other-scores", type=Path, required=True)
    a.add_argument("--weight", type=float, default=0.5)
    a.add_argument("--margin", type=float, default=2.0)
    a.add_argument("--out", type=Path, required=True)
    for s in (j, a):
        s.add_argument("--results", type=Path, required=True, help="of cross_offer")
        s.add_argument("--all-places", action="store_true", help="English too")
    args = p.parse_args(argv)
    results = read_results(args.results)
    if args.command == "jobs":
        lists = read_hotword_lists(args.lists) if args.lists else None
        out: dict[str, list[dict[str, Any]]] = {"main": [], "other": []}
        for u, r in results.items():
            for d in r["disputed"]:
                if not (args.all_places or settles(d)):
                    continue
                for side, pair in versions(r, d).items():
                    job = {
                        "uttid": f"{u}#{d['at']}",
                        "wav": f"{args.audio_dir}/{u}.wav",
                    }
                    job["candidates"] = pair
                    if side == "other" and lists is not None:
                        job["context"] = " ".join(lists[u])
                    out[side].append(job)
        _dump(args.main_jobs, out["main"])
        _dump(args.other_jobs, out["other"])
        print(json.dumps({"places": len(out["main"])}))
        return
    m, o = _scores(args.main_scores), _scores(args.other_scores)
    rows = [
        apply(r, m, o, args.weight, args.margin, args.all_places)
        for r in results.values()
    ]
    _dump(args.out, rows)
    print(json.dumps({"switched": sum(len(r["switched"]) for r in rows)}))


if __name__ == "__main__":
    main(sys.argv[1:])
