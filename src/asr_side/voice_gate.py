"""Voice gate: did anybody speak in this recording? Decides once, at the end.

Reads the frame probabilities of a VAD runner and writes one verdict per
utterance; it neither sees nor changes any text. Speech starts at ``enter``
and ends after ``min_silence`` seconds below ``leave``; the utterance is
``voiced`` when one such stretch lasts ``min_speech`` seconds, otherwise
``silent``. Recordings under ``min_audio`` seconds are marked ``short``: the
VAD alone is not reliable there, so the consumer should ask for more proof.

Output fields: ``voice`` (verdict), ``short``, ``speech_s`` (longest stretch),
``peak`` (highest probability).
"""

import argparse
import json
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

from post_common.runio import read_results

EPS = 1e-9


def longest_speech(
    probs: Sequence[float],
    hop_s: float,
    enter: float,
    leave: float,
    min_silence: float,
) -> float:
    """Length in seconds of the longest stretch of speech."""
    if hop_s <= 0:
        raise ValueError("hop_s must be positive")
    if not 0 <= leave <= enter <= 1:
        raise ValueError("need 0 <= leave <= enter <= 1")
    best = 0.0
    start = quiet = None
    for i, p in enumerate(probs):
        if start is None:
            if p >= enter:
                start, quiet = i, None
        elif p >= leave:
            quiet = None
        elif quiet is None:
            quiet = i
        if start is not None:
            end = i + 1 if quiet is None else quiet
            best = max(best, (end - start) * hop_s)
            if quiet is not None and (i + 1 - quiet) * hop_s >= min_silence - EPS:
                start = None
    return best


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--probs", type=Path, required=True, help="VAD runner output")
    p.add_argument("--enter", type=float, default=0.5)
    p.add_argument("--leave", type=float, default=0.35)
    p.add_argument("--min-speech", type=float, default=0.1)
    p.add_argument("--min-silence", type=float, default=0.1)
    p.add_argument("--min-audio", type=float, default=1.0)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args(argv)
    rows = read_results(args.probs)
    counts: Counter[str] = Counter()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as f:
        for uttid, row in rows.items():
            speech = longest_speech(
                row["probs"], row["hop_s"], args.enter, args.leave, args.min_silence
            )
            voice = "voiced" if speech >= args.min_speech - EPS else "silent"
            counts[voice] += 1
            out = {
                "uttid": uttid,
                "voice": voice,
                "short": row["audio_s"] < args.min_audio,
                "speech_s": round(speech, 3),
                "peak": max(row["probs"], default=0.0),
            }
            f.write(json.dumps(out, ensure_ascii=False) + "\n")
    print(json.dumps({"utterances": len(rows), **counts}))


if __name__ == "__main__":
    main()
