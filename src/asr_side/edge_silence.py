"""Long silence before the first and after the last sound: where to cut it.

FireRedASR2 sometimes drops a whole sentence when a recording starts or ends
with many seconds of silence (Qwen3-ASR does not; it needs no cut). This step
reads the frame probabilities of a VAD runner and gives the
one stretch of the recording to keep. Pauses between words are never touched:
the result is always a single ``start_s``..``end_s``.

It is careful on purpose. A frame counts as sound from a low probability on,
an edge is cut only if its silence is long (``min_edge``), and ``margin``
seconds of it stay. Without any sound nothing is cut; ``voice_gate`` decides
about such recordings.

Output fields: ``start_s``, ``end_s``, ``cut_s`` (seconds removed).
Consumer: whoever sends the recording to FireRedASR2 (``cut_wav``).
"""

import argparse
import io
import json
import wave
from collections.abc import Sequence
from pathlib import Path

from post_common.runio import read_results

LOW = 0.1
MIN_EDGE_S = 3.0
MARGIN_S = 0.5


def keep_span(
    probs: Sequence[float],
    hop_s: float,
    audio_s: float,
    low: float = LOW,
    min_edge: float = MIN_EDGE_S,
    margin: float = MARGIN_S,
) -> tuple[float, float]:
    """Seconds ``(start, end)`` of the part to keep."""
    if hop_s <= 0 or audio_s <= 0:
        raise ValueError("hop_s and audio_s must be positive")
    if not 0 <= margin <= min_edge:
        raise ValueError("need 0 <= margin <= min_edge")
    sound = [i for i, p in enumerate(probs) if p >= low]
    if not sound:
        return 0.0, audio_s
    first, last = sound[0] * hop_s, min((sound[-1] + 1) * hop_s, audio_s)
    start = first - margin if first >= min_edge else 0.0
    end = last + margin if audio_s - last >= min_edge else audio_s
    return start, end


def cut_wav(wav: bytes, start_s: float, end_s: float) -> bytes:
    """The recording between two times; samples in between stay as they are."""
    with wave.open(io.BytesIO(wav)) as f:
        params, rate = f.getparams(), f.getframerate()
        first, last = round(start_s * rate), round(end_s * rate)
        if not 0 <= first < last <= f.getnframes():
            raise ValueError(f"bad span {start_s}..{end_s}")
        f.setpos(first)
        frames = f.readframes(last - first)
    out = io.BytesIO()
    with wave.open(out, "wb") as f:
        f.setparams(params)
        f.writeframes(frames)
    return out.getvalue()


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--probs", type=Path, required=True, help="VAD runner output")
    p.add_argument("--low", type=float, default=LOW)
    p.add_argument("--min-edge", type=float, default=MIN_EDGE_S)
    p.add_argument("--margin", type=float, default=MARGIN_S)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args(argv)
    rows, cut = read_results(a.probs), 0
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open("w", encoding="utf-8") as f:
        for uttid, row in rows.items():
            whole = row["audio_s"]
            start, end = keep_span(
                row["probs"], row["hop_s"], whole, a.low, a.min_edge, a.margin
            )
            gone = round(whole - (end - start), 3)
            cut += gone > 0
            out = {"uttid": uttid, "start_s": start, "end_s": end, "cut_s": gone}
            f.write(json.dumps(out) + "\n")
    print(json.dumps({"utterances": len(rows), "cut": cut}))


if __name__ == "__main__":
    main()
