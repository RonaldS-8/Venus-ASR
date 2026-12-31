"""FireRedVAD (whole-clip model): speech probability per 10 ms, no decision.

Same output rows as ``voice_silero``. The model's own five-frame smoothing is
applied here, because it is part of the published system; thresholds are not.
Needs the FireRedASR2S repository on ``PYTHONPATH``.
"""

import sys

import numpy as np
import soundfile as sf
import torch
from fireredasr2s.fireredvad.vad import FireRedVad, FireRedVadConfig

from post_common.runio import (
    Result,
    ResultWriter,
    Stopwatch,
    read_manifest,
    runner_args,
)

SR = 16000
SMOOTH = 5


def main(argv: list[str] | None = None) -> None:
    p = runner_args(__doc__ or "")
    p.add_argument("--model", required=True, help="directory of FireRedVAD/VAD")
    args = p.parse_args(argv)
    torch.set_num_threads(1)
    vad = FireRedVad.from_pretrained(args.model, FireRedVadConfig(use_gpu=False))
    writer = ResultWriter(args.out)
    for item in writer.pending(read_manifest(args.manifest, args.limit)):
        audio, sr = sf.read(item.wav, dtype="int16")
        if sr != SR or audio.ndim != 1:
            raise ValueError(f"{item.uttid}: need 16 kHz mono")
        with Stopwatch() as sw, torch.no_grad():
            _, raw = vad.detect((audio, sr), do_postprocess=False)
            x = np.atleast_1d(raw.numpy())
            total = np.convolve(x, np.ones(SMOOTH))[: len(x)]
            seen = np.minimum(np.arange(1, len(x) + 1), SMOOTH)
            probs = [round(float(v), 4) for v in total / seen]
        extra = {"hop_s": 0.01, "probs": probs}
        writer.write(Result(item.uttid, "", sw.elapsed, len(audio) / SR, extra))


if __name__ == "__main__":
    main(sys.argv[1:])
