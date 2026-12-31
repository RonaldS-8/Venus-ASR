"""Score candidate transcripts with the unbiased FireRedASR2-AED (M8, no HotBias).

For each job ``{"uttid", "wav", "candidates": [text, ...]}`` the audio is
encoded once, then every candidate gets:

* ``aed``: teacher-forced log-probability of its tokens plus EOS (raw
  logits, natural log, no smoothing);
* ``ctc``: CTC forward-backward log-likelihood from the model's own CTC head.

Used by ``name_bench.arbitrate`` (E2 arbitration ablation, plan 6g).
"""

import argparse
import json
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as nnf


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--jobs", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--model-dir", type=Path, required=True)
    p.add_argument("--firered-repo", type=Path, required=True)
    p.add_argument("--hotbias-dir", type=Path, required=True)
    p.add_argument("--device", default="cpu", help="cpu or cuda[:N]")
    p.add_argument("--threads", type=int, default=4)
    args = p.parse_args(argv)

    sys.path.insert(0, str(args.hotbias_dir))
    from firered_asr2_aed.features import load_bridge

    torch.set_num_threads(args.threads)
    bridge = load_bridge(str(args.model_dir), str(args.firered_repo), args.device)
    eos = int(bridge.model.eos_id)
    jobs = [
        json.loads(line)
        for line in args.jobs.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not jobs:
        raise ValueError(f"{args.jobs} has no jobs")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as f, torch.no_grad():
        for job in jobs:
            start = time.perf_counter()
            encoded = bridge.encode(job["wav"])
            ctc = encoded["ctc_log_probs"][0, : int(encoded["encoder_lengths"][0])]
            scores = {}
            for text in job["candidates"]:
                tok = bridge.tokenize(text)
                if tok["unknown_positions"]:
                    raise ValueError(f"{job['uttid']}: unknown tokens in {text!r}")
                ids = [int(i) for i in tok["ids"]]
                logits = bridge.teacher_force(encoded, ids)["base_logits"]
                logp = nnf.log_softmax(logits.float(), dim=-1)
                labels = torch.tensor(ids + [eos], device=logp.device)
                aed = float(logp[torch.arange(len(labels)), labels].sum())
                if ids:
                    loss = nnf.ctc_loss(
                        ctc.float().unsqueeze(1),
                        torch.tensor([ids], device=ctc.device),
                        torch.tensor([ctc.shape[0]]),
                        torch.tensor([len(ids)]),
                        blank=0,
                        reduction="sum",
                        zero_infinity=False,
                    )
                else:
                    loss = -ctc[:, 0].float().sum()
                scores[text] = {"aed": aed, "ctc": -float(loss), "tokens": len(ids)}
            row = {
                "uttid": job["uttid"],
                "scores": scores,
                "score_s": round(time.perf_counter() - start, 6),
            }
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main(sys.argv[1:])
