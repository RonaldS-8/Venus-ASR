"""Score candidate transcripts with Qwen3-ASR (the twin of ``firered_score``).

For each job ``{"uttid", "wav", "candidates": [text, ...], "context"?}`` every
candidate gets ``lm``: the teacher-forced log-probability (natural log) of its
tokens plus the end token, after the same prompt the recogniser uses.
Resumable: jobs already in ``--out`` are skipped.
"""

import argparse
import json
import sys
from pathlib import Path

import soundfile as sf
import torch
import torch.nn.functional as nnf
from qwen_asr import Qwen3ASRModel


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--jobs", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--language", default="Chinese")
    p.add_argument("--device", default="cuda")
    args = p.parse_args(argv)
    asr = Qwen3ASRModel.from_pretrained(
        args.model, dtype=torch.float32, device_map=args.device
    )
    tok = asr.processor.tokenizer
    end = tok.convert_tokens_to_ids("<|im_end|>")
    done: set[str] = set()
    if args.out.exists():
        lines = args.out.read_text(encoding="utf-8").splitlines()
        done = {json.loads(line)["uttid"] for line in lines}
    jobs = [json.loads(x) for x in args.jobs.read_text(encoding="utf-8").splitlines()]
    with args.out.open("a", encoding="utf-8") as f, torch.no_grad():
        for job in jobs:
            if job["uttid"] in done:
                continue
            audio, sr = sf.read(job["wav"], dtype="float32", always_2d=False)
            if sr != 16000:
                raise ValueError(f"{job['uttid']}: expected 16 kHz audio, got {sr}")
            prompt = asr._build_text_prompt(job.get("context", ""), args.language)
            head = asr.processor(
                text=[prompt], audio=[audio], return_tensors="pt", padding=True
            )
            head = head.to(asr.model.device).to(asr.model.dtype)
            n = head["input_ids"].shape[1]
            scores = {}
            for text in job["candidates"]:
                ids = [*tok(text, add_special_tokens=False)["input_ids"], end]
                tail = torch.tensor([ids], device=asr.model.device)
                full = dict(head)
                full["input_ids"] = torch.cat([head["input_ids"], tail], dim=1)
                full["attention_mask"] = torch.ones_like(full["input_ids"])
                logits = asr.model.thinker(**full).logits[0, n - 1 : -1]
                logp = nnf.log_softmax(logits.float(), dim=-1)
                lm = float(logp.gather(1, tail[0][:, None]).sum())
                scores[text] = {"lm": lm, "tokens": len(ids)}
            row = {"uttid": job["uttid"], "scores": scores}
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()


if __name__ == "__main__":
    main(sys.argv[1:])
