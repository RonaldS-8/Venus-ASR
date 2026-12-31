"""Send llm_pick jobs to a local llama-server (OpenAI-compatible), stdlib only.

Each job ``{"uttid", "options", "prompt"}`` gets one chat completion at
temperature 0; the raw answer and the wall time are written per job.
Thinking is disabled through ``chat_template_kwargs`` where supported.
With ``--constrain`` the answer is restricted by a GBNF grammar to one
candidate letter (llama.cpp ``grammar`` field), so it is always parseable.
With ``--logprobs`` the first-token log-probabilities of the candidate
letters are kept too (``letter_logprobs``), for order-averaged scoring.
With ``--resume`` the jobs already answered in ``--out`` are skipped; a last
line cut off by a crash is dropped and asked again.
"""

import argparse
import json
import string
import sys
import time
import urllib.request
from pathlib import Path


def letter_grammar(n: int) -> str:
    """GBNF accepting exactly one of the first ``n`` capital letters."""
    if not 1 <= n <= len(string.ascii_uppercase):
        raise ValueError(f"cannot constrain to {n} candidates")
    return "root ::= " + " | ".join(f'"{c}"' for c in string.ascii_uppercase[:n])


def letter_logprobs(choice: dict, n: int) -> dict[str, float]:
    """First-token log-probabilities of the first ``n`` capital letters."""
    letters = set(string.ascii_uppercase[:n])
    content = (choice.get("logprobs") or {}).get("content") or []
    if not content:
        raise ValueError("server returned no logprobs")
    return {
        t["token"]: t["logprob"]
        for t in content[0].get("top_logprobs", [])
        if t["token"] in letters
    }


def ask(
    url: str,
    prompt: str,
    max_tokens: int,
    grammar: str | None = None,
    logprobs: bool = False,
) -> dict:
    payload: dict = {
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0,
        "max_tokens": max_tokens,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    if grammar is not None:
        payload["grammar"] = grammar
    if logprobs:
        payload["logprobs"] = True
        payload["top_logprobs"] = 20
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url, data=body, headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=300) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return data["choices"][0]


def answered(path: Path) -> set[str]:
    """Uttids with a whole line in ``path``; a cut-off last line is removed."""
    if not path.exists():
        return set()
    data = path.read_bytes()
    # power loss can leave a torn line or a run of NUL bytes at the end
    whole = data.split(b"\0", 1)[0]
    whole = whole[: whole.rfind(b"\n") + 1]
    if whole != data:
        path.write_bytes(whole)
    return {json.loads(x)["uttid"] for x in whole.decode("utf-8").splitlines() if x}


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--jobs", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--url", default="http://127.0.0.1:18080/v1/chat/completions")
    p.add_argument("--max-tokens", type=int, default=8)
    p.add_argument(
        "--constrain", action="store_true", help="grammar: one candidate letter"
    )
    p.add_argument(
        "--logprobs", action="store_true", help="keep candidate letter logprobs"
    )
    p.add_argument("--resume", action="store_true", help="skip answered jobs")
    args = p.parse_args(argv)
    jobs = [
        json.loads(line)
        for line in args.jobs.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if args.resume:
        done = answered(args.out)
        jobs = [j for j in jobs if j["uttid"] not in done]
    with args.out.open("a" if args.resume else "w", encoding="utf-8") as f:
        for job in jobs:
            start = time.perf_counter()
            grammar = letter_grammar(len(job["options"])) if args.constrain else None
            choice = ask(
                args.url, job["prompt"], args.max_tokens, grammar, args.logprobs
            )
            row = {
                "uttid": job["uttid"],
                "options": job["options"],
                "keep_index": job.get("keep_index", 0),
                "answer": choice["message"]["content"],
                "llm_s": round(time.perf_counter() - start, 4),
            }
            if args.logprobs:
                row["letter_logprobs"] = letter_logprobs(choice, len(job["options"]))
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()


if __name__ == "__main__":
    main(sys.argv[1:])
