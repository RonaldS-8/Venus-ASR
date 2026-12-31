"""Copy punctuation from the second recogniser's text. No character changes.

The main recogniser writes none. Both texts are aligned token by token; a mark
of the other text is copied when the token before it is the same in both. The
mark that ends the other text also ends the result.

Input: result files of the text and of the punctuated one. Output: the results
with the new ``text``. A text that has marks already is refused, because they
would be doubled.
"""

import argparse
import json
import sys
from pathlib import Path

from post_common.name_edits import opcodes
from post_common.runio import read_results
from post_common.text_norm import token_spans, tokenize

MARKS = "，。？！、；："


def punctuate(text: str, other: str) -> str:
    """``text`` with the marks of ``other``."""
    if any(c in MARKS for c in text):
        raise ValueError(f"already punctuated: {text!r}")
    a, b = tokenize(text), tokenize(other)
    spans, theirs = token_spans(text), token_spans(other)
    if not a or not b:
        return text
    marks: dict[int, str] = {}
    for tag, i1, i2, j1, _ in opcodes(a, b):
        if tag != "equal":
            continue
        for k in range(i2 - i1):
            j = j1 + k
            end = theirs[j + 1][0] if j + 1 < len(b) else len(other)
            found = [c for c in other[theirs[j][1] : end] if c in MARKS]
            if found:
                marks[i1 + k] = found[0]
    last = [c for c in other[theirs[-1][1] :] if c in MARKS]
    if last:
        marks[len(a) - 1] = last[0]
    out, pos = "", 0
    for i, (_, end) in enumerate(spans):
        out += text[pos:end]
        pos = end
        if i in marks:
            out += marks[i]
            while pos < len(text) and text[pos] == " ":
                pos += 1
    return out + text[pos:]


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--results", type=Path, required=True)
    p.add_argument("--other", type=Path, required=True, help="punctuated text")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args(argv)
    results, other = read_results(a.results), read_results(a.other)
    if missing := results.keys() - other.keys():
        raise ValueError(f"--other lacks {len(missing)} utterances")
    with a.out.open("w", encoding="utf-8", newline="\n") as f:
        for u, r in results.items():
            row = {**r, "text": punctuate(r["text"], other[u]["text"])}
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(json.dumps({"utterances": len(results)}))


if __name__ == "__main__":
    main(sys.argv[1:])
