"""Text normalization and tokenization shared by references and hypotheses.

Rules (applied identically to both sides):

* NFKC, which folds full-width letters/digits to half-width;
* lowercase;
* punctuation, symbols and separators become spaces;
* CJK characters are single tokens, Latin/digit runs are word tokens,
  so a pure-Chinese corpus yields character error rate (CER) and a
  code-switched one yields mixed error rate (MER).

Numbers are not converted: AISHELL-1 references use Chinese numerals and
the plan requires inverse text normalization to be off on the model side.
"""

import re
import unicodedata

_WORD_RE = re.compile(r"[a-z0-9]+|[^\sa-z0-9]")


def _is_separator(ch: str) -> bool:
    category = unicodedata.category(ch)
    return category[0] in ("P", "S", "Z", "C")


def normalize_text(text: str) -> str:
    """Return ``text`` folded, lowercased, with punctuation turned into spaces."""
    folded = unicodedata.normalize("NFKC", text).lower()
    spaced = "".join(" " if _is_separator(ch) else ch for ch in folded)
    return " ".join(spaced.split())


def tokenize(text: str) -> list[str]:
    """Normalize ``text`` and split it into scoring tokens."""
    return _WORD_RE.findall(normalize_text(text))


def token_spans(text: str) -> list[tuple[int, int]]:
    """Where each token of ``tokenize(text)`` stands in ``text`` itself."""
    folded, origin = "", []
    for i, ch in enumerate(text):
        piece = "".join(
            " " if _is_separator(c) else c
            for c in unicodedata.normalize("NFKC", ch).lower()
        )
        folded += piece
        origin += [i] * len(piece)
    return [
        (origin[m.start()], origin[m.end() - 1] + 1) for m in _WORD_RE.finditer(folded)
    ]
