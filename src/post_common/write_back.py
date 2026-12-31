"""Write edited tokens into the text they came from.

The stages compare and edit ``tokenize(text)``, which has no punctuation,
percent signs or decimal points. ``write_back`` changes only the places that
were edited, so ``1.6公里`` does not become ``16公里`` because a name elsewhere
in the sentence was corrected. Reads no files and imports no stage.
"""

from collections.abc import Sequence
from difflib import SequenceMatcher

from post_common.text_norm import token_spans, tokenize


def _word(ch: str) -> bool:
    return ch.isascii() and ch.isalnum()


def _join(left: str, right: str) -> str:
    """``left + right``, with a space where two words or numbers would fuse."""
    fuse = left and right and _word(left[-1]) and _word(right[0])
    return f"{left} {right}" if fuse else left + right


def _spell(piece: Sequence[str], source: str) -> str:
    """``piece`` as ``source`` writes it (1.6, not 1 6), else joined."""
    words, n = tokenize(source), len(piece)
    for i in range(len(words) - n + 1):
        if words[i : i + n] == list(piece):
            spans = token_spans(source)
            return source[spans[i][0] : spans[i + n - 1][1]]
    out = ""
    for word in piece:
        out = _join(out, word)
    return out


def write_back(text: str, tokens: Sequence[str], source: str = "") -> str:
    """``text`` changed so that it tokenizes to ``tokens``; the rest is kept.

    ``source`` is the text the new tokens were taken from, if there is one
    (an undo takes them from the draft).
    """
    old, spans = tokenize(text), token_spans(text)
    out, end = "", 0
    ops = SequenceMatcher(None, old, list(tokens), autojunk=False).get_opcodes()
    for tag, i1, i2, j1, j2 in ops:
        if tag == "equal":
            continue
        start = spans[i1][0] if i1 < i2 else (spans[i1 - 1][1] if i1 else 0)
        new = _spell(tokens[j1:j2], source) if j1 < j2 else ""
        out = _join(_join(out, text[end:start]), new)
        end = spans[i2 - 1][1] if i1 < i2 else start
    return _join(out, text[end:])
