"""Where a later text writes a listed name over something else.

Shared by the stages that judge such edits; reads no files and imports no
stage. ``base`` is the text decoded without hotwords, ``hyp`` a later text.
"""

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from difflib import SequenceMatcher

from post_common.codeswitch import is_han
from post_common.han_text import word_key
from post_common.text_norm import tokenize

Opcode = tuple[str, int, int, int, int]


@dataclass(frozen=True)
class NameEdit:
    """``hyp[start:end]`` is ``name``; ``base[base_start:base_end]`` is what
    the first pass had there (``heard``, may be empty)."""

    name: str
    heard: str
    start: int
    end: int
    base_start: int
    base_end: int


def opcodes(base: Sequence[str], hyp: Sequence[str]) -> list[Opcode]:
    return SequenceMatcher(None, base, hyp, autojunk=False).get_opcodes()


def occurrences(
    tokens: Sequence[str], words: Iterable[str]
) -> list[tuple[int, int, str]]:
    """Listed words in ``tokens`` as (start, end, word), longest first and
    without overlaps, in text order."""
    keys = {tuple(tokenize(w)): w for w in words}
    keys.pop((), None)
    taken = [False] * len(tokens)
    out = []
    for key in sorted(keys, key=lambda k: (-len(k), k)):
        n = len(key)
        for i in range(len(tokens) - n + 1):
            if tuple(tokens[i : i + n]) == key and not any(taken[i : i + n]):
                taken[i : i + n] = [True] * n
                out.append((i, i + n, keys[key]))
    return sorted(out)


def _to_base(ops: Sequence[Opcode], j: int, end: bool) -> int:
    """Base position matching boundary ``j`` of ``hyp``."""
    for tag, i1, i2, j1, j2 in ops:
        if (j1 < j <= j2) if end else (j1 <= j < j2):
            if tag == "equal" or i2 - i1 == j2 - j1:
                return i1 + j - j1
            return i2 if end else i1
    raise ValueError(f"position {j} outside the alignment")


def name_edits(
    base: Sequence[str], hyp: Sequence[str], hotwords: Iterable[str]
) -> list[NameEdit]:
    """Listed names of ``hyp`` that ``base`` does not have at that place."""
    ops = opcodes(base, hyp)
    out = []
    for s, e, w in occurrences(hyp, hotwords):
        bs, be = _to_base(ops, s, False), _to_base(ops, e, True)
        if list(base[bs:be]) != list(hyp[s:e]):
            out.append(NameEdit(w, "".join(base[bs:be]), s, e, bs, be))
    return out


@dataclass(frozen=True)
class UndoBlock:
    """What has to change together to take ``edits`` back: ``hyp[start:end]``
    becomes ``base[base_start:base_end]``."""

    edits: tuple[NameEdit, ...]
    start: int
    end: int
    base_start: int
    base_end: int


def undo_blocks(
    base: Sequence[str], hyp: Sequence[str], edits: Iterable[NameEdit]
) -> list[UndoBlock]:
    """``edits`` (in text order) as pieces that can be undone one by one.

    In a replaced block of unequal lengths every name is matched to the whole
    ``base`` block, so the whole ``hyp`` block goes back, once, however many
    names it holds.
    """
    uneven = [
        (j1, j2)
        for tag, i1, i2, j1, j2 in opcodes(base, hyp)
        if tag == "replace" and i2 - i1 != j2 - j1
    ]
    out: list[UndoBlock] = []
    for e in edits:
        start, end = e.start, e.end
        if e.base_end > e.base_start:
            start = next((a for a, z in uneven if a <= start < z), start)
            end = next((z for a, z in uneven if a < end <= z), end)
        b = UndoBlock((e,), start, end, e.base_start, e.base_end)
        if out and (start < out[-1].end or e.base_start < out[-1].base_end):
            last = out.pop()
            b = UndoBlock(
                (*last.edits, e),
                last.start,
                max(last.end, end),
                last.base_start,
                max(last.base_end, e.base_end),
            )
        out.append(b)
    return out


def sounds_same(a: str, b: str) -> bool:
    """True if two Han strings have the same pinyin, tones included."""
    if len(a) != len(b) or not a or not all(is_han(c) for c in a + b):
        return False
    return word_key(a, "exact") == word_key(b, "exact")
