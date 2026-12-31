"""Shared helpers for Han text: pinyin keys, runs, word cuts, joining tokens.

Every post-ASR stage may import this module; it imports no stage.
"""

from collections.abc import Callable, Iterable, Sequence
from pathlib import Path

from post_common.codeswitch import is_english, is_han
from post_common.name_per import to_syllables

MAX_SPAN = 6
LEXICON_MAX = 6

Key = tuple[str, ...]


def toneless(syllables: Sequence[str]) -> Key:
    return tuple(s.rstrip("012345") for s in syllables)


def word_key(word: str, mode: str) -> Key:
    syl = to_syllables(list(word), is_name=True)
    if mode == "exact":
        return tuple(syl)
    if mode == "tone":
        return toneless(syl)
    raise ValueError(f"unknown mode {mode!r}")


def homophone_groups(words: Iterable[str], cache: dict) -> dict[Key, list[str]]:
    """Exact-homophone groups (two or more Han hotwords) keyed by pinyin."""
    groups: dict[Key, list[str]] = {}
    for w in words:
        if len(w) < 2 or not all(is_han(c) for c in w):
            continue
        k = cache.get(w)
        if k is None:
            k = cache[w] = word_key(w, "exact")
        groups.setdefault(k, [])
        if w not in groups[k]:
            groups[k].append(w)
    return {k: g for k, g in groups.items() if len(g) >= 2}


def han_runs(tokens: Sequence[str]) -> list[tuple[int, int]]:
    runs, start = [], None
    for i, t in enumerate(tokens):
        if is_han(t):
            if start is None:
                start = i
        elif start is not None:
            runs.append((start, i))
            start = None
    if start is not None:
        runs.append((start, len(tokens)))
    return runs


def in_longer_word(text: str, start: int, end: int, lexicon: set[str]) -> bool:
    """True if a longer lexicon word contains or crosses ``text[start:end]``."""
    lo = max(0, start - LEXICON_MAX + 1)
    for a in range(lo, end):
        for b in range(max(a + 2, start + 1), min(len(text), a + LEXICON_MAX) + 1):
            if (a, b) == (start, end) or b <= start or a >= end:
                continue
            if text[a:b] in lexicon:
                return True
    return False


def cuts_a_word(text: str, start: int, end: int, lexicon: set[str]) -> bool:
    """True if ``start`` or ``end`` falls inside a lexicon word. Unlike
    ``in_longer_word``, words that lie wholly inside the span do not count."""
    for edge in (start, end):
        for a in range(max(0, edge - LEXICON_MAX + 1), edge):
            for b in range(edge + 1, min(len(text), a + LEXICON_MAX) + 1):
                if text[a:b] in lexicon:
                    return True
    return False


def detokenize(tokens: Sequence[str]) -> str:
    """Han characters joined directly; a space before each English word."""
    text = ""
    for t in tokens:
        if is_english(t) and text:
            text += " "
        text += t
    return text


def jieba_segmenter() -> Callable[[str], list[str]]:
    import jieba

    jieba.setLogLevel(60)
    return lambda text: list(jieba.cut(text, HMM=True))


def jieba_words() -> list[tuple[str, int]]:
    import jieba

    path = Path(jieba.__file__).parent / "dict.txt"
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) >= 2:
            rows.append((parts[0], int(parts[1])))
    return rows


def jieba_lexicon() -> set[str]:
    return {w for w, _ in jieba_words()}
