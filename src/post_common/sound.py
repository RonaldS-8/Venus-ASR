"""How alike two Han spans sound. Shared helper; imports no stage."""

from collections.abc import Sequence

from post_common.han_text import toneless
from post_common.name_per import to_syllables

INITIALS = "zh ch sh b p m f d t n l g k h j q x r z c s y w".split()
# Confusable pairs from accents and dialects.
FUZZY_INITIALS = frozenset(
    frozenset(p)
    for p in (("z", "zh"), ("c", "ch"), ("s", "sh"), ("n", "l"), ("f", "h"), ("r", "l"))
)
FUZZY_FINALS = frozenset(
    frozenset(p)
    for p in (
        ("an", "ang"),
        ("en", "eng"),
        ("in", "ing"),
        ("ian", "iang"),
        ("uan", "uang"),
    )
)


def _split(syllable: str) -> tuple[str, str]:
    for i in INITIALS:
        if syllable.startswith(i):
            return i, syllable[len(i) :]
    return "", syllable


def sound_distance(a: Sequence[str], b: Sequence[str]) -> float:
    """Edit distance of two Han spans in toneless syllables, 0 to 1. Two
    syllables sharing the initial or the final are half as far apart."""
    x, y = (toneless(to_syllables(list(s), is_name=False)) for s in (a, b))
    if not x or not y:
        return 1.0
    row = [float(j) for j in range(len(y) + 1)]
    for i, p in enumerate(x, 1):
        new = [float(i)]
        for j, q in enumerate(y, 1):
            (pi, pf), (qi, qf) = _split(p), _split(q)
            cost = 0.0 if p == q else 0.5 if pi == qi or pf == qf else 1.0
            new.append(min(row[j] + 1, new[-1] + 1, row[j - 1] + cost))
        row = new
    return row[-1] / max(len(x), len(y))


def confusable(a: str, b: str) -> bool:
    """Whether two different toneless syllables differ only in one initial or
    one final that speakers mix up (zh/z, n/l, an/ang ...)."""
    (ai, af), (bi, bf) = _split(a), _split(b)
    if ai == bi:
        return frozenset((af, bf)) in FUZZY_FINALS
    return af == bf and frozenset((ai, bi)) in FUZZY_INITIALS
