"""Carry one change of a sentence over to a later version of that sentence."""

from post_common.text_norm import tokenize
from post_common.write_back import write_back


def merge_change(original: str, current: str, changed: str) -> str:
    """Apply to ``current`` the one change that turns ``original`` to ``changed``.

    Changes must be applied left to right: what follows the place is still as
    in ``original``. A place that cannot be found raises.
    """
    a, b, c = tokenize(original), tokenize(changed), tokenize(current)
    head = 0
    while head < min(len(a), len(b)) and a[head] == b[head]:
        head += 1
    tail = 0
    while tail < min(len(a), len(b)) - head and a[-1 - tail] == b[-1 - tail]:
        tail += 1
    end = len(c) - tail
    start = end - (len(a) - tail - head)
    if c[start:end] != a[head : len(a) - tail]:
        raise ValueError(f"cannot place the change in {current!r}")
    return write_back(current, [*c[:start], *b[head : len(b) - tail], *c[end:]])
