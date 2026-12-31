"""Edit-distance alignment and error counting on token sequences."""

from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import kaldialign

# kaldialign needs an epsilon symbol that cannot occur in real tokens.
_EPS = "\u0000"

AlignedPair = tuple[str | None, str | None]


@dataclass(frozen=True)
class ErrorCounts:
    """Substitutions, deletions and insertions against ``ref_len`` tokens."""

    ref_len: int = 0
    sub: int = 0
    dele: int = 0
    ins: int = 0
    sentences: int = 0
    wrong_sentences: int = 0

    @property
    def errors(self) -> int:
        return self.sub + self.dele + self.ins

    @property
    def error_rate(self) -> float:
        if self.ref_len == 0:
            raise ValueError("error rate is undefined for an empty reference")
        return self.errors / self.ref_len

    @property
    def sentence_error_rate(self) -> float:
        if self.sentences == 0:
            raise ValueError("sentence error rate is undefined for zero sentences")
        return self.wrong_sentences / self.sentences

    def __add__(self, other: "ErrorCounts") -> "ErrorCounts":
        return ErrorCounts(
            ref_len=self.ref_len + other.ref_len,
            sub=self.sub + other.sub,
            dele=self.dele + other.dele,
            ins=self.ins + other.ins,
            sentences=self.sentences + other.sentences,
            wrong_sentences=self.wrong_sentences + other.wrong_sentences,
        )


def align(ref: Sequence[str], hyp: Sequence[str]) -> list[AlignedPair]:
    """Return a minimum-edit alignment; ``None`` marks an inserted/deleted side."""
    if _EPS in ref or _EPS in hyp:
        raise ValueError("tokens must not contain the NUL epsilon symbol")
    pairs = kaldialign.align(list(ref), list(hyp), _EPS)
    return [(None if r == _EPS else r, None if h == _EPS else h) for r, h in pairs]


def count_errors(ref: Sequence[str], hyp: Sequence[str]) -> ErrorCounts:
    """Count S/D/I for one sentence."""
    sub = dele = ins = 0
    for r, h in align(ref, hyp):
        if r is None:
            ins += 1
        elif h is None:
            dele += 1
        elif r != h:
            sub += 1
    wrong = int(sub + dele + ins > 0)
    return ErrorCounts(len(ref), sub, dele, ins, 1, wrong)


def corpus_errors(pairs: Iterable[tuple[Sequence[str], Sequence[str]]]) -> ErrorCounts:
    """Sum sentence counts; the corpus rate is total errors over total tokens."""
    total = ErrorCounts()
    for ref, hyp in pairs:
        total = total + count_errors(ref, hyp)
    return total
