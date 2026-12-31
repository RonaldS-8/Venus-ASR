"""Name-PER: pronunciation-level error rate on reference name spans.

Each reference name span is mapped to the hypothesis tokens aligned to it
(insertions strictly inside the span included, boundary insertions
excluded). Both sides are converted to toned pinyin syllables and the
syllable edit distance is accumulated, so homophone characters count as
correct while wrong initials, finals or tones count as errors.
"""

from collections.abc import Sequence
from dataclasses import dataclass

from pypinyin import Style, pinyin
from pypinyin.constants import PHRASES_DICT

from post_common.alignment import align

# Surname readings for common polyphonic surnames (TONE3 style). Applied to
# the first character of a name that is not a known pypinyin phrase, so
# transliterated foreign names in the phrase dictionary keep their reading.
SURNAME_READINGS: dict[str, str] = {
    "单": "shan4",
    "仇": "qiu2",
    "曾": "zeng1",
    "解": "xie4",
    "区": "ou1",
    "查": "zha1",
    "朴": "piao2",
    "盖": "ge3",
    "华": "hua4",
    "任": "ren2",
    "种": "chong2",
    "繁": "po2",
    "员": "yun4",
    "召": "shao4",
    "秘": "bi4",
    "覃": "qin2",
    "缪": "miao4",
    "莘": "shen1",
    "隗": "wei3",
    "宓": "fu2",
    "那": "na1",
    "柏": "bai3",
    "翟": "zhai2",
    "贾": "jia3",
    "薄": "bo2",
    "纪": "ji3",
    "燕": "yan1",
    "折": "she2",
    "卜": "bu3",
    "冼": "xian3",
}


def to_syllables(tokens: Sequence[str], is_name: bool = True) -> list[str]:
    """Toned pinyin (TONE3, neutral tone as 5) for ``tokens``."""
    text = "".join(tokens)
    if not text:
        return []
    syllables = [
        item[0] for item in pinyin(text, style=Style.TONE3, neutral_tone_with_five=True)
    ]
    first = text[0]
    if is_name and text not in PHRASES_DICT and first in SURNAME_READINGS:
        syllables[0] = SURNAME_READINGS[first]
    return syllables


def aligned_hyp_span(
    ref: Sequence[str], hyp: Sequence[str], start: int, end: int
) -> list[str]:
    """Hypothesis tokens aligned to ``ref[start:end]``."""
    if not 0 <= start < end <= len(ref):
        raise ValueError(f"bad span [{start}, {end}) for length {len(ref)}")
    out: list[str] = []
    ri = 0
    for r, h in align(ref, hyp):
        if r is None:
            if start < ri < end and h is not None:
                out.append(h)
            continue
        if start <= ri < end and h is not None:
            out.append(h)
        ri += 1
    return out


@dataclass(frozen=True)
class NamePerCounts:
    """Syllable edit errors against ``ref_syllables`` reference syllables."""

    errors: int = 0
    ref_syllables: int = 0
    names: int = 0
    names_exact_pron: int = 0

    @property
    def name_per(self) -> float:
        if self.ref_syllables == 0:
            raise ValueError("Name-PER is undefined with no reference names")
        return self.errors / self.ref_syllables

    @property
    def pron_accuracy(self) -> float:
        if self.names == 0:
            raise ValueError("pronunciation accuracy is undefined with no names")
        return self.names_exact_pron / self.names

    def __add__(self, other: "NamePerCounts") -> "NamePerCounts":
        return NamePerCounts(
            self.errors + other.errors,
            self.ref_syllables + other.ref_syllables,
            self.names + other.names,
            self.names_exact_pron + other.names_exact_pron,
        )


def _syllable_distance(ref: Sequence[str], hyp: Sequence[str]) -> int:
    return sum(1 for r, h in align(ref, hyp) if r != h)


def name_per_counts(
    ref: Sequence[str], hyp: Sequence[str], spans: Sequence[tuple[int, int]]
) -> NamePerCounts:
    """Name-PER counts for the reference name ``spans`` of one sentence."""
    total = NamePerCounts()
    for start, end in spans:
        ref_syl = to_syllables(ref[start:end])
        hyp_syl = to_syllables(aligned_hyp_span(ref, hyp, start, end))
        dist = _syllable_distance(ref_syl, hyp_syl)
        total = total + NamePerCounts(dist, len(ref_syl), 1, int(dist == 0))
    return total
