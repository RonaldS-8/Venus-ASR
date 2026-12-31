"""T5 (Chinese with a few English words): slice rule and metrics.

Applied identically to references and hypotheses, and only on T5:

* consecutive single-letter tokens are merged ("p r" -> "pr"), so spelled
  acronyms match their written form;
* English word recall counts reference English words found in the
  hypothesis (bag of words, case already folded);
* English mis-conversion counts reference English words aligned to a Han
  token (written as Chinese or as a transliteration);
* E-WER counts errors on reference English positions plus inserted English
  tokens; the Chinese-part CER does the same for Han tokens.

Spelling variants (color/colour) are not made equivalent.

A lenient English recall (user decision 2026-12-17: plural-type slips are
acceptable for now) also counts a reference word as found when the
hypothesis has it up to a plural/possessive ending (project/projects,
city/cities) or with different spacing (smart phone/smartphone,
lay up/layup). The strict recall is unchanged and stays the main metric.
"""

import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass

from post_common.alignment import align

_EN_RE = re.compile(r"^[a-z]+$")

# Function words and fillers dropped from English hotword targets; frozen
# with the bench.
STOPWORDS = frozenset(
    "a an the of to in on at for and or but is are was be it this that "
    "i you he she we they me my your ok okay yes no so do does did not "
    "um uh uhm hmm mm ah oh eh er huh".split()
)


def is_english(token: str) -> bool:
    return bool(_EN_RE.match(token))


def is_han(token: str) -> bool:
    return len(token) == 1 and "一" <= token <= "鿿"


def merge_spelled_letters(tokens: Sequence[str]) -> list[str]:
    """Join runs of single-letter English tokens into one token."""
    out: list[str] = []
    run: list[str] = []
    for tok in [*tokens, ""]:
        if len(tok) == 1 and is_english(tok):
            run.append(tok)
            continue
        if run:
            out.append("".join(run))
            run = []
        if tok:
            out.append(tok)
    return out


def is_light_mix(
    tokens: Sequence[str], min_en: int = 1, max_en: int = 3, max_ratio: float = 0.3
) -> bool:
    """Mostly Chinese with ``min_en``..``max_en`` English words (spec §2)."""
    if not tokens:
        return False
    n_en = sum(is_english(t) for t in tokens)
    n_han = sum(is_han(t) for t in tokens)
    if n_han == 0:
        return False
    return min_en <= n_en <= max_en and n_en / len(tokens) <= max_ratio


def english_targets(tokens: Sequence[str]) -> list[str]:
    """English hotword targets: >= 2 letters and not a stopword."""
    return [t for t in tokens if is_english(t) and len(t) >= 2 and t not in STOPWORDS]


def lenient_key(word: str) -> str:
    """``word`` without a plural or possessive ending."""
    if len(word) > 4 and word.endswith("ies"):
        return word[:-3] + "y"
    if len(word) > 3 and word.endswith("es") and word[-3] in "sxz":
        return word[:-2]
    if len(word) > 4 and word.endswith(("ches", "shes")):
        return word[:-2]
    if len(word) > 3 and word.endswith("s") and not word.endswith(("ss", "us", "is")):
        return word[:-1]
    return word


def _keys(words: Sequence[str]) -> Counter[str]:
    """Lenient keys of single words and of adjacent pairs joined."""
    keys = Counter(lenient_key(w) for w in words)
    keys.update(lenient_key(a + b) for a, b in zip(words, words[1:], strict=False))
    return keys


def lenient_found(ref_en: Sequence[str], hyp_en: Sequence[str]) -> int:
    """Reference English words found up to plural endings and spacing.

    A reference word counts if its key, or the key of it joined with a
    neighbour (``smart`` + ``phone``), occurs among the hypothesis keys
    (single words and adjacent pairs joined).
    """
    hyp = _keys(hyp_en)
    found = 0
    for i, w in enumerate(ref_en):
        cands = [w]
        if i > 0:
            cands.append(ref_en[i - 1] + w)
        if i + 1 < len(ref_en):
            cands.append(w + ref_en[i + 1])
        if any(hyp[lenient_key(c)] > 0 for c in cands):
            found += 1
    return found


@dataclass(frozen=True)
class CodeSwitchCounts:
    en_ref: int = 0
    en_found: int = 0
    en_to_han: int = 0
    en_errors: int = 0
    han_ref: int = 0
    han_errors: int = 0
    en_found_lenient: int = 0

    @property
    def en_recall(self) -> float:
        if self.en_ref == 0:
            raise ValueError("English recall is undefined with no English words")
        return self.en_found / self.en_ref

    @property
    def en_recall_lenient(self) -> float:
        if self.en_ref == 0:
            raise ValueError("English recall is undefined with no English words")
        return self.en_found_lenient / self.en_ref

    @property
    def en_misconversion(self) -> float:
        if self.en_ref == 0:
            raise ValueError("mis-conversion is undefined with no English words")
        return self.en_to_han / self.en_ref

    @property
    def e_wer(self) -> float:
        if self.en_ref == 0:
            raise ValueError("E-WER is undefined with no English words")
        return self.en_errors / self.en_ref

    @property
    def han_cer(self) -> float:
        if self.han_ref == 0:
            raise ValueError("Chinese-part CER is undefined with no Han tokens")
        return self.han_errors / self.han_ref

    def __add__(self, other: "CodeSwitchCounts") -> "CodeSwitchCounts":
        return CodeSwitchCounts(
            *(a + b for a, b in zip(_fields(self), _fields(other), strict=True))
        )


def _fields(c: CodeSwitchCounts) -> tuple[int, ...]:
    return (
        c.en_ref,
        c.en_found,
        c.en_to_han,
        c.en_errors,
        c.han_ref,
        c.han_errors,
        c.en_found_lenient,
    )


def codeswitch_counts(ref: Sequence[str], hyp: Sequence[str]) -> CodeSwitchCounts:
    """Counts for one sentence; call on merged tokens for both sides."""
    ref_en = Counter(t for t in ref if is_english(t))
    hyp_en = Counter(t for t in hyp if is_english(t))
    found = sum(min(c, hyp_en[w]) for w, c in ref_en.items())
    en_to_han = en_err = han_err = 0
    for r, h in align(ref, hyp):
        if r is None:
            if h is not None and is_english(h):
                en_err += 1
            elif h is not None and is_han(h):
                han_err += 1
            continue
        wrong = h is None or r != h
        if is_english(r):
            en_err += int(wrong)
            en_to_han += int(h is not None and is_han(h))
        elif is_han(r):
            han_err += int(wrong)
    return CodeSwitchCounts(
        en_ref=sum(ref_en.values()),
        en_found=found,
        en_to_han=en_to_han,
        en_errors=en_err,
        han_ref=sum(is_han(t) for t in ref),
        han_errors=han_err,
        en_found_lenient=lenient_found(
            [t for t in ref if is_english(t)], [t for t in hyp if is_english(t)]
        ),
    )
