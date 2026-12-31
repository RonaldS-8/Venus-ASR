"""Shared phoneme space for Chinese pinyin and English words (E1).

Chinese syllables map from pinyin initial/final to ARPAbet phones; English
words go through G2P (CMUdict first, g2p_en's neural model for words it
lacks). A hotword such as ``tony`` can then be matched against a first pass
that transliterated it as 托尼, and ``software`` against a misheard ``sofa``.
"""

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass

VOWELS = frozenset("AA AE AH AO AW AY EH ER EY IH IY OW OY UH UW".split())
CONSONANTS = frozenset(
    "B CH D DH F G HH JH K L M N NG P R S SH T TH V W Y Z ZH".split()
)

PINYIN_INITIALS: dict[str, tuple[str, ...]] = {
    "b": ("B",),
    "p": ("P",),
    "m": ("M",),
    "f": ("F",),
    "d": ("D",),
    "t": ("T",),
    "n": ("N",),
    "l": ("L",),
    "g": ("G",),
    "k": ("K",),
    "h": ("HH",),
    "j": ("JH",),
    "q": ("CH",),
    "x": ("SH",),
    "zh": ("JH",),
    "ch": ("CH",),
    "sh": ("SH",),
    "r": ("R",),
    "z": ("Z",),
    "c": ("T", "S"),
    "s": ("S",),
    "y": ("Y",),
    "w": ("W",),
    "": (),
}
PINYIN_FINALS: dict[str, tuple[str, ...]] = {
    "a": ("AA",),
    "o": ("AO",),
    "e": ("AH",),
    "i": ("IY",),
    "u": ("UW",),
    "v": ("UW",),
    "ai": ("AY",),
    "ei": ("EY",),
    "ao": ("AW",),
    "ou": ("OW",),
    "an": ("AA", "N"),
    "en": ("AH", "N"),
    "ang": ("AA", "NG"),
    "eng": ("AH", "NG"),
    "ong": ("UH", "NG"),
    "er": ("ER",),
    "ia": ("Y", "AA"),
    "ie": ("Y", "EH"),
    "iao": ("Y", "AW"),
    "iu": ("Y", "OW"),
    "ian": ("Y", "EH", "N"),
    "in": ("IY", "N"),
    "iang": ("Y", "AA", "NG"),
    "ing": ("IY", "NG"),
    "iong": ("Y", "UH", "NG"),
    "ua": ("W", "AA"),
    "uo": ("W", "AO"),
    "uai": ("W", "AY"),
    "ui": ("W", "EY"),
    "uan": ("W", "AA", "N"),
    "un": ("W", "AH", "N"),
    "uang": ("W", "AA", "NG"),
    "ue": ("Y", "EH"),
    "ve": ("Y", "EH"),
    "van": ("Y", "EH", "N"),
    "vn": ("Y", "UW", "N"),
    # Interjections such as 嗯 / 呣 / 噷 / 欸.
    "n": ("N",),
    "ng": ("NG",),
    "m": ("M",),
    "hm": ("HH", "M"),
    "hng": ("HH", "NG"),
    "ê": ("EH",),
}
# Finals that read differently after some initials.
APICAL = frozenset("zh ch sh r z c s".split())
PALATAL = frozenset("j q x y".split())
AFTER_Y = {"e": ("EH",), "an": ("EH", "N"), "i": ("IY",)}

# Extra hypothesis phones that cost VOWEL_INSERT_COST instead of GAP_COST.
SOFT = VOWELS | {"W", "Y"}
NEAR = 0.4
VOWEL_COST = 0.6
GAP_COST = 1.0
VOWEL_INSERT_COST = 0.5
_NEAR_PAIRS = (
    ("P", "B"), ("T", "D"), ("K", "G"), ("F", "V"), ("S", "Z"), ("SH", "ZH"),
    ("CH", "JH"), ("TH", "DH"), ("S", "SH"), ("Z", "ZH"), ("TH", "S"),
    ("DH", "Z"), ("DH", "D"), ("TH", "F"), ("L", "R"), ("N", "NG"), ("M", "N"),
    ("L", "N"), ("W", "V"), ("HH", "F"), ("CH", "SH"), ("JH", "ZH"),
    ("L", "ER"), ("R", "ER"), ("Y", "IY"), ("W", "UW"),
    ("AA", "AH"), ("AA", "AO"), ("AA", "AE"), ("AH", "AO"), ("AH", "AE"),
    ("AE", "EH"), ("EH", "EY"), ("EH", "IH"), ("IH", "IY"), ("UH", "UW"),
    ("OW", "AO"), ("OW", "UH"), ("ER", "AH"), ("AY", "AA"), ("AY", "AE"),
    ("AW", "AA"), ("AW", "AO"), ("OY", "AO"), ("EY", "IY"),
)  # fmt: skip
NEAR_PAIRS = frozenset(frozenset(p) for p in _NEAR_PAIRS)


def syllable_phones(initial: str, final: str) -> tuple[str, ...]:
    """ARPAbet phones of one pinyin syllable given its initial and final."""
    if initial not in PINYIN_INITIALS:
        raise ValueError(f"unknown pinyin initial {initial!r}")
    if initial in APICAL and final == "i":
        fin: tuple[str, ...] = ("IH",)
    elif initial == "y" and final in AFTER_Y:
        fin = AFTER_Y[final]
    elif initial in PALATAL and final in ("u", "un", "uan", "ue"):
        fin = PINYIN_FINALS[{"u": "v", "un": "vn", "uan": "van", "ue": "ve"}[final]]
    elif final in PINYIN_FINALS:
        fin = PINYIN_FINALS[final]
    else:
        raise ValueError(f"unknown pinyin final {final!r} after {initial!r}")
    return PINYIN_INITIALS[initial] + fin


def phone_cost(a: str, b: str) -> float:
    """Substitution cost in [0, 1] between two ARPAbet phones."""
    if a == b:
        return 0.0
    if frozenset((a, b)) in NEAR_PAIRS:
        return NEAR
    if a in VOWELS and b in VOWELS:
        return VOWEL_COST
    return 1.0


@dataclass(frozen=True)
class PhoneSeq:
    """Phones of a hypothesis plus where its syllables or words start/end."""

    phones: tuple[str, ...]
    starts: frozenset[int]
    ends: frozenset[int]

    @classmethod
    def join(cls, pieces: Iterable[Sequence[str]]) -> "PhoneSeq":
        """Concatenate per-syllable or per-word phone pieces."""
        phones: list[str] = []
        starts: set[int] = set()
        ends: set[int] = set()
        for piece in pieces:
            if not piece:
                raise ValueError("empty phone piece")
            starts.add(len(phones))
            phones.extend(piece)
            ends.add(len(phones))
        return cls(tuple(phones), frozenset(starts), frozenset(ends))


def phone_distance(word: Sequence[str], hyp: PhoneSeq) -> float:
    """Best alignment cost of ``word`` inside ``hyp``, per word phone.

    The match must start and end on a syllable/word boundary of ``hyp``, so
    a word cannot borrow half a syllable. A word phone with no partner costs
    ``GAP_COST``; an extra hypothesis vowel or glide costs less, since
    Chinese transliteration adds them to make syllables (托 = T W AO).
    Empty ``hyp`` gives 1.0.
    """
    if not word:
        raise ValueError("word has no phones")
    if not hyp.phones:
        return 1.0
    inf = float("inf")
    ins = [VOWEL_INSERT_COST if h in SOFT else GAP_COST for h in hyp.phones]
    prev = [0.0 if j in hyp.starts else inf for j in range(len(hyp.phones) + 1)]
    for w in word:
        cur = [inf]
        for j, h in enumerate(hyp.phones, 1):
            cur.append(
                min(
                    prev[j - 1] + phone_cost(w, h),
                    prev[j] + GAP_COST,
                    cur[j - 1] + ins[j - 1],
                )
            )
        prev = cur
    return min(min(prev[j] for j in hyp.ends) / len(word), 1.0)


Lookup = Callable[[str], Sequence[str]]


def _g2p_en_lookup() -> Lookup:
    from g2p_en import G2p  # imported lazily: heavy, needs NLTK cmudict

    g2p = G2p()

    def lookup(word: str) -> Sequence[str]:
        prons = g2p.cmu.get(word)
        return prons[0] if prons else g2p.predict(word)

    return lookup


class EnglishG2p:
    """Cached English word to stress-free ARPAbet phones."""

    def __init__(self, lookup: Lookup | None = None) -> None:
        self._lookup = lookup if lookup is not None else _g2p_en_lookup()
        self._cache: dict[str, tuple[str, ...]] = {}

    def __call__(self, word: str) -> tuple[str, ...]:
        key = word.lower()
        if key not in self._cache:
            phones = tuple(p.rstrip("012") for p in self._lookup(key))
            phones = tuple(p for p in phones if p.strip())
            unknown = [p for p in phones if p not in VOWELS and p not in CONSONANTS]
            if not phones or unknown:
                raise ValueError(f"G2P gave {phones!r} for {word!r}")
            self._cache[key] = phones
        return self._cache[key]
