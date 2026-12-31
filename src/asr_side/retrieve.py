"""Pronunciation retrieval of top-K hotwords from a large list.

Two-pass decoding: the first pass decodes without hotwords; this module
turns that hypothesis and every hotword into pronunciation units (toned
pinyin syllables for Chinese, lowercase words for English), finds each
hotword's best local match inside the hypothesis, and keeps the K closest
words under a distance threshold. The second pass injects only those.

With ``--en-max-dist`` (E1), English hotwords are also matched in a shared
ARPAbet phoneme space (see ``phonemes``), so a first pass that wrote
``sofa`` or 托尼 can still retrieve ``software`` or ``tony``. Matches on the
hypothesis's English words use ``--en-max-dist``; matches that may land on
Chinese characters (transliteration) use the stricter ``--en-zh-max-dist``,
since Chinese-only sentences otherwise pull in English words. Words with
fewer than ``--en-min-phones`` phones use the spelling match only.

``lists`` writes the per-utterance top-K lists from first-pass results.
Recall against reference names is measured in ``name_bench.retrieve_eval``.
"""

import argparse
import json
import sys
import time
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

from asr_side.phonemes import (
    EnglishG2p,
    PhoneSeq,
    phone_distance,
    syllable_phones,
)
from post_common.codeswitch import is_english, merge_spelled_letters
from post_common.name_per import to_syllables
from post_common.runio import read_hotword_lists, read_results
from post_common.sound import FUZZY_FINALS, FUZZY_INITIALS
from post_common.text_norm import tokenize

INITIALS = "zh ch sh b p m f d t n l g k h j q x r z c s y w".split()
INITIAL_COST = 0.5
FINAL_COST = 0.5
FUZZY_FACTOR = 0.5
TONE_COST = 0.1
GAP_COST = 1.0
EN_PHONETIC = str.maketrans("ckqzvdbp", "kkksftpp")


@dataclass(frozen=True)
class Unit:
    """One pronunciation unit: a toned syllable or an English word."""

    initial: str
    final: str
    tone: str
    english: bool = False


def split_syllable(syllable: str) -> Unit:
    """Split a TONE3 syllable such as ``zhang1`` into its parts."""
    tone = syllable[-1] if syllable[-1].isdigit() else "5"
    body = syllable.rstrip("0123456789")
    for ini in INITIALS:
        if body.startswith(ini) and len(body) > len(ini):
            return Unit(ini, body[len(ini) :], tone)
    return Unit("", body, tone)


def to_units(text: str, is_name: bool = False) -> list[Unit]:
    """Pronunciation units for ``text``; Han runs go through pinyin."""
    units: list[Unit] = []
    han: list[str] = []

    def flush() -> None:
        if han:
            units.extend(split_syllable(s) for s in to_syllables(han, is_name))
            han.clear()

    for tok in merge_spelled_letters(tokenize(text)):
        if is_english(tok) or tok.isdigit():
            flush()
            units.append(Unit("", tok, "", english=True))
        else:
            han.append(tok)
    flush()
    return units


def _edit(a: str, b: str) -> int:
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def _en_key(word: str) -> str:
    """Crude phonetic key: map similar consonants, drop later vowels."""
    w = word.translate(EN_PHONETIC)
    key = w[:1] + "".join(c for c in w[1:] if c not in "aeiouyhw")
    return "".join(c for i, c in enumerate(key) if i == 0 or c != key[i - 1])


def _part_cost(a: str, b: str, fuzzy: frozenset[frozenset[str]], cost: float) -> float:
    if a == b:
        return 0.0
    return cost * FUZZY_FACTOR if frozenset((a, b)) in fuzzy else cost


def unit_cost(a: Unit, b: Unit) -> float:
    """Substitution cost in [0, 1] between two units."""
    if a.english or b.english:
        if not (a.english and b.english):
            return 1.0
        x, y = a.final, b.final
        spell = _edit(x, y) / max(len(x), len(y))
        kx, ky = _en_key(x), _en_key(y)
        sound = _edit(kx, ky) / max(len(kx), len(ky), 1)
        return min(spell, sound)
    c = _part_cost(a.initial, b.initial, FUZZY_INITIALS, INITIAL_COST)
    c += _part_cost(a.final, b.final, FUZZY_FINALS, FINAL_COST)
    if a.tone != b.tone:
        c += TONE_COST
    return min(c, 1.0)


def match_distance(word: Sequence[Unit], hyp: Sequence[Unit]) -> float:
    """Best local alignment cost of ``word`` inside ``hyp``, per word unit.

    Free start and end in ``hyp``; gaps cost ``GAP_COST``. An empty
    hypothesis gives 1.0 (no match).
    """
    if not word:
        raise ValueError("word has no pronunciation units")
    if not hyp:
        return 1.0
    prev = [0.0] * (len(hyp) + 1)
    for i, w in enumerate(word, 1):
        cur = [i * GAP_COST]
        for j, h in enumerate(hyp, 1):
            cur.append(
                min(
                    prev[j - 1] + unit_cost(w, h),
                    prev[j] + GAP_COST,
                    cur[j - 1] + GAP_COST,
                )
            )
        prev = cur
    return min(prev) / len(word)


class Retriever:
    """Caches word pronunciations across utterances sharing a vocabulary."""

    def __init__(
        self,
        k: int,
        max_dist: float,
        en_max_dist: float | None = None,
        en_zh_max_dist: float = 0.0,
        en_min_phones: int = 3,
        g2p: EnglishG2p | None = None,
    ) -> None:
        if k <= 0:
            raise ValueError("k must be positive")
        if en_max_dist is not None and g2p is None:
            raise ValueError("en_max_dist needs a g2p")
        self.k = k
        self.max_dist = max_dist
        self.en_max_dist = en_max_dist
        self.en_zh_max_dist = en_zh_max_dist
        self.en_min_phones = en_min_phones
        self.g2p = g2p
        self._units: dict[str, list[Unit]] = {}

    def units(self, word: str) -> list[Unit]:
        if word not in self._units:
            units = to_units(word, is_name=True)
            if not units:
                raise ValueError(f"hotword {word!r} has no pronunciation units")
            self._units[word] = units
        return self._units[word]

    def is_english(self, word: str) -> bool:
        return all(u.english for u in self.units(word))

    def phones(self, units: Iterable[Unit]) -> PhoneSeq:
        """Phones of ``units``, one piece per syllable or word; no digits."""
        if self.g2p is None:
            raise ValueError("no g2p configured")
        g2p = self.g2p
        return PhoneSeq.join(
            g2p(u.final) if u.english else syllable_phones(u.initial, u.final)
            for u in units
            if not (u.english and u.final.isdigit())
        )

    def _english(
        self, word: str, spelled: float, hyp: Sequence[Unit], cache: dict
    ) -> float | None:
        """E1 distance of an English word, or None if over both thresholds."""
        assert self.en_max_dist is not None
        wp = self.phones(self.units(word)).phones
        if len(wp) < self.en_min_phones:
            return spelled if spelled <= self.en_max_dist else None
        if "en" not in cache:
            cache["en"] = self.phones(u for u in hyp if u.english)
            cache["all"] = self.phones(hyp)
        d = min(spelled, phone_distance(wp, cache["en"]))
        if d <= self.en_max_dist:
            return d
        d = phone_distance(wp, cache["all"])
        return d if d <= self.en_zh_max_dist else None

    def scored(self, hyp_text: str, words: Iterable[str]) -> list[tuple[float, str]]:
        """``(distance, word)`` for words within their threshold, closest first."""
        hyp = to_units(hyp_text)
        cache: dict[str, PhoneSeq] = {}
        out = []
        for w in set(words):
            d: float | None = match_distance(self.units(w), hyp)
            if self.en_max_dist is not None and self.is_english(w):
                d = self._english(w, d, hyp, cache)
            elif d > self.max_dist:
                d = None
            if d is not None:
                out.append((d, w))
        return sorted(out)

    def retrieve(self, hyp_text: str, words: Iterable[str]) -> list[str]:
        """Up to ``k`` words within their threshold, closest first."""
        return [w for _, w in self.scored(hyp_text, words)[: self.k]]


@dataclass(frozen=True)
class EhraFilter:
    """Thresholds of the EHRA-style filter; distances, lower is closer."""

    fused: float
    lexical: float
    margin: float = float("inf")
    gate: float = float("inf")


class EhraRetriever(Retriever):
    """E1 control: EHRA-style filtering (ROCLING 2026, 2026.rocling-main.20).

    Same candidate distances as ``Retriever``, different filter: an
    utterance whose best fused distance is over ``gate`` gets no list; else
    a word is kept only if its fused distance (min of spelling and phones on
    all spans, no English/Chinese split) is within ``fused``, its spelling
    distance within ``lexical``, and its fused distance within ``margin`` of
    the utterance's best. EHRA's semantic-embedding score is left out: it
    carries no signal for names or transliterations.
    """

    def __init__(
        self, k: int, flt: EhraFilter, g2p: EnglishG2p, en_min_phones: int = 3
    ) -> None:
        super().__init__(k, flt.fused, en_min_phones=en_min_phones, g2p=g2p)
        self.flt = flt

    def scored(self, hyp_text: str, words: Iterable[str]) -> list[tuple[float, str]]:
        hyp = to_units(hyp_text)
        hyp_phones: PhoneSeq | None = None
        rows = []
        for w in set(words):
            lex = fused = match_distance(self.units(w), hyp)
            if self.is_english(w):
                wp = self.phones(self.units(w)).phones
                if len(wp) >= self.en_min_phones:
                    if hyp_phones is None:
                        hyp_phones = self.phones(hyp)
                    fused = min(lex, phone_distance(wp, hyp_phones))
            rows.append((fused, lex, w))
        if not rows:
            return []
        best = min(f for f, _, _ in rows)
        if best > self.flt.gate:
            return []
        return sorted(
            (f, w)
            for f, lex, w in rows
            if f <= self.flt.fused
            and lex <= self.flt.lexical
            and f <= best + self.flt.margin
        )


def build_lists(
    lists: dict[str, list[str]],
    hyps: dict[str, str],
    retriever: Retriever,
) -> tuple[dict[str, list[str]], float]:
    """Retrieved lists per utterance and mean milliseconds per utterance."""
    missing = sorted(set(lists) - set(hyps))
    if missing:
        raise KeyError(
            f"{len(missing)} uttids have no first-pass result, e.g. {missing[0]}"
        )
    out: dict[str, list[str]] = {}
    start = time.perf_counter()
    for uttid, words in lists.items():
        out[uttid] = retriever.retrieve(hyps[uttid], words)
    ms = (time.perf_counter() - start) * 1000 / len(lists)
    return out, ms


def _write_jsonl(path: Path, lists: dict[str, list[str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for uttid, words in lists.items():
            f.write(json.dumps({"uttid": uttid, "hotwords": words}, ensure_ascii=False))
            f.write("\n")


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("lists")
    b.add_argument("--lists", type=Path, required=True, help="full per-utt lists")
    b.add_argument("--hyp", type=Path, required=True, help="first-pass results")
    b.add_argument("--k", type=int, default=100)
    b.add_argument("--max-dist", type=float, default=0.5)
    b.add_argument(
        "--en-max-dist",
        type=float,
        default=None,
        help="E1: phoneme match for English words on English spans",
    )
    b.add_argument(
        "--en-zh-max-dist",
        type=float,
        default=0.0,
        help="E1: threshold for English words matched on Chinese spans",
    )
    b.add_argument("--en-min-phones", type=int, default=3)
    b.add_argument(
        "--ehra",
        type=float,
        nargs=4,
        metavar=("FUSED", "LEXICAL", "MARGIN", "GATE"),
        default=None,
        help="E1 control: EHRA-style filter instead of fixed thresholds",
    )
    b.add_argument("--out", type=Path, required=True)
    args = p.parse_args(argv)

    hyps = {u: r["text"] for u, r in read_results(args.hyp).items()}
    if args.ehra is not None:
        if args.en_max_dist is not None:
            p.error("--ehra and --en-max-dist are exclusive")
        retriever: Retriever = EhraRetriever(
            args.k, EhraFilter(*args.ehra), EnglishG2p(), args.en_min_phones
        )
    else:
        g2p = EnglishG2p() if args.en_max_dist is not None else None
        retriever = Retriever(
            args.k,
            args.max_dist,
            args.en_max_dist,
            args.en_zh_max_dist,
            args.en_min_phones,
            g2p,
        )
    out, ms = build_lists(read_hotword_lists(args.lists), hyps, retriever)
    _write_jsonl(args.out, out)
    print(json.dumps({"utterances": len(out), "ms_per_utt": round(ms, 2)}))


if __name__ == "__main__":
    main(sys.argv[1:])
