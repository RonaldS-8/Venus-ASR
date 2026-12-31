import pytest

from asr_side.phonemes import (
    CONSONANTS,
    PINYIN_FINALS,
    PINYIN_INITIALS,
    VOWELS,
    EnglishG2p,
    PhoneSeq,
    phone_cost,
    phone_distance,
    syllable_phones,
)


def test_syllable_phones() -> None:
    assert syllable_phones("t", "uo") == ("T", "W", "AO")
    assert syllable_phones("n", "i") == ("N", "IY")
    assert syllable_phones("zh", "i") == ("JH", "IH")
    assert syllable_phones("y", "an") == ("Y", "EH", "N")
    assert syllable_phones("x", "ue") == ("SH", "Y", "EH")
    assert syllable_phones("j", "u") == ("JH", "UW")
    assert syllable_phones("", "n") == ("N",)
    with pytest.raises(ValueError, match="initial"):
        syllable_phones("v", "a")
    with pytest.raises(ValueError, match="final"):
        syllable_phones("b", "xyz")


def test_tables_use_known_phones() -> None:
    phones = set().union(*PINYIN_INITIALS.values(), *PINYIN_FINALS.values())
    assert phones <= VOWELS | CONSONANTS


def test_phone_cost_levels() -> None:
    assert phone_cost("T", "T") == 0.0
    assert phone_cost("T", "D") == pytest.approx(0.4)
    assert phone_cost("AA", "IY") == pytest.approx(0.6)
    assert phone_cost("T", "AA") == 1.0


def test_phone_seq_join() -> None:
    seq = PhoneSeq.join([("T", "W", "AO"), ("N", "IY")])
    assert seq.phones == ("T", "W", "AO", "N", "IY")
    assert seq.starts == {0, 3}
    assert seq.ends == {3, 5}
    with pytest.raises(ValueError):
        PhoneSeq.join([()])


def test_phone_distance_transliteration() -> None:
    tony = ("T", "OW", "N", "IY")
    tuo_ni = PhoneSeq.join([("T", "W", "AO"), ("N", "IY")])
    assert phone_distance(tony, tuo_ni) < 0.3
    other = PhoneSeq.join([("SH", "IH"), ("JH", "IY")])
    assert phone_distance(tony, other) > 0.6
    assert phone_distance(tony, PhoneSeq.join([])) == 1.0
    with pytest.raises(ValueError):
        phone_distance((), tuo_ni)


def test_phone_distance_anchors_on_boundaries() -> None:
    # "N IY" sits inside one piece here, so it cannot match on its own.
    inside = PhoneSeq.join([("AA", "N", "IY", "AA")])
    split = PhoneSeq.join([("AA",), ("N", "IY"), ("AA",)])
    assert phone_distance(("N", "IY"), split) == 0.0
    assert phone_distance(("N", "IY"), inside) > 0.0


def test_english_g2p_cache_and_checks() -> None:
    calls: list[str] = []

    def lookup(word: str) -> list[str]:
        calls.append(word)
        return {"tony": ["T", "OW1", "N", "IY0"], "bad": ["XX"]}.get(word, [])

    g2p = EnglishG2p(lookup)
    assert g2p("Tony") == ("T", "OW", "N", "IY")
    assert g2p("tony") == ("T", "OW", "N", "IY")
    assert calls == ["tony"]
    with pytest.raises(ValueError):
        g2p("bad")
    with pytest.raises(ValueError):
        g2p("nothing")
