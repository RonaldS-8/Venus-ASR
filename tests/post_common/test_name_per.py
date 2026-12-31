import pytest

from post_common.name_per import (
    NamePerCounts,
    aligned_hyp_span,
    name_per_counts,
    to_syllables,
)
from post_common.text_norm import tokenize


def test_to_syllables_toned() -> None:
    assert to_syllables(list("王颖春")) == ["wang2", "ying3", "chun1"]


def test_to_syllables_surname_override() -> None:
    assert to_syllables(list("单雄信"))[0] == "shan4"
    assert to_syllables(list("曾国藩"))[0] == "zeng1"


def test_to_syllables_non_name_keeps_default() -> None:
    assert to_syllables(list("单位"), is_name=False)[0] == "dan1"


def test_to_syllables_empty() -> None:
    assert to_syllables([]) == []


def test_aligned_hyp_span_substitution_and_inner_insertion() -> None:
    ref = list("记者王颖春说")
    assert aligned_hyp_span(ref, list("记者王英春说"), 2, 5) == list("王英春")
    assert aligned_hyp_span(ref, list("记者王颖x春说"), 2, 5) == list("王颖x春")


def test_aligned_hyp_span_deletion_and_bad_span() -> None:
    ref = list("王颖春说")
    assert aligned_hyp_span(ref, list("王春说"), 0, 3) == list("王春")
    with pytest.raises(ValueError):
        aligned_hyp_span(ref, ref, 3, 2)


def test_name_per_homophone_is_correct() -> None:
    ref = tokenize("记者王颖春说")
    hyp = tokenize("记者王影春说")
    counts = name_per_counts(ref, hyp, [(2, 5)])
    assert counts.errors == 0
    assert counts.pron_accuracy == 1.0


def test_name_per_wrong_tone_and_deletion() -> None:
    ref = tokenize("邓郁松认为")
    counts = name_per_counts(ref, tokenize("邓玉松认为"), [(0, 3)])
    assert counts.errors == 0  # 玉 and 郁 are both yu4: homophone
    counts = name_per_counts(ref, tokenize("邓宇松认为"), [(0, 3)])
    assert counts.errors == 1  # 宇 yu3 vs 郁 yu4
    counts = name_per_counts(ref, tokenize("邓认为"), [(0, 3)])
    assert counts.name_per == pytest.approx(2 / 3)


def test_name_per_counts_undefined_when_empty() -> None:
    with pytest.raises(ValueError):
        _ = NamePerCounts().name_per
    with pytest.raises(ValueError):
        _ = NamePerCounts().pron_accuracy
