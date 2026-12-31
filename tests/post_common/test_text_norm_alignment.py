import pytest

from post_common.alignment import ErrorCounts, align, corpus_errors, count_errors
from post_common.text_norm import normalize_text, tokenize


def test_normalize_folds_width_case_and_punctuation() -> None:
    assert normalize_text("Ｈｅｌｌｏ，世界！ AI。") == "hello 世界 ai"


def test_tokenize_splits_cjk_chars_and_latin_words() -> None:
    assert tokenize("我用iPhone 15打电话") == [
        "我",
        "用",
        "iphone",
        "15",
        "打",
        "电",
        "话",
    ]


def test_tokenize_keeps_chinese_numerals_and_drops_symbols() -> None:
    assert tokenize("二〇二六年 ¥100%") == ["二", "〇", "二", "六", "年", "100"]


def test_tokenize_empty() -> None:
    assert tokenize("  ，。 ") == []


def test_align_marks_insertions_and_deletions() -> None:
    pairs = align(list("abc"), list("axbd"))
    assert (None, "x") in pairs
    assert ("c", "d") in pairs


def test_align_rejects_epsilon_token() -> None:
    with pytest.raises(ValueError):
        align(["\u0000"], ["a"])


def test_count_errors_sub_del_ins() -> None:
    counts = count_errors(list("今天天气好"), list("今天天汽很好呀"))
    assert (counts.sub, counts.dele, counts.ins) == (1, 0, 2)
    assert counts.ref_len == 5
    assert counts.error_rate == pytest.approx(0.6)
    assert counts.wrong_sentences == 1


def test_count_errors_exact_match() -> None:
    counts = count_errors(list("对"), list("对"))
    assert counts.errors == 0
    assert counts.wrong_sentences == 0


def test_corpus_errors_is_micro_average() -> None:
    total = corpus_errors([(list("ab"), list("ab")), (list("abcd"), list("abc"))])
    assert total.ref_len == 6
    assert total.errors == 1
    assert total.sentence_error_rate == pytest.approx(0.5)


def test_rates_undefined_on_empty() -> None:
    with pytest.raises(ValueError):
        _ = ErrorCounts().error_rate
    with pytest.raises(ValueError):
        _ = ErrorCounts().sentence_error_rate
