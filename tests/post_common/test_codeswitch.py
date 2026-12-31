import pytest

from post_common.codeswitch import (
    CodeSwitchCounts,
    codeswitch_counts,
    english_targets,
    is_light_mix,
    lenient_found,
    lenient_key,
    merge_spelled_letters,
)
from post_common.text_norm import tokenize


def _tok(text: str) -> list[str]:
    return merge_spelled_letters(tokenize(text))


def test_merge_spelled_letters() -> None:
    assert merge_spelled_letters(["发", "p", "r", "给", "a"]) == ["发", "pr", "给", "a"]
    assert merge_spelled_letters([]) == []
    assert _tok("把 P R merge 一下") == _tok("把PR merge一下")


def test_is_light_mix() -> None:
    assert is_light_mix(_tok("帮我把PPT发给Kevin"))
    assert not is_light_mix(_tok("今天很好"))
    assert not is_light_mix(_tok("hello world"))
    assert not is_light_mix(_tok("我 a b c d 的 e f g h"))  # merged, but ratio
    assert not is_light_mix([])
    assert not is_light_mix(_tok("用 one two three four 说"), max_en=3)


def test_english_targets_drop_stopwords_and_single_letters() -> None:
    assert english_targets(_tok("把the PPT发给Kevin ok吗 x")) == ["ppt", "kevin"]


def test_codeswitch_counts_exact() -> None:
    ref = _tok("帮我把PPT发给Kevin")
    c = codeswitch_counts(ref, ref)
    assert (c.en_ref, c.en_found, c.en_errors, c.han_errors) == (2, 2, 0, 0)
    assert c.en_recall == 1.0 and c.e_wer == 0.0 and c.han_cer == 0.0


def test_codeswitch_counts_misconversion_and_insertions() -> None:
    ref = _tok("帮我merge一下")
    hyp = _tok("帮我摸挤一下ok")
    c = codeswitch_counts(ref, hyp)
    assert c.en_ref == 1 and c.en_found == 0
    assert c.en_to_han == 1 and c.en_misconversion == 1.0
    assert c.en_errors == 2  # merge substituted + "ok" inserted
    assert c.han_errors == 1  # extra Han char inserted
    assert c.han_cer == pytest.approx(1 / 4)


def test_counts_add_and_undefined() -> None:
    total = CodeSwitchCounts(1, 1, 0, 0, 2, 0) + CodeSwitchCounts(1, 0, 1, 1, 2, 1)
    assert total == CodeSwitchCounts(2, 1, 1, 1, 4, 1)
    empty = CodeSwitchCounts()
    for attr in ("en_recall", "en_misconversion", "e_wer", "han_cer"):
        with pytest.raises(ValueError):
            getattr(empty, attr)


def test_lenient_key() -> None:
    assert lenient_key("projects") == "project"
    assert lenient_key("cities") == "city"
    assert lenient_key("boxes") == "box"
    assert lenient_key("watches") == "watch"
    assert lenient_key("class") == "class"
    assert lenient_key("bus") == "bus"
    assert lenient_key("its") == "its"


def test_lenient_found_plural_and_spacing() -> None:
    assert lenient_found(["project"], ["projects"]) == 1
    assert lenient_found(["smart", "phone"], ["smartphones"]) == 2
    assert lenient_found(["layup"], ["lay", "up"]) == 1
    assert lenient_found(["hong", "kong"], ["hongkong"]) == 2
    assert lenient_found(["electric"], ["electronic"]) == 0
    assert lenient_found(["fish"], []) == 0


def test_codeswitch_counts_lenient() -> None:
    c = codeswitch_counts(["这", "个", "project"], ["这", "个", "projects"])
    assert c.en_recall == 0.0
    assert c.en_recall_lenient == 1.0
    with pytest.raises(ValueError):
        _ = CodeSwitchCounts().en_recall_lenient
