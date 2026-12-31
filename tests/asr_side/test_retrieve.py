import json
from pathlib import Path

import pytest

from asr_side.phonemes import EnglishG2p
from asr_side.retrieve import (
    EhraFilter,
    EhraRetriever,
    Retriever,
    Unit,
    main,
    match_distance,
    split_syllable,
    to_units,
    unit_cost,
)


def test_split_syllable() -> None:
    assert split_syllable("zhang1") == Unit("zh", "ang", "1")
    assert split_syllable("an4") == Unit("", "an", "4")
    assert split_syllable("de") == Unit("d", "e", "5")


def test_to_units_mixed() -> None:
    units = to_units("帮我给Kevin打电话")
    assert Unit("", "kevin", "", english=True) in units
    assert sum(not u.english for u in units) == 6
    assert to_units("") == []


def test_unit_cost_levels() -> None:
    zhang1, zang1 = split_syllable("zhang1"), split_syllable("zang1")
    assert unit_cost(zhang1, zhang1) == 0.0
    assert unit_cost(zhang1, split_syllable("zhang3")) == pytest.approx(0.1)
    assert unit_cost(zhang1, zang1) == pytest.approx(0.25)
    assert unit_cost(zhang1, split_syllable("li3")) == 1.0
    en = Unit("", "kevin", "", english=True)
    assert unit_cost(en, zhang1) == 1.0
    assert unit_cost(en, Unit("", "kevin", "", english=True)) == 0.0
    assert unit_cost(en, Unit("", "kevan", "", english=True)) < 0.3


def test_match_distance_local() -> None:
    word = to_units("王颖春", is_name=True)
    assert match_distance(word, to_units("本报记者王颖春国家发改委")) == 0.0
    near = match_distance(word, to_units("本报记者王英春国家发改委"))
    assert 0 < near < 0.2
    assert match_distance(word, to_units("今天天气很好")) > 0.5
    assert match_distance(word, []) == 1.0
    with pytest.raises(ValueError):
        match_distance([], word)


def test_retriever_ranks_and_thresholds() -> None:
    r = Retriever(k=2, max_dist=0.5)
    words = ["王颖春", "李明", "张大伟", "丈大伟"]
    got = r.retrieve("记者王英春和张大伟", words)
    assert got[0] == "张大伟" or got[0] == "丈大伟"
    assert len(got) == 2
    assert "王颖春" in Retriever(k=4, max_dist=0.5).retrieve("记者王英春", words)
    assert Retriever(k=4, max_dist=0.2).retrieve("今天天气很好", words) == []
    with pytest.raises(ValueError):
        Retriever(k=0, max_dist=0.5)
    with pytest.raises(ValueError, match="no pronunciation"):
        r.units("，")


def _jsonl(path: Path, rows: list[dict]) -> Path:
    path.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), "utf-8"
    )
    return path


FAKE_PRON = {
    "tony": "T OW1 N IY0",
    "software": "S AO1 F T W EH2 R",
    "night": "N AY1 T",
    "nite": "N AY1 T",
    "up": "AH1 P",
    "kevin": "K EH1 V IH0 N",
    "meeting": "M IY1 T IH0 NG",
}


def fake_g2p() -> EnglishG2p:
    return EnglishG2p(lambda w: FAKE_PRON[w].split())


def test_retriever_e1_english_spans() -> None:
    words = ["night", "kevin", "tony"]
    off = Retriever(k=10, max_dist=0.3)
    assert "night" not in off.retrieve("那个 nite 很长", words)
    on = Retriever(k=10, max_dist=0.3, en_max_dist=0.3, g2p=fake_g2p())
    assert "night" in on.retrieve("那个 nite 很长", words)
    # Transliteration needs the Chinese-span threshold.
    assert "tony" not in on.retrieve("他的名字叫托尼", words)
    zh = Retriever(
        k=10, max_dist=0.3, en_max_dist=0.4, en_zh_max_dist=0.3, g2p=fake_g2p()
    )
    assert "tony" in zh.retrieve("他的名字叫托尼", words)
    assert zh.retrieve("今天天气很好", words) == []


def test_retriever_e1_short_words_spell_only() -> None:
    r = Retriever(
        k=10, max_dist=0.3, en_max_dist=0.4, en_zh_max_dist=0.5, g2p=fake_g2p()
    )
    assert r.retrieve("我们 up 一下", ["up"]) == ["up"]
    assert r.retrieve("阿婆", ["up"]) == []


def test_retriever_e1_keeps_chinese_path_and_digits() -> None:
    r = Retriever(k=10, max_dist=0.3, en_max_dist=0.4, g2p=fake_g2p())
    assert r.retrieve("记者王颖春 2019 年", ["王颖春", "meeting"]) == ["王颖春"]
    with pytest.raises(ValueError, match="needs a g2p"):
        Retriever(k=1, max_dist=0.3, en_max_dist=0.4)
    with pytest.raises(ValueError, match="no g2p"):
        Retriever(k=1, max_dist=0.3).phones(to_units("你好"))


def test_ehra_retriever_filters() -> None:
    words = ["night", "kevin", "tony"]
    loose = EhraRetriever(10, EhraFilter(fused=0.3, lexical=9.0), fake_g2p())
    assert "tony" in loose.retrieve("他的名字叫托尼", words)
    assert "night" in loose.retrieve("那个 nite 很长", words)
    # A lexical threshold drops cross-script (transliteration) matches.
    strict = EhraRetriever(10, EhraFilter(fused=0.3, lexical=0.5), fake_g2p())
    assert strict.retrieve("他的名字叫托尼", words) == []
    assert "night" in strict.retrieve("那个 nite 很长", words)
    # Utterance gate and relative margin.
    gated = EhraRetriever(10, EhraFilter(fused=0.9, lexical=9.0, gate=0.0), fake_g2p())
    assert gated.retrieve("他的名字叫托尼", words) == []
    margin = EhraRetriever(
        10, EhraFilter(fused=0.9, lexical=9.0, margin=0.0), fake_g2p()
    )
    assert margin.retrieve("我叫 kevin", words) == ["kevin"]
    assert loose.retrieve("你好", []) == []


def test_main_lists_ehra_flags(tmp_path: Path) -> None:
    lists = tmp_path / "lists.jsonl"
    lists.write_text('{"uttid": "u1", "hotwords": ["王颖春"]}\n', encoding="utf-8")
    hyp = tmp_path / "hyp.jsonl"
    hyp.write_text('{"uttid": "u1", "text": "记者王颖春"}\n', encoding="utf-8")
    with pytest.raises(SystemExit):
        main(
            ["lists", "--lists", str(lists), "--hyp", str(hyp), "--out",
             str(tmp_path / "o.jsonl"), "--ehra", "0.3", "0.5", "9", "9",
             "--en-max-dist", "0.4"]
        )  # fmt: skip
