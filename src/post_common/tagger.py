"""Where a text names a person, by the word tagger. Shared helper."""

from collections.abc import Callable

Tagger = Callable[[str], list[tuple[int, int]]]


def person_tagger() -> Tagger:
    import jieba
    import jieba.posseg

    jieba.setLogLevel(60)

    def tag(text: str) -> list[tuple[int, int]]:
        spans, at = [], 0
        for word, flag in jieba.posseg.cut(text):
            if flag == "nr" and len(word) >= 2:
                spans.append((at, at + len(word)))
            at += len(word)
        return spans

    return tag
