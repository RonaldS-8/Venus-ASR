"""Replace long names inside a text; shared by the stages that decide which.

Imports no stage. The stage passes ``choose``; this module only walks over the
Han runs and keeps listed words and dictionary words untouched.
"""

from collections.abc import Callable, Iterable

from post_common.codeswitch import is_han
from post_common.han_text import MAX_SPAN, han_runs
from post_common.text_norm import tokenize
from post_common.write_back import write_back

MIN_CHARS = 3
FULL_NAME = 3  # surname and a two-character given name
SURNAMES = frozenset(
    "赵钱孙李周吴郑王冯陈褚卫蒋沈韩杨朱秦尤许何吕施张孔曹严华金魏陶姜戚谢邹喻"
    "柏水窦章云苏潘葛奚范彭郎鲁韦昌马苗凤花方俞任袁柳鲍史唐费廉岑薛雷贺倪汤"
    "滕殷罗毕郝邬安常乐于时傅皮卞齐康伍余元卜顾孟平黄和穆萧尹姚邵湛汪祁毛禹狄"
    "米贝明臧计伏成戴谈宋茅庞熊纪舒屈项祝董梁杜阮蓝闵席季麻强贾路娄危江童颜郭"
    "梅盛林刁钟徐邱骆高夏蔡田樊胡凌霍虞万支柯管卢莫经房裘缪干解应宗丁宣邓郁单"
    "杭洪包诸左石崔吉钮龚程嵇邢裴陆荣翁荀羊惠甄曲封芮羿储靳汲松井段富巫乌焦巴"
    "弓牧山谷车侯全班仰秋仲伊宫宁仇栾甘厉祖武符刘景詹束龙叶幸司黎薄印白怀蒲台"
    "从鄂索赖卓蔺屠蒙池乔阴胥苍双闻党翟谭贡劳逄姬申扶堵冉宰雍璩桑桂濮牛寿通边"
    "扈燕冀郏浦尚农温别庄晏柴瞿阎充慕连茹习宦艾鱼容向古易慎戈廖庾终暨居衡步都"
    "耿满弘匡国文寇广阙东欧利蔚越师巩厍聂晁勾敖融冷辛阚那简饶空曾沙养鞠须丰巢"
    "关查红游竺权逯盖益桓公肖佟闫覃代岳涂区候初操仝苑谌但"
)

# (Han run, start, length) -> listed names that fit there
Choose = Callable[[str, int, int], list[str]]


def han_words(hotwords: Iterable[str]) -> set[str]:
    return {w for w in hotwords if w and all(is_han(c) for c in w)}


def replace_long_names(
    text: str, words: set[str], lexicon: set[str], choose: Choose
) -> tuple[str, list[tuple[str, str]]]:
    """``text`` with spans of ``MIN_CHARS`` or more characters replaced where
    exactly one listed name fits, longest span first, and the edits made."""
    tokens = tokenize(text)
    edits = []
    for s, e in han_runs(tokens):
        run = "".join(tokens[s:e])
        i = 0
        while i < len(run):
            step = 1
            for n in range(min(MAX_SPAN, len(run) - i), 1, -1):
                span = run[i : i + n]
                if span in words:
                    step = n
                    break
                if n < MIN_CHARS or span in lexicon or any(w in span for w in words):
                    continue
                found = choose(run, i, n)
                if len(found) == 1:
                    tokens[s + i : s + i + n] = found[0]
                    edits.append((span, found[0]))
                    step = n
                    break
            i += step
    return (write_back(text, tokens), edits) if edits else (text, [])
