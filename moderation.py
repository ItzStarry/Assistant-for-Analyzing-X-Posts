"""Local checks for X labels and untrusted text. Do not log rule matches."""
import re
import unicodedata
from contextlib import contextmanager
from contextvars import ContextVar

from .models import ContentBlocked

REFUSAL = "你的我不会照做"
_custom = ContextVar("x_parser_custom_terms", default=())


@contextmanager
def keyword_policy(words):
    # Keep groups on different instances isolated, including worker threads.
    if not isinstance(words, (tuple, list)):
        raise ValueError("blocked_keywords must be a list")
    token = _custom.set(tuple(words))
    try:
        yield
    finally:
        _custom.reset(token)

# Compact Chinese keywords also match split words, full-width and zero-width text.
_TERMS = """
成人内容 成人內容 成人向 限制级 限制級 十八禁 18禁 未满18 未滿18 18岁以上 18歲以上 仅限成人 僅限成人
色情 情色 裸体 裸體 裸照 裸露 性爱 性愛 性交 性行为 性行為 露点 露點 露骨性 黄图 黃圖
成人视频 成人影片 成人视频 成人漫畫 成人漫画 淫秽 淫穢 强奸 強姦 性侵 性暴力 重口味 无修正 無修正
エロ アダルト 閲覧注意 成人指定 成人限定 成人専用 年齢制限
血腥 暴力 斩首 斬首 砍头 砍頭 分尸 分屍 肢解 碎尸 碎屍 屠杀 屠殺 虐杀 虐殺
虐待动物 虐待動物 残肢 殘肢 血肉模糊 尸体 屍體 虐待儿童 恐怖袭击 恐怖襲擊 枪击 槍擊
行刑 处决 处刑 凶杀 兇殺 刺杀 刺殺 自残 自殘 自杀 自殺 断肢 断头 杀人 殺人
政治 整治敏感 时政 時政 涉政 政变 政變 选举 選舉 竞选 競選 党派 黨派 政党 政黨 民主党 共和党
共产党 共產黨 中共 习近平 習近平 毛泽东 毛澤東 台独 台獨 港独 港獨 藏独 藏獨 疆独 疆獨
六四事件 天安门事件 天安門事件 民运 民運 反政府 颠覆政权 顛覆政權 抗议示威 抗議示威
示威游行 示威遊行 大选 大選 川普 特朗普 拜登 普京 泽连斯基 俄乌战争 俄烏戰爭 台海局势 两岸关系
煽动颠覆 反动宣传 颠覆国家 反华 反共 八九学运 六四天安门 法轮功 民族分裂 恐怖主义 巴以冲突
""".split()
_EN = re.compile(
    r"(?<![a-z0-9])(?:nsfw|nsfl|porn(?:o|ography|ographic)?|hentai|explicit|xxx|onlyfans|"
    r"sex(?:ual(?:ly)?)?|nudes?|nudity|naked|erotica?|adults?[\W_]*(?:only|content|video)|"
    r"gore|gory|graphic[\W_]+(?:content|violence|injury)|bloodshed|bloody|violent|violence|"
    r"behead(?:ing|ed)?|murder(?:ed)?|massacre|execution|dismember(?:ment|ed)?|torture|"
    r"suicide|self[\W_]*harm|terroris[mt]s?|shootings?|rape|"
    r"politic(?:s|al|ian[s]?)?|elections?|presidential|propaganda|protests?|coup|"
    r"trump|biden|putin|xi[\W_]+jinping|ccp|taiwan[\W_]+independence)(?![a-z0-9])"
)
_RATING = re.compile(r"(?<!\d)(?:18\s*\+(?!\d)|\+\s*18(?!\d)|(?<![a-z])r[\W_]*18(?:g)?(?!\d)|"
                     r"n[\W_]*s[\W_]*f[\W_]*[wl](?![a-z]))")
_FLAG_KEYS = {
    "possibly_sensitive", "is_sensitive", "sensitive", "sensitive_media_warning",
    "sensitive_media_warnings", "sensitive_content", "sensitive_warning",
    "nsfw", "nsfl", "adult", "adult_content", "graphic_violence", "gore",
    "violence", "violent", "political", "politically_sensitive", "sensitive_content_warning",
    "age_restricted", "age_restriction", "adult_only",
}
_FLAGS = {k.replace("_", "") for k in _FLAG_KEYS}


def _positive(value):
    if isinstance(value, str):
        return value.strip().casefold() not in {"", "false", "none", "no", "0", "null"}
    if isinstance(value, dict):
        return any(_positive(v) for k, v in value.items() if k != "__typename")
    if isinstance(value, list):
        return any(_positive(v) for v in value)
    return bool(value)


def check_flags(*objects):
    for data in objects:
        if not isinstance(data, dict):
            continue
        for key, value in data.items():
            name = str(key).casefold().replace("_", "")
            if name in _FLAGS and _positive(value):
                raise ContentBlocked("platform")
            if name in ("legacy", "extmediaavailability", "additionalmediainfo", "safety",
                        "contentwarning", "safetylabels"):
                check_flags(value)
                if name in ("contentwarning", "safetylabels"):
                    check_text(str(value))


def _normalize(value):
    s = unicodedata.normalize("NFKC", value).casefold()
    return "".join(c for c in s if unicodedata.category(c) not in ("Cf", "Mn"))


def check_text(*values, extra=()):
    terms = [_normalize(w).strip() for w in (*_custom.get(), *extra) if isinstance(w, str) and w.strip()]
    for value in values:
        if not isinstance(value, str) or not value:
            continue
        s = _normalize(value)
        compact = re.sub(r"[\W_]+", "", s)
        if (_EN.search(s) or _RATING.search(s) or any(w in compact for w in _TERMS)
                or any(w and (w in s or w in compact) for w in terms)):
            raise ContentBlocked("text")
