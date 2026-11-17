"""特征构建与模型管道。

特征（按计划：仅标签 + 元数据 + 简介，不用图片/正文）：
  - 标签集合 → TF-IDF（每部小说的标签串视作"文档"，标签视作"词"）
  - 作者     → one-hot（收藏中高频作者，其余归入 AUTHOR::OTHER；train.top_authors
               默认 0 = 关闭——实测收藏率特征已覆盖它，且 one-hot 对稀疏作者是纯噪声）
  - 简介     → char n-gram TF-IDF（可选，train.caption_features；易过拟合，见 README）
  - 数值     → 字数/收藏数/浏览数/同系列已收藏数（log1p+标准化）、是否系列、
               是否 R-18（原样通过）
  - 比值     → 收藏密度（收藏/字数）、收藏转化率（收藏/浏览）——线性模型学不出
               计数特征间的交互，比值让"单位字数/单位浏览的收藏效率"直接入模
  - 个性化   → 作者收藏数（该作者已被收藏的部数，连续值）、同系列已收藏数
  - 偏好率   → 标签/作者/系列的**收藏率**（经验贝叶斯平滑），见 PreferenceStats：
               作者收藏数只说明"你收过这位作者几部"，没有分母——多产作者天然占优；
               收藏率才是"这位作者的作品你有多大比例会收"，且对小样本做平滑，
               新作者/新系列自然回落到全局均值（中性），不会乱给极端权重
  - 不包含"发布距今天数"：它是时间混淆的主要载体，已从评分特征移除
    （老化窗口逻辑用独立的 days_since_publish()，不受影响）
"""
import json
import re
from collections import defaultdict
from itertools import combinations

import numpy as np

TAG_SEP = "\x1f"  # 标签之间的分隔符，正常标签不会包含它
PAIR_SEP = "\x1e"  # 标签对内部两个标签的连接符（单元分隔符，正常标签不会包含）

# "users入り" 人气徽章（100users入り / オリジナルR-18小説100users入り 等）：
# 是社区收藏数阈值标记，不是内容描述——不进内容标签特征，
# 阈值单独作为 users_badge 数值特征（模型自行学习其正权重）
USERS_BADGE_RE = re.compile(r"(\d{1,6})\s*users入り")

# 读者愿望类标签（向作者喊话，不描述作品内容本身）：与徽章一样算"非内容标签"——
# 不进 tags_str，也不进订阅源/高价值候选/负样本检索词；
# 另作 wish_badge 标志特征（被读者催更往往是人气/质量的正向信号，让模型自行学习）
WISH_TAGS = frozenset({"続編希望"})

# 年龄分级标记（R-18 / R-18G，兼容 R18/R18G 等写法）：描述的是受众限制而不是
# 作品题材，因此同样不算内容标签——分级信息由独立的 r18 特征承载
R18_TAG_RE = re.compile(r"^r-?18g?$", re.IGNORECASE)


def is_r18_tag(tag):
    """是否为 R-18 / R-18G 这类年龄分级标记（容忍 R18/R18G 写法）。"""
    return bool(R18_TAG_RE.match(str(tag or "").strip()))


# 元数据标记：语言 / 篇幅 / 原创性 / 时代设定——描述作品的"属性"而不是"题材"，
# 与徽章（users入り）、愿望标签（続編希望）、分级（R-18）同类。不排除它们的话，
# 模型会学到"看到短編/中國語就判负"（这些标记在随机负样本里高频出现），
# 把真正的题材信号淹没。配置里的额外项（train.non_content_tags）另行注入。
META_TAGS = frozenset({
    # 语言：pixiv 上同一个事实有多种写法（简/繁/日文新字体/英文），全都要认——
    # 只写"中國語"会漏掉实际更常见的"中国語"，让它变成内容标签进模型和报告
    "中國語", "中国語", "中国语", "中文", "中文繁體", "繁體中文", "简体中文",
    "简体", "繁體", "简中", "繁中", "Chinese",
    # 篇幅
    "短編", "短篇", "長編", "长篇", "連載", "连载", "完結", "完结", "読切",
    # 原创性 / 媒介
    "創作", "オリジナル", "原创", "二次創作", "二次创作", "版権", "派生作品",
    # 时代设定（pixiv 官方 genre，可按需在 config 里增删）
    "現代", "现代",
})
_extra_non_content = frozenset()


def set_non_content_tags(tags):
    """注入配置里的额外非内容标签（train.non_content_tags），由 load_config 调用。"""
    global _extra_non_content
    _extra_non_content = frozenset(
        str(t).strip() for t in (tags or []) if str(t).strip())


def is_content_tag(tag):
    t = str(tag or "").strip()
    return (not USERS_BADGE_RE.search(t) and t not in WISH_TAGS
            and not is_r18_tag(t) and t not in META_TAGS
            and t not in _extra_non_content)


def extract_users_badge(tags):
    """取作品中 users入り 徽章的最大阈值（无则 0）。"""
    best = 0
    for t in tags or []:
        m = USERS_BADGE_RE.search(str(t))
        if m:
            best = max(best, int(m.group(1)))
    return best


def extract_wish_badge(tags):
    """作品是否带"続編希望"这类读者愿望标签（1/0）。"""
    return int(any(str(t or "").strip() in WISH_TAGS for t in (tags or [])))


FEATURE_COLUMNS = [
    "tags_str", "tag_pairs_str", "author_str", "caption",
    "text_length", "total_bookmarks", "total_view", "series_likes", "users_badge",
    "bookmark_density", "view_bookmark_rate", "author_likes",
    "is_series", "r18", "wish_badge",
    # 偏好率（由 PreferenceStats 计算，见类注释）：标签/作者/系列的平滑收藏率
    "tag_rate_mean", "tag_rate_max", "tag_rate_min", "tag_hit_frac",
    "author_rate", "author_n", "series_rate",
]
COUNT_COLS = ["text_length", "total_bookmarks", "total_view", "series_likes", "users_badge",
              "bookmark_density", "view_bookmark_rate"]
# 个性化计数特征：进口味塔与全特征模型，不进质量塔/元数据基线（它们是口味信号，
# 混进"仅元数据"基线会让混淆诊断失去意义）
PERSONAL_COUNT_COLS = ["author_likes"]
# 偏好率列（概率量，0~1，已由平滑约束在合理区间）：只做标准化，不能套 log1p
RATE_COLS = ["tag_rate_mean", "tag_rate_max", "tag_rate_min", "tag_hit_frac", "author_rate", "series_rate"]
# 偏好计数（作者作品数）：与其它计数一样 log1p + 标准化
PREF_COUNT_COLS = ["author_n"]
PREF_COLS = RATE_COLS + PREF_COUNT_COLS
# 0/1 标志列：直接 passthrough（不做 log/标准化）
FLAG_COLS = ["is_series", "r18", "wish_badge"]

# 数值/标志列 → 画像显示名（taste_profile 逐块推导尾名时用）
COUNT_NAME_MAP = {
    "text_length": "字数",
    "total_bookmarks": "收藏数",
    "total_view": "浏览数",
    "series_likes": "同系列已收藏数",
    "users_badge": "users入り徽章",
    "bookmark_density": "收藏密度",
    "view_bookmark_rate": "收藏转化率",
    "author_likes": "作者收藏数",
}
FLAG_NAME_MAP = {"is_series": "是否系列", "r18": "R-18", "wish_badge": "続編希望"}

# 偏好率列 → 画像显示名
RATE_NAME_MAP = {
    "tag_rate_mean": "标签收藏率均值",
    "tag_rate_max": "标签收藏率最高",
    "tag_rate_min": "标签收藏率最低",
    "tag_hit_frac": "已知标签占比",
    "author_rate": "作者收藏率",
    "author_n": "作者作品数",
    "series_rate": "系列收藏率",
}


class PreferenceStats:
    """标签 / 作者 / 系列的**收藏率**统计（经验贝叶斯平滑），供偏好率特征使用。

    为什么需要它：作者 one-hot 只回答"是不是高频作者"，作者收藏数只回答"收过几部"
    ——两者都没有分母。一位更了 200 部你收了 20 部（10%）的作者，和一位更了 21 部
    你收了 20 部（95%）的作者，在"收藏数"上是同一个量级，但后者显然更对口。

    平滑：rate = (p + k·prior) / (n + k)。n 越小越靠近全局收藏率 prior，
    于是新作者/新系列/新标签自动是"中性"的，不会因为 1 部作品的巧合拿到极端权重。
    k 的取值由时间切分实测确定（标签 8 / 作者 4 / 系列 4，见 README）。

    **只允许用训练段数据构建**：时间切分评估里必须用训练段行建 stats，否则留出期的
    标签会通过 rate 泄漏进特征（AUC 会虚高）。train.py 已按此约定调用。
    """

    def __init__(self, prior, tag=None, author=None, series=None,
                 k_tag=8.0, k_author=4.0, k_series=4.0):
        self.prior = float(prior)
        self.tag = tag or {}
        self.author = author or {}
        self.series = series or {}
        self.k_tag = float(k_tag)
        self.k_author = float(k_author)
        self.k_series = float(k_series)

    # ---------- 构建 ----------
    @staticmethod
    def _smooth(items, prior, k):
        """items: [(key, label)] → {key: (n, p, rate)}（label 1=收藏）。"""
        st = defaultdict(lambda: [0, 0])
        for key, lab in items:
            if not key:
                continue
            st[key][0] += 1
            st[key][1] += lab
        return {key: (c, p, (p + k * prior) / (c + k)) for key, (c, p) in st.items()}

    @classmethod
    def from_rows(cls, rows, k_tag=8.0, k_author=4.0, k_series=4.0):
        """从已标注行构建（label=1 视为收藏；-1/0 视为未收藏；排除 explicit_mid）。"""
        rows = [r for r in (rows or []) if r.get("label_source") != "explicit_mid"]
        if not rows:
            return cls(0.5, k_tag=k_tag, k_author=k_author, k_series=k_series)
        prior = float(np.mean([1 if r.get("label") == 1 else 0 for r in rows]))
        tags, auth, ser = [], [], []
        for r in rows:
            lab = 1 if r.get("label") == 1 else 0
            tl = r.get("tags")
            if isinstance(tl, str):
                try:
                    tl = json.loads(tl)
                except (ValueError, TypeError):
                    tl = []
            for t in set(tl or []):
                if is_content_tag(t):
                    tags.append((t, lab))
            auth.append((str(r["user_id"]) if r.get("user_id") else "", lab))
            if r.get("is_series") and r.get("series_title"):
                ser.append((r["series_title"], lab))
        return cls(prior,
                   cls._smooth(tags, prior, k_tag),
                   cls._smooth(auth, prior, k_author),
                   cls._smooth(ser, prior, k_series),
                   k_tag, k_author, k_series)

    # ---------- 使用 ----------
    def features(self, rec, leave_one_out=False):
        """单部作品的偏好率特征（缺统计时回落到 prior，即中性）。

        leave_one_out=True 时（构建训练集特征矩阵），自动从标签/作者/系列计数中
        扣除当前样本自身的 (1, lab) 贡献，消除独苗作者/冷门标签的靶向目标自泄露。
        """
        prior = self.prior
        tl = rec.get("tags") or []
        if isinstance(tl, str):
            try:
                tl = json.loads(tl)
            except (ValueError, TypeError):
                tl = []
        content = list(dict.fromkeys(t for t in tl if is_content_tag(t)))
        has_self = bool(leave_one_out and rec.get("label") is not None
                        and rec.get("label_source") != "explicit_mid")
        lab = 1 if rec.get("label") == 1 else 0

        vals = []
        for t in content:
            if t not in self.tag:
                continue
            n_t, p_t, rate_t = self.tag[t]
            if has_self:
                n_t = max(0, int(n_t) - 1)
                p_t = max(0, int(p_t) - lab)
                if n_t > 0:
                    vals.append((p_t + self.k_tag * prior) / (n_t + self.k_tag))
            else:
                vals.append(rate_t)

        uid_key = str(rec["user_id"]) if rec.get("user_id") else ""
        au = self.author.get(uid_key)
        if au:
            n_a, p_a, rate_a = au
            if has_self and uid_key:
                n_a = max(0, int(n_a) - 1)
                p_a = max(0, int(p_a) - lab)
                author_rate = float((p_a + self.k_author * prior) / (n_a + self.k_author)) if n_a > 0 else prior
                author_n = float(n_a)
            else:
                author_rate = float(rate_a)
                author_n = float(n_a)
        else:
            author_rate = prior
            author_n = 0.0

        st_title = rec.get("series_title") or ""
        se = self.series.get(st_title)
        if se:
            n_s, p_s, rate_s = se
            if has_self and rec.get("is_series") and st_title:
                n_s = max(0, int(n_s) - 1)
                p_s = max(0, int(p_s) - lab)
                series_rate = float((p_s + self.k_series * prior) / (n_s + self.k_series)) if n_s > 0 else prior
            else:
                series_rate = float(rate_s)
        else:
            series_rate = prior

        return {
            "tag_rate_mean": float(np.mean(vals)) if vals else prior,
            "tag_rate_max": float(np.max(vals)) if vals else prior,
            "tag_rate_min": float(np.min(vals)) if vals else prior,
            # 已知标签占比：这部作品的标签有多少是模型见过的（衡量"可解释程度"）
            "tag_hit_frac": (float(len(vals)) / len(content)) if content else 0.0,
            "author_rate": author_rate,
            "author_n": author_n,
            "series_rate": series_rate,
        }

    def top_authors(self, n=10, min_works=3):
        """作者口味榜：按平滑收藏率排序（(rate, n, p) 三元组 + 作者 id）。"""
        items = [(uid, n_, p_, rate) for uid, (n_, p_, rate) in self.author.items()
                 if n_ >= min_works]
        items.sort(key=lambda x: (-x[3], -x[1]))
        return items[:n]



def clean_caption(text):
    r"""简介去 HTML 标签/换行，压成单行文本（供 char n-gram 向量化）。"""
    t = re.sub(r"<[^>]+>", " ", str(text or ""))
    return re.sub(r"\s+", " ", t).strip()


def is_series_novel(n):
    """App-API 作品对象是否属于某个系列（`series` 字段带 id/title 任一即可）。

    只判"是不是系列作品"，不关心系列叫什么——字数过滤要给系列作品开后门
    （单章可能只有 800 字，但整部系列很长），db.parse_novel 也复用它推导
    is_series / series_id，避免两处口径漂移。
    """
    series = n.get("series") or {}
    if not isinstance(series, dict):
        return False
    return any(series.get(k) for k in ("id", "series_id", "work_id", "title"))


def days_since_publish(create_date):
    if not create_date:
        return 0.0
    try:
        from datetime import datetime, timezone
        dt = datetime.fromisoformat(str(create_date).replace("Z", "+00:00"))
    except ValueError:
        return 0.0
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return max(0.0, (datetime.now(timezone.utc) - dt).total_seconds() / 86400)


def author_token(user_id, top_authors):
    uid = str(user_id) if user_id is not None else "unknown"
    return f"AUTHOR::{uid if uid in top_authors else 'OTHER'}"


def split_tag(tag):
    """拆分 Pixiv 常见的"拼串标签"：催眠/洗脑/改造、熟女#人妻#巨乳 → 各自独立。

    作者常把多个独立偏好挤在一个标签里，拆开后模型才能跨作品共享信号，
    屏蔽/加权匹配也更精准。`#`（含全角 ＃）无条件拆——Pixiv 标签不会含 #，
    作者用它把多个标签塞进一个；`/`（含全角 ／）拆分时若任一片段含空格，
    则视为系列名（如 Fate/Grand Order）整体保留，不拆。
    """
    t = (tag or "").strip()
    if not t:
        return []
    out = []
    for chunk in t.replace("＃", "#").split("#"):
        chunk = chunk.strip()
        if not chunk:
            continue
        parts = [p.strip() for p in chunk.replace("／", "/").split("/")]
        if len(parts) > 1 and any(" " in p for p in parts):
            out.append(chunk)
        else:
            out.extend(p for p in parts if p)
    # 同一标签内去重保序（如 a#a）
    seen = []
    for p in out:
        if p not in seen:
            seen.append(p)
    return seen


def record_to_feature_row(rec, top_authors, series_likes=None, author_likes=None,
                          stats=None, leave_one_out=False):
    """数据库行（或 parse_novel 结果）→ 特征行 dict。

    series_likes：{系列名: 同系列已收藏部数}（db.series_like_counts 的结果），
    即"同系列加分"——同系列前几部你都收藏了，后续部数理应获得更高先验。
    author_likes：{作者id字符串: 已收藏部数}（db.author_like_counts 的结果），
    同理是"同作者加分"的连续版。
    stats：PreferenceStats（标签/作者/系列的平滑收藏率）。None 时偏好率列全部取
    0.5 中性值——旧模型（没有 stats）也能正常打分，只是少了这几个信号。
    """
    tags = rec.get("tags") or []
    if isinstance(tags, str):
        tags = json.loads(tags)
    st = rec.get("series_title") or ""
    # users入り 徽章与続編希望 等读者愿望标签都不是内容标签
    content_tags = [t for t in tags if is_content_tag(t)]
    tl = float(rec.get("text_length") or 0)
    bm = float(rec.get("total_bookmarks") or 0)
    tv = float(rec.get("total_view") or 0)
    uid = rec.get("user_id")
    row = {
        "tags_str": TAG_SEP.join(t for t in content_tags if t),
        "tag_pairs_str": tag_pairs_str(content_tags),
        "author_str": author_token(uid, top_authors),
        "text_length": tl,
        "total_bookmarks": bm,
        "total_view": tv,
        # 比值特征：分母下限 1.0 防除零；无浏览/短篇不会冒出天文数字
        "bookmark_density": bm / max(tl, 1.0),
        "view_bookmark_rate": bm / max(tv, 1.0),
        "series_likes": max(
            0.0,
            float((series_likes or {}).get(st, 0))
            - (1.0 if (leave_one_out and rec.get("label") == 1 and rec.get("is_series") and st) else 0.0),
        ),
        "author_likes": max(
            0.0,
            float((author_likes or {}).get(str(uid) if uid is not None else "", 0))
            - (1.0 if (leave_one_out and rec.get("label") == 1 and uid is not None and str(uid)) else 0.0),
        ),
        "users_badge": float(extract_users_badge(tags)),
        "wish_badge": float(extract_wish_badge(tags)),
        # 不把"发布距今"作为特征：它是时间混淆的主要载体（推荐流偏新→易被标负）；
        # 老化窗口逻辑用独立的 days_since_publish()，不受影响
        "caption": clean_caption(rec.get("caption") or "") or "（无简介）",
        "is_series": int(bool(rec.get("is_series"))),
        "r18": int(bool(rec.get("r18"))),
    }
    row.update(stats.features(rec, leave_one_out=leave_one_out) if stats is not None
               else {c: (0.0 if c == "author_n" else 0.5) for c in PREF_COLS})
    return row


def build_frame(records, top_authors, series_likes=None, author_likes=None,
                stats=None, leave_one_out=False):
    import pandas as pd
    if isinstance(leave_one_out, bool):
        loo_fn = lambda _i: leave_one_out
    else:
        loo_idx = {int(x) for x in leave_one_out}
        loo_fn = lambda i: (i in loo_idx)
    rows = [record_to_feature_row(r, top_authors, series_likes, author_likes,
                                  stats, leave_one_out=loo_fn(i))
            for i, r in enumerate(records)]
    return pd.DataFrame(rows, columns=FEATURE_COLUMNS)


def series_like_counts_from_rows(rows):
    """从已标注行统计同系列已收藏部数（与 db.series_like_counts 等价，但只用传入行）。

    时间切分评估必须用训练段行构建，避免留出期标签泄漏进特征。
    """
    from collections import Counter
    c = Counter(
        r.get("series_title") or "" for r in rows
        if r.get("label") == 1 and r.get("is_series") and r.get("series_title")
    )
    return dict(c)


def author_like_counts_from_rows(rows):
    """从已标注行统计各作者已收藏部数（db.author_like_counts 的行内版本）。

    时间切分评估必须用训练段行构建，避免留出期标签泄漏进特征。
    """
    from collections import Counter
    c = Counter(str(r["user_id"]) for r in rows
                if r.get("label") == 1 and r.get("user_id"))
    return dict(c)


def top_author_ids(rows, n):
    """正样本中出现最多的前 n 位作者 id（字符串集合）。"""
    from collections import Counter
    c = Counter(str(r["user_id"]) for r in rows if r.get("label") == 1 and r.get("user_id"))
    return {uid for uid, _ in c.most_common(n)}


def _tag_tokenizer(s):
    return s.split(TAG_SEP)


def tag_pairs_str(tags):
    """内容标签的两两组合（无序对、去重），供"标签对"TF-IDF 特征使用。

    TF-IDF 把每个标签当独立词，线性模型学不出"[催眠, 洗脑] 一起出现"这类
    子题材组合信号；标签对把共现显式变成词。对内用 PAIR_SEP 连接、对间用
    TAG_SEP 分隔，与 tags_str 共用同一 tokenizer。开关见 train.tag_pair_min_df。
    """
    ts = sorted(t for t in tags if t)
    return TAG_SEP.join(f"{a}{PAIR_SEP}{b}" for a, b in combinations(ts, 2))


def build_pipeline(train_cfg, numeric_only=False, taste_only=False):
    """构建特征管道。

    - 默认（全特征）：标签 + 作者 + 简介(可选) + 数值 + 标志。
    - numeric_only=True：只保留外部元数据（字数/热度/是否系列/R-18），
      用作"时间/热度混淆诊断"基线，也是两塔里的**质量塔**（不含 series_likes）。
    - taste_only=True：只保留个性化特征（标签/作者/简介 + 同系列已收藏数），
      两塔里的**口味塔**。
    """
    from sklearn.compose import ColumnTransformer
    from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import FunctionTransformer, StandardScaler

    if numeric_only and taste_only:
        raise ValueError("numeric_only 与 taste_only 不能同时为真")

    if numeric_only:
        # 诊断基线只保留"外部元数据"（字数/热度），不含同系列加分——
        # series_likes 是个性化信号，混进基线会让"混淆诊断"失去意义
        diag_cols = [c for c in COUNT_COLS if c != "series_likes"]
        prep = ColumnTransformer([
            ("counts", Pipeline([("log", FunctionTransformer(np.log1p)),
                                 ("scale", StandardScaler())]), diag_cols),
            ("flags", "passthrough", FLAG_COLS),
        ])
    else:
        transformers = [
            ("tags", TfidfVectorizer(tokenizer=_tag_tokenizer, token_pattern=None, lowercase=False),
             "tags_str"),
        ]
        # 标签对（共现）特征：把"[催眠, 洗脑] 一起出现"显式变成词。高维稀疏
        # 易过拟合（与 caption_features 同类风险），min_df 收紧、0 = 关闭
        pair_min_df = int(train_cfg.get("tag_pair_min_df", 0) or 0)
        if pair_min_df > 0:
            transformers.append(
                ("tag_pairs", TfidfVectorizer(tokenizer=_tag_tokenizer, token_pattern=None,
                                              lowercase=False, min_df=pair_min_df),
                 "tag_pairs_str"))
        # 作者 one-hot：只有配置了 top_authors > 0 才启用。实测（本机 2.2 万条）
        # 加入偏好率特征后 one-hot 反而略降 AUC（稀疏作者的权重是纯噪声），
        # 默认关闭；想要"记住这位作者"的显式权重可调回 50~100
        if int(train_cfg.get("top_authors", 0) or 0) > 0:
            transformers.append(
                ("author", CountVectorizer(tokenizer=_tag_tokenizer, token_pattern=None,
                                           lowercase=False, binary=True), "author_str"))
        # 简介 char n-gram 易过拟合（高维稀疏 + 样本少），做成可开关并默认收紧正则
        # （min_df 提高）。实测对时间切分 AUC 无增益，故默认关闭（与 settings 一致）
        if train_cfg.get("caption_features", False):
            transformers.append(
                ("caption", TfidfVectorizer(
                    analyzer="char",
                    ngram_range=(2, 3),
                    min_df=int(train_cfg.get("caption_min_df", 5)),
                    max_features=int(train_cfg.get("caption_max_features", 30000)),
                    sublinear_tf=True), "caption"))
        # 偏好率（标签/作者/系列的平滑收藏率）：口味塔的核心信号，也进全特征模型；
        # 不进质量塔/元数据基线（它们是口味信号，会让混淆诊断失去意义）
        transformers.append(("rates", StandardScaler(), RATE_COLS))
        transformers.append(
            ("pref_counts", Pipeline([("log", FunctionTransformer(np.log1p)),
                                      ("scale", StandardScaler())]), PREF_COUNT_COLS))
        if taste_only:
            # 口味塔的数值块只含"个性化计数"（同系列/作者已收藏数），
            # 不含热度/字数/比值等客观信号
            transformers.append(
                ("counts", Pipeline([("log", FunctionTransformer(np.log1p)),
                                     ("scale", StandardScaler())]),
                 ["series_likes"] + PERSONAL_COUNT_COLS))
        else:
            transformers += [
                ("counts", Pipeline([("log", FunctionTransformer(np.log1p)),
                                     ("scale", StandardScaler())]),
                 COUNT_COLS + PERSONAL_COUNT_COLS),
                ("flags", "passthrough", FLAG_COLS),
            ]
        prep = ColumnTransformer(transformers)

    name = (train_cfg.get("model") or "logreg").lower()
    clf = None
    if name == "lightgbm":
        try:
            from lightgbm import LGBMClassifier
            clf = LGBMClassifier(
                n_estimators=300, learning_rate=0.05, num_leaves=31, verbose=-1,
            )
        except ImportError:
            print("[提示] 未安装 lightgbm，已回退到逻辑回归（pip install lightgbm 后可用）")
    elif name not in ("logreg", "two_tower"):
        # two_tower 的两个塔固定为线性模型，这里静默按 logreg 处理
        print(f"[提示] 未知的 train.model={name!r}，已回退到逻辑回归")
    if clf is None:
        # 不用 class_weight="balanced"：类平衡在 train.py 里折算进样本权重，
        # 与各来源的 PU 权重相乘，保证 config 里的数值是字面相对强度
        clf = LogisticRegression(
            max_iter=3000, C=float(train_cfg.get("logreg_c", 1.0)),
        )

    return Pipeline([("prep", prep), ("clf", clf)])


def _feature_names(prep, rows):
    """按 ColumnTransformer 的实际输出顺序推导每个特征的中文名。

    逐块处理，避免旧实现"硬拼完整特征尾名"在 numeric_only/taste_only 下错位。
    """
    id2name = {str(r["user_id"]): r["user_name"] for r in rows if r.get("user_id")}
    seen_author_names = set()
    names = []
    for name, trans, cols in prep.transformers_:
        if name == "tags":
            names += [f"标签:{t}" for t in trans.get_feature_names_out()]
        elif name == "tag_pairs":
            names += [f"标签对:{t.replace(PAIR_SEP, '×')}"
                      for t in trans.get_feature_names_out()]
        elif name == "author":
            for tok in trans.get_feature_names_out():
                uid = tok.split("::", 1)[-1]
                if uid == "OTHER":
                    names.append("作者:其他/低频作者")
                    continue
                nm = id2name.get(uid, uid)
                if nm in seen_author_names:
                    names.append(f"作者:{nm}({uid})")  # 不同作者同名时用 id 消歧
                else:
                    seen_author_names.add(nm)
                    names.append(f"作者:{nm}")
        elif name == "caption":
            names += [f"简介:{t}" for t in trans.get_feature_names_out()]
        elif name == "counts":
            for c in cols:
                names.append(COUNT_NAME_MAP.get(c, c))
        elif name in ("rates", "pref_counts"):
            for c in cols:
                names.append(RATE_NAME_MAP.get(c, c))
        elif name == "flags":
            for c in cols:
                names.append(FLAG_NAME_MAP.get(c, c))
        elif name == "remainder":
            # 默认 remainder="drop" 不产生输出列；passthrough 时才按原列名计入
            if isinstance(trans, str) and trans == "drop":
                continue
            for c in cols:
                names.append(str(c))
        else:
            # 兜底：未知块按输出维度补占位名，避免与 coef_ 长度错位
            try:
                n_out = len(trans.get_feature_names_out())
            except Exception:
                n_out = len(cols) if not isinstance(cols, str) else 1
            names += [f"{name}:{i}" for i in range(n_out)]
    return names


def taste_profile(pipeline, rows, top_pos=15, top_neg=15):
    """从拟合后的管道提取"口味画像"：权重最高的正向/负向特征。"""
    prep = pipeline.named_steps["prep"]
    clf = pipeline.named_steps["clf"]
    if not hasattr(clf, "coef_"):
        return [], []

    names = _feature_names(prep, rows)
    coefs = clf.coef_[0]
    if len(names) != len(coefs):
        return [], []  # 对齐失败时放弃画像，避免输出错误信息
    pairs = sorted(zip(names, coefs), key=lambda x: -x[1])
    return pairs[:top_pos], pairs[-top_neg:][::-1]


# ---------- 统一评分接口（P0） ----------
# 所有模型都通过 predict_proba(X)->一维 P(喜欢) 暴露，X 为标准 build_frame 产物，
# 因此 recommend/subscribe 无需感知底层是单模型、两塔还是将来的排序模型。


class PipelineScorer:
    """把单个 sklearn Pipeline 包装成统一评分接口（兼容旧 model.joblib）。"""

    def __init__(self, pipeline):
        self.pipeline = pipeline

    def predict_proba(self, X):
        return self.pipeline.predict_proba(X)[:, 1]


class TwoTowerScorer:
    """质量塔 + 口味塔在 logit 空间线性融合。

    p_final = sigmoid(a·clip(logit(p_quality)) + b·clip(logit(p_taste)) + c)

    logit_cap > 0 时把**两塔各自的 logit 截断在上限**（边际收益递减）。
    本机实测：质量塔 logit 全为负（max +0.87），截断它没有作用；真正过置信的是
    口味塔——标准差 2.0、最高 +6.6（p=0.999），而它只是标签 TF-IDF 的线性模型，
    标签越多系数越累加，分数就越极端。不截断时榜首会被"标签堆满的作品"垄断，
    而那批作品的极端分数与真实收藏行为是反相关的。
    2.0 ≈ p 0.88，是 5 个时间切点上 top-10/20/50 负样本率同时最优的取值。
    0 = 不截断（旧行为，也是旧模型反序列化后的默认值）。
    暴露 taste_pipeline/quality_pipeline 供口味画像提取。
    """

    def __init__(self, quality_pipeline, taste_pipeline, a, b, c, mode="lr",
                 logit_cap=0.0):
        self.quality_pipeline = quality_pipeline
        self.taste_pipeline = taste_pipeline
        self.a, self.b, self.c = float(a), float(b), float(c)
        self.mode = mode
        self.logit_cap = float(logit_cap or 0.0)

    @staticmethod
    def _logit(p):
        p = np.clip(np.asarray(p, dtype=float), 1e-6, 1.0 - 1e-6)
        return np.log(p / (1.0 - p))

    def predict_proba(self, X):
        lq = self._logit(self.quality_pipeline.predict_proba(X)[:, 1])
        lt = self._logit(self.taste_pipeline.predict_proba(X)[:, 1])
        # getattr：旧 joblib 里的实例没有这个属性，缺省按"不截断"处理
        cap = float(getattr(self, "logit_cap", 0.0) or 0.0)
        if cap > 0:
            lq = np.minimum(lq, cap)
            lt = np.minimum(lt, cap)
        return 1.0 / (1.0 + np.exp(-(self.a * lq + self.b * lt + self.c)))


def score_records(model, records, top_authors=None, series_likes=None, author_likes=None,
                  stats=None):
    """统一评分入口：任何 model 都返回每条 P(喜欢) 的一维数组。

    model 为 train.py 保存的 dict；旧格式（仅 pipeline）自动包装为 PipelineScorer。
    偏好率统计（stats）默认取模型里保存的那份——训练时算好、打分时原样复用，
    调用方（recommend / subscribe）不需要关心它从哪来；旧模型没有该字段则自动
    退化为中性值。
    """
    if top_authors is None:
        top_authors = set(model.get("top_authors") or [])
    if stats is None:
        stats = model.get("stats")
    scorer = model.get("scorer") or PipelineScorer(model["pipeline"])
    X = build_frame(records, top_authors, series_likes, author_likes, stats)
    return scorer.predict_proba(X)


def explain_records(model, records, top_k=3, series_likes=None, author_likes=None,
                    stats=None):
    """每条记录「为什么被推荐」：top-k 正向内容标签贡献。

    线性模型的输出是特征贡献之和，所以单条作品可以拆开解释：
    贡献 = 该行 TF-IDF 值 × 系数。只保留 >0 的标签特征（负贡献不展示——告诉用户
    "模型不喜欢你这条"对决策没帮助），按贡献降序取前 top_k。

    两塔模型取**口味塔**（标签/作者/同系列），质量塔只有字数热度，解释不了口味。
    旧格式单模型则取整条管道。任何一步对不上（特征名与系数长度不一致、模型不是
    线性分类器、sklearn 版本变化）都返回等长的空列表——报告只是少了「命中」行，
    绝不能因为解释而崩掉。

    返回与 records 等长的 list[list[str]]。
    """
    empty = [[] for _ in records]
    if not records:
        return empty
    try:
        scorer = model.get("scorer") or PipelineScorer(model["pipeline"])
    except KeyError:
        return empty
    pipeline = getattr(scorer, "taste_pipeline", None) or getattr(scorer, "pipeline", None)
    if pipeline is None:
        return empty
    try:
        prep = pipeline.named_steps["prep"]
        clf = pipeline.named_steps["clf"]
    except (AttributeError, KeyError):
        return empty
    if not hasattr(clf, "coef_"):
        return empty

    names = _feature_names(prep, records)
    coef = np.asarray(clf.coef_).ravel()
    if len(names) != len(coef):
        return empty          # 对齐失败时放弃解释，避免输出错误信息

    top_authors = set(model.get("top_authors") or [])
    if stats is None:
        stats = model.get("stats")
    X = build_frame(records, top_authors, series_likes, author_likes, stats)
    mat = prep.transform(X)
    # ColumnTransformer 会按 sparse_threshold 决定返回稀疏还是稠密矩阵：
    # 小语料/低维时密度超阈值就是 ndarray。两条路都要能走。
    sparse = hasattr(mat, "tocsr")
    if sparse:
        weighted = mat.tocsr().multiply(coef)   # 逐元素乘系数
        weighted.eliminate_zeros()

    out = []
    for i in range(mat.shape[0]):
        if sparse:
            row = weighted.getrow(i)
            vals, cols = row.data, row.indices
        else:
            vals = np.asarray(mat[i]).ravel() * coef
            cols = np.nonzero(vals)[0]
            vals = vals[cols]
        picked = []
        if len(vals):
            # 只对非零项排序（稀疏行通常几十个非零），比全量 argsort 快得多
            order = np.argsort(-vals)[: top_k * 4]
            for j in order:
                if vals[j] <= 0 or len(picked) >= top_k:
                    break
                nm = names[cols[j]]
                if nm.startswith("标签:"):
                    picked.append(nm[3:])
        out.append(picked)
    return out

