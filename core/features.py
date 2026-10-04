"""特征构建与模型管道。

特征（按计划：仅标签 + 元数据 + 简介，不用图片/正文）：
  - 标签集合 → TF-IDF（每部小说的标签串视作"文档"，标签视作"词"）
  - 作者     → one-hot（收藏中高频作者，其余归入 AUTHOR::OTHER）
  - 简介     → char n-gram TF-IDF（可选，train.caption_features；易过拟合，见 README）
  - 数值     → 字数/收藏数/浏览数/同系列已收藏数（log1p+标准化）、是否系列、
               是否 R-18（原样通过）
  - 比值     → 收藏密度（收藏/字数）、收藏转化率（收藏/浏览）——线性模型学不出
               计数特征间的交互，比值让"单位字数/单位浏览的收藏效率"直接入模
  - 个性化   → 作者收藏数（该作者已被收藏的部数，连续值；与作者 one-hot 的
               "是不是高频作者"互补，且不设 top_authors 的硬截断）
  - 不包含"发布距今天数"：它是时间混淆的主要载体，已从评分特征移除
    （老化窗口逻辑用独立的 days_since_publish()，不受影响）
"""
import json
import re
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
    # 语言
    "中國語", "中国语", "中文", "中文繁體", "繁體中文", "简体中文", "Chinese",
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
]
COUNT_COLS = ["text_length", "total_bookmarks", "total_view", "series_likes", "users_badge",
              "bookmark_density", "view_bookmark_rate"]
# 个性化计数特征：进口味塔与全特征模型，不进质量塔/元数据基线（它们是口味信号，
# 混进"仅元数据"基线会让混淆诊断失去意义）
PERSONAL_COUNT_COLS = ["author_likes"]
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


def clean_caption(text):
    r"""简介去 HTML 标签/换行，压成单行文本（供 char n-gram 向量化）。"""
    t = re.sub(r"<[^>]+>", " ", str(text or ""))
    return re.sub(r"\s+", " ", t).strip()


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


def record_to_feature_row(rec, top_authors, series_likes=None, author_likes=None):
    """数据库行（或 parse_novel 结果）→ 特征行 dict。

    series_likes：{系列名: 同系列已收藏部数}（db.series_like_counts 的结果），
    即"同系列加分"——同系列前几部你都收藏了，后续部数理应获得更高先验。
    author_likes：{作者id字符串: 已收藏部数}（db.author_like_counts 的结果），
    同理是"同作者加分"的连续版。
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
    return {
        "tags_str": TAG_SEP.join(t for t in content_tags if t),
        "tag_pairs_str": tag_pairs_str(content_tags),
        "author_str": author_token(uid, top_authors),
        "text_length": tl,
        "total_bookmarks": bm,
        "total_view": tv,
        # 比值特征：分母下限 1.0 防除零；无浏览/短篇不会冒出天文数字
        "bookmark_density": bm / max(tl, 1.0),
        "view_bookmark_rate": bm / max(tv, 1.0),
        "series_likes": float((series_likes or {}).get(st, 0)),
        "author_likes": float((author_likes or {}).get(str(uid) if uid is not None else "", 0)),
        "users_badge": float(extract_users_badge(tags)),
        "wish_badge": float(extract_wish_badge(tags)),
        # 不把"发布距今"作为特征：它是时间混淆的主要载体（推荐流偏新→易被标负）；
        # 老化窗口逻辑用独立的 days_since_publish()，不受影响
        "caption": clean_caption(rec.get("caption") or "") or "（无简介）",
        "is_series": int(bool(rec.get("is_series"))),
        "r18": int(bool(rec.get("r18"))),
    }


def build_frame(records, top_authors, series_likes=None, author_likes=None):
    import pandas as pd
    rows = [record_to_feature_row(r, top_authors, series_likes, author_likes)
            for r in records]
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

    p_final = sigmoid(a*logit(p_quality) + b*logit(p_taste) + c)
    暴露 taste_pipeline/quality_pipeline 供口味画像提取。
    """

    def __init__(self, quality_pipeline, taste_pipeline, a, b, c, mode="lr"):
        self.quality_pipeline = quality_pipeline
        self.taste_pipeline = taste_pipeline
        self.a, self.b, self.c = float(a), float(b), float(c)
        self.mode = mode

    @staticmethod
    def _logit(p):
        p = np.clip(np.asarray(p, dtype=float), 1e-6, 1.0 - 1e-6)
        return np.log(p / (1.0 - p))

    def predict_proba(self, X):
        z = (self.a * self._logit(self.quality_pipeline.predict_proba(X)[:, 1])
             + self.b * self._logit(self.taste_pipeline.predict_proba(X)[:, 1])
             + self.c)
        return 1.0 / (1.0 + np.exp(-z))


def score_records(model, records, top_authors=None, series_likes=None, author_likes=None):
    """统一评分入口：任何 model 都返回每条 P(喜欢) 的一维数组。

    model 为 train.py 保存的 dict；旧格式（仅 pipeline）自动包装为 PipelineScorer。
    """
    if top_authors is None:
        top_authors = set(model.get("top_authors") or [])
    scorer = model.get("scorer") or PipelineScorer(model["pipeline"])
    X = build_frame(records, top_authors, series_likes, author_likes)
    return scorer.predict_proba(X)
