"""配置加载与项目内路径。"""
from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent  # core/ 包目录（report.html.j2 所在）
PROJECT_ROOT = PACKAGE_DIR.parent              # 仓库根目录（config.yaml、data/ 所在）
DATA_DIR = PROJECT_ROOT / "data"
DB_PATH = DATA_DIR / "pixiv.db"
MODEL_PATH = DATA_DIR / "model.joblib"

DEFAULTS = {
    "refresh_token": "",
    "user_id": 0,
    "proxy": "",
    "request_delay_min": 1.0,
    "request_delay_max": 2.0,
    "collect": {
        "bookmark_restrict": "both",
        "negative_ratio": 2.0,
        "max_recommended_pages": 100,
        "follow_feed": True,
        "follow_aging_days": 7,
        "follow_max_pages": 20,
        "feed_aging_days": 7,
        "easy_negatives": True,
        "easy_negative_count": 100,
        "easy_max_pages": 10,
        "read_history": True,
        "title_skip_aging_days": 3,
        "easy_negative_words": ["短篇"],
        # 自动把库内"过于频繁"的通用标签并入上面的检索词池（0=关闭，N=最多并入几个）。
        # 判定：出现数 ≥ max(easy_negative_auto_min_support, easy_negative_auto_ratio×语料量)
        # （比例阈值配绝对下限，防小语料冷启动误选），且收藏率落在全局均值的
        # [easy_negative_auto_min_lift, easy_negative_auto_max_lift] 中性带内：
        # 高于上界=心头好标签（检索来对口作品会误标为负），
        # 低于下界=高频讨厌词（采样集中在你讨厌的题材上，不再是近似随机采样）
        "easy_negative_auto_tags": 3,
        "easy_negative_auto_ratio": 0.2,
        "easy_negative_auto_min_support": 20,
        "easy_negative_auto_max_lift": 1.2,
        "easy_negative_auto_min_lift": 0.5,
        # 中文过滤：抓取通道（推荐流/关注流/全站新作/搜索/阅读历史）只保留中文，
        # 收藏不受影响；false 关闭
        "only_chinese": True,
        # 字数过滤：抓取通道只保留字数 ≥ 该值的作品（即 Pixiv 页面的「字数」，
        # text_length），短篇不入库；收藏不受影响；字数缺失时不误杀；0 = 关闭
        "min_text_length": 1500,
    },
    "train": {
        "model": "two_tower",
        "top_authors": 100,
        # 额外的"非内容标签"（语言/篇幅/原创等元数据标记，除内置表之外的补充）：
        # 这些标签不进内容特征、订阅源与高价值候选
        "non_content_tags": [],
        "cv_folds": 5,
        "logreg_c": 1.0,
        # 样本权重的时间衰减：每过这么多年权重减半（按首次采集/收藏记录的时间），
        # 让近期口味影响更大、跟上喜好变化；0 = 关闭。min 是衰减下限，
        # 避免早期收藏被完全抹掉（0.2 = 最老也只降到两成）
        "time_decay_half_life_days": 365,
        "time_decay_min": 0.2,
        # 简介 char n-gram 特征：实测（本机数据）对时间切分 AUC 无增益且略负，
        # 故默认关闭；需要时可开启并调大 caption_min_df 抑制过拟合
        "caption_features": False,
        "caption_min_df": 5,
        "caption_max_features": 30000,
        # 标签共现对特征：出现 ≥ N 次的标签对才入模（TF-IDF），捕捉"标签组合"
        # 的子题材信号；高维稀疏易过拟合（与 caption_features 同类风险），0 = 关闭。
        # 默认关闭：实测当前库在时间切分上无增益（min_df 5/10 均略降融合 AUC），
        # 数据量上去后可再试 5~10
        "tag_pair_min_df": 0,
        # 两塔（train.model == "two_tower"）：质量塔 + 口味塔在 logit 空间融合
        "two_tower": {
            "combiner_c": 1.0,       # 组合器（2 特征 LR）的正则强度倒数
            "fixed_fallback": True,  # true=固定等权融合（稳健，默认）；false=用学习组合器
        },
        "negative_weights": {
            "recommended_unbookmarked": 0.5,
            "follow_unbookmarked": 1.0,
            "new_unbookmarked": 1.0,
            "read_unbookmarked": 0.7,
            "clicked_unbookmarked": 0.7,
            "title_skipped": 0.3,
            "explicit_dislike": 1.5,
            "not_interested": 0.8,
            "explicit_mid": 0.4,
        },
    },
    "web": {
        "phpsessid": "",
        "history_url": "",
        "history_max_pages": 5,
    },
    "recommend": {
        "pages": 3,
        "top_n": 50,
        "min_score": 0.0,
        "explore_slots": 5,
        "blocked_tags": [],
        "blocked_tags_as_negatives": False,
        "boost_tags": [],
        "boost_factor": 2.0,
        "diversity": True,
        "mmr_lambda": 0.7,
        "max_per_author": 2,
    },
    "subscribe": {
        "enabled": True,
        "tags": [],
        "auto_from_boost": 10,
        "min_factor": 1.3,
        "from_train": 5,
        # 口味画像（口味塔）正向标签前 N 名也并入订阅源（仅标签特征，
        # 作者/系列等其他特征不进），0=关闭
        "from_taste": 10,
        # train.py 输出的口味标签至少要在这么多部作品里出现过，避免稀有噪音标签
        "min_train_support": 20,
        # 每次抓取回看的天数：窗口固定为"最近 N 天"（不再只抓上次运行之后），
        # 天天跑也能在报告里看到整段窗口的新作；隔久了没跑会自动往前推（不漏抓）
        "lookback_days": 30,
        "max_pages_per_tag": 2,
        # 订阅区块每次最多展示多少部（按分数取前 N）：窗口回看多天后候选可能累积到
        # 数百部，不设上限会让报告过长；0=不限
        "max_items": 300,
    },
    "output": {
        "report_path": "data/report.html",
        "open_browser": True,
        "local_server": True,
        "serve_port": 8765,
        "listen": "lan",
        # 打分页面登录密码。留空则首次启动自动生成一次并存入 data/password
        # （固定不变）；填了则以此为准，便于自己指定
        "password": "",
    },
    "auto_boost": {
        "recent_days": 90,
        "recent_weight": 0.5,
        "min_total": 5,
        "smoothing": 5.0,
        "min_factor": 1.0,
        "max_factor": 3.0,
    },
}


def _merge(base, extra):
    out = dict(base)
    for k, v in (extra or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = v
    return out


def load_config(path=None):
    """读取 config.yaml，缺省键用内置默认值补齐。"""
    import yaml

    from . import features

    path = Path(path) if path else PROJECT_ROOT / "config.yaml"
    cfg = {}
    if path.exists():
        with open(path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}
    cfg = _merge(DEFAULTS, cfg)
    # 把配置里的额外非内容标签注入特征层（is_content_tag 是全局判定）
    features.set_non_content_tags((cfg.get("train") or {}).get("non_content_tags"))
    return cfg


def report_path(cfg):
    p = Path(cfg["output"]["report_path"])
    return p if p.is_absolute() else PROJECT_ROOT / p


def mobile_report_path(report_path):
    """同目录的手机版报告路径（report.html → report.mobile.html）。

    由桌面版路径自动派生，不设独立配置键；server.py 对传入的任意
    report_path 参数也用它派生手机版位置。
    """
    p = Path(report_path)
    return p.with_name(f"{p.stem}.mobile{p.suffix}")
