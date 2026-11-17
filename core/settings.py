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
    # 被限流时的退避起始秒数（每次失败翻倍，最多重试 3 次，见 pixiv_client._call）
    "retry_base_delay": 8.0,
    "collect": {
        "bookmark_restrict": "both",
        "negative_ratio": 2.0,
        "max_recommended_pages": 100,
        "follow_feed": True,
        "follow_aging_days": 7,
        "follow_max_pages": 20,
        # 【候选②b 关注作者旧作回溯】novel_follow 只回新作，作者的历史旧作抓不到；
        # 回溯逐个作者翻 user_novels，把"发布满 min_age_days 天仍未收藏"的旧作
        # 直接标为负样本（作者是你主动关注的对象，旧作长期没收藏＝不对口）。
        # once=True 时跑完写 meta 标记，之后自动跳过（--follow-backfill 强制重跑）
        "follow_backfill": True,
        "follow_backfill_once": True,
        "follow_backfill_min_age_days": 30,
        "follow_backfill_max_users": 0,
        "follow_backfill_pages_per_user": 3,
        "follow_backfill_max_works": 2000,
        "feed_aging_days": 7,
        # 【候选⑦ 同作者通道】推荐流/关注流都覆盖不到的来源：你收藏过作品、但**没有
        # 关注**的作者（很常见）。按"收藏部数"取前 N 位作者，翻他们的近期作品当候选。
        # 这批作品带最强的先验（作者收藏率），是报告头部的主要供给。
        # 只收最近 author_feed_days 天内发布的（旧作留给回溯负样本通道）；
        # 每次运行的成本 ≈ N × pages 次接口调用（默认 20×2，约 1 分钟）
        "author_feed": True,
        "author_feed_max_authors": 20,
        "author_feed_pages": 2,
        "author_feed_days": 365,
        "author_feed_min_works": 2,
        # 每位作者在候选池里最多保留多少部未处理作品（报告同作者只展示 2 部，
        # 池子堆满一位作者的几十章会把别的作者挤出去）
        "author_feed_max_pending_per_author": 10,
        # 【候选⑧ 同好收藏通道】推荐流是"算法猜你喜欢"，且实测连翻 25 页只产出
        # 116 部唯一作品（去重率 86%）、库外仅 25 部——供给枯竭。同好收藏是独立
        # 证据源：user_recommended 取口味相近用户，拉他们的**公开**小说收藏。
        # 实测 15 位同好捞出 130 部中文作品：81% 库外没见过、命中 top40 标签 100%、
        # 收藏数中位 1366（推荐流 517）、现有模型打分中位 0.55（推荐流 0.37）。
        # 成本 ≈ max_peers × pages 次接口调用
        "peer_feed": True,
        "peer_feed_max_peers": 20,
        "peer_feed_pages": 1,
        # 每位同好在池中最多保留多少部未处理候选（收藏上千部的同好会占满池子）
        "peer_feed_max_pending_per_peer": 20,
        # 【候选⑨ 系列续章通道】收藏过 26/29 章的系列，剩下 3 章是最强候选
        # （同作者 + 同世界观 + 同一故事线），而推荐流很少推系列中间章节。
        # 用 db.series_with_bookmarks 取「收藏过 ≥ min_bookmarked 章」的系列，
        # 逐个 novel_series 翻全量章节；库里最新章节就是最后收藏那章的系列直接跳过
        "series_feed": True,
        "series_feed_max_series": 30,
        "series_feed_pages": 5,
        "series_feed_min_bookmarked": 1,
        # 单次最多新增多少部系列续章候选（0=不限）；一个长系列能翻出几十章，
        # 不设上限会把池子占满
        "series_feed_max_new": 200,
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
        # 字数过滤：抓取通道只保留字数 ≥ 该值的**单篇**作品（即 Pixiv 页面的「字数」，
        # text_length）；**系列作品不受限**（系列的一章可能只有几百字，砍掉会断更）；
        # 收藏不受影响；字数缺失时不误杀；0 = 关闭
        "min_text_length": 1000,
        # 系列作品的可选字数下限（默认 0 = 系列完全不筛，按"系列不筛"的口径）：
        # 系列里也有「作者的话」「新书公告」这类几十字的占位章，设 300 可以挡掉它们
        "min_text_length_series": 0,
    },
    "train": {
        "model": "two_tower",
        # 作者 one-hot 的 top-N 名单。默认 0 = 关闭：加入"作者收藏率"偏好特征后，
        # 本机 2.2 万条实测 one-hot 反而略降 AUC（稀疏作者的 one-hot 权重是纯噪声，
        # 90% 时间切点：0.821 → 0.831 关闭后更高）。想看"某位作者的显式权重"可调回
        # 50~100，代价是少量 AUC
        "top_authors": 0,
        # 额外的"非内容标签"（语言/篇幅/原创等元数据标记，除内置表之外的补充）：
        # 这些标签不进内容特征、订阅源与高价值候选
        "non_content_tags": [],
        "cv_folds": 5,
        # 逻辑回归的正则强度倒数。加入偏好率特征后维度更高，实测 0.3 优于 1.0
        # （80% 切点融合 AUC 0.787 vs 0.782；90% 切点 0.821 vs 0.814）
        "logreg_c": 0.3,
        # 偏好率特征（标签/作者/系列的平滑收藏率）的经验贝叶斯平滑强度：
        # rate = (p + k·prior)/(n + k)，k 越大越保守（越靠近全局收藏率）。
        # 实测 k 太小（2）会被小样本带偏，太大（20+）会抹平差异
        "pref_smoothing_tags": 8.0,
        "pref_smoothing_authors": 4.0,
        "pref_smoothing_series": 4.0,
        # 作者口味榜（train.py 输出）只统计至少有这么多部作品出现过的作者，
        # 防"1 部全收"的巧合霸榜
        "pref_author_min_works": 3,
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
            "fixed_fallback": True,  # true=固定权重融合（稳健，默认）；false=用学习组合器
            # 口味塔的融合权重 b（p = sigmoid(logit(p_质量) + b·logit(p_口味))）。
            # 实测按「顶部指标」而不是 AUC 选参：5 个时间切点平均，
            # b=0.5 不截断 → top10 56%/top20 64%/top50 74%；
            # b=0.8 且截断 2.5 → 42%/62%/61%（top-10 在 5 个切点上全部更好）。
            # 两个旋钮耦合：有截断之后"更高的口味权重"不再放大极端分数
            "taste_weight": 0.8,
            # 两塔 logit 的上限截断（0 = 不截断，旧行为）。实测只有口味塔会被截到：
            # 质量塔 logit 全为负（max +0.87），口味塔标准差 2.0、最高 +6.6（p=0.999）
            # ——标签越多系数越累加，分数越极端，榜首于是被"标签堆满的作品"垄断。
            # 2.5 ≈ p 0.92；截太狠（1.5）反而更差，那会让排序掉回质量塔。
            # 换取值请跑 train.py 的「融合参数扫描」，看 top-k 负样本率，别看 AUC。
            "logit_cap": 2.5,
            # 训练时打印「融合参数扫描」表（只重算融合层，不重训两塔）
            "sweep": True,
            # 扫描用哪些时间切点（训练段占比）。多个切点同时更优的参数才值得采用；
            # 切点越多越稳，但每个切点要重训一次两塔，慢一倍左右
            "sweep_cuts": [0.8, 0.9],
        },
        "negative_weights": {
            "recommended_unbookmarked": 0.5,
            "follow_unbookmarked": 1.0,
            # 关注作者回溯的旧作：作者对口，但旧作你可能从没在 feed 里见过，
            # 证据强度略低于"关注流里看过的新作"，故略降权（可调到 1.0）
            "follow_backfill_unbookmarked": 0.8,
            # 同作者通道（collect.author_feed）：从你收藏过的作者那里主动捞的候选，
            # 点开读过仍未收藏 → 与推荐流同类证据，同权
            "author_unbookmarked": 0.5,
            # 同好收藏通道（collect.peer_feed）：别人收藏了、你也点开读过却没收藏。
            # 证据比"算法推给你"更强（对方口味与你相近），故略高于推荐流
            "peer_unbookmarked": 0.7,
            # 系列续章通道（collect.series_feed）：同一系列你收藏了前面章节，
            # 后面的章节点开读过仍没收藏 → 说明这个系列对你后来不对口了，
            # 证据较强（同系列先验极高），接近关注流
            "series_unbookmarked": 0.9,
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
        # 每次出报告参与重算的待处理候选上限（整池重算约 3~4 秒；上限太小会让
        # 新采集、还没分数的候选永远排不进池子——见 recommend.pending_recommend_items）
        "pool_limit": 5000,
        "min_score": 0.0,
        "explore_slots": 5,
        "blocked_tags": [],
        "blocked_tags_as_negatives": False,
        # 标签调权：{标签: 赔率倍率}，>1 加分、<1 减分（0 无效，屏蔽请用 blocked_tags）
        "boost_tags": [],
        "boost_factor": 2.0,
        "diversity": True,
        "mmr_lambda": 0.7,
        "max_per_author": 2,
        # 新作品来源的保底席位（下限，不是上限）：{label_source: 席位数}。
        # 质量塔靠收藏/浏览数判断"值不值得看"，刚发布的作品还没有热度信号，分数被
        # 系统性压低——实测订阅通道口味塔 0.55（与推荐流持平）、质量塔只有 0.15，
        # 纯按分数混排时 50 部的报告里只能进 2 部。配额给这些来源一个固定席位。
        # 只在"该来源进得太少"时生效；想给别的来源留席位就加 key（见 README 来源表）
        "source_quota": {"subscription": 8},
        # 来源配额多臂老虎机（docs/source-as-weight-20261031.md §4.4）：
        # 每个非推荐流通道维护 Beta(α₀ + hits, β₀ + shown - hits) 后验，按 Thompson 采样
        # 或后验均值动态分配报告席位，并为池中有候选的通道提供 min_quota 探索下限。
        "source_quota_bandit": {
            "enabled": False,
            "mode": "thompson",          # thompson | posterior_mean
            "budget_ratio": 0.30,        # 拿 top_n 的多少比例分给非推荐流通道（50×0.30=15 席）
            "min_quota": 1,              # 池中有候选的通道至少保底几席（防冷启动压到 0 席）
            "prior_alpha": 1.0,
            "prior_beta": 1.0,
            "use_hits": True,            # True 用 (点击 ∪ 👍/收藏) 计正例；False 仅看点击
            "respect_manual_floor": True,
        },
        # 分来源校准（docs/source-as-weight-20261031.md §4.3）：
        # final_score = sigmoid(logit(model_score) + b_channel)，
        # b_c = logit((clicks_c + α·p₀) / (impressions_c + α)) - logit(p₀)。
        # 未满 min_impressions 且 min_clicks 门槛的通道强制 b_c = 0.0，攒够曝光自动生效。
        "channel_calibration": {
            "enabled": True,
            "prior_strength": 100.0,
            "min_impressions": 300,
            "min_clicks": 15,
            "max_abs_bias": 1.0,
            "use_hits": False,
        },
        # 来源视图：点报告里的来源 chip，切到该通道自己的榜单，各取分数最高的 N 部
        # （只从候选池里取，某通道池子里不够就有多少显示多少）
        "source_view_n": 50,
        # 「新作采样」通道的发布日期下限（天）。该通道一半供给是"跨时间采样"——
        # 按中文关键词 date_asc 取到的老作品，目的是给训练补老负样本；但它们没有
        # 点击就永远不老化，长期以候选身份占着池子（实测 595/909 部是 2010~2013 年），
        # 按收藏数排序直接霸占榜单前排。这里按发布日期挡在报告之外，库里保留。
        # 0 = 不限制（老作品也进推荐池）
        "new_recent_max_age_days": 365,
        # 系列作品展示成"系列第一章"时，每次出报告最多做几次接口解析（新系列各一次，
        # 解析结果缓存在 series_first 表，之后同系列免费）；0 = 不解析，按原章节展示
        "series_lookup_max": 150,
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
        # 手机版报告里点作品标题：优先唤起 Pixiv App（pixiv://novels/<id>），
        # 唤起失败自动回落网页版。Android 走 intent:// 由系统兜底，iOS 用
        # 1.2 秒可见性检测回落。设为 false 则和以前一样只开网页
        "mobile_open_app": True,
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
