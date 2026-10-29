"""抓取推荐流 → 打分 → 标签屏蔽 → 渲染 HTML 报告。

已评分过的作品（scores 表）自动跳过，重复运行不会重复展示。
被屏蔽标签命中的作品仍会打分并记录，只是不进报告。
"""
import bisect
import json
import math
import re
import webbrowser
from datetime import datetime
from pathlib import Path

import joblib
import yaml
from jinja2 import Environment, FileSystemLoader

from core import blocklist, db, features, settings
from core.pixiv_client import PixivClient


_JP_KANA_RE = re.compile(r"[\u3040-\u30ff]")


def _is_japanese(text):
    """标签里出现平假名/片假名 → 当作日文，模板给它加 lang="ja"。

    只用假名判断：日文标签离不开假名（送假名、助词、片假名词），而中文标签
    （含「中文」「百合」这类汉字词）不含假名。中文作品挂日文系列标签（鬼滅の刃）
    也会被正确标成日文——这正是我们想要的字形。
    """
    return bool(_JP_KANA_RE.search(str(text or "")))


def _fmt_len(n):
    """字数：过万就换"万字"，跟卡片上其它数字（♥ 1.0 万）保持同一套量纲。"""
    try:
        n = int(n or 0)
    except (TypeError, ValueError):
        return "–"
    return f"{n / 10000:.1f} 万字" if n >= 10000 else f"{n} 字"


def _fmt_num(n):
    try:
        n = int(n or 0)
    except (TypeError, ValueError):
        return "–"
    return f"{n / 10000:.1f} 万" if n >= 10000 else str(n)


def _fmt_series(name):
    """系列名补书名号，但名字里**已经**带《》时不再套一层。

    Pixiv 的 series_title 有时就是作品名（《人偶女仆》），直接套会渲染成
    《《人偶女仆》》——线上报告里出现过 8 处。
    """
    s = str(name or "").strip()
    if not s:
        return ""
    return s if s[0] in "《（(" else f"《{s}》"


def resolve_blocked_tags(cfg):
    """屏蔽标签 = config.yaml 的 recommend.blocked_tags + 报告页「🏷」点选的补充名单。"""
    tags = [t.strip() for t in (cfg["recommend"].get("blocked_tags") or [])
            if t and t.strip()]
    for t in blocklist.load():
        if t not in tags:
            tags.append(t)
    return tags


def normalize_boost(rec_cfg):
    """boost_tags 支持三种写法，返回 {标签: 倍率}：

      - 列表 + boost_factor：["A", "B"] → {A: f, B: f}（统一倍率）
      - 映射：{A: 3.0, B: 1.5}（各自倍率）
      - 映射的列表：[{A: 3.0}, {B: 1.5}]——宽容写法，逐项合并；
        否则 dict 会被 str() 成 "{'A': 3.0}" 这种假标签名，倍率静默失效
    """
    bt = rec_cfg.get("boost_tags") or []
    factor = float(rec_cfg.get("boost_factor", 2.0))
    if isinstance(bt, dict):
        out = {}
        for k, v in bt.items():
            k = str(k).strip()
            if not k:
                continue
            try:
                out[k] = float(v)
            except (TypeError, ValueError):
                # 配置手误（如 "BL": "high"）不应让整次推荐崩掉，跳过并提示
                print(f"[警告] boost_tags 的倍率 {k}: {v!r} 不是数字，已忽略")
                continue
        return out
    out = {}
    for item in bt:
        if isinstance(item, dict):
            for k, v in item.items():
                k = str(k).strip()
                try:
                    if k:
                        out[k] = float(v)
                except (TypeError, ValueError):
                    continue
            continue
        t = str(item).strip()
        if t:
            out[t] = factor
    return out


def apply_boost(prob, boost_map, matched):
    """命中高价值标签时按赔率（odds）乘数提升分数。
    在赔率空间做乘法是保持概率语义的合规方式：p=0.5、倍率 3 → p'=0.75。
    命中多个标签时倍率连乘；结果永不低于原分数（概率已饱和时不降分）。
    """
    if not matched:
        return prob
    p = min(max(prob, 1e-6), 1.0 - 1e-6)
    odds = p / (1.0 - p)
    for t in matched:
        odds *= boost_map[t]
    return max(prob, min(odds / (1.0 + odds), 0.999))


def apply_diversity(candidates, top_n, mmr_lambda=0.7, max_per_author=2):
    """slate 级重排：MMR（相关性-多样性权衡）+ 同作者配额。

    candidates 须已按分数降序。先按 MMR 贪心选择（λ·分数 − (1−λ)·与已选的最大
    相似度，相似度 = 0.7·标签 Jaccard + 0.3·同作者），作者命中配额的作品跳过；
    若配额把候选全部卡死则放开兜底，保证报告不为空。
    """
    def sim(a, b):
        sa, sb = set(a["tags"]), set(b["tags"])
        jac = len(sa & sb) / len(sa | sb) if (sa or sb) else 0.0
        same_author = 1.0 if (a["author"] and a["author"] == b["author"]) else 0.0
        return 0.7 * jac + 0.3 * same_author

    remaining = list(candidates)
    picked, author_cnt = [], {}
    while remaining and len(picked) < top_n:
        best, best_val = None, None
        for it in remaining:
            if it["author"] and author_cnt.get(it["author"], 0) >= max_per_author:
                continue
            pen = max((sim(it, p) for p in picked), default=0.0)
            val = mmr_lambda * it["score"] - (1 - mmr_lambda) * pen
            if best_val is None or val > best_val:
                best, best_val = it, val
        if best is None:  # 配额卡死兜底：取剩余最高分
            best = remaining[0]
        remaining.remove(best)
        if best["author"]:
            author_cnt[best["author"]] = author_cnt.get(best["author"], 0) + 1
        picked.append(best)
    return picked


def exploration_items(pool, shown, n_slots):
    """探索位：从候选池 30%~70% 分位带挑 n_slots 部，补进报告尾部。

    纯按分展示只会收集头部反馈，模型永远不知道中游作品喜不喜欢（反馈闭环）。
    探索项打上 explore 标记（模板渲染「🧪 探索」徽章）；被点开后走
    clicked_unbookmarked / 收藏 等通道，比头部作品的反馈更有信息量。
    pool 必须已按分数降序；已在 shown 里的不重复选；分位带不足时有多少给多少。
    """
    n = len(pool)
    lo = max(1, math.ceil(n * 0.3))
    hi = max(1, math.ceil(n * 0.7))
    shown_ids = {i["novel_id"] for i in shown}
    picks = []
    for rank, it in enumerate(pool, 1):
        if len(picks) >= n_slots:
            break
        if not (lo <= rank <= hi) or it["novel_id"] in shown_ids:
            continue
        it["explore"] = True
        picks.append(it)
    return picks


def _better_count(pool_sorted, score):
    """降序池中分数严格高于 score 的个数（并列不算更优）。

    降序列表取负即为升序，二分求边界；避免对整个池子逐条线性扫描。
    """
    return bisect.bisect_left(pool_sorted, -score, key=lambda x: -x)


def tier_for(score, pool_sorted):
    """按传入分数集合的分位数分档（相对名次，不是概率）：前 20% 强推、前 50% 可看、其余略过。

    pool_sorted 必须是**将要展示的那批**分数（已降序），不是整个候选池——
    按池子算会让前 20% 覆盖整个面板，三档退化成一档（见 main() 里的说明）。
    调用方只排一次，避免逐条重排整个池子。
    """
    n = len(pool_sorted)
    if n == 0:
        return "可看"
    rank = _better_count(pool_sorted, score) + 1  # 并列分数取更优档
    if rank <= max(1, math.ceil(n * 0.2)):
        return "强推"
    if rank <= max(1, math.ceil(n * 0.5)):
        return "可看"
    return "略过"


def load_auto_boost(path=None):
    """读取 tune_boost.py 生成的自动权重文件（不存在或损坏则忽略）。"""
    p = Path(path) if path else settings.DATA_DIR / "auto_boost.yaml"
    if not p.exists():
        return {}
    try:
        data = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
        # users入り 人气徽章不是内容标签：老版本/手改的权重文件里可能残留，读入时剔除
        return {str(k).strip(): float(v) for k, v in data.items()
                if str(k).strip() and features.is_content_tag(k)}
    except Exception as e:
        print(f"[警告] 自动权重文件读取失败，已忽略：{e}")
        return {}


def novel_url(novel_id):
    return f"https://www.pixiv.net/novel/show.php?id={novel_id}"


_SOURCE_BADGES = {
    "recommended_recent": "推荐流",
    "follow_recent": "关注作者",
    "new_recent": "新作采样",
    "author_recent": "同作者",
    "peer_recent": "同好收藏",
    "series_recent": "系列续章",
}


def to_item(rec, score, matched):
    tags = rec["tags"]
    if isinstance(tags, str):
        tags = json.loads(tags)
    # 内容标签 vs 元数据标签（语言/篇幅/R-18 等）在**展示**层就分开：
    # 训练侧早已用 is_content_tag 排除它们，报告却曾把「中文/中国语/Chinese/中國語」
    # 逐条渲染成 chip——一部作品能挂 5 个同义语言标记，把真正的口味标签挤下去。
    content_tags = [t for t in tags if features.is_content_tag(t)]
    meta_tags = [t for t in tags if not features.is_content_tag(t)]
    return {
        "novel_id": rec["novel_id"],
        "title": rec["title"],
        "author": rec["user_name"],
        "url": novel_url(rec["novel_id"]),
        "tags": tags,
        "tags_content": content_tags,
        "meta_tags": meta_tags,
        "text_length": rec["text_length"],
        "total_bookmarks": rec["total_bookmarks"],
        "total_view": rec["total_view"],
        "is_series": bool(rec["is_series"]),
        "r18": bool(rec["r18"]),
        "series_title": rec["series_title"],
        "series_id": rec.get("series_id"),
        "score": float(score),
        "score_pct": int(round(float(score) * 100)),
        "blocked_by": list(matched),
        "source_badge": _SOURCE_BADGES.get(rec.get("label_source"), ""),
    }


def attach_explanations(model, pairs, series_likes=None, author_likes=None,
                        top_k=3):
    """给展示项补「命中」标签（模型 top-k 正贡献），失败只降级不报错。

    pairs 是 [(item, rec)]：rec 是数据库行（特征来源），item 是渲染用的展示项。
    解释来自同一个模型的同一份特征，因此与排序结果天然一致；旧模型/非线性格
    （如 lightgbm）不支持时 explain_records 返回空列表，报告只是少一行。
    """
    if not pairs:
        return
    try:
        expl = features.explain_records(
            model, [r for _, r in pairs], top_k=top_k,
            series_likes=series_likes, author_likes=author_likes)
    except Exception as e:                      # noqa: BLE001 —— 解释是锦上添花
        print(f"[提示] 「命中」标签生成失败，报告将不显示解释：{e}")
        return
    for (item, _), tags in zip(pairs, expl):
        item["why_tags"] = tags



def enrich_series(conn, client, items, max_lookups=60):
    """系列作品改指向该系列的第一章（报告里点进去从第 1 章开始读）。

    推荐命中的常是系列中间某章（"第 16 章 …"），直接点会从半截开始。这里解析出
    系列第一章，报告就把标题/链接换成第一章，并标注共几章。

    series_id 的解析顺序（越往后越贵）：
      1. 行内已有 series_id —— 新采集的数据都有
      2. 同系列标题下已解析过的兄弟行 —— 同一系列往往有多个章节在库里，免费
      3. 接口 novel_detail 查一次 —— 老库的历史行（series_id 为 NULL），结果写回库
    第一章信息缓存在 series_first 表，同一系列终身只查一次接口。

    max_lookups 限制本次最多做几次接口调用（报告可能有几百条，全查太慢），
    没轮到的下次出报告时接着补。返回本次补上"第一章"的条目数。
    """
    if client is None or not items:
        return 0
    budget = max(0, int(max_lookups or 0))
    total_budget = budget
    cache = {}       # series_id -> {"first_novel_id", "first_title", "chapter_count"} | None
    title_map = {}   # 系列标题 -> series_id（同一批里多个章节共用，省一次查库/接口）
    hits = 0
    for it in items:
        if not it.get("is_series"):
            continue
        title = it.get("series_title") or ""
        sid = (it.get("series_id") or title_map.get(title)
               or db.series_id_by_title(conn, title))
        if not sid and budget > 0:
            budget -= 1
            if (total_budget - budget) % 25 == 0:
                print(f"  系列解析中…（本次已调用 {total_budget - budget} 次接口）")
            sid = client.novel_series_id(it["novel_id"])
            if sid:
                db.set_novel_series_id(conn, it["novel_id"], sid)
        if not sid:
            continue
        it["series_id"] = sid
        if title:
            title_map[title] = sid
        if sid not in cache:
            info = db.get_series_first(conn, sid)
            if not info and budget > 0:
                budget -= 1
                info = client.series_first(sid)
                if info:
                    db.save_series_first(conn, sid, info["first_novel_id"],
                                         info.get("first_title"),
                                         info.get("chapter_count"))
            cache[sid] = info
        info = cache[sid]
        if not info or not info.get("first_novel_id"):
            continue
        it["first_novel_id"] = int(info["first_novel_id"])
        it["first_title"] = info.get("first_title") or ""
        it["chapter_count"] = int(info.get("chapter_count") or 0)
        it["first_url"] = novel_url(it["first_novel_id"])
        it["is_first_chapter"] = it["first_novel_id"] == it["novel_id"]
        hits += 1
    conn.commit()
    return hits


def score_feed(conn, feed, model, blocked_tags, boost_map=None, feed_aging_days=7,
               series_likes=None, author_likes=None, run_id=None):
    """对推荐流中的新作品打分并入库，返回 (shown, blocked_list, new_count)。

    标签语义（PU 式）：打分只表示"进了报告"，训练标签要等你真的点开读过：
    首次入库的未收藏新作一律 label=NULL（recommended_recent，不参与训练），
    点开链接读过且满老化窗口仍未收藏才转负（recommended_unbookmarked，训练时降权）。
    之后你收藏了它，收藏永远赢。boost_map 为高价值标签 → 倍率。
    """
    boost_map = boost_map or {}
    already = db.get_scored_ids(conn)
    warned = False

    # 先收集本批新作品，整批构建特征、一次 predict（feed 大时显著快于逐条预测）
    pending, pending_ids = [], set()
    for n in feed:
        try:
            nid = int(n["id"])
        except (KeyError, TypeError, ValueError):
            continue
        if nid in already or nid in pending_ids:
            continue
        pending.append((nid, n))
        pending_ids.add(nid)

    if not pending:
        return [], [], 0

    recs = [db.parse_novel(n) for _, n in pending]
    probs = features.score_records(model, recs, series_likes=series_likes,
                                   author_likes=author_likes)

    shown, blocked_list, new_count = [], [], 0
    pairs = []                                  # [(item, rec)] 供「命中」标签解释
    for (nid, n), rec, raw in zip(pending, recs, probs):
        if "is_bookmarked" not in n and not warned:
            warned = True
            print("[提示] 推荐流响应缺少 is_bookmarked 字段，已收藏作品漏网时无法识别"
                  "（后续会被收藏数据自动纠正）")
        label, source = db.classify_feed_item(n, feed_aging_days, "recommended")
        bookmarked = label == 1
        db.upsert_novel(conn, n, label=label, label_source=source, run_id=run_id)

        score = float(raw)
        tag_set = json.loads(rec["tags"])
        matched = [t for t in blocked_tags if t in tag_set]
        matched_boost = [t for t in tag_set if t in boost_map]
        if matched_boost:
            score = apply_boost(score, boost_map, matched_boost)
        db.record_score(conn, nid, score, matched)
        new_count += 1

        item = to_item({**rec, "label_source": source}, score, matched)
        item["boost_tags"] = matched_boost
        item["boosted"] = bool(matched_boost)
        if bookmarked:
            continue  # 已收藏过的不需要再推荐
        if matched:
            blocked_list.append(item)
        else:
            shown.append(item)
            pairs.append((item, rec))
    attach_explanations(model, pairs, series_likes, author_likes)
    conn.commit()
    return shown, blocked_list, new_count


def pending_recommend_items(conn, model, blocked_tags, boost_map=None,
                            series_likes=None, author_likes=None, exclude_ids=None,
                            limit=5000, min_text_length=0):
    """补充尚未处理的历史候选，返回展示项（格式同 score_feed）。

    报告不应只含本次新抓的：窗口内曝光过、你还没处理的（label=NULL——没点链接
    去读、没打过分、没收藏、也还没过老化窗）更该留在报告里等处理。
    已处理过的天然被排除：读过/打过分→label 或来源变化，收藏→label=1，
    超老化窗→转 0，插件"看过标题"→title_skipped。

    分数用当前模型重算（与本次新作品同尺度混排），并同步刷新 scores；
    屏蔽按**当前**名单重判——所以取消屏蔽后，原本被屏蔽的作品会重新出现。

    limit 是"本次参与重算的候选上限"（recommend.pool_limit，默认 5000）：
    重算整池只要几秒（本机 4400 部约 3.7s），而按**旧分数**截断会让新采集的候选
    （还没有分数 → COALESCE 成 0）永远排在后面、进不了池子——同作者通道刚捞回来的
    作品就这样被无声吞掉了。排序改成"没展示过的优先 → 没评过分的优先 → 新的优先"，
    万一池子超过上限，先算的也是真正没看过的新候选。

    min_text_length：**展示侧**的字数兜底（与入库过滤同口径：只卡单篇，系列豁免）。
    入库过滤只挡新数据，历史残留（规则上线前抓到的短篇）仍躺在库里，所以这里再挡一次。
    """
    boost_map = boost_map or {}
    exclude_ids = exclude_ids or set()
    rows = conn.execute(
        """SELECT n.* FROM novels n
           LEFT JOIN scores s ON s.novel_id = n.novel_id
           LEFT JOIN impressions i ON i.novel_id = n.novel_id
           WHERE n.label IS NULL
             AND n.label_source IN ('recommended_recent', 'follow_recent', 'new_recent',
                                    'author_recent', 'peer_recent', 'series_recent')
             AND NOT (n.text_length > 0 AND n.text_length < ? AND n.is_series = 0)
           ORDER BY (i.shown_at IS NOT NULL) ASC, (s.novel_id IS NULL) DESC,
                    n.first_seen DESC
           LIMIT ?""", (int(min_text_length or 0), int(limit))).fetchall()
    recs = [dict(r) for r in rows if r["novel_id"] not in exclude_ids]
    if not recs:
        return []
    probs = features.score_records(model, recs, series_likes=series_likes,
                                   author_likes=author_likes)

    items = []
    pairs = []
    for rec, raw in zip(recs, probs):
        score = float(raw)
        tags = json.loads(rec["tags"]) if rec["tags"] else []
        matched = [t for t in blocked_tags if t in tags]
        matched_boost = [t for t in tags if t in boost_map]
        if matched_boost:
            score = apply_boost(score, boost_map, matched_boost)
        db.record_score(conn, rec["novel_id"], score, matched)   # 刷新分数/屏蔽标记
        if matched:
            continue
        item = to_item(rec, score, matched)
        item["boost_tags"] = matched_boost
        item["boosted"] = bool(matched_boost)
        items.append(item)
        pairs.append((item, rec))
    attach_explanations(model, pairs, series_likes, author_likes)
    conn.commit()
    return items


def render_report(cfg, shown, blocked_list, new_count, auc, sub_items=None,
                  auc_detail=None, mobile=False):
    """渲染报告 HTML。mobile=True 时用手机版布局（同数据，触屏优化的另一套模板）。"""
    env = Environment(
        loader=FileSystemLoader(settings.PACKAGE_DIR), autoescape=True
    )
    # 日文标签（入れ替わり / 立場逆転）在中文 lang 下会用中文字形渲染，假名与汉字
    # 都变形。给它们单独标 lang="ja"，浏览器就会挑正确的日文字体回退。
    env.filters["ja"] = _is_japanese
    env.filters["fmtlen"] = _fmt_len
    env.filters["fmtnum"] = _fmt_num
    env.filters["series"] = _fmt_series
    tpl = env.get_template("report.mobile.html.j2" if mobile else "report.html.j2")
    return tpl.render(
        generated_at=datetime.now().strftime("%Y-%m-%d %H:%M"),
        auc=f"{auc:.3f}" if auc else "–",
        auc_detail=auc_detail,
        total_scored=new_count,
        items=shown,
        sub_items=sub_items or [],
        blocked_items=blocked_list,
        # 手机版：点击作品优先唤起 Pixiv App（pixiv://novels/<id>），失败回落网页版
        open_app=bool((cfg.get("output") or {}).get("mobile_open_app", True)),
    )


def main(cfg=None, db_path=None, model_path=None, feed=None, open_browser=None,
         auto_boost_path=None):
    cfg = cfg or settings.load_config()
    model_path = Path(model_path) if model_path else settings.MODEL_PATH
    db_path = Path(db_path) if db_path else settings.DB_PATH

    if not model_path.exists():
        raise SystemExit("[终止] 未找到模型文件，请先运行: python train.py")
    try:
        model = joblib.load(model_path)
    except Exception as e:
        raise SystemExit(
            f"[终止] 模型加载失败：{e}。通常是 sklearn 版本变化导致反序列化不兼容，"
            "请重新运行 python train.py")
    import sklearn
    mver = model.get("meta", {}).get("sklearn_version")
    if mver and mver != sklearn.__version__:
        print(f"[提示] 模型由 sklearn {mver} 训练，当前 {sklearn.__version__}；"
              f"如出现异常请重新运行 python train.py")

    # interactive 必须在 feed 被重新赋值前确定：feed 一旦是生成器就不再是 None，
    # 若在下面用 `feed is None` 判断会永远为假，导致反馈服务器分支成为死代码。
    interactive = feed is None
    client = None
    if feed is None:
        client = PixivClient(cfg)
        client.login()
        feed = client.recommended(int(cfg["recommend"]["pages"]))

    blocked_tags = resolve_blocked_tags(cfg)
    if blocked_tags:
        print(f"[屏蔽] 生效的屏蔽标签：{blocked_tags}")
    manual = normalize_boost(cfg["recommend"])
    auto = load_auto_boost(auto_boost_path)
    boost_map = {**auto, **manual}  # 手动配置覆盖同名的自动权重
    if boost_map:
        origin = f"手动覆盖：{manual}" if manual else "全部来自自动调权（tune_boost.py）"
        print(f"[高价值标签] 生效 {len(boost_map)} 条（{origin}）")

    conn = db.connect(db_path)
    run_id = db.new_run_id()  # 本次推荐运行批次号，随首次入库写入 novels.run_id
    series_likes = db.series_like_counts(conn)
    author_likes = db.author_like_counts(conn)
    shown, blocked_list, new_count = score_feed(
        conn, feed, model, blocked_tags, boost_map,
        feed_aging_days=float(cfg["collect"].get("feed_aging_days", 7)),
        series_likes=series_likes, author_likes=author_likes, run_id=run_id,
    )
    # 顺带做老化转正：窗口内未标注的作品到期后转为负样本
    aged = db.age_unlabeled(conn, {
        "recommended_recent": float(cfg["collect"].get("feed_aging_days", 7)),
        "follow_recent": float(cfg["collect"].get("follow_aging_days", 7)),
        "new_recent": float(cfg["collect"].get("feed_aging_days", 7)),
        "author_recent": float(cfg["collect"].get("feed_aging_days", 7)),
        "peer_recent": float(cfg["collect"].get("feed_aging_days", 7)),
        "series_recent": float(cfg["collect"].get("feed_aging_days", 7)),
    })
    if aged:
        print(f"[老化] {aged} 部过窗未标注作品已转为负样本，下次训练生效")

    # ---- 订阅标签：喜欢的标签的新作，单独成一个区块推荐 ----
    sub_items = []
    scfg = cfg.get("subscribe") or {}
    if scfg.get("enabled", False):
        import subscribe
        train_top = subscribe.read_train_top()
        tags = subscribe.resolve_tags(scfg, auto, train_top["tags"],
                                      train_top["taste_tags"])
        if tags:
            print(f"[订阅] 生效标签：{tags}")
            if client is not None:
                crawled = subscribe.crawl_new(conn, client, cfg, tags, run_id=run_id)
                print(f"[订阅] 新抓取 {crawled} 部")
            sub_items = subscribe.score_and_render_items(
                conn, model, blocked_tags, boost_map,
                max_items=scfg.get("max_items"),
                window_days=scfg.get("lookback_days", scfg.get("first_days", 30)),
                min_text_length=int(cfg["collect"].get("min_text_length") or 0))
            print(f"[订阅] 本次推荐 {len(sub_items)} 部订阅新作")
        else:
            print("[订阅] 未配置订阅标签（subscribe.tags 或 auto_from_boost）")
    # 补充历史未处理作品：报告不只有本次新抓的，上次没处理的这次还在
    extra = pending_recommend_items(
        conn, model, blocked_tags, boost_map, series_likes=series_likes,
        author_likes=author_likes, exclude_ids={i["novel_id"] for i in shown},
        limit=int(cfg["recommend"].get("pool_limit", 5000)),
        min_text_length=int(cfg["collect"].get("min_text_length") or 0))
    if extra:
        print(f"[推荐] 补充 {len(extra)} 部历史未处理作品（未读/未评分/未收藏）")
        shown = shown + extra

    pool = [i for i in shown if i["score"] >= float(cfg["recommend"]["min_score"])]
    pool.sort(key=lambda i: -i["score"])

    dcfg = cfg["recommend"]
    top_n = int(dcfg.get("top_n", 50))
    # 探索位：从候选池中游（30%~70% 分位）刻意挑几部补进报告尾部——纯按分展示
    # 只会收集头部反馈，模型永远不知道中游作品喜不喜欢（反馈闭环）
    explore_n = int(dcfg.get("explore_slots", 0) or 0)
    explore_n = max(0, min(explore_n, top_n // 2))  # 主体仍是高分，探索位最多占一半
    main_n = max(1, top_n - explore_n)
    if dcfg.get("diversity", True):
        shown = apply_diversity(pool, main_n,
                                float(dcfg.get("mmr_lambda", 0.7)),
                                int(dcfg.get("max_per_author", 2)))
    else:
        shown = pool[:main_n]
    if explore_n and len(pool) > len(shown):
        shown = shown + exploration_items(pool, shown, explore_n)

    # 分档按**展示集合**算，不是整个候选池：池子通常有几百部，而报告只取前 top_n，
    # 按池子算会导致「前 20%」几乎覆盖整个面板（实测 50 部里 43 部都是「强推」，
    # 「略过」永远不出现，三档退化成一种）。按展示集合算，档位才等于"它在这批里的位置"。
    shown_scores = sorted((i["score"] for i in shown), reverse=True)
    for rank, it in enumerate(shown, 1):
        it["rank"] = rank
        it["tier"] = tier_for(it["score"], shown_scores)
        it["pool_total"] = len(pool)
    blocked_list.sort(key=lambda i: -i["score"])

    # 系列作品：展示项改成指向该系列第一章（避免点进去从中间某章开始读）
    series_hits = enrich_series(
        conn, client, shown + sub_items,
        max_lookups=int(dcfg.get("series_lookup_max", 150)))
    series_items = sum(1 for i in shown + sub_items if i.get("is_series"))
    if series_hits:
        print(f"[系列] {series_hits}/{series_items} 部系列作品已改为指向第一章"
              f"（其余没有系列 id，或超出本次解析预算 series_lookup_max）")

    # 登记"在报告里出现过"（只影响下轮轮换，不算曝光）：曝光 = 你点开链接去读过
    # 或打过分（见 db._AGING_NEEDS_CLICKED / record_click）——只是展示过不算
    db.record_shown(conn, [i["novel_id"] for i in shown]
                    + [i["novel_id"] for i in blocked_list])
    conn.close()

    meta = model.get("meta", {})
    auc = meta.get("temporal_auc") or meta.get("cv_auc")
    auc_detail = None
    if meta.get("model") == "two_tower" and meta.get("quality_auc") is not None:
        auc_detail = (f"质量塔 {meta['quality_auc']:.3f} ｜ "
                      f"口味塔 {meta['taste_auc']:.3f}")
    html = render_report(cfg, shown, blocked_list, new_count, auc, sub_items,
                         auc_detail)
    out_path = settings.report_path(cfg)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html, encoding="utf-8")
    # 手机版：同一份报告数据的触屏布局，server.py 的 /m 路由与启动二维码指向它
    mobile_path = settings.mobile_report_path(out_path)
    mobile_path.write_text(
        render_report(cfg, shown, blocked_list, new_count, auc, sub_items,
                      auc_detail, mobile=True),
        encoding="utf-8")

    print(f"[完成] 本次新评分 {new_count} 部 ｜ 屏蔽 {len(blocked_list)} 部 ｜ 展示 {len(shown)} 部")
    print(f"[完成] 报告已生成：{out_path}")
    print(f"[完成] 手机版报告已生成：{mobile_path}（server.py 的 /m 路由使用）")
    if open_browser is None:
        open_browser = bool(cfg["output"]["open_browser"])
    if open_browser and new_count + len(blocked_list) > 0:
        use_server = bool(cfg["output"].get("local_server", True))
        if interactive and use_server:
            # 交互模式：起本地服务器（👍/👎 打分、插件曝光上报、手机远程访问），Ctrl+C 停止
            from server import serve_blocking, access_urls
            port = int(cfg["output"].get("serve_port", 8765))
            print("[提示] 报告中的 👍/👎 打分需要在本地服务器模式下才能保存")
            try:
                # 访问地址由 serve_blocking 的启动横幅统一打印，这里只负责打开浏览器
                webbrowser.open(access_urls(port)[0])
            except Exception:
                pass
            serve_blocking(port, db_path=db_path, report_path=out_path)
            return {"new": new_count, "blocked": len(blocked_list), "shown": len(shown)}
        try:
            webbrowser.open(out_path.as_uri())
        except Exception:
            pass
    return {"new": new_count, "blocked": len(blocked_list), "shown": len(shown)}


if __name__ == "__main__":
    main()
