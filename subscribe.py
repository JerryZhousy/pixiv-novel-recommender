"""订阅标签：把"你喜欢的标签"在一段时间内的全部新作抓回来、打分，
在报告里单独成一个区块推荐。

与主推荐流的区别：
  - 来源是标签精确搜索（你主动圈定的口味），不是 Pixiv 推荐算法
  - 抓回来的作品 label=NULL（source=subscription）：它们是主动抓取的候选，
    不是"曝光后未收藏"，因此**不参与训练、不会被老化窗口转负**；
    你之后收藏/打分时才变成正式样本
  - 抓取窗口固定回看 lookback_days 天（默认 30），而不是"上次抓取之后"：
    天天跑也能拿到整段窗口内的新作，报告不会只剩最近一天的作品；
    游标只用于"上次跑得更早"时把窗口再往前推（不漏抓），见 crawl_new
  - 作品级缓存：抓到已在缓存里的作品（已标注/已评分）直接用库里的数据，
    不再重复写入——窗口固定回看多天，同一部作品每天都会被搜到，
    缓存让频繁运行省下重复处理（搜索照常，才能发现刚发布的新作）
"""
from datetime import datetime, timedelta
from pathlib import Path

from core import db, features


def read_train_top(path=None):
    """读取 train.py 写入的订阅源标签（data/train_top_tags.json）。

    返回 {"tags": [...], "taste_tags": [...]}：tags 是 train 输出的口味标签
    （高价值候选 + 口味画像标签，受 from_train 截断），taste_tags 是口味画像
    （口味塔）的正向标签前 N 名（仅标签特征）。老版本 JSON 没有 taste_tags
    字段，按空列表处理。
    """
    import json
    from core import settings
    p = Path(path) if path else settings.DATA_DIR / "train_top_tags.json"
    out = {"tags": [], "taste_tags": []}
    if not p.exists():
        return out
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            for key in ("tags", "taste_tags"):
                out[key] = [str(t).strip() for t in (data.get(key) or [])
                            if str(t).strip()]
    except Exception:
        return out
    return out


def resolve_tags(sub_cfg, auto_boost, train_tags=None, taste_tags=None):
    """订阅标签 = 手动 tags + 自动调权 top N（过 min_factor）+ train 输出前 N
    + 口味画像（口味塔）正向标签前 N。

    四个来源按此顺序合并去重（手动 > 自动调权 > train 输出 > 口味画像标签）。
    users入り 人气徽章、続編希望 等读者愿望标签不是内容标签
    （`features.is_content_tag`），任何来源都不纳入。
    """
    def ok(t):
        return bool(t) and features.is_content_tag(t)

    tags = []
    for t in (sub_cfg.get("tags") or []):
        t = str(t).strip()
        if ok(t) and t not in tags:
            tags.append(t)
    n_auto = int(sub_cfg.get("auto_from_boost") or 0)
    if n_auto > 0 and auto_boost:
        min_factor = float(sub_cfg.get("min_factor", 1.3))
        added = 0
        for t, f in sorted(auto_boost.items(), key=lambda kv: -kv[1]):
            if added >= n_auto:
                break
            if not ok(t) or f < min_factor or t in tags:
                continue
            tags.append(t)
            added += 1
    n_train = int(sub_cfg.get("from_train", 5) or 0)
    added = 0
    for t in (train_tags or []):
        if added >= n_train:
            break
        if not ok(t) or t in tags:
            continue
        tags.append(t)
        added += 1
    n_taste = int(sub_cfg.get("from_taste", 10) or 0)
    added = 0
    for t in (taste_tags or []):
        if added >= n_taste:
            break
        if not ok(t) or t in tags:
            continue
        tags.append(t)
        added += 1
    return tags


def crawl_new(conn, client, cfg, tags, run_id=None):
    """按标签抓取窗口内的作品：至少回看 lookback_days 天（默认 30）。

    窗口起点 = min(上次游标, 今天 - lookback_days)：
      - 天天跑：起点固定为 lookback_days 天前，报告里是整段窗口的新作，
        而不是只剩"上次运行到现在"这一天
      - 隔了很久没跑：起点取更早的游标，不会漏掉这段时间

    作品级缓存：窗口固定回看多天，同一部作品会被反复抓到——已标注（收藏/反馈/
    老化）或已评分（报告展示过）的作品再写一次不会改变任何结果，直接用库里的
    缓存跳过（`db.cached_candidate_ids`），只对新增与未处理的候选走 upsert。
    搜索本身照常进行（才能发现刚发布的新作），省下的是重复写入与标签解析。
    作品以 label=NULL、source=subscription 入库；run_id 记录本次运行批次。
    返回本次实际写入（新增/更新）的数量。
    """
    scfg = cfg.get("subscribe") or {}
    today = datetime.now().date()
    # lookback_days 是本窗口长度；first_days 是旧键名（语义相同），显式配置仍生效
    lookback_days = int(scfg.get("lookback_days",
                                 scfg.get("first_days", 30)) or 30)
    max_pages = int(scfg.get("max_pages_per_tag", 2))
    window_start = today - timedelta(days=lookback_days)
    crawled = 0
    for tag in tags:
        last = db.get_tag_last_crawl(conn, tag)
        start = window_start
        if last:
            last_date = datetime.fromisoformat(last).date()
            start = min(last_date, window_start)   # 游标更早则往前推，避免漏抓
        start_s, end = start.isoformat(), today.isoformat()
        # 先收齐本标签窗口内的结果，再一次性判定哪些已缓存
        batch = list(client.search_novels(
            tag, max_pages=max_pages, sort="date_desc",
            search_target="exact_match_for_tags",
            start_date=start_s, end_date=end))
        ids = []
        for n in batch:
            try:
                ids.append(int(n["id"]))
            except (KeyError, TypeError, ValueError):
                continue
        cached = db.cached_candidate_ids(conn, ids)
        count = 0
        for n in batch:
            try:
                nid = int(n["id"])
            except (KeyError, TypeError, ValueError):
                continue
            if nid in cached:
                continue                      # 已缓存：直接用库里的，不再重复处理
            label = 1 if n.get("is_bookmarked") else None
            db.upsert_novel(conn, n, label=label,
                            label_source="bookmark_feed" if label == 1
                            else "subscription", run_id=run_id)
            count += 1
        # 只有确实抓到作品才推进游标：搜索失败（网络异常被内部吞掉）时
        # 不推进，避免下次漏抓这段窗口
        if ids:
            db.set_tag_last_crawl(conn, tag,
                                  datetime.now().isoformat(timespec="seconds"))
        crawled += count
        print(f"[订阅] 「{tag}」{start_s} ~ {end}：抓到 {len(ids)} 部"
              f"（回看 {lookback_days} 天：新增/更新 {count}，"
              f"缓存命中 {len(ids) - count}）")
    return crawled


def score_and_render_items(conn, model, blocked_tags, boost_map, max_items=None,
                           window_days=None, min_text_length=0, record=True):
    """给订阅候选打分，返回按分数降序、过滤屏蔽后的展示项。

    候选 = 窗口内（window_days 天前至今首次入库）且 label=NULL（你还没处理）的
    订阅作品，分两组：
      - **没展示过的**（无评分）优先占位：新抓到的先看
      - **展示过但一直没处理的**（有评分）按分数补位：报告不会只剩新抓的一两条，
        积压的候选仍然可见、可以继续处理
    window_days 限定"订阅新作"的时间范围（与抓取窗口一致），避免陈年旧作一直占位。
    max_items 限制展示数量（None/0 不限）。

    record：是否在这里直接记分。默认 True（订阅作品自成一块展示时，返回的
    items 就是最终展示集合）。recommend.main 现在把订阅候选并进所有来源的大池子
    再按分数截断 top_n，这里返回的几百部里可能只有几部真进报告——那种情况要传
    record=False，由调用方只给**最终展示**的作品记分。否则被截掉的作品会被当成
    "已展示"，下一轮排到队尾，永远轮不到（历史上订阅候选就是这样静默消失的）。

    min_text_length：展示侧字数兜底（与入库过滤同口径，只卡单篇、系列豁免）——
    入库过滤只挡新数据，规则上线前抓到的短篇仍躺在库里，这里再挡一次。
    """
    import json

    from core import features
    from recommend import to_item, apply_boost, split_boost_tags, tier_for

    boost_map = boost_map or {}

    sql = """SELECT n.*, (s.novel_id IS NOT NULL) AS scored
             FROM novels n LEFT JOIN scores s ON s.novel_id = n.novel_id
             WHERE n.label_source = 'subscription' AND n.label IS NULL
               AND NOT (n.text_length > 0 AND n.text_length < ? AND n.is_series = 0)"""
    params = [int(min_text_length or 0)]
    if window_days:
        since = (datetime.now().date()
                 - timedelta(days=int(window_days))).isoformat()
        sql += " AND n.first_seen >= ?"
        params.append(since)
    sql += " ORDER BY scored ASC, s.score DESC"   # 没展示过的优先
    rows = conn.execute(sql, params).fetchall()
    if not rows:
        return []

    recs = [dict(r) for r in rows]
    probs = features.score_records(model, recs, series_likes=db.series_like_counts(conn),
                                   author_likes=db.author_like_counts(conn))

    items = []
    pairs = []                                  # [(item, rec)] 供「命中」标签解释
    for rec, raw in zip(recs, probs):
        score = float(raw)
        tag_set = json.loads(rec["tags"]) if rec["tags"] else []
        matched = [t for t in blocked_tags if t in tag_set]
        matched_boost = [t for t in tag_set if t in boost_map]
        if matched_boost:
            score = apply_boost(score, boost_map, matched_boost)
        if matched or rec.get("label") is not None:
            # 屏蔽 / 已反馈：记分表示"已处理"，不再参与后续候选（它们不进报告）
            db.record_score(conn, rec["novel_id"], score, matched)
            continue
        item = to_item(rec, score, matched)
        up, down = split_boost_tags(boost_map, matched_boost)
        item["boost_tags"] = up
        item["penalty_tags"] = down
        item["boosted"] = bool(up)
        item["penalized"] = bool(down)
        item["scored"] = bool(rec.get("scored"))   # 内部标记：排序与记分判定用
        items.append(item)
        pairs.append((item, rec))

    # 没展示过的排在前面（新作品先看），组内按分数；已展示未处理的随后补位
    items.sort(key=lambda i: (bool(i.get("scored")), -i["score"]))
    if max_items and len(items) > int(max_items):
        print(f"[订阅] 候选 {len(items)} 部，只展示 {int(max_items)} 部"
              f"（新抓到的优先，subscribe.max_items 可调）")
        items = items[:int(max_items)]
    # 只有真正进入报告、且此前没记分的作品才记分（= 已曝光）：被 max_items 截掉的
    # 这次不记分，否则它们会被永久"消费"掉、再也看不到（历史上就是这样消失的）
    if record:
        for it in items:
            if not it.get("scored"):
                db.record_score(conn, it["novel_id"], it["score"], it["blocked_by"])
            it.pop("scored", None)
    conn.commit()

    # 分档按**实际展示的这批**算（items 已截到 max_items），与 recommend.py 保持一致
    pool_scores = sorted((i["score"] for i in items), reverse=True)
    for it in items:
        it["tier"] = tier_for(it["score"], pool_scores)
    # 「命中」标签：与排序同一个模型、同一份特征，所以解释和顺序天然一致。
    # 只解释真正会展示的那批（max_items 截断掉的没必要算）
    shown_ids = {it["novel_id"] for it in items}
    pairs = [(it, rec) for it, rec in pairs if it["novel_id"] in shown_ids]
    try:
        from recommend import attach_explanations
        attach_explanations(model, pairs,
                            series_likes=db.series_like_counts(conn),
                            author_likes=db.author_like_counts(conn))
    except Exception as e:                      # noqa: BLE001 —— 解释失败不影响报告
        print(f"[提示] 订阅区块「命中」标签生成失败，已跳过：{e}")
    return items
