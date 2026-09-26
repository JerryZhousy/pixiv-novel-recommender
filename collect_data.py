"""采集训练数据。

正样本：你的小说收藏（公开+私密）
负样本：
  ① 推荐流候选（点击后满老化窗口仍未收藏，才成为难负样本）
  ② 关注作者新作（从本地首次抓取起算老化，过窗未收藏才成为难负样本）
  ③ 全站最新小说/检索采样（点击后才可能成为负样本）

标签语义详见 db.py 模块注释；可反复运行，全部增量入库。
"""
import json
import random
import time

from core import db, features, settings
from core.pixiv_client import PixivClient


def warn_missing_bookmark_flag(items_iter, state):
    """is_bookmarked 字段缺失时只警告一次（防御已收藏作品漏网的前提失效）。"""
    for n in items_iter:
        if not state.get("warned") and "is_bookmarked" not in n:
            state["warned"] = True
            print("[提示] feed 响应缺少 is_bookmarked 字段，已收藏作品漏网时将无法识别"
                  "（首回合按未收藏处理，后续会被收藏数据自动纠正）")
        yield n


def play_done_sound():
    """采集完成后播放提示音（Windows 用 winsound 双音；其他平台退化为终端响铃）。"""
    try:
        import winsound
        winsound.Beep(880, 180)
        winsound.Beep(1175, 250)
    except Exception:
        try:
            print("\a", end="", flush=True)
        except Exception:
            pass


def auto_negative_tags(rows, cfg, blocked_tags):
    """从已标注语料挑「过于频繁」的通用标签，补充新作候选检索词。

    「过于频繁」= 出现数 ≥ max(easy_negative_auto_min_support,
    easy_negative_auto_ratio × 语料量)——比例阈值配绝对下限，语料小时
    "20%" 没有意义（10 部里 2 部就占 20%），防冷启动误选。

    收藏率须落在全局均值的中性带 [min_lift×, max_lift×] 内：
    - 高于上界的是心头好标签——拿去检索会把大量对口作品误标为负；
    - 低于下界的是"高频讨厌词"——采样集中在你讨厌的题材上，不再是
      近似随机采样，还会让模型把该标签过度绑定为负（min_lift=0 关闭下界）。

    统计衰减（有意为之）：标签出现越频繁，其收藏率被"构造性"地拉向全局均值
    （占语料 80% 的标签，rate≈全局率），上界对最高频的标签几乎不起作用
    ——这正好就是我们要的通用词。

    users入り 人气徽章不是内容标签；屏蔽标签名显式排除——
    blocked_tags_as_negatives 开启时屏蔽作品会进统计，不能让屏蔽标签本身入选。
    返回按 (出现数降序, 标签名) 排序的前 easy_negative_auto_tags 个（确定性）。
    """
    ccfg = cfg["collect"]
    n_auto = int(ccfg.get("easy_negative_auto_tags", 3) or 0)
    if n_auto <= 0 or not rows:
        return []
    total = len(rows)
    pos = sum(1 for r in rows if r["label"] == 1)
    if pos == 0:
        return []  # 没有正样本就算不出收藏率基准，宁缺毋滥
    p0 = pos / total
    min_support = max(int(ccfg.get("easy_negative_auto_min_support", 20)),
                      int(float(ccfg.get("easy_negative_auto_ratio", 0.2)) * total))
    max_lift = float(ccfg.get("easy_negative_auto_max_lift", 1.2))
    min_lift = float(ccfg.get("easy_negative_auto_min_lift", 0.5))
    bset = {t for t in (blocked_tags or []) if t}

    stats = {}
    for r in rows:
        tags = json.loads(r["tags"]) if isinstance(r["tags"], str) else (r["tags"] or [])
        for t in set(tags):
            if not t or t in bset or not features.is_content_tag(t):
                continue
            s = stats.setdefault(t, [0, 0])
            s[1] += 1
            if r["label"] == 1:
                s[0] += 1
    cand = []
    for t, (p, n) in stats.items():
        if n < min_support:
            continue
        lift = (p / n) / p0
        if min_lift <= lift <= max_lift:
            cand.append((t, n))
    cand.sort(key=lambda x: (-x[1], x[0]))
    return [t for t, _ in cand[:n_auto]]


def easy_negative_search_words(cfg, rows, blocked_tags):
    """新作候选检索词池：config 手写词在前 + 自动高频标签补充（重复保留手写版本）。"""
    ccfg = cfg["collect"]
    manual = [w for w in (ccfg.get("easy_negative_words") or []) if w]
    out = list(manual)
    n_auto = int(ccfg.get("easy_negative_auto_tags", 3) or 0)
    if n_auto <= 0:
        print("[候选③] 自动补充检索词：0 个（easy_negative_auto_tags=0，已关闭）")
        return out
    added = [t for t in auto_negative_tags(rows, cfg, blocked_tags) if t not in out]
    if added:
        out.extend(added)
        print(f"[候选③] 自动补充检索词：{added}")
    else:
        print("[候选③] 自动补充检索词：0 个（无落入收藏率中性带的高频通用标签，"
              "达标词可能已在手写列表中）")
    return out


def main(cfg=None, db_path=None):
    cfg = cfg or settings.load_config()
    conn = db.connect(db_path)
    run_id = db.new_run_id()  # 本次采集批次号，随首次入库写入 novels.run_id
    client = PixivClient(cfg, run_id=run_id)
    client.login()
    state = {"warned": False}

    ccfg = cfg["collect"]
    restrict = ccfg["bookmark_restrict"]
    restricts = ["public", "private"] if restrict == "both" else [restrict]

    pos_total = 0
    pos_new = 0
    for r in restricts:
        print(f"[收藏] 正在拉取 {r} 书签小说（user_id={client.user_id}）…")
        for i, n in enumerate(client.bookmarks(client.user_id, r), 1):
            res = db.upsert_novel(conn, n, label=1, label_source=f"bookmark_{r}",
                                  run_id=run_id)
            pos_total += 1
            pos_new += 1 if res["inserted"] else 0
            if not res["inserted"]:
                print(f"  第 {i} 条已入库（书签按收藏时间倒序，其后均为旧书签），"
                      f"提前结束 {r} 通道")
                break
            if i % 50 == 0:
                print(f"  已处理 {i} 条…")
                conn.commit()
    conn.commit()

    # ---- 候选①：推荐流未收藏（点击后才可能老化为负样本）----
    feed_aging = float(ccfg.get("feed_aging_days", 7))
    # 目标按**库中正样本总数**（收藏规模）算，而不是本次增量拉到的条数：书签按
    # 收藏时间倒序，命中已入库就会提前结束（常常只有个位数），用它算会把目标
    # 缩到几乎没有。抓取量仍受 max_recommended_pages 限制，是逐步逼近的长期目标。
    # 计数器仍用"负样本缺口"：它现在衡量的是**候选池规模**（推荐候选要点开读过
    # 满窗才转负，所以每次只补缺口那么多部，避免无上限翻页）。
    cnt = db.counts(conn)
    pos_db, neg_existing = cnt["pos"], cnt["neg"]
    target_neg = int(pos_db * float(ccfg["negative_ratio"]))
    need = max(0, target_neg - neg_existing)
    print(f"[候选①] 库中已有负样本 {neg_existing}（含已过窗转正的），负样本目标约 {target_neg}"
          f"（库中正样本 {pos_db}×{ccfg['negative_ratio']}），本次最多再收 {need} 部推荐候选"
          f"（点击后满 {feed_aging} 天才转负）")
    candidate_new = 0
    if need > 0:
        print("[候选①] 正在拉取个性化推荐流…")
        for n in warn_missing_bookmark_flag(
                client.recommended(int(ccfg["max_recommended_pages"])), state):
            label, source = db.classify_feed_item(n, feed_aging, "recommended")
            res = db.upsert_novel(conn, n, label=label, label_source=source,
                                  run_id=run_id)
            if res["inserted"] and label is None:
                candidate_new += 1
                if candidate_new % 30 == 0:
                    print(f"  新增待处理候选 {candidate_new}…")
                    conn.commit()
            if candidate_new >= need:
                break
    conn.commit()

    # ---- 候选②：关注作者新作（首次抓取后老化窗口）----
    if ccfg.get("follow_feed", True):
        aging = float(ccfg.get("follow_aging_days", 7))
        print(f"[候选②] 拉取关注作者新作（首次抓取后老化窗口 {aging} 天）…")
        seen_n = 0
        for n in warn_missing_bookmark_flag(
                client.following_novels(int(ccfg.get("follow_max_pages", 20))), state):
            label, source = db.classify_feed_item(n, aging, "follow")
            db.upsert_novel(conn, n, label=label, label_source=source, run_id=run_id)
            seen_n += 1

    # ---- 候选③：新作/检索采样（点击后才可能老化为负样本）----
    if ccfg.get("easy_negatives", True):
        want = int(ccfg.get("easy_negative_count", 100))
        candidate_count = 0

        def _add(n):
            """新作采样首次入库只作为待处理候选，不按发布日期直接标负。"""
            nonlocal candidate_count
            label, source = db.classify_feed_item(n, feed_aging, "new")
            res = db.upsert_novel(conn, n, label=label, label_source=source,
                                  run_id=run_id)
            if res["inserted"] and res["label"] is None:
                candidate_count += 1

        # 已标注行只取一次：高频标签统计用，屏蔽作品的剔除口径与训练一致
        exclude_blocked = not bool(cfg["recommend"].get("blocked_tags_as_negatives"))
        blocked = list(cfg["recommend"].get("blocked_tags") or [])
        rows = db.load_labeled(conn, exclude_blocked=exclude_blocked,
                               blocked_tags=blocked if exclude_blocked else None)
        words = easy_negative_search_words(cfg, rows, blocked)
        from_search = 0
        if words:
            # 跨时间采样：配置的检索词 + date_asc 取老作品（新作品由 novel_new 覆盖）
            word = random.choice(words)
            print(f"[候选③] 检索词「{word}」（date_asc，取老作品）…")
            for n in client.search_novels(word, max_pages=int(ccfg.get("easy_max_pages", 10))):
                if candidate_count >= want:
                    break
                before = candidate_count
                _add(n)
                from_search += candidate_count - before
        if candidate_count < want:
            print(f"[候选③] 拉取全站最新小说补足（已 {candidate_count}/{want}）…")
            for n in client.new_novels(int(ccfg.get("easy_max_pages", 10))):
                if candidate_count >= want:
                    break
                _add(n)
        if words:
            src = f"其中检索采样 {from_search} 部"
        else:
            src = "全部来自最新作品（可配置 easy_negative_words 跨时间采样）"
        print(f"[候选③] 新增新作/检索候选 {candidate_count} 部（{src}）")

    # ---- 负样本④：已读未收藏（网页版阅读历史，Premium 功能，需 PHPSESSID）----
    web_cfg = cfg.get("web") or {}
    if web_cfg.get("phpsessid"):
        from core.langfilter import filter_feed
        from core.web_client import fetch_read_history
        print("[负样本④] 拉取网页版阅读历史（已读未收藏 = 可靠负样本）…")
        read_n = 0
        hist_iter = fetch_read_history(
            web_cfg["phpsessid"], proxy=cfg.get("proxy") or "",
            url_template=web_cfg.get("history_url"),
            max_pages=int(web_cfg.get("history_max_pages", 5)),
            delay=(float(cfg.get("request_delay_min", 1.0)),
                   float(cfg.get("request_delay_max", 2.0))))
        # 已收藏的不受过滤影响（语言/字数）；两项过滤独立，关掉中文过滤后
        # 字数过滤仍然生效
        hist_iter = filter_feed(
            hist_iter, run_id=run_id,
            only_chinese=bool(ccfg.get("only_chinese", True)),
            min_text_length=int(ccfg.get("min_text_length") or 0))
        for n in hist_iter:
            label = 1 if n.get("is_bookmarked") else 0
            res = db.upsert_novel(conn, n, label=label,
                                  label_source="bookmark_feed" if label == 1
                                  else "read_unbookmarked", run_id=run_id)
            read_n += 1 if res["inserted"] else 0
        print(f"[负样本④] 新增已读未收藏 {read_n} 部")
    elif ccfg.get("read_history", True):
        print("[负样本④] 未配置 web.phpsessid，跳过阅读历史通道（Premium 功能，见 README）")

    # ---- 负样本⑤：标题跳过（浏览器插件上报的曝光，过窗仍未点开/收藏）----
    skipped = db.age_impressions(conn, float(ccfg.get("title_skip_aging_days", 3)))
    if skipped:
        print(f"[负样本⑤] {skipped} 部'曝光后一直未点开'的作品转为弱负样本")

    # ---- 老化转正：窗口内未标注的作品到期后转为负样本 ----
    aged = db.age_unlabeled(conn, {
        "recommended_recent": feed_aging,
        "follow_recent": float(ccfg.get("follow_aging_days", 7)),
        "new_recent": feed_aging,
    })
    conn.commit()

    c = db.counts(conn)
    print(f"[完成] 本次处理收藏 {pos_total}（新增 {pos_new}）｜推荐流新增候选 {candidate_new}")
    print(f"[完成] 老化转正 {aged} 部 ｜ 库中现有：正样本 {c['pos']} ｜ 负样本 {c['neg']} ｜ 共 {c['total']} 部")
    if c["pos"] > 0:
        print("下一步：python train.py")
    conn.close()
    play_done_sound()


if __name__ == "__main__":
    main()
