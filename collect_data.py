"""采集训练数据。

正样本：你的小说收藏（公开+私密）
负样本：
  ① 推荐流候选（点击后满老化窗口仍未收藏，才成为难负样本）
  ② 关注作者新作（从本地首次抓取起算老化，过窗未收藏才成为难负样本）
  ②b 关注作者旧作回溯（一次性：逐个作者翻历史作品，发布满 N 天仍未收藏直接判负）
  ③ 全站最新小说/检索采样（点击后才可能成为负样本）
  ④ 网页版阅读历史（已读未收藏）

标签语义详见 db.py 模块注释；可反复运行，全部增量入库。
"""
import argparse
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


BACKFILL_SOURCE = "follow_backfill_unbookmarked"
BACKFILL_MARKER = "follow_backfill_done"
BACKFILL_USERS_KEY = "follow_backfill_users"


def _backfill_done_users(conn):
    """已完整回溯过的作者 id 集合（断点续跑用；接口抖动/中途中断后不必从头再来）。"""
    try:
        return {int(x) for x in json.loads(db.get_meta(conn, BACKFILL_USERS_KEY) or "[]")}
    except (TypeError, ValueError):
        return set()


def _save_backfill_done_users(conn, done):
    db.set_meta(conn, BACKFILL_USERS_KEY, json.dumps(sorted(done)))


def follow_backfill(conn, client, cfg, run_id="", force=False, restart=False):
    """关注作者旧作回溯（一次性）：把关注作者的**历史旧作未收藏**直接标为负样本。

    关注流（novel_follow）只回"关注作者的新作"，作者多年前的旧作永远抓不到——
    而这批作品是很好的难负样本：作者本身是你主动关注、会定期查看的对象，
    其旧作长期没被你收藏，多半是题材/写法不对口。

    做法：拉关注列表（公开+私密）→ 逐个作者翻 user_novels（最新在前）→
      · is_bookmarked 为真，或库里已是正样本 → 正样本（upsert 保证不降级）
      · 发布日期距今 < follow_backfill_min_age_days → 跳过（新作留给关注流按
        老化窗口处理，避免"还没来得及看"被误判成不喜欢）
      · 其余 → label=0 / label_source=follow_backfill_unbookmarked

    once=True 时完成后写 meta 标记，之后运行自动跳过；`--follow-backfill`
    可强制重跑（已标负的行重复 upsert 不会重复计数）。

    断点续跑：每处理完一位作者就把 uid 记进 meta（`follow_backfill_users`），
    下次运行直接跳过这些作者——接口抖动、手动中断、或达到 max_works 上限后
    都能接着跑，不必从头再扫一遍。`restart=True` 清空该集合重新开始。

    返回统计 dict；未启用/已完成时返回 None。
    """
    ccfg = cfg["collect"]
    if not ccfg.get("follow_backfill", True):
        return None
    once = bool(ccfg.get("follow_backfill_once", True))
    marker = db.get_meta(conn, BACKFILL_MARKER)
    if marker and once and not force:
        print(f"[候选②b] 关注作者旧作回溯已完成（{marker}），跳过"
              "（重跑：python collect_data.py --follow-backfill）")
        return None

    min_age = float(ccfg.get("follow_backfill_min_age_days", 30) or 0)
    max_users = int(ccfg.get("follow_backfill_max_users", 0) or 0)
    pages = max(1, int(ccfg.get("follow_backfill_pages_per_user", 3) or 1))
    max_works = int(ccfg.get("follow_backfill_max_works", 2000) or 0)
    done = set() if restart else _backfill_done_users(conn)
    if done:
        print(f"[候选②b] 断点续跑：跳过已回溯过的 {len(done)} 位作者")
    print(f"[候选②b] 关注作者旧作回溯：逐个作者翻 {pages} 页，只收发布满 {min_age:g} 天的旧作；"
          f"作者上限 {max_users or '全部'}，负样本上限 {max_works or '不限'}"
          f"（每页都要等限速延迟，关注作者多时会跑一会儿）")

    stats = {"users": 0, "skipped_users": 0, "scanned": 0, "pos": 0, "neg": 0,
             "fresh": 0, "truncated": False}
    try:
        for i, u in enumerate(client.following_users(max_users=max_users), 1):
            uid = u.get("id")
            if not uid:
                continue
            if uid in done:
                stats["skipped_users"] += 1
                continue
            stats["users"] += 1
            print(f"  [{i}{'' if not max_users else '/' + str(max_users)}] "
                  f"{u.get('name') or uid}（id={uid}）…")
            ok = True
            try:
                for n in client.user_novels(uid, max_pages=pages):
                    stats["scanned"] += 1
                    if n.get("is_bookmarked"):
                        db.upsert_novel(conn, n, label=1, label_source="follow_bookmark",
                                        run_id=run_id)
                        stats["pos"] += 1
                        continue
                    if min_age and features.days_since_publish(n.get("create_date")) < min_age:
                        stats["fresh"] += 1
                        continue
                    res = db.upsert_novel(conn, n, label=0, label_source=BACKFILL_SOURCE,
                                          run_id=run_id)
                    if res["label"] == 1:
                        stats["pos"] += 1
                    elif res["label"] == 0 and res["prev"] != 0:
                        stats["neg"] += 1
                        if stats["neg"] % 100 == 0:
                            print(f"    已转负 {stats['neg']} 部…")
                            conn.commit()
                    if max_works and stats["neg"] >= max_works:
                        stats["truncated"] = True
                        break
            except Exception as e:
                # 单个作者失败（删号/私密/接口异常）不该中断整条回溯，也不标记完成
                ok = False
                print(f"    [警告] 该作者作品拉取失败，跳过：{e}")
            if ok:
                done.add(uid)
                if len(done) % 20 == 0:
                    _save_backfill_done_users(conn, done)
            conn.commit()
            if stats["truncated"]:
                break
    finally:
        _save_backfill_done_users(conn, done)
        conn.commit()

    if stats["truncated"]:
        print(f"[候选②b] 达到上限 {max_works} 部负样本，本次提前结束"
              f"（未写完成标记，下次运行会从断点继续）")
    elif stats["users"]:
        db.set_meta(conn, BACKFILL_MARKER, f"{db.now_iso()} neg={stats['neg']}")
        print(f"[候选②b] 回溯完成并记入 meta（一次性，之后自动跳过）")
    print(f"[候选②b] 本次扫描 {stats['scanned']} 部（{stats['users']} 位作者，"
          f"跳过已处理 {stats['skipped_users']} 位）｜转负 {stats['neg']} 部｜"
          f"已收藏 {stats['pos']} 部｜因太新跳过 {stats['fresh']} 部")
    return stats


def author_feed(conn, client, cfg, run_id=""):
    """候选⑦：同作者通道——你收藏过作品、但可能没关注的作者的近期作品。

    为什么需要它：推荐流是 Pixiv 的算法喂给你的，关注流只覆盖你**主动关注**的
    作者。而"收藏过但没关注"的作者（很常见：看完一部觉得好，懒得点关注）两个
    通道都覆盖不到——他们的新作只能靠推荐流碰运气。

    做法：按收藏部数取前 N 位作者（db.top_bookmarked_authors）→ 逐个翻 user_novels
    （最新在前，每人 pages 页）→
      · 已收藏 → 正样本（upsert 保证不降级）
      · 发布日期在 author_feed_days 天内 → 待处理候选（NULL / author_recent），
        进报告池、等你看过再定标签
      · 更老的 → 跳过（旧作交给回溯通道做负样本，避免在这里造一堆没人看的候选）

    **优先挑没关注的作者**：已关注的作者由关注流（新作）+ 回溯通道（旧作）全量覆盖，
    再翻一遍纯属重复劳动。关注名单来自回溯通道落盘的 `meta.follow_backfill_users`
    （没有跑过回溯时为空 → 不做筛选，按收藏数原样取）。

    候选不直接判负：与推荐流一样，点开读过满老化窗口仍未收藏才转
    author_unbookmarked（见 db._AGING_NEEDS_CLICKED）。

    **每人配额**：报告里同作者最多展示 `recommend.max_per_author` 部，而一位多产
    作者一次能翻出几十章——全塞进候选池只会把池子占满、把别的作者挤出去（实测
    单次 25 部全来自同一人，报告却只能显示 2 部）。所以每位作者在池中最多保留
    `author_feed_max_pending_per_author`（默认 10）部未处理候选，超了就跳过该作者。
    返回新增候选数。
    """
    ccfg = cfg["collect"]
    if not ccfg.get("author_feed", True):
        return 0
    n_authors = int(ccfg.get("author_feed_max_authors", 20) or 0)
    if n_authors <= 0:
        return 0
    pages = max(1, int(ccfg.get("author_feed_pages", 2) or 1))
    days = float(ccfg.get("author_feed_days", 365) or 0)
    min_works = int(ccfg.get("author_feed_min_works", 2))
    per_author_cap = int(ccfg.get("author_feed_max_pending_per_author", 10) or 0)
    followed = _backfill_done_users(conn)
    # 多取一些候选，好把已关注的作者筛掉后仍能凑够 n_authors 位。
    # 取 20 倍是因为实测"收藏榜前列几乎都被关注了"（本机前 100 位里只有 3 位没关注）
    pool = db.top_bookmarked_authors(conn, max(n_authors * 20, 200),
                                     min_works=min_works)
    targets, skipped = [], 0
    for uid, name, likes in pool:
        if uid in followed:
            skipped += 1
            continue
        targets.append((uid, name, likes))
        if len(targets) >= n_authors:
            break
    if not targets:
        # 关注名单为空（没跑过回溯）或收藏榜前列全被关注：退回原名单
        targets = pool[:n_authors]
        skipped = 0
    if not targets:
        print("[候选⑦] 库里还没有足够的收藏作者，跳过同作者通道")
        return 0
    print(f"[候选⑦] 同作者通道：{len(targets)} 位作者 × 每人 {pages} 页，"
          f"只收最近 {days:g} 天发布的作品（旧作交给回溯通道）"
          + (f"；已跳过 {skipped} 位已关注作者（关注流/回溯已覆盖）" if skipped else "") + "…")
    added, capped = 0, 0
    for i, (uid, name, likes) in enumerate(targets, 1):
        # 该作者在池里已有多少未处理候选：达到配额就整位跳过（省接口调用）
        pending = db.pending_count_of_author(conn, uid) if per_author_cap > 0 else 0
        if per_author_cap > 0 and pending >= per_author_cap:
            capped += 1
            print(f"  [{i}/{len(targets)}] {name}：池中已有 {pending} 部未处理候选"
                  f"（配额 {per_author_cap}），跳过")
            continue
        budget = max(0, per_author_cap - pending) if per_author_cap > 0 else None
        print(f"  [{i}/{len(targets)}] {name}（id={uid}，已收藏 {likes} 部）…")
        try:
            for n in client.author_novels(uid, max_pages=pages):
                if n.get("is_bookmarked"):
                    db.upsert_novel(conn, n, label=1, label_source="bookmark_feed",
                                    run_id=run_id)
                    continue
                if days and features.days_since_publish(n.get("create_date")) > days:
                    continue
                label, source = db.classify_feed_item(n, 0, "author")
                res = db.upsert_novel(conn, n, label=label, label_source=source,
                                      run_id=run_id)
                if res["inserted"] and res["label"] is None:
                    added += 1
                    if budget is not None:
                        budget -= 1
                        if budget <= 0:
                            break
        except Exception as e:      # 单个作者失败不影响整条通道
            print(f"    [警告] 该作者作品拉取失败，跳过：{e}")
        conn.commit()
    print(f"[候选⑦] 新增同作者候选 {added} 部"
          + (f"；{capped} 位作者已达配额跳过" if capped else ""))
    return added


def peer_feed(conn, client, cfg, run_id=""):
    """候选⑧：同好收藏通道——口味相近用户的公开小说收藏。

    为什么需要它：推荐流（novel_recommended）是一个**高度重复的固定池子**——
    实测连翻 25 页（825 个位点）只产出 116 部唯一作品（去重率 86%），
    其中库外从未见过的仅 25 部。也就是说报告长期在同一个百来部的小集合里排序，
    再怎么调模型权重也排不出新东西。这不是"质量不高"，是**供给枯竭**。

    同好收藏是完全独立的证据源：推荐流是"算法猜你喜欢"，而同好收藏是
    "另一个跟你口味相近的人亲手收藏过"。实测 15 位同好可捞出 130 部中文作品：
      · 81% 库里没见过（真增量）
      · 命中个人 top40 标签 100%
      · 收藏数中位 1366（推荐流 517、个人收藏 516）
      · 现有模型打分中位 0.55（推荐流 0.37），≥0.7 占比 24% vs 9%
    → 换源即见效，不需要重训模型。

    做法：user_recommended 取口味相近用户 → 逐个拉 user_bookmarks_novel(public)
    → 已收藏判正样本，其余作待处理候选（NULL / peer_recent）。

    **候选不直接判负**：与推荐流一样，点开读过满老化窗口仍未收藏才转
    peer_unbookmarked（见 db._AGING_NEEDS_CLICKED）。同好收藏偏旧
    （发布距今中位 866 天），若按发布日期计会在入库那刻就过窗被判负。

    **每人配额**：一位收藏上千部的同好一次能翻出上百部，全塞进池子会把别人
    挤出去。每位同好最多保留 peer_feed_max_pending_per_peer 部未处理候选。
    返回新增候选数。
    """
    ccfg = cfg["collect"]
    if not ccfg.get("peer_feed", True):
        return 0
    n_peers = int(ccfg.get("peer_feed_max_peers", 20) or 0)
    if n_peers <= 0:
        return 0
    pages = max(1, int(ccfg.get("peer_feed_pages", 1) or 1))
    per_peer_cap = int(ccfg.get("peer_feed_max_pending_per_peer", 20) or 0)

    print(f"[候选⑧] 同好收藏通道：取 {n_peers} 位口味相近用户，"
          f"每人翻 {pages} 页公开收藏…")
    targets = []
    for u in client.peer_users(max_users=n_peers):
        uid = u.get("id")
        if uid:
            targets.append((uid, u.get("name") or str(uid)))
    if not targets:
        print("[候选⑧] 没有取到同好用户，跳过")
        return 0

    added, capped = 0, 0
    for i, (uid, name) in enumerate(targets, 1):
        # 该同好已贡献多少未处理候选：达到配额就整位跳过（省接口调用）
        pending = db.pending_count_of_peer(conn, uid) if per_peer_cap > 0 else 0
        if per_peer_cap > 0 and pending >= per_peer_cap:
            capped += 1
            print(f"  [{i}/{len(targets)}] {name}：池中已有 {pending} 部未处理候选"
                  f"（配额 {per_peer_cap}），跳过")
            continue
        budget = max(0, per_peer_cap - pending) if per_peer_cap > 0 else None
        print(f"  [{i}/{len(targets)}] {name}（id={uid}）…")
        try:
            for n in client.peer_bookmarks(uid, max_pages=pages):
                if n.get("is_bookmarked"):
                    db.upsert_novel(conn, n, label=1, label_source="bookmark_feed",
                                    run_id=run_id)
                    continue
                label, source = db.classify_feed_item(n, 0, "peer")
                res = db.upsert_novel(conn, n, label=label, label_source=source,
                                      run_id=run_id)
                if res["inserted"] and res["label"] is None:
                    db.record_peer_pick(conn, uid, n["id"])
                    added += 1
                    if budget is not None:
                        budget -= 1
                        if budget <= 0:
                            break
        except Exception as e:      # 单个同好失败不影响整条通道
            print(f"    [警告] 该用户收藏拉取失败，跳过：{e}")
        conn.commit()
    print(f"[候选⑧] 新增同好候选 {added} 部"
          + (f"；{capped} 位已达配额跳过" if capped else ""))
    return added


def series_feed(conn, client, cfg, run_id=""):
    """候选⑨：系列续章通道——你收藏过的系列里，还没收藏的章节。

    为什么需要它：一个系列你收藏了 26/29 章，剩下 3 章是最强的候选——
    同作者、同世界观、同一故事线，口味相关性天然极高，而推荐流很少把
    系列中间章节推给你。库内已有 630 个系列，其中 13 个系列有你收藏过的章节。

    做法：db.series_with_bookmarks 取「收藏过 ≥ min_pos 章」的系列 →
    逐个 novel_series 翻全量章节 →
      · 已收藏 → 正样本（upsert 保证不降级）
      · 其余 → 待处理候选（NULL / series_recent），进报告池等你看过再定标签

    **跳过已抓全的系列**：`series_first` 缓存里记录了该系列的真实章节数
    （content_count，出报告解析第一章时写入）。若库内已有章节数 ≥ 该值、
    且池里没有待处理章节，说明这个系列已经抓全、没有新章，直接跳过省接口调用。
    没有缓存时**不跳**——宁可多发一次请求，也不能漏掉真正的新章节。

    候选同样不直接判负（见 db._AGING_NEEDS_CLICKED）。返回新增候选数。
    """
    ccfg = cfg["collect"]
    if not ccfg.get("series_feed", True):
        return 0
    n_series = int(ccfg.get("series_feed_max_series", 30) or 0)
    if n_series <= 0:
        return 0
    pages = max(1, int(ccfg.get("series_feed_pages", 5) or 1))
    min_pos = int(ccfg.get("series_feed_min_bookmarked", 1) or 1)
    max_new = int(ccfg.get("series_feed_max_new", 200) or 0)

    targets = db.series_with_bookmarks(conn, n_series, min_pos=min_pos)
    if not targets:
        print("[候选⑨] 库里还没有收藏过章节的系列，跳过系列续章通道")
        return 0
    print(f"[候选⑨] 系列续章通道：{len(targets)} 个收藏过的系列，每个最多翻 {pages} 页…")

    added, skipped = 0, 0
    for i, (sid, stitle, pos, have, _last_pos_date) in enumerate(targets, 1):
        # 跳过「已经抓全、且没有待处理章节」的系列：只有在 series_first 缓存里
        # 知道该系列的真实章节数（content_count）时才能判断——不能靠「库内最新
        # 发布日期 == 最后收藏日期」推断，因为**还没入库的新章节**根本不在库里，
        # 那样会把真正有新章的系列误跳过（实测会漏掉全部续章）。
        info = db.get_series_first(conn, sid)
        known_total = int((info or {}).get("chapter_count") or 0)
        if known_total and have >= known_total and db.pending_count_of_series(conn, sid) == 0:
            skipped += 1
            continue
        print(f"  [{i}/{len(targets)}] 《{(stitle or sid)[:24]}》"
              f"（已收藏 {pos} 章 / 库内 {have} 章）…")
        try:
            for n in client.series_novels(sid, max_pages=pages):
                if n.get("is_bookmarked"):
                    db.upsert_novel(conn, n, label=1, label_source="bookmark_feed",
                                    run_id=run_id)
                    continue
                label, source = db.classify_feed_item(n, 0, "series")
                res = db.upsert_novel(conn, n, label=label, label_source=source,
                                      run_id=run_id)
                if res["inserted"] and res["label"] is None:
                    added += 1
                    if max_new and added >= max_new:
                        break
        except Exception as e:      # 单个系列失败不影响整条通道
            print(f"    [警告] 该系列章节拉取失败，跳过：{e}")
        conn.commit()
        if max_new and added >= max_new:
            print(f"  达到单次上限 {max_new} 部，提前结束")
            break
    print(f"[候选⑨] 新增系列续章候选 {added} 部"
          + (f"；{skipped} 个系列无更新跳过" if skipped else ""))
    return added


def main(cfg=None, db_path=None, force_backfill=False, skip_backfill=False,
         only_backfill=False, backfill_max_works=None, backfill_pages=None,
         backfill_restart=False, purge_short_only=False):
    cfg = cfg or settings.load_config()
    # 命令行可临时覆盖回溯口径（不写回 config.yaml）
    if backfill_max_works is not None:
        cfg["collect"]["follow_backfill_max_works"] = int(backfill_max_works)
    if backfill_pages is not None:
        cfg["collect"]["follow_backfill_pages_per_user"] = int(backfill_pages)
    conn = db.connect(db_path)
    run_id = db.new_run_id()  # 本次采集批次号，随首次入库写入 novels.run_id

    # 只做历史短篇清理：不登录、不抓取
    if purge_short_only:
        n = db.purge_short_unlabeled(conn, int(cfg["collect"].get("min_text_length") or 0))
        c = db.counts(conn)
        print(f"[清理] 移除 {n} 部历史残留的短篇单篇候选（未标注、非系列、"
              f"不足 {cfg['collect'].get('min_text_length')} 字）")
        print(f"[完成] 库中现有：正样本 {c['pos']} ｜ 负样本 {c['neg']} ｜ 共 {c['total']} 部")
        conn.close()
        return

    client = PixivClient(cfg, run_id=run_id)
    client.login()
    state = {"warned": False}

    # 只跑回溯通道：一次性补负样本时不必重跑收藏/推荐流/新作等全部通道
    if only_backfill:
        follow_backfill(conn, client, cfg, run_id=run_id, force=True,
                        restart=backfill_restart)
        c = db.counts(conn)
        print(f"[完成] 库中现有：正样本 {c['pos']} ｜ 负样本 {c['neg']} ｜ 共 {c['total']} 部")
        conn.close()
        play_done_sound()
        return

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

    # ---- 候选②b：关注作者旧作回溯（一次性把历史旧作未收藏标为负样本）----
    if not skip_backfill:
        follow_backfill(conn, client, cfg, run_id=run_id, force=force_backfill,
                        restart=backfill_restart)

    # ---- 候选⑦：同作者通道（收藏过但没关注的作者的近期作品）----
    author_feed(conn, client, cfg, run_id=run_id)

    # ---- 候选⑧：同好收藏通道（口味相近用户的公开收藏）----
    peer_feed(conn, client, cfg, run_id=run_id)

    # ---- 候选⑨：系列续章通道（收藏过的系列里还没收藏的章节）----
    series_feed(conn, client, cfg, run_id=run_id)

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
            min_text_length=int(ccfg.get("min_text_length") or 0),
            min_text_length_series=int(ccfg.get("min_text_length_series") or 0))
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
        "author_recent": feed_aging,
        "peer_recent": feed_aging,
        "series_recent": feed_aging,
    })

    # ---- 清理历史残留的短篇单篇候选 ----
    # 字数过滤只在入库那一刻生效，规则上线前抓到的短篇会一直躺在候选池里被反复推荐
    # （报告侧另有兜底，但留着它们只会占 pool_limit 名额）。只删"未标注 + 单篇"，
    # 已收藏/已定案的负样本、以及系列作品都不动。
    purged = db.purge_short_unlabeled(conn, int(ccfg.get("min_text_length") or 0))
    if purged:
        print(f"[清理] 移除 {purged} 部历史残留的短篇单篇候选"
              f"（不足 {ccfg.get('min_text_length')} 字、未标注、非系列；"
              f"系列与已收藏不受影响）")
    conn.commit()

    c = db.counts(conn)
    print(f"[完成] 本次处理收藏 {pos_total}（新增 {pos_new}）｜推荐流新增候选 {candidate_new}")
    print(f"[完成] 老化转正 {aged} 部 ｜ 库中现有：正样本 {c['pos']} ｜ 负样本 {c['neg']} ｜ 共 {c['total']} 部")
    if c["pos"] > 0:
        print("下一步：python train.py")
    conn.close()
    play_done_sound()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="采集 Pixiv 训练数据（收藏正样本 + 多通道负样本）")
    ap.add_argument("--follow-backfill", action="store_true",
                    help="强制重跑关注作者旧作回溯（忽略 follow_backfill_once 的完成标记）")
    ap.add_argument("--no-follow-backfill", action="store_true",
                    help="本次跳过关注作者旧作回溯")
    ap.add_argument("--only-follow-backfill", action="store_true",
                    help="只跑关注作者旧作回溯（不重跑收藏/推荐流/新作等通道）")
    ap.add_argument("--backfill-max-works", type=int, default=None,
                    help="临时覆盖单次转负上限（0 = 不限，抓完为止）")
    ap.add_argument("--backfill-pages", type=int, default=None,
                    help="临时覆盖每位作者的翻页数（每页约 30 部）")
    ap.add_argument("--backfill-restart", action="store_true",
                    help="清空断点续跑记录，从头重新回溯所有关注作者")
    ap.add_argument("--purge-short", action="store_true",
                    help="只清理历史残留的短篇单篇候选（不登录、不抓取）")
    _args = ap.parse_args()
    main(force_backfill=_args.follow_backfill,
         skip_backfill=_args.no_follow_backfill,
         only_backfill=_args.only_follow_backfill,
         backfill_max_works=_args.backfill_max_works,
         backfill_pages=_args.backfill_pages,
         backfill_restart=_args.backfill_restart,
         purge_short_only=_args.purge_short)
