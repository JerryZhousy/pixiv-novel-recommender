"""SQLite 存储层：小说元数据、样本标签、评分与曝光记录。

标签语义（PU 式：未收藏 ≠ 不喜欢）：
  1    = 正样本（收藏 / 报告里点 👍，可靠；一旦置 1 永久保留）
  0    = 负样本（关注流首次抓取后过窗未收藏 / 已读未收藏 / 关注作者回溯到的旧作；
         推荐流与新作必须点击后过窗；标题跳过属弱负样本低权重）
  -1   = 报告里点 👎（显式强负样本，训练权重最高）
  NULL = 已曝光但未标注（老化窗口内的 feed 新作 / 只有曝光记录的作品）
"""
import json
import secrets
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

from . import features, settings

SCHEMA = """
CREATE TABLE IF NOT EXISTS novels (
    novel_id        INTEGER PRIMARY KEY,
    title           TEXT,
    user_id         INTEGER,
    user_name       TEXT,
    tags            TEXT,
    caption         TEXT,
    text_length     INTEGER DEFAULT 0,
    total_bookmarks INTEGER DEFAULT 0,
    total_view      INTEGER DEFAULT 0,
    is_series       INTEGER DEFAULT 0,
    series_title    TEXT,
    series_id       INTEGER,
    create_date     TEXT,
    r18             INTEGER DEFAULT 0,
    label           INTEGER,
    label_source    TEXT,
    first_seen      TEXT,
    run_id          TEXT
);
CREATE TABLE IF NOT EXISTS scores (
    novel_id   INTEGER PRIMARY KEY,
    score      REAL,
    blocked    INTEGER DEFAULT 0,
    blocked_by TEXT,
    scored_at  TEXT
);
CREATE TABLE IF NOT EXISTS impressions (
    novel_id   INTEGER PRIMARY KEY,
    first_seen TEXT,
    last_seen  TEXT,
    times      INTEGER DEFAULT 1,
    clicked    INTEGER DEFAULT 0,
    clicked_at TEXT,
    shown_at   TEXT,
    channel    TEXT
);
CREATE TABLE IF NOT EXISTS tag_crawls (
    tag        TEXT PRIMARY KEY,
    last_crawl TEXT
);
CREATE TABLE IF NOT EXISTS meta (
    key   TEXT PRIMARY KEY,
    value TEXT
);
CREATE TABLE IF NOT EXISTS series_first (
    series_id      INTEGER PRIMARY KEY,
    first_novel_id INTEGER,
    first_title    TEXT,
    chapter_count  INTEGER,
    updated_at     TEXT
);
CREATE TABLE IF NOT EXISTS peer_picks (
    peer_id    INTEGER,
    novel_id   INTEGER,
    first_seen TEXT,
    PRIMARY KEY (peer_id, novel_id)
);
-- 离线客户端回传的幂等记录：手机断网时打的分/点击先排队，联网后重发。
-- 网络抖动会让同一批 op 重发多次，op_id 主键保证"重复推送不重复生效"。
CREATE TABLE IF NOT EXISTS sync_ops (
    op_id      TEXT PRIMARY KEY,
    kind       TEXT,
    payload    TEXT,
    result     TEXT,
    applied_at TEXT
);
-- 🔖「稍后再看」的本地记录：真相在 pixiv 那边（marker），这里只记"我们成功标记过"。
-- 报告 HTML 是静态文件，不记的话刷新一次按钮又变回未按下——而 pixiv 上其实早就标好了。
-- 与 novels 表无关：marker 不改训练标签，所以不写 label（见 server.py 的 /api/read_later）。
CREATE TABLE IF NOT EXISTS markers (
    novel_id  INTEGER PRIMARY KEY,
    marked_at TEXT
);
CREATE INDEX IF NOT EXISTS idx_novels_label ON novels(label);
"""


def connect(db_path=None):
    db_path = Path(db_path) if db_path else settings.DB_PATH
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    conn.executescript(SCHEMA)
    # 迁移按 PRAGMA user_version 逐级执行，避免每次 connect 全表扫描
    version = conn.execute("PRAGMA user_version").fetchone()[0]
    if version < 1:
        _normalize_stored_tags(conn)
        conn.execute("PRAGMA user_version = 1")
        version = 1
        conn.commit()
    if version < 2:
        _ensure_run_id_column(conn)
        conn.execute("PRAGMA user_version = 2")
        conn.commit()
    if version < 3:
        # 拆分规则扩展到 # 拼串标签（熟女#人妻#…）：对老库重跑一次归一化
        _normalize_stored_tags(conn)
        conn.execute("PRAGMA user_version = 3")
        conn.commit()
    if version < 4:
        _ensure_clicked_column(conn)
        conn.execute("PRAGMA user_version = 4")
        conn.commit()
    if version < 5:
        _ensure_impression_time_columns(conn)
        conn.execute("PRAGMA user_version = 5")
        conn.commit()
    if version < 6:
        _restore_unclicked_recommended_negatives(conn)
        conn.execute("PRAGMA user_version = 6")
        conn.commit()
    if version < 7:
        _restore_unclicked_new_negatives(conn)
        conn.execute("PRAGMA user_version = 7")
        conn.commit()
    if version < 8:
        _ensure_series_id_column(conn)
        conn.execute("PRAGMA user_version = 8")
        conn.commit()
    if version < 9:
        # 语种规则收紧（标题假名规则 + 中文语种标签翻案）：老库里按旧规则
        # 放进来的非中文候选要清掉，否则「新作采样」前排永远是那批 2010 年代的日文
        _purge_non_chinese_candidates(conn)
        conn.execute("PRAGMA user_version = 9")
        conn.commit()
    if version < 10:
        # 曝光通道溯源：record_feedback / age_impressions 会把 novels.label_source
        # 改写成 explicit_like / clicked_unbookmarked / title_skipped，导致原本是哪个
        # 候选通道带来的曝光被抹掉。在 impressions 表固化 channel 列并回填存量数据。
        _ensure_impression_channel_column(conn)
        conn.execute("PRAGMA user_version = 10")
        conn.commit()
    return conn


def _ensure_run_id_column(conn):
    """迁移 v2：为老库补 novels.run_id（新建库由 SCHEMA 直接含该列）。幂等。"""
    cols = {r["name"] for r in conn.execute("PRAGMA table_info(novels)")}
    if "run_id" not in cols:
        conn.execute("ALTER TABLE novels ADD COLUMN run_id TEXT")


def _ensure_clicked_column(conn):
    """迁移 v4：为老库补 impressions.clicked（报告页点击=读过的更强信号）。幂等。"""
    cols = {r["name"] for r in conn.execute("PRAGMA table_info(impressions)")}
    if "clicked" not in cols:
        conn.execute("ALTER TABLE impressions ADD COLUMN clicked INTEGER DEFAULT 0")


def _ensure_impression_time_columns(conn):
    """迁移 v5：补 impressions.clicked_at（点击时间）与 shown_at（报告展示时间）。

    两者分开记：shown_at 只用于"这一轮别再重复展示"，不参与老化；
    clicked_at 才是"真的点开读过"的曝光依据（点击后过窗未收藏才转负）。
    """
    cols = {r["name"] for r in conn.execute("PRAGMA table_info(impressions)")}
    if "clicked_at" not in cols:
        conn.execute("ALTER TABLE impressions ADD COLUMN clicked_at TEXT")
    if "shown_at" not in cols:
        conn.execute("ALTER TABLE impressions ADD COLUMN shown_at TEXT")


def _ensure_series_id_column(conn):
    """迁移 v8：为老库补 novels.series_id（系列第一章跳转用）。幂等。

    只加列不回溯：老行留 NULL，展示时先按 series_title 找同系列已解析的兄弟行，
    找不到才花一次接口调用（novel_detail）解析并写回，逐步补齐。
    """
    cols = {r["name"] for r in conn.execute("PRAGMA table_info(novels)")}
    if "series_id" not in cols:
        conn.execute("ALTER TABLE novels ADD COLUMN series_id INTEGER")


def _restore_unclicked_recommended_negatives(conn):
    """迁移 v6：撤销旧规则把首次抓到的老推荐直接标负的污染。

    历史上没有点击证据的 recommended_unbookmarked 无法证明用户接触过作品，
    恢复为待处理候选；有 clicked_at 的行保留，因为它们符合新规则。
    """
    conn.execute(
        """UPDATE novels AS n SET label=NULL, label_source='recommended_recent'
           WHERE n.label=0 AND n.label_source='recommended_unbookmarked'
             AND NOT EXISTS (
                 SELECT 1 FROM impressions i
                 WHERE i.novel_id=n.novel_id AND i.clicked_at IS NOT NULL
             )"""
    )


def _purge_non_chinese_candidates(conn):
    """迁移 v9：清掉语种规则上线前混进候选池的非中文作品。

    `collect.only_chinese` 只在**入库时**生效，规则上线前抓进来的行永远留在库里：
    实测 new_recent 通道 1105 部候选里 195 部是日文（全部来自 2026-09-13 那次
    首次全量抓取），它们分数高（老作品收藏多）又永远等不到点击，就长期霸占
    「新作采样」榜单的前排。

    删除范围收得很紧——只删**同时满足**下面三条的行：
      · label IS NULL（用户从没表过态，删掉不损失任何训练信号）；
      · 没有任何 clicked 曝光（点开过的作品有"用户确实见过"的证据，留着）；
      · 按当前规则判为非中文。
    已收藏（label=1）与已标注负样本一律不动——前者是显式正样本，后者虽不可靠
    但已经进了训练集，删掉会让历史模型与库对不上。scores/impressions 的孤儿行
    一起清掉，避免留下指向不存在作品的记录。
    """
    from .langfilter import is_chinese      # 局部导入：db 是底层，别在模块级拉 langfilter

    # 老库可能缺 caption/tags 列（SCHEMA 是 CREATE TABLE IF NOT EXISTS，不会补列），
    # 缺列时按空值参与判定——宁可少删，不能让迁移在启动时炸掉
    cols = {r["name"] for r in conn.execute("PRAGMA table_info(novels)")}
    cap = "n.caption" if "caption" in cols else "''"
    tag = "n.tags" if "tags" in cols else "''"
    rows = conn.execute(
        f"""SELECT n.novel_id, n.title, {cap} AS caption, {tag} AS tags FROM novels n
           WHERE n.label IS NULL
             AND NOT EXISTS (
                 SELECT 1 FROM impressions i
                 WHERE i.novel_id = n.novel_id AND i.clicked_at IS NOT NULL
             )"""
    ).fetchall()
    drop = []
    for r in rows:
        try:
            tags = json.loads(r["tags"]) if r["tags"] else []
        except (TypeError, ValueError):
            tags = []
        if not is_chinese({"title": r["title"], "caption": r["caption"], "tags": tags}):
            drop.append(int(r["novel_id"]))
    if not drop:
        return
    marks = ",".join("?" * len(drop))
    conn.execute(f"DELETE FROM scores WHERE novel_id IN ({marks})", drop)
    conn.execute(f"DELETE FROM impressions WHERE novel_id IN ({marks})", drop)
    conn.execute(f"DELETE FROM novels WHERE novel_id IN ({marks})", drop)
    print(f"[语言过滤] 清理 {len(drop)} 部历史残留的非中文候选"
          f"（语种规则收紧前入库，明细见 data/skipped_lang.json 的历史记录）")


def _restore_unclicked_new_negatives(conn):
    """迁移 v7：撤销旧规则把无点击证据的新作采样直接判负的污染（v6 的 new 通道版）。

    de793dd 之前新作/检索采样候选"首次发现即判负"：novel_new/检索抓到的作品
    没等用户接触就被标成 new_unbookmarked。没有点击证据就无法证明用户见过
    作品——与 v6 对 recommended_unbookmarked 的处理一致，恢复为待处理候选；
    有 clicked_at 的行保留（符合现行"点击后过窗"规则）。
    """
    conn.execute(
        """UPDATE novels AS n SET label=NULL, label_source='new_recent'
           WHERE n.label=0 AND n.label_source='new_unbookmarked'
             AND NOT EXISTS (
                 SELECT 1 FROM impressions i
                 WHERE i.novel_id=n.novel_id AND i.clicked_at IS NOT NULL
             )"""
    )


def _expand_tags(tags):
    out = []
    for t in tags or []:
        for p in features.split_tag(t):
            if p and p not in out:
                out.append(p)
    return out


def _normalize_stored_tags(conn):
    """迁移：把库内已存的拼串标签拆开（`/` 与 `#`，幂等，无变化时不写库）。"""
    rows = conn.execute("SELECT novel_id, tags FROM novels").fetchall()
    changed = 0
    for r in rows:
        try:
            tags = json.loads(r["tags"]) if r["tags"] else []
        except (ValueError, TypeError):
            continue
        new = _expand_tags(tags)
        if new != tags:
            conn.execute(
                "UPDATE novels SET tags=? WHERE novel_id=?",
                (json.dumps(new, ensure_ascii=False), r["novel_id"]),
            )
            changed += 1
    if changed:
        conn.commit()


def now_iso():
    return datetime.now().isoformat(timespec="seconds")


def new_run_id():
    """生成一次采集/推荐运行的批次号（UTC 时间戳 + 随机后缀）。

    写入 novels.run_id 表示该作品"首次入库"所属批次（更新不改写）；
    P3 的 LambdaRank 分组可据此近似"同批曝光"（更精确需曝光级记录）。
    """
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S") + "-" + secrets.token_hex(3)


def parse_novel(n):
    """App API 的 novel 对象 → 数据库行 dict（不含 label）。标签做拼串拆分（/ 与 #）。"""
    raw_tags = [t.get("name", "").strip() for t in (n.get("tags") or []) if t.get("name")]
    tags = _expand_tags(raw_tags)
    series = n.get("series") or {}
    is_series = 1 if features.is_series_novel(n) else 0
    series_id = None
    for k in ("id", "series_id", "work_id"):
        try:
            if series.get(k):
                series_id = int(series[k])
                break
        except (TypeError, ValueError):
            continue
    return {
        "novel_id": int(n["id"]),
        "title": n.get("title") or "",
        "user_id": (n.get("user") or {}).get("id"),
        "user_name": (n.get("user") or {}).get("name") or "",
        "tags": json.dumps(tags, ensure_ascii=False),
        "caption": n.get("caption") or "",
        "text_length": int(n.get("text_length") or 0),
        "total_bookmarks": int(n.get("total_bookmarks") or 0),
        "total_view": int(n.get("total_view") or 0),
        "is_series": is_series,
        "series_title": series.get("title") or "",
        "series_id": series_id,
        "create_date": n.get("create_date") or "",
        "r18": 1 if any(features.is_r18_tag(t) for t in tags) else 0,
    }


def upsert_novel(conn, n_api_obj, label, label_source, run_id=None):
    """插入或更新一部小说。

    run_id 只在首次 INSERT 时写入（记录首次入库批次，更新不改写），
    供将来按"同批曝光"做排序分组。

    标签合并优先级：1（正样本）> -1（👎 显式负样本，粘性）> 窗口保护 > 0 > NULL。
    - 一旦 label=1 就永久保留，任何后续信号都不能降级；
    - 一旦 label=-1（👎）就粘性保留，只有 label=1 能覆盖；
    - 老化窗口保护：处于 *_recent（NULL，"待处理候选"）的作品，未经曝光确认的
      弱负样本来源（label_source 不在 STRONG_NEGATIVE_SOURCES 里）不能把它转负，
      否则"还没来得及看"会经由其它通道重新混进来。强信号
      （read_unbookmarked，用户真的打开过）可以越过窗口。

    返回 {"inserted": bool, "label": 最终label, "prev": 原label（新行为 None）}。
    """
    row = parse_novel(n_api_obj)
    nid = row["novel_id"]
    old = conn.execute(
        "SELECT label, label_source FROM novels WHERE novel_id=?", (nid,)
    ).fetchone()

    if old is None:
        row["label"] = label
        row["label_source"] = label_source
        row["first_seen"] = now_iso()
        row["run_id"] = run_id
        cols = ",".join(row)
        marks = ",".join("?" * len(row))
        conn.execute(f"INSERT INTO novels({cols}) VALUES({marks})", tuple(row.values()))
        return {"inserted": True, "label": label, "prev": None}

    new_label = old["label"]
    if label == 1 or old["label"] == 1:
        new_label = 1
    elif old["label"] == -1:
        new_label = -1  # 👎 粘性：弱信号不能降级显式负样本
    elif old["label"] is None and old["label_source"] and \
            old["label_source"].endswith("_recent") and label == 0 \
            and label_source not in STRONG_NEGATIVE_SOURCES:
        new_label = None  # 窗口保护：保持未标注，到期由 age_unlabeled 转正
    elif label == 0 or old["label"] == 0:
        new_label = 0
    new_source = label_source if (new_label != old["label"]) else old["label_source"]

    conn.execute(
        """UPDATE novels SET title=?, user_id=?, user_name=?, tags=?, caption=?,
           text_length=?, total_bookmarks=?, total_view=?, is_series=?, series_title=?,
           series_id=COALESCE(?, series_id), create_date=?, r18=?, label=?, label_source=?
           WHERE novel_id=?""",
        (
            row["title"], row["user_id"], row["user_name"], row["tags"], row["caption"],
            row["text_length"], row["total_bookmarks"], row["total_view"], row["is_series"],
            row["series_title"], row["series_id"], row["create_date"], row["r18"],
            new_label, new_source, nid,
        ),
    )
    return {"inserted": False, "label": new_label, "prev": old["label"]}


def load_labeled(conn, exclude_blocked=True, blocked_tags=None):
    """取所有已标注小说（label -1/0/1；-1 为报告里的 👎 显式负样本）。

    exclude_blocked=True 且提供 blocked_tags 时，按标签精确匹配过滤掉
    被屏蔽的作品（无论是否已评分），使其不参与训练。
    """
    q = "SELECT * FROM novels WHERE label IN (-1, 0, 1)"
    rows = [dict(r) for r in conn.execute(q)]
    # 过滤掉无任何特征的骨架行（如对不在库的作品打分时创建的空行）：
    # 它们学不到东西，只会稀释信号
    rows = [r for r in rows
            if (r.get("title") or "") or (r.get("tags") and r["tags"] != "[]")]
    if not exclude_blocked or not blocked_tags:
        return rows
    bset = {t.strip() for t in blocked_tags if t and t.strip()}
    if not bset:
        return rows
    out = []
    for r in rows:
        tags = json.loads(r["tags"]) if r["tags"] else []
        if not bset.intersection(tags):
            out.append(r)
    return out


def record_score(conn, novel_id, score, blocked_by):
    """写入评分；blocked_by 为命中的屏蔽标签列表（非空即视为被屏蔽）。"""
    conn.execute(
        "INSERT OR REPLACE INTO scores(novel_id, score, blocked, blocked_by, scored_at) "
        "VALUES(?,?,?,?,?)",
        (
            int(novel_id), float(score), 1 if blocked_by else 0,
            json.dumps(list(blocked_by or []), ensure_ascii=False), now_iso(),
        ),
    )


def record_scores(conn, rows):
    """批量写入评分（rows = [(novel_id, score, blocked_by)]），一次 executemany。

    出报告时整池重算会命中几千部作品，逐条 record_score 等于把同一条 SQL 解析
    几千遍（还有几千次 Python↔SQLite 往返）。批量版只解析一次语句，
    参数在 Python 侧序列化好——语义与逐条调用完全相同（同为 INSERT OR REPLACE，
    同一时间戳），返回写入条数。
    """
    rows = list(rows or [])
    if not rows:
        return 0
    ts = now_iso()
    conn.executemany(
        "INSERT OR REPLACE INTO scores(novel_id, score, blocked, blocked_by, scored_at) "
        "VALUES(?,?,?,?,?)",
        [(int(nid), float(sc), 1 if bb else 0,
          json.dumps(list(bb or []), ensure_ascii=False), ts)
         for nid, sc, bb in rows],
    )
    return len(rows)


def get_scored_ids(conn):
    return {r["novel_id"] for r in conn.execute("SELECT novel_id FROM scores")}


def cached_candidate_ids(conn, ids):
    """返回其中"已缓存、无需再处理"的作品 id 集合。

    判据 = 已入库（novels 有行）且满足其一：
      - 已标注（label 非 NULL）：收藏/反馈/老化都已定案，再抓到不改变结论
      - 已评分（scores 有行）：报告展示过，且打分只做一次
    订阅窗口固定回看多天，这些作品每次都会被抓到，重复写入不会改变任何结果，
    故调用方可直接跳过（未标注且未评分的候选不在此列：它们仍需刷新元数据，
    也是"抓取时发现已收藏 → 升级正样本"的通道）。
    """
    ids = [int(i) for i in (ids or [])]
    if not ids:
        return set()
    out = set()
    # SQLite 变量数有上限，分批查询
    for i in range(0, len(ids), 900):
        chunk = ids[i:i + 900]
        q = ("SELECT n.novel_id FROM novels n LEFT JOIN scores s "
             "ON s.novel_id = n.novel_id "
             "WHERE n.novel_id IN (%s) "
             "AND (n.label IS NOT NULL OR s.novel_id IS NOT NULL)"
             % ",".join("?" * len(chunk)))
        out.update(int(r["novel_id"]) for r in conn.execute(q, chunk))
    return out


# ---------- 标注规则（采集与推荐两侧共用） ----------
# 已收藏 = 正样本（可靠）；
# 推荐/新作/关注未收藏 = 「待处理候选」（NULL）。推荐和新作必须点击后才老化；
# 关注从本地首次抓取起算老化。三者都不能按首次抓到时的 create_date 直接标负。

# 能越过老化窗口的强负向信号（用户真实接触过该作品）：
#   read_unbookmarked        —— 网页阅读历史里真的打开过
#   explicit_dislike         —— 报告里点了 👎
#   follow_backfill_unbookmarked —— 关注作者回溯：只收"发布日期早已远超老化窗口"的旧作，
#       作者又是你主动关注、会定期查看的对象，因此不必再等 first_seen 窗口；
#       同时它是唯一需要覆盖已有 follow_recent(NULL) 行的通道（那些行往往就是
#       回溯抓到的同一批作品，若被窗口保护挡住，回溯就白跑了）
STRONG_NEGATIVE_SOURCES = {
    "read_unbookmarked", "explicit_dislike", "follow_backfill_unbookmarked",
}


def _aged(since, aging_days):
    """自 `since` 起算是否已满老化窗口（关注=first_seen，推荐/新作=clicked_at）。

    缺失时间视为已过窗——否则这类作品会永久滞留 NULL。
    """
    if not since:
        return True
    return features.days_since_publish(since) >= aging_days


def classify_feed_item(n, aging_days, channel):
    """候选作品 → (label, label_source)，首次发现的未收藏作品一律保持 NULL。

    ``aging_days`` 保留在接口中，供调用方沿用原有配置；实际老化统一由
    ``age_unlabeled`` 按点击时间或 first_seen 处理，避免旧作品首次抓到即被误标。
    """
    if n.get("is_bookmarked"):
        return 1, ("follow_bookmark" if channel == "follow" else "bookmark_feed")
    return None, f"{channel}_recent"


# 这些来源的"未收藏"只在**点开链接去读过**（或打过分）之后才算数：
# 推荐流每次抓几百部、报告只展示 top_n 部，若"抓取/展示即曝光"，你根本没看的
# 作品会被静默判成"看过但没收藏"——标签是假的，你也永远没机会处理。
# 同作者通道（author_recent）同理：主动捞回来的候选不等于你看过
# 同好收藏（peer_recent）/系列续章（series_recent）同理：都是"主动捞回来的候选"，
# 尤其同好收藏偏旧（发布距今中位 866 天），若按发布日期计会在入库那刻就过窗判负
_AGING_NEEDS_CLICKED = frozenset({"recommended_recent", "new_recent", "author_recent",
                                  "peer_recent", "series_recent"})


def age_unlabeled(conn, rules):
    """把超过老化窗口仍未标注的作品转正为负样本。

    rules: {label_source: 天数}，如 {"follow_recent": 7, "recommended_recent": 7}。
    推荐流和新作来源（_AGING_NEEDS_CLICKED）要求"点开链接读过"（impressions.clicked_at
    非空，由报告页点击上报写入），并从点击时间起算；关注来源从本地 first_seen
    起算，使补抓到的旧作仍有完整观察窗口。返回转正数量。
    """
    aged = 0
    for src, days in rules.items():
        if src in _AGING_NEEDS_CLICKED:
            # 曝光 = 点开链接去读过：计时从**点击时间**起算，且只有点击过的才进入
            # 老化——只是出现在报告里不算（你多半没看，判负会误伤）
            rows = conn.execute(
                "SELECT n.novel_id, i.clicked_at AS since FROM novels n "
                "JOIN impressions i ON i.novel_id = n.novel_id "
                "WHERE n.label IS NULL AND n.label_source = ? "
                "AND i.clicked_at IS NOT NULL",
                (src,),
            ).fetchall()
        else:
            # 关注流从**本地首次抓取时间**起算（不是发布日期）：补抓到的旧作
            # 若按 create_date 计，会在入库那一刻就"过窗"被直接判负
            rows = conn.execute(
                "SELECT novel_id, first_seen AS since FROM novels "
                "WHERE label IS NULL AND label_source = ?",
                (src,),
            ).fetchall()
        target = src.replace("_recent", "_unbookmarked")
        for r in rows:
            if _aged(r["since"], days):
                conn.execute(
                    "UPDATE novels SET label=0, label_source=? WHERE novel_id=?",
                    (target, r["novel_id"]),
                )
                aged += 1
    conn.commit()
    return aged


def _time_decay(first_seen, now, half_life_days, min_decay):
    """指数时间衰减因子：每过 half_life_days 权重减半，最低 min_decay。"""
    if not first_seen:
        return float(min_decay)      # 没有时间信息，按最老的一批处理
    try:
        age = (now - datetime.fromisoformat(str(first_seen))).total_seconds() / 86400.0
    except (TypeError, ValueError):
        return float(min_decay)
    if age <= 0:
        return 1.0
    return max(float(min_decay), 0.5 ** (age / float(half_life_days)))


def sample_weights(rows, weight_map, half_life_days=0, min_decay=0.2):
    """按 label/label_source 分配训练权重（PU 式）。

    label=1 默认 1.0，但中等评价（explicit_mid）是弱正向，单独设权
    （默认 0.4，可调，设 0 表示中评只标记不参与训练）；
    label=-1 按来源区分严重度：explicit_dislike（👎 不喜欢）默认 1.5、
    not_interested（🚫 不感兴趣）默认 0.8；
    0 → 按 label_source 查 weight_map（如 recommended_unbookmarked: 0.5）；
    未配置的来源按 1.0。

    half_life_days > 0 时再乘一层**时间衰减**（按 first_seen，即首次采集/收藏
    被记录的时间）：每过 half_life_days 权重减半、最低不低于 min_decay。这样近期
    收藏与反馈对口味的影响更大，模型能跟上喜好变化；0 表示关闭（权重与时间无关）。
    返回与 rows 等长的 list[float]。
    """
    out = []
    now = datetime.now()
    for r in rows:
        lab = r.get("label")
        src = r.get("label_source") or ""
        if lab == 1:
            if src == "explicit_mid":
                w = float((weight_map or {}).get("explicit_mid", 0.4))
            else:
                w = 1.0
        elif lab == -1:
            wm = weight_map or {}
            w = wm.get(src)  # not_interested 有自己的较低权重
            if w is None:
                w = wm.get("explicit_dislike", 1.5)
            w = float(w)
        else:
            w = float((weight_map or {}).get(src, 1.0))
        if half_life_days and float(half_life_days) > 0:
            w *= _time_decay(r.get("first_seen"), now,
                             half_life_days, min_decay)
        out.append(w)
    return out


def record_feedback(conn, novel_id, verdict):
    """报告打分（四档，严重度只升不降）：

      like(👍)            → 1,  explicit_like       权重 1.0（与收藏同级，最高）
      dislike(👎)         → -1, explicit_dislike   权重 1.5（强负向）
      not_interested(🚫)  → -1, not_interested     权重 0.8（弱负向：不感兴趣）
      mid(😐)             → 1,  explicit_mid       权重 0.4（弱正向）

    规则：👍 覆盖一切；👎 可覆盖不感兴趣/中评/未标注，但不能降级 👍；
    不感兴趣不能覆盖不喜欢的严重度；😐 不改动已标记的负向。
    """
    nid = int(novel_id)
    if verdict == "like":
        label, source, sev = 1, "explicit_like", 3
    elif verdict == "dislike":
        label, source, sev = -1, "explicit_dislike", 2
    elif verdict == "not_interested":
        label, source, sev = -1, "not_interested", 1
    else:
        label, source, sev = 1, "explicit_mid", 0

    old = conn.execute(
        "SELECT label, label_source FROM novels WHERE novel_id=?", (nid,)
    ).fetchone()
    if old is None:
        conn.execute(
            "INSERT INTO novels(novel_id, title, tags, label, label_source, first_seen) "
            "VALUES(?,?,?,?,?,?)",
            (nid, "", "[]", label, source, now_iso()),
        )
        conn.commit()
        return {"updated": False, "label": label}

    old_label, old_source = old["label"], old["label_source"]
    if old_label == 1:
        # 正样本只被 👍 覆盖（且仅当中评想升级为喜欢时改写来源）
        if verdict == "like" and old_source == "explicit_mid":
            conn.execute("UPDATE novels SET label_source='explicit_like' WHERE novel_id=?",
                         (nid,))
        conn.commit()
        return {"updated": False, "label": 1}
    if old_label == -1 and sev < 2:
        # 已"不喜欢"的作品：中评/不感兴趣不能降低严重度
        conn.commit()
        return {"updated": False, "label": -1}
    conn.execute("UPDATE novels SET label=?, label_source=? WHERE novel_id=?",
                 (label, source, nid))
    conn.commit()
    return {"updated": True, "label": label}


def feedback_snapshot(conn, novel_ids):
    """打分**之前**记下 (novel_id, label, label_source)，供撤销原样写回。

    撤销不能靠"反向再打一档"：严重度只升不降，👎 之后没有任何档位能把它降回
    未标注；而 👍 一旦写入就是正样本，也无法用弱信号削弱。所以只能快照恢复。
    """
    ids = _valid_ids(novel_ids)
    out = []
    for nid in ids:
        row = conn.execute(
            "SELECT label, label_source FROM novels WHERE novel_id=?", (nid,)
        ).fetchone()
        # 行不存在（理论上不会，打分前一定 upsert 过）：恢复时按 NULL 处理
        out.append((nid,
                    row["label"] if row else None,
                    row["label_source"] if row else None))
    return out


def restore_labels(conn, snapshots):
    """把 feedback_snapshot() 的结果原样写回（撤销一次打分）。返回恢复的行数。"""
    n = 0
    for nid, label, source in snapshots or []:
        conn.execute("UPDATE novels SET label=?, label_source=? WHERE novel_id=?",
                     (label, source, int(nid)))
        n += 1
    conn.commit()
    return n


# 报告页四档 → 库里的 label_source。record_feedback 写进去的四个来源，
# 也是"用户显式打过标记"的唯一判据（收藏/老化转负都不是用户点的）。
_VERDICT_BY_SOURCE = {
    "explicit_like": "like",
    "explicit_mid": "mid",
    "explicit_dislike": "dislike",
    "not_interested": "not_interested",
}


def explicit_marks(conn):
    """返回 {novel_id: verdict}：报告页刷新后恢复「已标记」折叠状态用。

    报告的 HTML 是**静态产物**，刷新时浏览器只是重读那份文件，而"已标记"以前只
    活在 DOM 里——F5 一下，一百多部已经打过分的作品全部变回未标记，再点一次就是
    重复打分（严重度只升不降，等于往训练集里塞脏样本）。真相在库里，所以由服务端
    在每次 GET 页面时把当前状态注入。

    只取用户显式点过的四档：explicit_like / explicit_mid / explicit_dislike /
    not_interested。收藏（bookmarked）、老化转负（*_unbookmarked）、插件曝光
    （title_skipped）都不是"点了按钮"的结果，不该在页面上显示成已标记。

    本机实测这类行只有一百多条，整表返回几十 KB，省掉一次 HTML 解析。
    """
    sql = ("SELECT novel_id, label_source FROM novels WHERE label_source IN (%s)"
           % ",".join("?" * len(_VERDICT_BY_SOURCE)))
    out = {}
    for row in conn.execute(sql, tuple(_VERDICT_BY_SOURCE)):
        out[int(row["novel_id"])] = _VERDICT_BY_SOURCE[row["label_source"]]
    return out


def record_marker(conn, novel_id):
    """记下"已经成功加入 pixiv 标记（🔖 稍后再看）"。

    只用于报告页刷新后把 🔖 按钮恢复成按下态——marker 不改训练标签，
    所以这里**不碰** novels.label（与 /api/read_later 的语义一致）。
    """
    conn.execute("INSERT OR REPLACE INTO markers(novel_id, marked_at) VALUES(?,?)",
                 (int(novel_id), now_iso()))
    conn.commit()


def marker_ids(conn):
    """已标记的作品 id 列表（报告页 🔖 按钮的初始状态）。"""
    return [int(r["novel_id"]) for r in conn.execute("SELECT novel_id FROM markers")]


def record_feedback_batch(conn, novel_ids, verdict):
    """批量打分（报告的勾选+批量操作）。返回处理数量。"""
    n = 0
    for nid in novel_ids:
        try:
            record_feedback(conn, int(nid), verdict)
            n += 1
        except (TypeError, ValueError):
            continue
    return n


def _valid_ids(novel_ids):
    """清洗 id 列表：转 int、丢弃非法值并去重（保序）。"""
    out = []
    for nid in novel_ids or []:
        try:
            nid = int(nid)
        except (TypeError, ValueError):
            continue
        if nid not in out:
            out.append(nid)
    return out


def tags_of(conn, novel_ids):
    """取一批作品的标签并集（用于"屏蔽选中作品的标签"）。"""
    out = set()
    ids = _valid_ids(novel_ids)
    for i in range(0, len(ids), 900):  # SQLite 变量数有上限，分批查询
        chunk = ids[i:i + 900]
        q = "SELECT tags FROM novels WHERE novel_id IN (%s)" % ",".join("?" * len(chunk))
        for r in conn.execute(q, chunk):
            if not r["tags"]:
                continue
            try:
                out.update(json.loads(r["tags"]))
            except (ValueError, TypeError):
                continue
    return out


def record_impressions(conn, novel_ids, at=None):
    """记录"推荐里看到过"（浏览器插件上报）。返回新记录数。

    at：事件**实际发生**的时间（ISO 字符串）。离线客户端排队回传时，点击/曝光
    可能比到达服务器的时刻早几个小时甚至几天；按到达时间记会让老化窗口整体后移，
    把"读过一周没收藏"的作品多留在候选池里一周。默认 None = 现在。
    """
    ids = _valid_ids(novel_ids)
    if not ids:
        return 0
    now = at or now_iso()
    existing = set()
    for i in range(0, len(ids), 900):  # 先查存量算"新记录"数，再整批 upsert
        chunk = ids[i:i + 900]
        q = "SELECT novel_id FROM impressions WHERE novel_id IN (%s)" % ",".join("?" * len(chunk))
        existing.update(r["novel_id"] for r in conn.execute(q, chunk))
    conn.executemany(
        "INSERT INTO impressions(novel_id, first_seen, last_seen, times) "
        "VALUES(?,?,?,1) "
        "ON CONFLICT(novel_id) DO UPDATE SET last_seen=excluded.last_seen, times=times+1",
        [(nid, now, now) for nid in ids],
    )
    conn.commit()
    return len(ids) - len(existing)


def age_impressions(conn, aging_days):
    """曝光超过 N 天且仍无标签的作品 → 负样本。

    两种强度分开记：从报告里**点开链接去读过**的（impressions.clicked）转
    `clicked_unbookmarked`（同"已读未收藏"，权重 0.7）；只是看到标题的转
    `title_skipped`（权重 0.3）。这是网页版阅读历史之外的第二条"读过"通道——
    不依赖 Premium，只要报告是通过本地服务器打开的。
    与 upsert 的窗口保护不同：曝光/点击是"用户真的看到/点开过"的直接观察，
    所以允许越过 feed 窗口。只转换已有元数据（tags 非空）的作品：空特征行
    学不到东西，只会稀释其他信号。
    """
    rows = conn.execute(
        """SELECT i.novel_id, i.first_seen, i.clicked FROM impressions i
           JOIN novels n ON n.novel_id = i.novel_id
           WHERE n.label IS NULL AND n.tags != '[]'
             AND i.first_seen IS NOT NULL"""   # 只有插件上报过"看到过"的才老化
    ).fetchall()
    converted = 0
    for r in rows:
        age_days = (datetime.now() - datetime.fromisoformat(r["first_seen"])).total_seconds() / 86400
        if age_days >= aging_days:
            source = "clicked_unbookmarked" if r["clicked"] else "title_skipped"
            conn.execute(
                "UPDATE novels SET label=0, label_source=? WHERE novel_id=?",
                (source, r["novel_id"]),
            )
            converted += 1
    conn.commit()
    return converted


def record_click(conn, novel_id, at=None):
    """记录"从报告点开链接去读"：比插件曝光（只看标题）更强的信号。

    写进 impressions 并标记 clicked；老化时据此转成 clicked_unbookmarked
    （读过未收藏），见 age_impressions。

    at：点击**实际发生**的时间（离线客户端回传时带上排队时的时刻）。
    老化窗口从点击时间起算，所以这里必须用原始时间而不是入库时间——
    否则离线攒了三天的点击，会在回传那一刻重新开始计时。
    """
    try:
        nid = int(novel_id)
    except (TypeError, ValueError):
        return
    now = at or now_iso()
    conn.execute(
        "INSERT INTO impressions(novel_id, clicked, clicked_at) VALUES(?,1,?) "
        "ON CONFLICT(novel_id) DO UPDATE SET clicked=1, "
        "clicked_at=COALESCE(impressions.clicked_at, excluded.clicked_at)",
        (nid, now),
    )
    conn.commit()


CANDIDATE_CHANNELS = (
    "recommended_recent",
    "follow_recent",
    "author_recent",
    "peer_recent",
    "series_recent",
    "new_recent",
    "subscription",
)

_CHANNEL_BY_SOURCE = {
    "recommended_recent": "recommended_recent",
    "recommended_unbookmarked": "recommended_recent",
    "follow_recent": "follow_recent",
    "follow_unbookmarked": "follow_recent",
    "follow_bookmark": "follow_recent",
    "author_recent": "author_recent",
    "author_unbookmarked": "author_recent",
    "peer_recent": "peer_recent",
    "peer_unbookmarked": "peer_recent",
    "series_recent": "series_recent",
    "series_unbookmarked": "series_recent",
    "new_recent": "new_recent",
    "new_unbookmarked": "new_recent",
    "subscription": "subscription",
}


def normalize_channel(source):
    """把候选或老化后的 label_source 归一到 7 个标准候选通道名；非候选通道返回 None。"""
    if not source:
        return None
    return _CHANNEL_BY_SOURCE.get(str(source).strip())


def _ensure_impression_channel_column(conn):
    """迁移 v10：为 impressions 补 channel 列并从存量 novels.label_source / peer_picks 回填。"""
    cols = {r["name"] for r in conn.execute("PRAGMA table_info(impressions)")}
    if "channel" not in cols:
        conn.execute("ALTER TABLE impressions ADD COLUMN channel TEXT")
    rows = conn.execute(
        """SELECT i.novel_id, n.label_source FROM impressions i
           LEFT JOIN novels n ON n.novel_id = i.novel_id
           WHERE i.channel IS NULL"""
    ).fetchall()
    updates = []
    for r in rows:
        ch = normalize_channel(r["label_source"])
        if ch:
            updates.append((ch, int(r["novel_id"])))
    if updates:
        conn.executemany("UPDATE impressions SET channel=? WHERE novel_id=?", updates)
    # 若某条曝光作品已被点过 👍/👎 覆盖了 label_source，但 peer_picks 有记录，则归因回 peer_recent
    conn.execute(
        """UPDATE impressions SET channel='peer_recent'
           WHERE channel IS NULL
             AND EXISTS (SELECT 1 FROM peer_picks p WHERE p.novel_id = impressions.novel_id)"""
    )


def record_shown(conn, novel_ids, channels=None):
    """登记"在报告里展示过"（只用于轮换与通道统计，不算插件曝光）。

    与 record_impressions（插件上报"看到过"）分开：展示不等于用户看过，
    所以不写 first_seen/times（那会触发 title_skipped 老化），只更新 shown_at。
    同时把展示时刻作品所属的候选通道写入 impressions.channel（已有值则保留首次来源），
    防止后续用户点 👍/👎 或触发老化覆盖 novels.label_source 后丢失通道归因。
    """
    ids = _valid_ids(novel_ids)
    if not ids:
        return 0
    now = now_iso()
    ch_map = {}
    if isinstance(channels, dict):
        for k, v in channels.items():
            try:
                nid = int(k)
            except (TypeError, ValueError):
                continue
            ch = normalize_channel(v)
            if ch:
                ch_map[nid] = ch
    missing = [nid for nid in ids if nid not in ch_map]
    for i in range(0, len(missing), 900):
        chunk = missing[i:i + 900]
        q = "SELECT novel_id, label_source FROM novels WHERE novel_id IN (%s)" % ",".join("?" * len(chunk))
        for r in conn.execute(q, chunk):
            ch = normalize_channel(r["label_source"])
            if ch:
                ch_map[int(r["novel_id"])] = ch
    conn.executemany(
        "INSERT INTO impressions(novel_id, shown_at, channel) VALUES(?,?,?) "
        "ON CONFLICT(novel_id) DO UPDATE SET shown_at=excluded.shown_at, "
        "channel=COALESCE(impressions.channel, excluded.channel)",
        [(nid, now, ch_map.get(nid)) for nid in ids],
    )
    conn.commit()
    return len(ids)


def channel_engagement_stats(conn, channels=None):
    """按候选通道汇总报告展示、点击与显式反馈统计（供多臂老虎机配额与分来源校准使用）。

    通道归因优先级：
      1. impressions.channel（出报告 record_shown 时固化，不受后续打分/老化覆盖影响）
      2. normalize_channel(novels.label_source)（兼容历史数据与未调 record_shown 的直接点击）
      3. peer_picks 表存在记录 → peer_recent

    返回 {channel: {"shown": int, "clicks": int, "likes": int, "dislikes": int,
                    "hits": int, "ctr": float, "hit_rate": float}}。
    其中 hits = 点击 ∪ 正向反馈(label=1)，但若用户显式打了负分(label=-1)则即使曾点开
    链接也不计入正向 hits（点进去发现是雷并回来点 👎 是负反馈，不能奖励该通道）。
    """
    target_channels = tuple(channels) if channels else CANDIDATE_CHANNELS
    out = {
        ch: {"shown": 0, "clicks": 0, "likes": 0, "dislikes": 0,
             "hits": 0, "ctr": 0.0, "hit_rate": 0.0}
        for ch in target_channels
    }
    peer_ids = {int(r["novel_id"]) for r in conn.execute("SELECT novel_id FROM peer_picks")}
    rows = conn.execute(
        """SELECT i.novel_id, i.shown_at, i.clicked, i.channel AS imp_channel,
                  n.label, n.label_source
           FROM impressions i
           LEFT JOIN novels n ON n.novel_id = i.novel_id
           WHERE i.shown_at IS NOT NULL OR i.clicked = 1"""
    ).fetchall()
    for r in rows:
        nid = int(r["novel_id"])
        ch = (normalize_channel(r["imp_channel"])
              or normalize_channel(r["label_source"])
              or ("peer_recent" if nid in peer_ids else None))
        if not ch or ch not in out:
            continue
        st = out[ch]
        st["shown"] += 1
        clicked = int(r["clicked"] or 0) == 1
        label = r["label"]
        if clicked:
            st["clicks"] += 1
        if label == 1:
            st["likes"] += 1
        elif label == -1:
            st["dislikes"] += 1
        # 正向命中：点开读过或显式正向(👍/收藏)，但排除点开后专门回来点 👎/🚫 的负反馈
        if (clicked or label == 1) and label != -1:
            st["hits"] += 1
    for st in out.values():
        n = st["shown"]
        if n > 0:
            st["ctr"] = st["clicks"] / n
            st["hit_rate"] = st["hits"] / n
    return out


def get_tag_last_crawl(conn, tag):
    r = conn.execute("SELECT last_crawl FROM tag_crawls WHERE tag=?", (tag,)).fetchone()
    return r["last_crawl"] if r else None


def set_tag_last_crawl(conn, tag, ts):
    conn.execute(
        "INSERT INTO tag_crawls(tag, last_crawl) VALUES(?,?) "
        "ON CONFLICT(tag) DO UPDATE SET last_crawl=excluded.last_crawl",
        (tag, ts),
    )
    conn.commit()


def get_meta(conn, key):
    """读取采集层的全局状态（如"关注作者回溯已完成"标记）；不存在返回 None。"""
    r = conn.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
    return r["value"] if r else None


def set_meta(conn, key, value):
    conn.execute(
        "INSERT INTO meta(key, value) VALUES(?,?) "
        "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
        (key, str(value)),
    )
    conn.commit()


def get_series_first(conn, series_id):
    """系列第一章缓存（series_first 表）；未解析过返回 None。

    系列信息是静态的（第一章不会变），所以解析一次就长期复用，避免每次出报告
    都为同一系列重复调 novel_series 接口。
    """
    try:
        sid = int(series_id)
    except (TypeError, ValueError):
        return None
    r = conn.execute(
        "SELECT first_novel_id, first_title, chapter_count FROM series_first "
        "WHERE series_id=?", (sid,)
    ).fetchone()
    return dict(r) if r else None


def save_series_first(conn, series_id, first_novel_id, first_title="", chapter_count=None):
    try:
        sid = int(series_id)
        fid = int(first_novel_id)
    except (TypeError, ValueError):
        return
    conn.execute(
        "INSERT INTO series_first(series_id, first_novel_id, first_title, chapter_count, "
        "updated_at) VALUES(?,?,?,?,?) "
        "ON CONFLICT(series_id) DO UPDATE SET first_novel_id=excluded.first_novel_id, "
        "first_title=excluded.first_title, chapter_count=excluded.chapter_count, "
        "updated_at=excluded.updated_at",
        (sid, fid, first_title or "", int(chapter_count or 0), now_iso()),
    )
    conn.commit()


def set_novel_series_id(conn, novel_id, series_id):
    """把解析出的系列 id 写回作品行（老库 series_id 为 NULL 的行逐步补齐）。"""
    try:
        conn.execute("UPDATE novels SET series_id=? WHERE novel_id=? AND series_id IS NULL",
                     (int(series_id), int(novel_id)))
    except (TypeError, ValueError):
        return


def series_id_by_title(conn, series_title):
    """按系列标题找同系列已解析过的 series_id（同一系列常有多个章节在库里）。"""
    if not series_title:
        return None
    r = conn.execute(
        "SELECT series_id FROM novels WHERE series_title=? AND series_id IS NOT NULL "
        "LIMIT 1", (series_title,)
    ).fetchone()
    return int(r["series_id"]) if r else None


def series_like_counts(conn):
    """同系列已收藏部数（"同系列加分"特征的数据源）。"""
    rows = conn.execute(
        "SELECT series_title, COUNT(*) c FROM novels "
        "WHERE label=1 AND is_series=1 AND series_title != '' GROUP BY series_title"
    ).fetchall()
    return {r["series_title"]: r["c"] for r in rows}


def author_like_counts(conn):
    """各作者已收藏部数（"作者收藏数"特征的数据源，与 series_like_counts 同构）。"""
    rows = conn.execute(
        "SELECT user_id, COUNT(*) c FROM novels "
        "WHERE label=1 AND user_id IS NOT NULL GROUP BY user_id"
    ).fetchall()
    return {str(r["user_id"]): r["c"] for r in rows}


def top_bookmarked_authors(conn, limit=20, min_works=2):
    """收藏过最多作品的作者（同作者候选通道的取数口径）。

    排除作品数过少的作者（min_works）：收藏 1 部就进候选池，翻页成本全花在
    偶然作者上不划算。返回 [(user_id, user_name, 收藏部数)]，按收藏部数降序。
    """
    try:
        limit = int(limit)
    except (TypeError, ValueError):
        return []
    if limit <= 0:
        return []
    rows = conn.execute(
        """SELECT user_id, MAX(user_name) nm, COUNT(*) c FROM novels
           WHERE label=1 AND user_id IS NOT NULL
           GROUP BY user_id HAVING COUNT(*) >= ?
           ORDER BY c DESC, user_id ASC LIMIT ?""",
        (int(min_works), limit),
    ).fetchall()
    return [(int(r["user_id"]), r["nm"] or str(r["user_id"]), int(r["c"])) for r in rows]


def pending_count_of_author(conn, user_id):
    """某位作者在候选池里还有多少部"未处理"作品（label IS NULL）。

    同作者通道的每人配额用：报告里同作者最多展示 max_per_author 部，池子里堆
    几十章同一位作者的作品只会把别人挤出去。
    """
    try:
        uid = int(user_id)
    except (TypeError, ValueError):
        return 0
    r = conn.execute("SELECT COUNT(*) c FROM novels WHERE user_id=? AND label IS NULL",
                     (uid,)).fetchone()
    return int(r["c"] or 0)


def series_with_bookmarks(conn, limit=30, min_pos=1):
    """收藏过至少 min_pos 章的系列（系列续章通道的取数口径）。

    只挑「你确实追过」的系列：收藏 1 章就说明这个系列对你口，
    该系列里你还没收藏的章节是相关性最高的候选（同作者 + 同世界观 + 同一故事线）。

    返回 [(series_id, series_title, 收藏章数, 库内章数, 最后收藏章节发布日期)]，
    按收藏章数降序。最后一项用于跳过「没有更新」的系列（省接口调用）。
    """
    try:
        limit, min_pos = int(limit), int(min_pos)
    except (TypeError, ValueError):
        return []
    if limit <= 0:
        return []
    rows = conn.execute(
        """SELECT series_id, MAX(series_title) st,
                  SUM(CASE WHEN label=1 THEN 1 ELSE 0 END) pos,
                  COUNT(*) n,
                  MAX(CASE WHEN label=1 THEN create_date END) last_pos_date
           FROM novels WHERE series_id IS NOT NULL
           GROUP BY series_id HAVING pos >= ?
           ORDER BY pos DESC, series_id ASC LIMIT ?""",
        (max(1, min_pos), limit),
    ).fetchall()
    return [(int(r["series_id"]), r["st"] or "", int(r["pos"]), int(r["n"]),
             r["last_pos_date"] or "") for r in rows]


def pending_count_of_series(conn, series_id):
    """某个系列在候选池里还有多少部"未处理"章节（label IS NULL）。"""
    try:
        sid = int(series_id)
    except (TypeError, ValueError):
        return 0
    r = conn.execute("SELECT COUNT(*) c FROM novels WHERE series_id=? AND label IS NULL",
                     (sid,)).fetchone()
    return int(r["c"] or 0)


def record_peer_pick(conn, peer_id, novel_id):
    """记录「这部候选是哪位同好带来的」（同好收藏通道的每人配额用）。

    novels 表本身不记来源用户（同好不是作品作者），配额统计需要一个旁路表。
    重复插入用 INSERT OR IGNORE 忽略（同一部作品可能被多位同好收藏，
    但只记首次贡献者，配额是"别让一个人占满池子"，不需要精确去重到人）。
    """
    try:
        conn.execute(
            "INSERT OR IGNORE INTO peer_picks(peer_id, novel_id, first_seen) VALUES(?,?,?)",
            (int(peer_id), int(novel_id), now_iso()))
    except (TypeError, ValueError, sqlite3.Error):
        pass


def pending_count_of_peer(conn, peer_id):
    """某位同好带来的候选里还有多少部"未处理"（label IS NULL）。

    同好收藏通道的每人配额：一位收藏上千部的同好一次能翻出上百部，
    全塞进池子会把别的同好挤出去。
    """
    try:
        pid = int(peer_id)
    except (TypeError, ValueError):
        return 0
    r = conn.execute(
        """SELECT COUNT(*) c FROM peer_picks p
           JOIN novels n ON n.novel_id = p.novel_id
           WHERE p.peer_id = ? AND n.label IS NULL""", (pid,)).fetchone()
    return int(r["c"] or 0)


def purge_short_unlabeled(conn, min_text_length, dry_run=False):
    """删除"未标注 + 单篇 + 字数低于阈值"的历史残留候选。返回删除数量。

    为什么需要它：字数过滤只在**入库那一刻**生效（langfilter.keep_novel），
    报告与候选池从来不按字数复查。于是过滤规则上线前入库的短篇会永久留在
    候选池里反复被推荐——本机实测 210 部（全部是 2026-09-26 及更早入库的），
    旧阈值 1500 时用户仍能看到 600 字的单篇，根因就在这里。

    只删 label IS NULL（还没被判定过的候选）：
      - label=1（收藏/👍）是正样本，绝不能删；
      - label=0/-1 是已经定案的负样本，是合法训练数据（"读过没收藏"的短篇
        恰恰是有用的难负样本），保留；
      - 系列作品不删（系列的一章可能很短，按新规则应当保留）。
    删除的作品若日后被收藏，收藏通道会重新把它以正样本入库，不会永久丢失。
    """
    try:
        min_len = int(min_text_length)
    except (TypeError, ValueError):
        return 0
    if min_len <= 0:
        return 0
    ids = [int(r["novel_id"]) for r in conn.execute(
        """SELECT novel_id FROM novels
           WHERE label IS NULL AND text_length > 0 AND text_length < ?
             AND is_series = 0""", (min_len,))]
    if dry_run or not ids:
        return len(ids)
    for i in range(0, len(ids), 500):
        chunk = ids[i:i + 500]
        marks = ",".join("?" * len(chunk))
        conn.execute(f"DELETE FROM scores WHERE novel_id IN ({marks})", chunk)
        conn.execute(f"DELETE FROM impressions WHERE novel_id IN ({marks})", chunk)
        conn.execute(f"DELETE FROM novels WHERE novel_id IN ({marks})", chunk)
    conn.commit()
    return len(ids)


def counts(conn):
    row = conn.execute(
        """SELECT COUNT(*) total,
                  SUM(CASE WHEN label=1 THEN 1 ELSE 0 END) pos,
                  SUM(CASE WHEN label IN (0,-1) THEN 1 ELSE 0 END) neg,
                  SUM(CASE WHEN label=-1 THEN 1 ELSE 0 END) dislike
           FROM novels"""
    ).fetchone()
    return {"total": row["total"] or 0, "pos": row["pos"] or 0,
            "neg": row["neg"] or 0, "dislike": row["dislike"] or 0}
