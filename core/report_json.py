"""报告 JSON 快照：给安卓离线客户端用的结构化数据源（data/report.json）。

为什么不直接让客户端解析 report.html：
  - HTML 是给渲染服务的——分档颜色、折叠标签、撤销提示都长在 markup 里，
    客户端要的是字段（分数/档位/来源/标签/系列第一章），解析 HTML 又脆又慢；
  - 离线时要能在本地"原地重排"（关键词筛选、标签筛选、隐藏已打分），
    只有结构化数据做得到。

与 report.html 的关系：同一批展示项、同一次运行写出，字段取自 recommend.to_item
（外加 rank/tier/why_tags 等展示期字段）。客户端拉不到服务器时用本地缓存，
拉到新快照就整体替换——几百部作品的体量，全量传输比维护增量简单得多。

`revision` 是**内容指纹**（作品 id + 分数 + 档位），只在展示集合真的变了才变，
客户端据此判断"要不要覆盖本地缓存"，不受服务器重启/重新渲染影响。
"""
import hashlib
import json
from datetime import datetime
from pathlib import Path

from .files import atomic_write_text

SCHEMA_VERSION = 1
FILENAME = "report.json"


def path_for(report_path):
    """由桌面版报告路径派生快照路径（report.html → report.json）。

    与 settings.mobile_report_path 同一套路：不设独立配置键，
    传进来的 report_path 是什么，快照就落在它旁边。
    """
    p = Path(report_path)
    return p.with_name(f"{p.stem}.json")


def _novel_url(novel_id):
    return f"https://www.pixiv.net/novel/show.php?id={int(novel_id)}"


def _item_payload(it):
    """把一个展示项压成客户端要的字段（丢弃渲染用的临时键）。

    字段命名跟客户端保持一致（bookmarks/views 而不是 total_bookmarks），
    客户端不必记住后端数据库列名。
    """
    nid = int(it["novel_id"])
    tags = it.get("tags_content")
    if tags is None:
        tags = it.get("tags") or []
    open_id = it.get("first_novel_id") or nid
    return {
        "novel_id": nid,
        "title": it.get("title") or "",
        # 卡片上显示/打开的标题：系列作品会被换成「第 1 章 …」
        "open_title": it.get("first_title") or it.get("title") or "",
        "author": it.get("author") or "",
        "url": it.get("url") or _novel_url(nid),
        "open_url": it.get("first_url") or it.get("url") or _novel_url(nid),
        # 点开时用哪个 id 唤起 Pixiv App（系列作品是第一章）
        "open_novel_id": int(open_id),
        "tags": list(tags),
        "meta_tags": list(it.get("meta_tags") or []),
        "why_tags": list(it.get("why_tags") or []),
        "boost_tags": list(it.get("boost_tags") or []),
        # 倍率 <1 的命中标签（降权）：与 boost_tags 分开，客户端才能区分方向
        "penalty_tags": list(it.get("penalty_tags") or []),
        "score": round(float(it.get("score") or 0.0), 4),
        "score_pct": int(it.get("score_pct") or 0),
        "tier": it.get("tier") or "",
        "rank": int(it.get("rank") or 0),
        "source": it.get("label_source") or "",
        "source_badge": it.get("source_badge") or "",
        # 来源视图：source_rank 是该来源**自己榜单**里的名次（0 = 不在这个来源的
        # top N 里），source_tier 是按该来源分数分布重算的档位。混排的 rank/tier
        # 对来源视图没有意义——混排第 180 名在同好通道里可能排第 3。
        "source_rank": int(it.get("source_rank") or 0),
        "source_tier": it.get("source_tier") or "",
        # 该卡只在点来源 chip 时出现（它没挤进混排 top_n）
        "source_only": bool(it.get("source_only")),
        "text_length": int(it.get("text_length") or 0),
        "bookmarks": int(it.get("total_bookmarks") or 0),
        "views": int(it.get("total_view") or 0),
        "is_series": bool(it.get("is_series")),
        "series_title": it.get("series_title") or "",
        "chapter_count": int(it.get("chapter_count") or 0),
        "r18": bool(it.get("r18")),
        "explore": bool(it.get("explore")),
        "blocked_by": list(it.get("blocked_by") or []),
    }


def _revision(items, generated_at):
    """内容指纹：作品 id + 分数 + 档位 + 来源名次。

    tier 用 .get 而不是下标：来源视图专用卡只有 source_tier，没有混排档位。
    """
    h = hashlib.sha1()
    for it in items:
        h.update(f"{it['novel_id']}:{it['score']:.4f}:{it.get('tier') or ''}"
                 f":{it.get('source_rank') or 0};".encode("utf-8"))
    h.update(str(generated_at).encode("utf-8"))
    return h.hexdigest()[:16]


def build(items, generated_at=None, total_scored=0, pool_total=0, auc=None,
          auc_detail=None, blocked_tags=(), tag_facets=(), source_facets=(),
          source_extra=()):
    """构造快照 dict（不落盘）。

    items 是混排主体（报告 top_n 部）；source_extra 是「来源视图」专用卡——
    每个来源自己 top N 里没挤进混排的那部分。

    两者**分两个数组**下发（items / source_items），不是并成一串：
    混排条数是客户端"还剩 N 部待看"和 ping 里 items 的来源，掺进来源视图会
    凭空多出几十部。客户端默认只渲染 items，点了来源 chip 才把 source_items
    里同来源的卡按 source_rank 排进去。
    """
    generated_at = generated_at or datetime.now().strftime("%Y-%m-%d %H:%M")
    payload = [_item_payload(it) for it in items]
    seen = {p["novel_id"] for p in payload}
    extra = []
    for it in source_extra or ():
        p = _item_payload(it)
        if p["novel_id"] in seen:
            continue                      # 已经在混排里，不重复下发
        p["source_only"] = True
        seen.add(p["novel_id"])
        extra.append(p)
    return {
        "schema": SCHEMA_VERSION,
        "generated_at": generated_at,
        # 指纹覆盖两边：来源榜单换了一批作品，客户端也该重新拉
        "revision": _revision(payload + extra, generated_at),
        "total_scored": int(total_scored or 0),
        "pool_total": int(pool_total or 0),
        "auc": round(float(auc), 4) if auc else None,
        "auc_detail": auc_detail or "",
        "blocked_tags": list(blocked_tags or ()),
        "tag_facets": [{"tag": f["tag"], "n": int(f["n"])}
                       for f in (tag_facets or ())],
        # 来源 chip：n 是"该来源自己榜单的条数"，不是混排里该来源有几部
        # （推荐流混排 141 部，它的榜单只有 50 部，两者必须跟网页一致）
        "source_facets": [{"source": f["source"],
                           "badge": f.get("badge") or f["source"],
                           "n": int(f["n"])}
                          for f in (source_facets or ())],
        "count": len(payload),
        "source_count": len(extra),
        "items": payload,
        "source_items": extra,
    }


def write(snapshot, path=None):
    """原子写入快照文件，返回路径。"""
    p = Path(path) if path else Path(FILENAME)
    atomic_write_text(p, json.dumps(snapshot, ensure_ascii=False, indent=None))
    return p


def load(path=None):
    """读取快照；文件缺失/损坏返回 None（调用方降级成 404/空列表）。"""
    p = Path(path) if path else Path(FILENAME)
    if not p.exists():
        return None
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except (ValueError, OSError):
        return None
    if not isinstance(data, dict) or not isinstance(data.get("items"), list):
        return None
    return data
