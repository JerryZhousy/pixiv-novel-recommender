"""离线客户端回传：把手机端排队的行为按**原始时间**写进本地库。

设计要点（每一条都对应一个真实的失败模式）：

1. **幂等**：每个 op 带客户端生成的 op_id，落库前先查 sync_ops。手机在地铁里攒了
   一批打分，出站时网络一断一续，同一批 op 会被重发好几次——op_id 主键 +
   结果缓存保证"重复推送不重复生效"，且重发时返回与首次一致的结果。
2. **原始时间**：click 用 op.ts（点击发生的那一刻），不是到达服务器的时刻。
   老化窗口从点击时间起算（见 db.age_unlabeled），按到达时间记会让离线攒下的
   点击在回传那一刻重新开始计时，把"读过一周没收藏"的作品多留一周。
3. **部分成功**：一条 op 失败不影响其它 op；逐条返回结果，客户端据此决定
   "删掉 / 留着重试"。永久性错误（未配置 web.phpsessid 导致 🔖 必然失败）标
   `permanent=True`，客户端不再无限重试。
4. **不向 HTTP 层抛异常**：调用方只拿到结构化 results，永远能回 200——
   一条脏数据不该让整批回传失败。

支持的 op（与 server.py 的接口一一对应，语义完全复用报告页那套）：

  feedback        {novel_id, verdict}  👍like / 😐mid / 👎dislike / 🚫not_interested
  feedback_batch  {ids, verdict}       批量打分
  click           {novel_id}           点开作品去读（老化后转 clicked_unbookmarked）
  read_later      {novel_id}           🔖 加入 pixiv 标记（需要 web.phpsessid）
  tag_block       {add, remove}        标签屏蔽名单（写 data/blocked_tags.yaml）
"""
import json
import time
from datetime import datetime

from . import blocklist, db

KINDS = ("feedback", "feedback_batch", "click", "read_later", "tag_block")
VERDICTS = ("like", "mid", "dislike", "not_interested")

# 单次回传最多处理多少条：客户端断网几天可能攒几百条，一次全塞进一个请求会让
# 响应变慢、也更容易被中途掐断。客户端按批发，服务端再兜一层上限。
MAX_OPS = 200
# sync_ops 只是幂等去重表，不是审计日志：留最近若干条即可，避免无限增长
MAX_REMEMBERED = 5000


def _op_time(ts):
    """客户端毫秒时间戳 → 本地 ISO 时间；非法/离谱的值返回 None（调用方退回"现在"）。

    离谱包括：1970 年附近（客户端没取到时间）、未来一天以上（手机时区/时钟错了）。
    这两种都比"按到达时间记"更糟，所以宁可退回现在。
    """
    try:
        secs = float(ts) / 1000.0
    except (TypeError, ValueError):
        return None
    now = time.time()
    if secs < 946684800 or secs > now + 86400:   # 2000-01-01 之前 / 未来一天以上
        return None
    return datetime.fromtimestamp(secs).isoformat(timespec="seconds")


def _as_int(v):
    try:
        return int(v)
    except (TypeError, ValueError):
        return 0


def _fail(op_id, error, permanent=True):
    return {"id": op_id, "ok": False, "error": error, "permanent": permanent}


def _apply_one(conn, op_id, kind, op, read_later, blocklist_path=None):
    """执行一条 op，返回结果 dict（id/ok/…）。异常由 apply_ops 兜住。"""
    if kind == "feedback":
        nid = _as_int(op.get("novel_id"))
        verdict = str(op.get("verdict") or "")
        if not nid:
            return _fail(op_id, "缺少 novel_id")
        if verdict not in VERDICTS:
            return _fail(op_id, f"未知 verdict：{verdict}")
        res = db.record_feedback(conn, nid, verdict)
        return {"id": op_id, "ok": True, "novel_id": nid,
                "updated": bool(res.get("updated")), "label": res.get("label")}

    if kind == "feedback_batch":
        ids = [i for i in (op.get("ids") or []) if _as_int(i)]
        verdict = str(op.get("verdict") or "")
        if not ids:
            return _fail(op_id, "缺少 ids")
        if verdict not in VERDICTS:
            return _fail(op_id, f"未知 verdict：{verdict}")
        n = db.record_feedback_batch(conn, ids, verdict)
        return {"id": op_id, "ok": True, "updated": n}

    if kind == "click":
        nid = _as_int(op.get("novel_id"))
        if not nid:
            return _fail(op_id, "缺少 novel_id")
        db.record_click(conn, nid, at=_op_time(op.get("ts")))
        return {"id": op_id, "ok": True, "novel_id": nid}

    if kind == "read_later":
        nid = _as_int(op.get("novel_id"))
        if not nid:
            return _fail(op_id, "缺少 novel_id")
        if read_later is None:
            # 没注入实现＝服务器没有 pixiv 网页登录能力，重试一万次也一样
            return _fail(op_id, "服务器未启用「稍后再看」（缺 web.phpsessid）")
        try:
            read_later(nid)
        except SystemExit as e:            # 缺配置的友好提示
            return _fail(op_id, str(e).strip() or "pixiv 未登录")
        except Exception as e:             # noqa: BLE001 —— 网络/pixiv 侧错误可重试
            return _fail(op_id, f"pixiv 标记失败：{e}", permanent=False)
        # 与 server.py 的 /api/read_later 一致：pixiv 那边标好了，本地记一笔，
        # 报告页刷新时靠它把 🔖 恢复成按下态（marker 不改训练标签，不写 label）
        db.record_marker(conn, nid)
        return {"id": op_id, "ok": True, "novel_id": nid}

    if kind == "tag_block":
        add = [str(t) for t in (op.get("add") or []) if str(t).strip()]
        remove = [str(t) for t in (op.get("remove") or []) if str(t).strip()]
        if not add and not remove:
            return _fail(op_id, "add/remove 至少给一个")
        tags = blocklist.update(add=add, remove=remove, p=blocklist_path)
        return {"id": op_id, "ok": True, "blocked_tags": tags}

    return _fail(op_id, f"未知 kind：{kind}")


def _cached(conn, op_id):
    """已处理过的 op 直接回放当时的结果（幂等）。"""
    row = conn.execute("SELECT result FROM sync_ops WHERE op_id=?", (op_id,)).fetchone()
    if row is None or not row["result"]:
        return None
    try:
        res = json.loads(row["result"])
    except (TypeError, ValueError):
        return None
    return res if isinstance(res, dict) else None


def _remember(conn, op_id, kind, op, result):
    conn.execute(
        "INSERT OR REPLACE INTO sync_ops(op_id, kind, payload, result, applied_at) "
        "VALUES(?,?,?,?,?)",
        (op_id, kind, json.dumps(op, ensure_ascii=False)[:4000],
         json.dumps(result, ensure_ascii=False), db.now_iso()),
    )
    conn.commit()
    n = conn.execute("SELECT COUNT(*) FROM sync_ops").fetchone()[0]
    if n > MAX_REMEMBERED:
        conn.execute(
            "DELETE FROM sync_ops WHERE op_id IN ("
            "  SELECT op_id FROM sync_ops ORDER BY applied_at ASC LIMIT ?)",
            (n - MAX_REMEMBERED,))
        conn.commit()


def apply_ops(conn, ops, read_later=None, blocklist_path=None):
    """按顺序应用一批 op，返回 results 列表（与输入同序）。

    read_later：调用方注入的"加入 pixiv 标记"实现（server.py 的 _marker_novel）。
    传 None 时 read_later 类 op 一律回永久失败——同步模块不依赖 pixiv 客户端，
    这样测试和离线场景都能直接调。

    blocklist_path：标签屏蔽名单的落盘位置（默认 data/blocked_tags.yaml）。
    测试传临时路径，避免把测试标签写进用户的真实名单。
    """
    results = []
    for raw in (ops or [])[:MAX_OPS]:
        if not isinstance(raw, dict):
            results.append(_fail("", "op 必须是 JSON 对象"))
            continue
        op_id = str(raw.get("id") or "").strip()
        kind = str(raw.get("kind") or "").strip()
        if not op_id:
            results.append(_fail("", "缺少 op id（客户端必须为每条操作生成唯一 id）"))
            continue
        cached = _cached(conn, op_id)
        if cached is not None:
            results.append({**cached, "duplicate": True})
            continue
        try:
            res = _apply_one(conn, op_id, kind, raw, read_later, blocklist_path)
        except Exception as e:             # noqa: BLE001 —— 单条失败不拖垮整批
            res = _fail(op_id, f"{kind or 'op'} 执行失败：{e}", permanent=False)
        _remember(conn, op_id, kind, raw, res)
        results.append(res)
    return results
