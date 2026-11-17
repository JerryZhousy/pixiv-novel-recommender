"""本地冒烟测试：不访问 Pixiv API，用合成数据验证 db → train → recommend 全流程，
重点验证标签屏蔽与去重。运行：python tests_smoke.py
"""
import hashlib
import json
import random
import shutil
import sys
import tempfile
from pathlib import Path

from core import db, report_json, settings

PASS_MARK = "✅"


def fake_novel(nid, tags, uid, uname="作者", text_length=3000,
               total_bookmarks=100, total_view=500, series=False,
               create_date="2025-06-01T00:00:00+09:00", bookmarked=False):
    return {
        "id": nid,
        "title": f"测试小说{nid}",
        "caption": "简介",
        "user": {"id": uid, "name": uname},
        "tags": [{"name": t} for t in tags],
        "text_length": text_length,
        "total_bookmarks": total_bookmarks,
        "total_view": total_view,
        "series": {"id": 9, "title": "某系列"} if series else None,
        "create_date": create_date,
        "is_bookmarked": bookmarked,
    }


def _month_date(i, start_year=2025, start_month=7):
    """生成跨越 14 个月的发布日期，让时间切分评估有真实的混合分布。"""
    m = start_month + (i % 14)
    y = start_year + (m - 1) // 12
    mm = (m - 1) % 12 + 1
    return f"{y}-{mm:02d}-15T00:00:00+09:00"


def build_dataset(tmp):
    """收藏 = 奇幻/战斗系标签；负样本 = 校园/日常系标签。类间可分，期望 AUC 很高。
    两类样本的发布日期都跨 14 个月混合分布，供时间切分评估使用。"""
    conn = db.connect(tmp / "pixiv.db")
    rng = random.Random(7)
    pos_tags = ["奇幻", "战斗", "冒险", "魔法", "异世界"]
    neg_tags = ["校园", "日常", "恋爱", "社团", "青春"]
    for i in range(60):
        tags = rng.sample(pos_tags, k=3) + (["R-18"] if i % 10 == 0 else [])
        db.upsert_novel(conn, fake_novel(10000 + i, tags, uid=101 + i % 2,
                                         uname="收藏作者A" if i % 2 else "收藏作者B",
                                         create_date=_month_date(i)),
                        label=1, label_source="bookmark_public")
    for i in range(40):
        db.upsert_novel(conn, fake_novel(20000 + i, rng.sample(neg_tags, k=3), uid=201 + i % 3,
                                         create_date=_month_date(i)),
                        label=0, label_source="recommended_unbookmarked")
    conn.commit()
    return conn


def main():
    tmp = Path(tempfile.mkdtemp(prefix="pnr_smoke_"))
    try:
        from copy import deepcopy
        cfg = deepcopy(settings.DEFAULTS)
        cfg["output"]["report_path"] = str(tmp / "report.html")
        cfg["output"]["open_browser"] = False
        cfg["recommend"]["blocked_tags"] = ["R-18"]
        cfg["recommend"]["pages"] = 1
        old_dd = settings.DATA_DIR
        settings.DATA_DIR = tmp  # 全程隔离：任何默认路径读写都落在临时目录

        db_path = tmp / "pixiv.db"
        model_path = tmp / "model.joblib"

        # ---- 1. 数据入库 ----
        conn = build_dataset(tmp)
        c = db.counts(conn)
        assert c["pos"] == 60 and c["neg"] == 40, f"入库计数错误: {c}"
        print(f"{PASS_MARK} 数据入库：正 {c['pos']} / 负 {c['neg']}")

        # ---- 2. 训练（时间切分 + 随机CV + 元数据基线）----
        import train
        meta = train.main(cfg, db_path=db_path, model_path=model_path)
        assert model_path.exists(), "模型文件未生成"
        assert meta["cv_auc"] is not None and meta["cv_auc"] > 0.9, \
            f"AUC 异常偏低: {meta['cv_auc']}"
        assert meta["temporal_auc"] is not None, "时间切分评估未执行"
        assert meta["baseline_auc"] is not None, "元数据基线未执行"
        print(f"{PASS_MARK} 训练完成：随机CV AUC={meta['cv_auc']:.3f} ｜ "
              f"时间切分 AUC={meta['temporal_auc']:.3f} ｜ 元数据基线={meta['baseline_auc']:.3f}")

        # 顶部指标（"前几名对不对口"的直接度量）必须被算出来并写进 meta
        assert meta.get("topk") is not None, "顶部指标未写入 meta"
        assert meta["topk"].get("neg_rate_at_k") is not None, "top-k 负样本率未计算"
        if meta.get("model") == "two_tower":
            assert meta.get("logit_cap") == float(cfg["train"]["two_tower"]["logit_cap"]), \
                f"meta 未记录 logit_cap: {meta.get('logit_cap')}"
        print(f"{PASS_MARK} 顶部指标：top-10 负样本率 "
              f"{meta['topk']['neg_rate_at_k']:.0%}（基线 {meta['topk']['base_neg_rate']:.0%}）"
              f" ｜ logit_cap={meta.get('logit_cap')}")

        # 截断语义：cap>0 时两塔 logit 都被压到上限以内；cap=0 时不截断
        import numpy as np
        _lq, _lt = np.array([5.0, -1.0]), np.array([6.0, 0.5])
        capped = train._combine_logits(_lq, _lt, 1.0, 1.0, 0.0, logit_cap=2.0)
        assert np.allclose(capped, np.array([4.0, -0.5])), f"截断计算错误: {capped}"
        assert np.allclose(train._combine_logits(_lq, _lt, 1.0, 1.0, 0.0, logit_cap=0.0),
                           np.array([11.0, -0.5])), "cap=0 应等价于不截断"
        # top_k_neg_rate：正样本排在前 = 0，负样本排在前 = 1
        _y = np.array([1, 1, 0, 0])
        assert train.top_k_neg_rate(_y, np.array([.9, .8, .7, .1]), 2) == 0.0
        assert train.top_k_neg_rate(_y, np.array([.1, .2, .7, .9]), 2) == 1.0
        print(f"{PASS_MARK} 顶部指标与 logit 截断语义正确")

        # train 输出前几名 → 订阅源文件
        tt = json.loads((tmp / "train_top_tags.json").read_text(encoding="utf-8"))
        assert tt["tags"], "train 未输出订阅标签"
        # 口味画像（口味塔）标签前 N 名：只允许出现标签特征（作者/系列等其他特征不能漏进来）
        tag_vocab = {"奇幻", "战斗", "冒险", "魔法", "异世界", "R-18",
                     "校园", "日常", "恋爱", "社团", "青春"}
        assert tt.get("taste_tags"), "train 未输出口味画像（口味塔）标签"
        assert set(tt["taste_tags"]) <= tag_vocab, \
            f"口味画像订阅源混入了作者/系列等非标签特征: {tt['taste_tags']}"
        print(f"{PASS_MARK} train 输出订阅源：{tt['tags']} ｜ 口味画像标签前 N 名：{tt['taste_tags']}")

        # ---- 2.5 标注规则（采集与推荐共用）：分类/老化转正/样本权重 ----
        import collect_data
        from datetime import datetime, timezone
        now_iso = datetime.now(timezone.utc).isoformat()
        old_n = fake_novel(40001, ["奇幻"], 101, create_date="2024-01-01T00:00:00+09:00")
        recent_n = fake_novel(40002, ["奇幻"], 101, create_date=now_iso)
        bm_n = fake_novel(40003, ["奇幻"], 101, create_date="2024-01-01T00:00:00+09:00",
                          bookmarked=True)
        assert db.classify_feed_item(old_n, 7, "follow") == (None, "follow_recent")
        assert db.classify_feed_item(recent_n, 7, "follow") == (None, "follow_recent")
        assert db.classify_feed_item(bm_n, 7, "follow") == (1, "follow_bookmark")
        assert db.classify_feed_item(old_n, 7, "recommended") == (None, "recommended_recent")
        assert db.classify_feed_item(bm_n, 7, "recommended") == (1, "bookmark_feed")
        assert db.classify_feed_item(old_n, 7, "new") == (None, "new_recent")
        assert db.classify_feed_item(recent_n, 7, "new") == (None, "new_recent")
        print(f"{PASS_MARK} 标注规则：首次发现一律记 NULL / 已收藏转正（三通道共用）")

        # 窗口保护：弱负样本（new_unbookmarked 等）不能把 *_recent 未标注转负；
        # 强信号（read_unbookmarked，用户真的打开过）可以
        n1 = fake_novel(41001, ["奇幻"], 103, create_date=now_iso)
        db.upsert_novel(conn, n1, label=None, label_source="recommended_recent")
        res = db.upsert_novel(conn, fake_novel(41001, ["奇幻"], 103, create_date=now_iso),
                              label=0, label_source="new_unbookmarked")
        assert res["label"] is None, f"弱负样本不应越过老化窗口: {res}"
        res = db.upsert_novel(conn, fake_novel(41001, ["奇幻"], 103, create_date=now_iso),
                              label=0, label_source="read_unbookmarked")
        assert res["label"] == 0, f"强信号应能越过窗口: {res}"
        # 👎 粘性：显式负样本不被弱信号覆盖，只有 👍 能覆盖
        db.record_feedback(conn, 41002, "dislike")
        res = db.upsert_novel(conn, fake_novel(41002, ["奇幻"], 103, create_date=now_iso),
                              label=0, label_source="new_unbookmarked")
        assert res["label"] == -1, f"👎 应粘性保留: {res}"
        res = db.upsert_novel(conn, fake_novel(41002, ["奇幻"], 103, create_date=now_iso),
                              label=1, label_source="bookmark_public")
        assert res["label"] == 1, f"👍 应能覆盖 👎: {res}"
        print(f"{PASS_MARK} 标签粘性：弱负不越窗、👎 不被降级、👍 最高优先")

        # ---- 候选②b 关注作者旧作回溯：旧作判负 / 新作跳过 / 已收藏保正 / 一次性 ----
        _old = "2023-01-01T00:00:00+09:00"
        _works = {
            901: [
                fake_novel(60001, ["校园", "日常"], 901, create_date=_old),        # 旧作未收藏 → 负
                fake_novel(60002, ["校园", "日常"], 901, create_date=now_iso),     # 太新 → 跳过
                fake_novel(60003, ["奇幻"], 901, create_date=_old, bookmarked=True),  # 已收藏 → 正
                fake_novel(60004, ["校园"], 901, create_date=_old),                # 库里 follow_recent → 转负
            ],
            902: [fake_novel(60005, ["校园"], 902, create_date=_old)],
        }

        class _FakeBackfillClient:
            """只实现回溯用到的两个接口：关注列表 + 作者全部作品。"""

            def following_users(self, max_users=0):
                for i, u in enumerate([{"id": 901, "name": "作者901"},
                                       {"id": 902, "name": "作者902"}], 1):
                    if max_users and i > max_users:
                        return
                    yield u

            def user_novels(self, uid, max_pages=3):
                yield from _works.get(uid, [])

        # 60004 先按"关注流待处理候选"入库：回溯必须能越过老化窗口把它转负
        db.upsert_novel(conn, _works[901][3], label=None, label_source="follow_recent")

        bcfg = deepcopy(cfg)
        bcfg["collect"].update({
            "follow_backfill": True, "follow_backfill_once": True,
            "follow_backfill_min_age_days": 30, "follow_backfill_max_users": 0,
            "follow_backfill_pages_per_user": 1, "follow_backfill_max_works": 0,
        })
        st = collect_data.follow_backfill(conn, _FakeBackfillClient(), bcfg, run_id="t-bf")
        assert st["neg"] == 3, f"回溯转负数量错误: {st}"       # 60001 + 60004 + 60005
        assert st["pos"] == 1 and st["fresh"] == 1, f"回溯统计错误: {st}"
        lab = {r["novel_id"]: (r["label"], r["label_source"])
               for r in conn.execute("SELECT novel_id, label, label_source FROM novels "
                                     "WHERE novel_id BETWEEN 60001 AND 60005")}
        assert lab[60001] == (0, "follow_backfill_unbookmarked"), lab.get(60001)
        assert lab[60003] == (1, "follow_bookmark"), lab.get(60003)
        assert lab[60004] == (0, "follow_backfill_unbookmarked"), "回溯应越过老化窗口保护"
        assert 60002 not in lab, "太新的作品不该被回溯入库（留给关注流按老化窗口处理）"
        assert db.get_meta(conn, collect_data.BACKFILL_MARKER), "一次性完成标记未写入"
        assert collect_data.follow_backfill(conn, _FakeBackfillClient(), bcfg) is None, \
            "一次性通道第二次运行应自动跳过"
        assert db.sample_weights(
            [{"label": 0, "label_source": "follow_backfill_unbookmarked", "first_seen": None}],
            bcfg["train"]["negative_weights"])[0] == 0.8
        print(f"{PASS_MARK} 关注作者回溯：旧作判负 3 / 新作跳过 1 / 已收藏保正 1，"
              "越过窗口保护 + 一次性标记生效")

        # ---- 拼串标签拆分（/ 与 #，入库 + 库内迁移）----
        from core import features as _ft
        rec = db.parse_novel(fake_novel(45001, ["催眠/洗脑/改造", "R-18", "Fate/Grand Order"], 101))
        tags_n = json.loads(rec["tags"])
        assert tags_n == ["催眠", "洗脑", "改造", "R-18", "Fate/Grand Order"], f"拆分错误: {tags_n}"
        assert rec["r18"] == 1
        # # 拼串（作者把多个标签塞进一个）无条件拆；全角 ＃ 同样处理
        assert _ft.split_tag("熟女#人妻#人母#少妇#巨乳#巨臀#爆乳肥臀#丰满肉体") == \
            ["熟女", "人妻", "人母", "少妇", "巨乳", "巨臀", "爆乳肥臀", "丰满肉体"]
        assert _ft.split_tag("催眠/洗脑#改造") == ["催眠", "洗脑", "改造"]
        assert _ft.split_tag("a#a") == ["a"], "同标签内应去重"
        assert _ft.split_tag("＃全角＃标签") == ["全角", "标签"]
        assert _ft.split_tag("Fate/Grand Order") == ["Fate/Grand Order"], "含空格系列名不拆"
        conn.execute("INSERT INTO novels(novel_id, title, tags, label, label_source, first_seen) "
                     "VALUES(45002, '', '[\"催眠/洗脑/改造\"]', NULL, 'impression', '2024-01-01')")
        conn.execute("INSERT INTO novels(novel_id, title, tags, label, label_source, first_seen) "
                     "VALUES(45003, '', '[\"熟女#人妻#巨乳\"]', NULL, 'impression', '2024-01-01')")
        conn.commit()
        db._normalize_stored_tags(conn)
        tags_m = json.loads(
            conn.execute("SELECT tags FROM novels WHERE novel_id=45002").fetchone()["tags"])
        assert tags_m == ["催眠", "洗脑", "改造"], f"库内迁移失败: {tags_m}"
        tags_h = json.loads(
            conn.execute("SELECT tags FROM novels WHERE novel_id=45003").fetchone()["tags"])
        assert tags_h == ["熟女", "人妻", "巨乳"], f"# 库内迁移失败: {tags_h}"
        print(f"{PASS_MARK} 拼串标签（/ 与 #）：入库自动拆分 + 库内自动迁移（系列名不拆）")

        from core import features as _ft
        rows_t = [
            {"label": 1, "user_id": 301, "user_name": "作者", "tags": json.dumps(["奇幻"]),
             "text_length": 100, "total_bookmarks": 10, "total_view": 10,
             "create_date": "2025-06-01T00:00:00+09:00"},
            {"label": 0, "user_id": 302, "user_name": "作者", "tags": json.dumps(["校园"]),
             "text_length": 100, "total_bookmarks": 10, "total_view": 10,
             "create_date": "2025-06-01T00:00:00+09:00"},
        ]
        X_t = _ft.build_frame(rows_t, {"301", "302"})
        pipe_t = _ft.build_pipeline({"model": "logreg"})
        pipe_t.fit(X_t, [1, 0])
        pos_p, _ = _ft.taste_profile(pipe_t, rows_t, top_pos=50, top_neg=0)
        anames = [n for n, _ in pos_p if n.startswith("作者:") and "其他" not in n]
        assert len(anames) == len(set(anames)), f"口味画像作者名重复: {anames}"
        print(f"{PASS_MARK} 口味画像：同名作者用 id 消歧，不输出重复行")

        # 未知模型名回退到逻辑回归（而不是 NameError）
        from core import features
        pipe_fb = features.build_pipeline({"model": "nonexistent"})
        assert pipe_fb.named_steps["clf"].__class__.__name__ == "LogisticRegression"

        db.upsert_novel(conn, fake_novel(40004, ["奇幻"], 102,
                                         create_date="2024-01-01T00:00:00+09:00"),
                        label=None, label_source="follow_recent")
        conn.execute("UPDATE novels SET first_seen='2024-01-01T00:00:00' WHERE novel_id=40004")
        db.upsert_novel(conn, fake_novel(40005, ["奇幻"], 102, create_date=now_iso),
                        label=None, label_source="follow_recent")
        db.upsert_novel(conn, fake_novel(40006, ["校园"], 202,
                                         create_date="2024-01-01T00:00:00+09:00"),
                        label=None, label_source="recommended_recent")
        # 推荐流来源要'在报告里展示过'才进入老化（抓来没展示过的不该被判负）
        db.record_click(conn, 40006)
        conn.execute("UPDATE impressions SET clicked_at="
                     "'2024-01-01T00:00:00' WHERE novel_id="
                     "40006")
        db.upsert_novel(conn, fake_novel(40007, ["校园"], 202, create_date=now_iso),
                        label=None, label_source="recommended_recent")
        db.upsert_novel(conn, fake_novel(40008, ["校园"], 202,
                                         create_date="2024-01-01T00:00:00+09:00"),
                        label=None, label_source="new_recent")
        db.record_click(conn, 40008)
        conn.execute("UPDATE impressions SET clicked_at="
                     "'2024-01-01T00:00:00' WHERE novel_id=40008")
        db.upsert_novel(conn, fake_novel(40009, ["校园"], 202,
                                         create_date="2024-01-01T00:00:00+09:00"),
                        label=None, label_source="new_recent")
        # 点击了但还没满窗口：同样保持 NULL（"满 7 天才转负"的另一半规则）
        db.upsert_novel(conn, fake_novel(40010, ["校园"], 202,
                                         create_date="2024-01-01T00:00:00+09:00"),
                        label=None, label_source="recommended_recent")
        db.record_click(conn, 40010)   # clicked_at = 现在
        aged = db.age_unlabeled(conn, {"follow_recent": 7, "recommended_recent": 7,
                                       "new_recent": 7})
        lab = {r["novel_id"]: r["label"] for r in
               conn.execute("SELECT novel_id, label FROM novels WHERE novel_id>=40004")}
        assert aged == 3 and lab[40004] == 0 and lab[40005] is None \
            and lab[40006] == 0 and lab[40007] is None and lab[40008] == 0 \
            and lab[40009] is None and lab[40010] is None, \
            f"老化转正错误（只有满窗口的才该转负）: aged={aged}, {lab}"
        print(f"{PASS_MARK} 老化转正：关注从首次抓取起算；推荐/新作仅点击后满窗转负")
        # 没有点击证据的候选绝不进入训练集（PU 语义：未收藏 ≠ 不喜欢）
        trained = {r["novel_id"] for r in db.load_labeled(conn, exclude_blocked=False)}
        assert not {40005, 40007, 40009, 40010} & trained, \
            f"未点击候选混进了训练集: {sorted({40005, 40007, 40009, 40010} & trained)}"
        print(f"{PASS_MARK} 未点击候选不进训练集（已过期也不判负）")

        # 缺失发布日期不能绕过点击保护；点击后仍按点击时间正常转负
        nodate = fake_novel(46001, ["奇幻"], 104, create_date="")
        assert db.classify_feed_item(nodate, 7, "recommended") ==             (None, "recommended_recent")
        db.upsert_novel(conn, nodate, label=None, label_source="recommended_recent")
        db.record_click(conn, 46001)
        conn.execute("UPDATE impressions SET clicked_at="
                     "'2024-01-01T00:00:00' WHERE novel_id="
                     "46001")
        db.age_unlabeled(conn, {"recommended_recent": 7})
        row_nd = conn.execute("SELECT label FROM novels WHERE novel_id=46001").fetchone()
        assert row_nd["label"] == 0, f"缺失日期作品未能过窗转负: {dict(row_nd)}"
        print(f"{PASS_MARK} 缺失日期不绕过点击保护，点击后可正常转负")

        # 保持后续报告集成场景隔离：这些未点击候选只服务于上面的老化断言。
        conn.execute("DELETE FROM novels WHERE novel_id IN (40005, 40007, 40009, 40010)")
        conn.execute("DELETE FROM impressions WHERE novel_id IN (40005, 40007, 40009, 40010)")
        conn.commit()

        w = db.sample_weights(
            [{"label": 0, "label_source": "recommended_unbookmarked"},
             {"label": 0, "label_source": "follow_unbookmarked"},
             {"label": 0, "label_source": "new_unbookmarked"},
             {"label": 0, "label_source": "read_unbookmarked"},
             {"label": 0, "label_source": "title_skipped"},
             {"label": -1, "label_source": "explicit_dislike"},
             {"label": -1, "label_source": "not_interested"},
             {"label": 1, "label_source": "explicit_mid"},
             {"label": 1, "label_source": "bookmark_public"}],
            cfg["train"]["negative_weights"])
        assert w == [0.5, 1.0, 1.0, 0.7, 0.3, 1.5, 0.8, 0.4, 1.0], \
            f"PU 降权映射错误: {w}"
        print(f"{PASS_MARK} PU 式样本权重：推荐流 0.5 / 已读 0.7 / 标题跳过 0.3 / 👎 1.5 / 🚫 0.8 / 中评 0.4")

        # 时间衰减：权重随收藏时间指数衰减（半衰期语义），可关闭、有下限
        from datetime import datetime as _dt, timedelta as _td
        _now = _dt.now()
        rows_t = [
            {"label": 1, "label_source": "bookmark_public",
             "first_seen": _now.isoformat()},
            {"label": 1, "label_source": "bookmark_public",
             "first_seen": (_now - _td(days=365)).isoformat()},
            {"label": 1, "label_source": "bookmark_public",
             "first_seen": (_now - _td(days=3650)).isoformat()},
            {"label": 0, "label_source": "new_unbookmarked",
             "first_seen": (_now - _td(days=365)).isoformat()},
        ]
        wt = db.sample_weights(rows_t, cfg["train"]["negative_weights"],
                               half_life_days=365, min_decay=0.2)
        assert abs(wt[0] - 1.0) < 1e-6, f"新样本不应衰减: {wt}"
        assert abs(wt[1] - 0.5) < 1e-3, f"一个半衰期应减半: {wt}"
        assert abs(wt[2] - 0.2) < 1e-6, f"应受 min_decay 下限: {wt}"
        assert abs(wt[3] - 0.5) < 1e-3, f"负样本同样按时间衰减: {wt}"
        assert db.sample_weights(rows_t, cfg["train"]["negative_weights"]) == \
            [1.0, 1.0, 1.0, 1.0], "默认 half_life=0 时不应衰减"
        print(f"{PASS_MARK} 时间衰减：样本权重随收藏时间指数衰减（半衰期 365 天、"
              "下限 0.2，可配置关闭）")

        # ---- 3.9 偏好率特征（PreferenceStats）：平滑收藏率 + 中性回落 ----
        from core import features as _pf
        _pr = [
            # 作者 A：4 收 4 部（100%）；作者 B：1 收 4 部（25%）；标签 X 全收
            {"label": 1, "user_id": 701, "tags": '["奇幻"]', "is_series": 1,
             "series_title": "系列A"},
            {"label": 1, "user_id": 701, "tags": '["奇幻"]', "is_series": 1,
             "series_title": "系列A"},
            {"label": 1, "user_id": 701, "tags": '["奇幻"]'},
            {"label": 1, "user_id": 701, "tags": '["奇幻"]'},
            {"label": 1, "user_id": 702, "tags": '["校园"]'},
            {"label": 0, "user_id": 702, "tags": '["校园"]'},
            {"label": 0, "user_id": 702, "tags": '["校园"]'},
            {"label": 0, "user_id": 702, "tags": '["校园"]'},
        ]
        _st = _pf.PreferenceStats.from_rows(_pr, k_tag=8.0, k_author=4.0, k_series=4.0)
        assert _st.prior == 0.625, f"全局收藏率口径错误: {_st.prior}"
        # 平滑：作者 A 的 4/4 不该是 100%，应被 prior 往回拉；作者 B 的 1/4 被往上拉
        a_rate = _st.author["701"][2]
        b_rate = _st.author["702"][2]
        assert 0.625 < a_rate < 1.0, f"高收藏率作者应被平滑（<1）: {a_rate}"
        assert 0.25 < b_rate < 0.625, f"低收藏率作者应被平滑（>0.25）: {b_rate}"
        # 没见过的作者/系列/标签 → 中性（prior），不会凭空给极端权重
        _f_unseen = _st.features({"tags": '["未见过"]', "user_id": 999})
        assert abs(_f_unseen["author_rate"] - 0.625) < 1e-9, _f_unseen
        assert abs(_f_unseen["series_rate"] - 0.625) < 1e-9, _f_unseen
        assert abs(_f_unseen["tag_rate_mean"] - 0.625) < 1e-9, _f_unseen
        assert _f_unseen["tag_hit_frac"] == 0.0 and _f_unseen["author_n"] == 0.0
        # 已知作者/系列：特征反映真实统计
        _f_seen = _st.features({"tags": '["奇幻"]', "user_id": 701,
                                "is_series": 1, "series_title": "系列A"})
        assert abs(_f_seen["author_rate"] - a_rate) < 1e-9
        assert _f_seen["tag_hit_frac"] == 1.0 and _f_seen["author_n"] == 4.0
        assert _f_seen["series_rate"] > 0.625
        # 无 stats 时 build_frame 退化为中性 0.5（旧模型兼容）
        _row0 = _pf.record_to_feature_row(
            {"tags": '["奇幻"]', "user_id": 701}, set())
        assert all(_row0[c] == 0.5 for c in _pf.RATE_COLS), _row0
        assert _row0["author_n"] == 0.0, _row0
        # 作者 one-hot 默认关闭（top_authors=0）：管道里不应出现 author 块
        _tcfg0 = dict(cfg["train"])
        _tcfg0["top_authors"] = 0
        _blocks = [n for n, _t, _c in
                   _pf.build_pipeline(_tcfg0, taste_only=True).named_steps["prep"].transformers]
        assert "author" not in _blocks, f"top_authors=0 时不该有作者 one-hot: {_blocks}"
        assert "rates" in _blocks, f"偏好率特征缺失: {_blocks}"
        # 质量塔/元数据基线必须**不含**偏好率（否则混淆诊断失去意义）
        _qblocks = [n for n, _t, _c in
                    _pf.build_pipeline(_tcfg0, numeric_only=True).named_steps["prep"].transformers]
        assert "rates" not in _qblocks and "pref_counts" not in _qblocks, _qblocks
        print(f"{PASS_MARK} 偏好率特征：收藏率经验贝叶斯平滑，未见过的作者/系列回落中性；"
              "质量塔不含该特征")

        # ---- 3.10 同作者通道（候选⑦）：只收近期作品，不直接判负 ----
        _now2 = datetime.now(timezone.utc).isoformat()
        _old2 = "2020-01-01T00:00:00+09:00"
        _aworks = {
            801: [
                fake_novel(61001, ["奇幻"], 801, create_date=_now2),                 # 近期 → 候选
                fake_novel(61002, ["奇幻"], 801, create_date=_old2),                 # 旧作 → 跳过
                fake_novel(61003, ["奇幻"], 801, create_date=_now2, bookmarked=True),  # 已收藏 → 正
            ],
        }

        class _FakeAuthorClient:
            def author_novels(self, uid, max_pages=2):
                yield from _aworks.get(uid, [])

        # 801 有 2 部收藏 → 进"收藏最多的作者"名单；901/902 也已被收藏过（回溯测试）
        for _i in range(2):
            db.upsert_novel(conn, fake_novel(61100 + _i, ["奇幻"], 801),
                            label=1, label_source="bookmark_public")
        _top = db.top_bookmarked_authors(conn, 10, min_works=2)
        assert any(u == 801 for u, _n, _c in _top), f"收藏作者未进候选名单: {_top}"
        _acfg = deepcopy(cfg)
        _acfg["collect"].update({"author_feed": True, "author_feed_max_authors": 5,
                                 "author_feed_pages": 1, "author_feed_days": 365,
                                 "author_feed_min_works": 2})
        _added = collect_data.author_feed(conn, _FakeAuthorClient(), _acfg, run_id="t-af")
        assert _added >= 1, f"同作者通道没有新增候选: {_added}"
        _alab = {r["novel_id"]: (r["label"], r["label_source"])
                 for r in conn.execute("SELECT novel_id, label, label_source FROM novels "
                                       "WHERE novel_id BETWEEN 61001 AND 61003")}
        assert _alab[61001] == (None, "author_recent"), _alab.get(61001)
        assert _alab[61003] == (1, "bookmark_feed"), _alab.get(61003)
        assert 61002 not in _alab, "超出 author_feed_days 的旧作不该进候选"
        # 候选不直接判负：与推荐流一样，必须"点开读过 + 满老化窗口"
        assert db.age_unlabeled(conn, {"author_recent": 0}) == 0, \
            "未点击的同作者候选不该被老化转负"
        db.record_click(conn, 61001)
        conn.execute("UPDATE impressions SET clicked_at='2024-01-01T00:00:00' "
                     "WHERE novel_id=61001")
        conn.commit()
        assert db.age_unlabeled(conn, {"author_recent": 7}) == 1, "点击过窗后应转负"
        assert conn.execute("SELECT label_source FROM novels WHERE novel_id=61001"
                            ).fetchone()["label_source"] == "author_unbookmarked"
        assert db.sample_weights(
            [{"label": 0, "label_source": "author_unbookmarked", "first_seen": None}],
            _acfg["train"]["negative_weights"])[0] == 0.5
        # 每人配额：池里未处理候选已满的作者整位跳过（连接口都不发）。
        # 101 是合成数据里收藏最多的作者（30 部），必然在候选名单里
        for _i in range(2):
            db.upsert_novel(conn, fake_novel(61200 + _i, ["奇幻"], 101, create_date=_now2),
                            label=None, label_source="author_recent")
        assert db.pending_count_of_author(conn, 101) == 2, "未处理候选计数错误"

        class _CountingClient:
            def __init__(self):
                self.called = []

            def author_novels(self, uid, max_pages=2):
                self.called.append(uid)
                return iter(())

        _cc = _CountingClient()
        _qcfg = deepcopy(_acfg)
        _qcfg["collect"].update({"author_feed_max_authors": 3,
                                 "author_feed_max_pending_per_author": 2})
        collect_data.author_feed(conn, _cc, _qcfg, run_id="t-af2")
        assert 101 not in _cc.called, f"达到配额仍请求了该作者: {_cc.called}"
        assert _cc.called, f"未达配额的作者应正常请求: {_cc.called}"
        # 清理本节造的行：未标注候选会进报告池，影响后面"展示数量"的断言
        conn.execute("DELETE FROM novels WHERE novel_id BETWEEN 61000 AND 61999")
        conn.execute("DELETE FROM impressions WHERE novel_id BETWEEN 61000 AND 61999")
        conn.commit()
        print(f"{PASS_MARK} 同作者通道：近期作品进候选（NULL）/ 旧作跳过 / 已收藏保正；"
              "点击过窗才转负；每人配额防单作者占满池子")

        # ---- 3.11 同好收藏通道（候选⑧）：他人公开收藏进候选，不直接判负 ----
        _peer_works = {
            9101: [
                fake_novel(62001, ["奇幻"], 9101, uname="同好甲"),                 # → 候选
                fake_novel(62002, ["奇幻"], 9101, uname="同好甲", bookmarked=True),  # 已收藏 → 正
            ],
            9102: [
                fake_novel(62003, ["奇幻"], 9102, uname="同好乙"),                 # → 候选
            ],
        }

        class _FakePeerClient:
            def __init__(self):
                self.peers_asked = []
                self.bookmark_asked = []

            def peer_users(self, max_users=20, max_pages=3):
                for uid in (9101, 9102):
                    self.peers_asked.append(uid)
                    yield {"id": uid, "name": f"同好{uid}"}

            def peer_bookmarks(self, uid, max_pages=1):
                self.bookmark_asked.append(uid)
                yield from _peer_works.get(uid, [])

        _pcfg = deepcopy(cfg)
        _pcfg["collect"].update({"peer_feed": True, "peer_feed_max_peers": 5,
                                 "peer_feed_pages": 1,
                                 "peer_feed_max_pending_per_peer": 20})
        _pc = _FakePeerClient()
        _padded = collect_data.peer_feed(conn, _pc, _pcfg, run_id="t-pf")
        assert _padded == 2, f"同好通道新增候选数应为 2（62001/62003）: {_padded}"
        _plab = {r["novel_id"]: (r["label"], r["label_source"])
                 for r in conn.execute("SELECT novel_id, label, label_source FROM novels "
                                       "WHERE novel_id BETWEEN 62001 AND 62003")}
        assert _plab[62001] == (None, "peer_recent"), _plab.get(62001)
        assert _plab[62003] == (None, "peer_recent"), _plab.get(62003)
        assert _plab[62002] == (1, "bookmark_feed"), _plab.get(62002)
        # 同好收藏偏旧（发布距今中位 866 天）：未点击时**绝不能**被老化判负
        assert db.age_unlabeled(conn, {"peer_recent": 0}) == 0, \
            "未点击的同好候选不该被老化转负"
        db.record_click(conn, 62001)
        conn.execute("UPDATE impressions SET clicked_at='2024-01-01T00:00:00' "
                     "WHERE novel_id=62001")
        conn.commit()
        assert db.age_unlabeled(conn, {"peer_recent": 7}) == 1, "点击过窗后应转负"
        assert conn.execute("SELECT label_source FROM novels WHERE novel_id=62001"
                            ).fetchone()["label_source"] == "peer_unbookmarked"
        assert db.sample_weights(
            [{"label": 0, "label_source": "peer_unbookmarked", "first_seen": None}],
            _pcfg["train"]["negative_weights"])[0] == 0.7
        # 每人配额：把 9101 的未处理候选堆到配额上限，应整位跳过（不发接口）
        for _i in range(3):
            db.upsert_novel(conn, fake_novel(62100 + _i, ["奇幻"], 9101),
                            label=None, label_source="peer_recent")
            db.record_peer_pick(conn, 9101, 62100 + _i)
        assert db.pending_count_of_peer(conn, 9101) == 3, \
            f"同好未处理候选计数错误: {db.pending_count_of_peer(conn, 9101)}"
        _pqcfg = deepcopy(_pcfg)
        _pqcfg["collect"]["peer_feed_max_pending_per_peer"] = 2
        _pc2 = _FakePeerClient()
        collect_data.peer_feed(conn, _pc2, _pqcfg, run_id="t-pf2")
        assert 9101 not in _pc2.bookmark_asked, \
            f"达到配额仍请求了该同好: {_pc2.bookmark_asked}"
        assert 9102 in _pc2.bookmark_asked, \
            f"未达配额的同好应正常请求: {_pc2.bookmark_asked}"
        # 关掉开关时整条通道不发请求
        _poff = deepcopy(_pcfg)
        _poff["collect"]["peer_feed"] = False
        _pc3 = _FakePeerClient()
        assert collect_data.peer_feed(conn, _pc3, _poff, run_id="t-pf3") == 0
        assert not _pc3.peers_asked, "peer_feed=false 时不该请求同好列表"
        conn.execute("DELETE FROM novels WHERE novel_id BETWEEN 62000 AND 62999")
        conn.execute("DELETE FROM impressions WHERE novel_id BETWEEN 62000 AND 62999")
        conn.execute("DELETE FROM peer_picks WHERE novel_id BETWEEN 62000 AND 62999")
        conn.commit()
        print(f"{PASS_MARK} 同好收藏通道：他人公开收藏进候选（NULL）/ 已收藏保正；"
              "点击过窗才转负；每人配额防单同好占满池子；开关可整条关闭")

        # ---- 3.12 系列续章通道（候选⑨）：收藏过的系列的未收藏章节进候选 ----
        _series_novels = [
            fake_novel(63001, ["奇幻"], 9301, series=True, bookmarked=True),
            fake_novel(63002, ["奇幻"], 9301, series=True),   # 未收藏 → 候选
            fake_novel(63003, ["奇幻"], 9301, series=True),   # 未收藏 → 候选
        ]

        class _FakeSeriesClient:
            def __init__(self):
                self.asked = []

            def series_novels(self, sid, max_pages=5):
                self.asked.append(sid)
                yield from _series_novels

        # 先入库一个"已收藏"章节，使该系列进入 series_with_bookmarks 名单
        db.upsert_novel(conn, fake_novel(63001, ["奇幻"], 9301, series=True),
                        label=1, label_source="bookmark_public")
        _sid = conn.execute("SELECT series_id FROM novels WHERE novel_id=63001"
                            ).fetchone()["series_id"]
        assert _sid, "系列 id 未写入"
        assert any(s[0] == _sid for s in db.series_with_bookmarks(conn, 50)), \
            "收藏过的系列未进入续章候选名单"
        _scfg = deepcopy(cfg)
        _scfg["collect"].update({"series_feed": True, "series_feed_max_series": 10,
                                 "series_feed_pages": 3,
                                 "series_feed_min_bookmarked": 1,
                                 "series_feed_max_new": 100})
        _sc = _FakeSeriesClient()
        _sadded = collect_data.series_feed(conn, _sc, _scfg, run_id="t-sf")
        assert _sadded == 2, f"系列续章应新增 2 部（63002/63003）: {_sadded}"
        _slab = {r["novel_id"]: (r["label"], r["label_source"])
                 for r in conn.execute("SELECT novel_id, label, label_source FROM novels "
                                       "WHERE novel_id BETWEEN 63001 AND 63003")}
        assert _slab[63002] == (None, "series_recent"), _slab.get(63002)
        assert _slab[63003] == (None, "series_recent"), _slab.get(63003)
        assert _slab[63001] == (1, "bookmark_public"), _slab.get(63001)
        # 同样不直接判负
        assert db.age_unlabeled(conn, {"series_recent": 0}) == 0, \
            "未点击的系列续章不该被老化转负"
        db.record_click(conn, 63002)
        conn.execute("UPDATE impressions SET clicked_at='2024-01-01T00:00:00' "
                     "WHERE novel_id=63002")
        conn.commit()
        assert db.age_unlabeled(conn, {"series_recent": 7}) == 1
        assert conn.execute("SELECT label_source FROM novels WHERE novel_id=63002"
                            ).fetchone()["label_source"] == "series_unbookmarked"
        assert db.sample_weights(
            [{"label": 0, "label_source": "series_unbookmarked", "first_seen": None}],
            _scfg["train"]["negative_weights"])[0] == 0.9
        # 系列已抓全（缓存 chapter_count=2，库内 2 章）且池里无待处理 → 跳过不发接口。
        # 注意不能用「库内最新日期 == 最后收藏日期」推断：还没入库的新章节不在库里，
        # 那样会把真正有新章的系列误跳过（曾导致续章通道产出为 0）
        _s2 = _FakeSeriesClient()
        _scfg2 = deepcopy(_scfg)
        conn.execute("DELETE FROM novels WHERE novel_id = 63003")
        db.save_series_first(conn, _sid, 63001, "第一章", chapter_count=2)
        conn.commit()
        collect_data.series_feed(conn, _s2, _scfg2, run_id="t-sf2")
        assert _sid not in _s2.asked, f"已抓全的系列不该再请求: {_s2.asked}"
        # 反过来：缓存说还有 5 章、库里只有 2 章 → 必须请求（有新章未入库）
        _s3 = _FakeSeriesClient()
        db.save_series_first(conn, _sid, 63001, "第一章", chapter_count=5)
        conn.commit()
        collect_data.series_feed(conn, _s3, _scfg2, run_id="t-sf3")
        assert _sid in _s3.asked, f"未抓全的系列必须请求: {_s3.asked}"
        conn.execute("DELETE FROM novels WHERE novel_id BETWEEN 63000 AND 63999")
        conn.execute("DELETE FROM impressions WHERE novel_id BETWEEN 63000 AND 63999")
        conn.commit()
        print(f"{PASS_MARK} 系列续章通道：未收藏章节进候选（NULL）/ 已收藏保正；"
              "点击过窗才转负；无更新的系列跳过不发接口")

        # 配置模板：键与 DEFAULTS 完全对齐（防漂移），凭据字段留空
        import yaml as _yaml
        _tpl_path = settings.PROJECT_ROOT / "config.example.yaml"
        assert _tpl_path.exists(), "config.example.yaml 缺失"
        _tpl = _yaml.safe_load(_tpl_path.read_text(encoding="utf-8"))

        def _keys(d, prefix=""):
            out = set()
            for k, v in (d or {}).items():
                out.add(prefix + k)
                if isinstance(v, dict):
                    out |= _keys(v, prefix + k + ".")
            return out

        _missing = sorted(_keys(settings.DEFAULTS) - _keys(_tpl))
        _extra = sorted(_keys(_tpl) - _keys(settings.DEFAULTS))
        assert not _missing and not _extra, \
            f"配置模板与 DEFAULTS 不一致：缺少 {_missing}，多出 {_extra}"
        assert not _tpl.get("refresh_token") and not _tpl.get("proxy") \
            and not (_tpl.get("web") or {}).get("phpsessid"), "模板里的凭据字段必须留空"
        print(f"{PASS_MARK} 配置模板：{len(_keys(_tpl))} 项与 DEFAULTS 完全对齐，凭据留空")

        # ---- 3. 推荐打分 + 标签屏蔽 ----
        import recommend
        assert recommend.load_auto_boost() == {}, "测试隔离失败：读到了真实项目的自动权重"
        feed = [
            fake_novel(30001, ["奇幻", "战斗", "冒险"], 101),              # 高分
            fake_novel(30002, ["校园", "日常", "恋爱"], 201),              # 低分
            fake_novel(30003, ["奇幻", "魔法", "R-18"], 101),              # 应被屏蔽
            fake_novel(30004, ["奇幻", "异世界"], 102, bookmarked=True),   # 已收藏，不展示
            fake_novel(30005, ["校园", "青春"], 202),                      # 低分
        ]
        stats = recommend.main(cfg, db_path=db_path, model_path=model_path,
                               feed=feed, open_browser=False)
        assert stats["new"] == 5, f"新评分数量错误: {stats}"
        assert stats["blocked"] == 1, f"屏蔽数量错误: {stats}"
        assert stats["shown"] == 3, f"展示数量错误(应排除1屏蔽+1已收藏): {stats}"

        report = (tmp / "report.html").read_text(encoding="utf-8")
        main_part = report.split("<details>")[0]  # 正文（折叠的屏蔽明细之前）
        assert "测试小说30001" in main_part and "测试小说30002" in main_part
        assert "测试小说30003" not in main_part, "被屏蔽作品出现在了报告正文"
        assert "测试小说30004" not in report, "已收藏作品出现在了报告正文"
        assert "屏蔽 1 部" in report, "报告统计行缺少屏蔽数"
        assert "测试小说30003" in report, "屏蔽明细折叠区应列出被屏蔽作品供核对"
        assert "命中标签：R-18" in report, "屏蔽明细未列出命中标签"
        assert "稍后再看" in main_part and "sendLater" in report, \
            "报告缺少「稍后再看」按钮或其处理函数"
        import re
        assert 'onclick="return openRead(this)"' in main_part and "reportRead" in report, "作品链接缺少点击上报/新窗口打开（openRead）"
        assert re.search(r"function applyTagBlock\(\).*?closeTagModal\(\)", report, re.S),             "屏蔽选中后应关闭屏蔽标签弹窗"
        print(f"{PASS_MARK} 打分+屏蔽+报告：新 {stats['new']} / 屏蔽 {stats['blocked']} / 展示 {stats['shown']}")

        # 手机版报告：与电脑版同一份数据的触屏布局（server.py /m 路由与启动二维码指向它）
        mreport = (tmp / "report.mobile.html").read_text(encoding="utf-8")
        assert 'name="viewport"' in mreport, "手机版报告缺少 viewport meta"
        assert "手机版" in mreport and "sendFb" in mreport and "sendLater" in mreport, \
            "手机版报告缺少打分按钮或共享脚本"
        assert 'id="desklink"' in mreport and 'id="moblink"' not in mreport, \
            "手机版页脚应链去电脑版，而不是再链自己"
        mmain = mreport.split("<details>")[0]  # 正文（折叠的屏蔽明细之前）
        assert "测试小说30001" in mmain and "测试小说30003" not in mmain, \
            "手机版报告正文与电脑版数据不一致"
        assert "测试小说30003" in mreport, "手机版屏蔽明细折叠区缺失"
        # 点作品标题优先唤起 Pixiv App：scheme + Android intent 兜底 + 网页版回落地址
        assert "window.__MOBILE__ = true" in mreport and "window.__OPEN_APP__ = true" in mreport, \
            "手机版未开启 App 唤起开关"
        assert "pixiv://novels/" in mreport and "intent://novels/" in mreport, \
            "手机版缺少 Pixiv App 深链（iOS scheme / Android intent）"
        assert "jp.pxv.android" in mreport, "Android intent 包名缺失或写错"
        assert 'data-web="https://www.pixiv.net/novel/show.php?id=' in mreport, \
            "作品链接缺少网页版回落地址 data-web"
        assert 'data-web=' not in report, "电脑版不该带 App 深链相关属性"
        print(f"{PASS_MARK} 手机版报告：viewport/触屏打分按钮齐备，数据与电脑版一致")

        # ---- 系列第一章：报告里系列作品指向该系列第一章 ----
        rec_s = db.parse_novel(fake_novel(55516, ["奇幻"], 101, series=True))
        assert rec_s["series_id"] == 9 and rec_s["is_series"] == 1, \
            f"系列 id 未解析: {rec_s['series_id']}"

        class _FakeSeriesClient:
            """只实现系列解析用到的两个接口，并记录调用次数。"""

            def __init__(self):
                self.calls = []

            def novel_series_id(self, nid):
                self.calls.append(("detail", nid))
                return 777

            def series_first(self, sid):
                self.calls.append(("series", sid))
                return {"first_novel_id": 55501, "first_title": "第1章 开端",
                        "chapter_count": 16}

        s_items = [
            {"novel_id": 55516, "is_series": True, "series_title": "某系列", "series_id": None},
            # 同系列的兄弟行：按标题命中已解析的 series_id，不该再调接口
            {"novel_id": 55502, "is_series": True, "series_title": "某系列", "series_id": None},
            {"novel_id": 55503, "is_series": False, "series_title": "", "series_id": None},
        ]
        sc = _FakeSeriesClient()
        hits = recommend.enrich_series(conn, sc, s_items, max_lookups=10)
        assert hits == 2, f"系列命中数错误: {hits}"
        assert sc.calls == [("detail", 55516), ("series", 777)], \
            f"系列解析应只调 2 次接口（老行查 id + 查第一章），实际: {sc.calls}"
        assert s_items[0]["first_url"].endswith("id=55501"), s_items[0].get("first_url")
        assert s_items[0]["chapter_count"] == 16 and s_items[0]["is_first_chapter"] is False
        assert s_items[1]["first_novel_id"] == 55501, "同系列兄弟行未复用缓存"
        assert "first_url" not in s_items[2], "非系列作品不该被改写"
        assert db.get_series_first(conn, 777)["first_novel_id"] == 55501, "第一章缓存未落库"

        # 第二次：全部命中缓存，一次接口都不该调
        class _NoCallClient:
            def novel_series_id(self, nid):
                raise AssertionError("缓存命中时不该再查 novel_detail")

            def series_first(self, sid):
                raise AssertionError("缓存命中时不该再查 novel_series")

        assert recommend.enrich_series(conn, _NoCallClient(), s_items, max_lookups=10) == 2, \
            "第二次解析应全部走缓存"
        # 预算为 0 时不解析（不花接口）
        assert recommend.enrich_series(
            conn, _NoCallClient(), [{"novel_id": 55520, "is_series": True,
                                     "series_title": "全新系列", "series_id": None}],
            max_lookups=0) == 0
        # client=None（离线出报告）：不调接口，但缓存命中照样补第一章
        _s_none = [{"novel_id": 55516, "is_series": True, "series_title": "某系列",
                    "series_id": 777}]
        assert recommend.enrich_series(conn, None, _s_none, max_lookups=10) == 1, \
            "无 client 时应该仍能用 series_first 缓存"
        assert _s_none[0]["first_novel_id"] == 55501, "离线时缓存未生效"

        # 系列续章（series_recent）：捞的就是"你还没读的新章节"，不能被改指向第一章
        _cont = [{"novel_id": 55530, "is_series": True, "series_title": "某系列",
                  "series_id": 777, "label_source": "series_recent"}]
        assert recommend.enrich_series(conn, None, _cont, max_lookups=10) == 0, \
            "续章不该算作『已改为指向第一章』"
        assert "first_novel_id" not in _cont[0] and "first_url" not in _cont[0], \
            "续章不应改指向第一章"
        assert _cont[0]["chapter_count"] == 16, "续章应补上总章数"
        _rc = dict(rec_s)
        _rc["label_source"] = "series_recent"
        _it_cont = recommend.to_item(_rc, 0.7, [])
        _it_cont.update({"rank": 3, "tier": "可看", "boost_tags": [], "boosted": False,
                         "chapter_count": 16})
        _h = recommend.render_report(cfg, [_it_cont], [], 1, 0.7)
        _meta = _h.split('class="meta"')[1].split("</div>")[0]
        assert "系列《某系列》" in _meta and "共&nbsp;16&nbsp;章" in _meta, \
            f"续章应显示系列名 + 总章数: {_meta[:90]}"
        assert "1/16" not in _meta, "续章不该显示「1/16」（它指向的就是自己那一章）"

        # 报告渲染：标题/链接换成第一章，标注共几章，点击上报仍记推荐的那一章
        it_s = recommend.to_item(rec_s, 0.9, [])
        it_s.update({"rank": 1, "tier": "强推", "beat_pct": 90, "boost_tags": [],
                     "boosted": False, "explore": False, "series_id": 777,
                     "first_novel_id": 55501, "first_title": "第1章 开端",
                     "chapter_count": 16, "first_url": recommend.novel_url(55501),
                     "is_first_chapter": False})
        html_s = recommend.render_report(cfg, [it_s], [], 1, 0.7)
        assert "第1章 开端" in html_s, "报告未显示系列第一章标题"
        assert "id=55501" in html_s and 'data-open-id="55501"' in html_s, \
            "报告链接未指向系列第一章"
        assert 'data-id="55516"' in html_s, "点击上报应仍记模型推荐的那一章"
        # 系列名与章节数都要在（章节数用 &nbsp; 连成整体，避免手机上「章」单独掉行）
        _flat_s = html_s.replace("&nbsp;", " ")
        assert "系列《某系列》" in _flat_s, "系列名未展示"
        assert "1/16" in _flat_s and "共 16 章" in _flat_s, "系列章节数未展示"
        # 没解析到第一章的系列：只有系列名，不能退化成一句光秃秃的「系列」
        it_n = recommend.to_item(rec_s, 0.5, [])
        it_n.update({"rank": 2, "tier": "可看", "boost_tags": [], "boosted": False})
        html_n = recommend.render_report(cfg, [it_n], [], 1, 0.7)
        _meta_n = html_n.split('class="meta"')[1].split("</div>")[0]
        assert "系列《某系列》" in _meta_n and "章" not in _meta_n, \
            f"未解析第一章的系列应只显示系列名: {_meta_n[:80]}"
        print(f"{PASS_MARK} 系列第一章：老行按标题/接口解析 series_id，缓存命中零请求，"
              "报告链接指向第一章且同时显示系列名")

        # 同一系列只留分数最高的一章：报告把系列作品统一指向「第 1 章」，同系列的
        # 多个章节会显示成完全一样的标题，看起来像重复卡片
        _ds = recommend.dedupe_series([
            {"novel_id": 1, "series_id": 9, "series_title": "甲", "score": 0.9},
            {"novel_id": 2, "series_id": 9, "series_title": "甲", "score": 0.5},
            {"novel_id": 3, "series_id": None, "series_title": "乙", "score": 0.4},
            {"novel_id": 4, "series_id": None, "series_title": "乙", "score": 0.3},
            {"novel_id": 5, "series_id": None, "series_title": None, "score": 0.2},
            {"novel_id": 6, "series_id": None, "series_title": None, "score": 0.1},
        ])
        assert [i["novel_id"] for i in _ds] == [1, 3, 5, 6], \
            f"系列去重错误: {[i['novel_id'] for i in _ds]}"
        assert _ds[0]["score"] == 0.9, "去重应保留分数最高的那一章"
        # 有 series_id 的新行 + 只有系列标题的老行，必须归到同一系列（否则重复照样在）
        _ds2 = recommend.dedupe_series([
            {"novel_id": 10, "series_id": 77, "series_title": "丙",
             "author": "甲", "score": 0.8},
            {"novel_id": 11, "series_id": None, "series_title": "丙",
             "author": "甲", "score": 0.6},
        ])
        assert [i["novel_id"] for i in _ds2] == [10], \
            f"有 id 的新行与只有标题的老行未合并: {[i['novel_id'] for i in _ds2]}"
        # 不同作者的同名系列不能错并成一个
        _ds3 = recommend.dedupe_series([
            {"novel_id": 20, "series_id": None, "series_title": "短編集",
             "author": "甲", "score": 0.8},
            {"novel_id": 21, "series_id": None, "series_title": "短編集",
             "author": "乙", "score": 0.7},
        ])
        assert len(_ds3) == 2, "不同作者的同名系列被错并了"
        print(f"{PASS_MARK} 系列去重：同 series_id / 同系列标题只留最高分的一章，"
              "无系列作品互不影响")

        # 屏蔽记录已入库（含命中标签）
        row = conn.execute(
            "SELECT blocked, blocked_by FROM scores WHERE novel_id=30003").fetchone()
        assert row["blocked"] == 1 and json.loads(row["blocked_by"]) == ["R-18"], \
            f"屏蔽记录入库错误: {dict(row)}"

        # blocked_as_negatives=False 时，屏蔽作品不参与训练（标签级过滤）
        rows = db.load_labeled(conn, exclude_blocked=True, blocked_tags=["R-18"])
        assert 30003 not in {r["novel_id"] for r in rows}, "屏蔽作品混入了训练集"
        print(f"{PASS_MARK} 屏蔽作品已记录且默认不参与训练")

        # 老化窗口内的新作：已曝光（打分+展示）但未标注（不参与训练）
        feed_recent = [fake_novel(34001, ["奇幻", "战斗"], 101, create_date=now_iso)]
        st_recent = recommend.main(cfg, db_path=db_path, model_path=model_path,
                                   feed=feed_recent, open_browser=False)
        assert st_recent["shown"] >= 1, f"窗口内新作应正常展示: {st_recent}"
        # 未点击的旧候选会持续补进报告，故 shown 总数不固定；要断言的是本批新作确实在报告里
        recent_main = (tmp / "report.html").read_text(encoding="utf-8").split("<details>")[0]
        assert "测试小说34001" in recent_main, "本次新抓的窗口内新作没进报告正文"
        row = conn.execute(
            "SELECT label, label_source FROM novels WHERE novel_id=34001").fetchone()
        assert row["label"] is None and row["label_source"] == "recommended_recent", \
            f"窗口内新作应为未标注: {dict(row)}"
        assert conn.execute("SELECT 1 FROM scores WHERE novel_id=34001").fetchone()
        print(f"{PASS_MARK} 已曝光≠已标注：新作打分展示但 label=NULL，不污染训练集")

        # ---- 3.45 显式反馈（👍/😐/👎）、曝光转弱负样本、反馈服务器 ----
        r1 = db.record_feedback(conn, 30002, "like")     # 0 → 1
        r2 = db.record_feedback(conn, 30001, "dislike")  # 0 → -1
        r3 = db.record_feedback(conn, 30004, "dislike")  # 已收藏的不降级
        assert r1["label"] == 1 and r2["label"] == -1 and r3["label"] == 1, \
            f"反馈标签错误: {r1} {r2} {r3}"
        r4 = db.record_feedback(conn, 41003, "mid")      # 中评 → 弱正样本
        assert r4["label"] == 1, f"中评标签错误: {r4}"
        row_mid = conn.execute(
            "SELECT label_source FROM novels WHERE novel_id=41003").fetchone()
        assert row_mid["label_source"] == "explicit_mid", f"中评来源错误: {dict(row_mid)}"
        w_fb = db.sample_weights(
            [{"label": -1, "label_source": "explicit_dislike"},
             {"label": 1, "label_source": "explicit_like"}],
            cfg["train"]["negative_weights"])
        assert w_fb == [1.5, 1.0], f"👎 权重错误: {w_fb}"
        rows_fb = db.load_labeled(conn, exclude_blocked=True, blocked_tags=["R-18"])
        fb_map = {r["novel_id"]: r["label"] for r in rows_fb}
        assert fb_map.get(30001) == -1 and fb_map.get(30002) == 1, \
            f"load_labeled 未包含 -1 或反馈丢失: {fb_map.get(30001)} {fb_map.get(30002)}"
        print(f"{PASS_MARK} 显式反馈：👍→正样本 😐→弱正样本 👎→强负样本(1.5)，收藏不被降级")

        # 四档严重度：🚫(-1, 0.8) < 👎(-1, 1.5) < 👍(1)；👍 只升不降
        db.record_feedback(conn, 46002, "not_interested")
        src = conn.execute("SELECT label_source FROM novels WHERE novel_id=46002")             .fetchone()["label_source"]
        assert src == "not_interested", f"不感兴趣来源错误: {src}"
        db.record_feedback(conn, 46002, "dislike")
        src = conn.execute("SELECT label_source FROM novels WHERE novel_id=46002")             .fetchone()["label_source"]
        assert src == "explicit_dislike", f"不喜欢应覆盖不感兴趣: {src}"
        db.record_feedback(conn, 46002, "not_interested")
        src = conn.execute("SELECT label_source FROM novels WHERE novel_id=46002")             .fetchone()["label_source"]
        assert src == "explicit_dislike", f"不感兴趣不应降低严重度: {src}"
        db.record_feedback(conn, 46002, "mid")
        lab = conn.execute("SELECT label FROM novels WHERE novel_id=46002").fetchone()["label"]
        assert lab == -1, f"中评不应改动已不喜欢的作品: {lab}"
        r_like = db.record_feedback(conn, 46002, "like")
        assert r_like["label"] == 1, f"👍 应覆盖一切: {r_like}"
        print(f"{PASS_MARK} 四档严重度：🚫可被👎覆盖、负向不被中评削弱、👍 覆盖一切")

        # 中等评价不计入收藏率统计（tune_boost / 口味画像）
        import tune_boost
        wq, _ = tune_boost.compute_weights(
            [{"label": 1, "label_source": "bookmark_public", "tags": json.dumps(["共同"]),
              "create_date": "2025-06-01T00:00:00+09:00"},
             {"label": 1, "label_source": "bookmark_public", "tags": json.dumps(["共同"]),
              "create_date": "2025-06-01T00:00:00+09:00"},
             {"label": 1, "label_source": "bookmark_public", "tags": json.dumps(["共同"]),
              "create_date": "2025-06-01T00:00:00+09:00"},
             {"label": 1, "label_source": "bookmark_public", "tags": json.dumps(["共同"]),
              "create_date": "2025-06-01T00:00:00+09:00"},
             {"label": 0, "label_source": "new_unbookmarked", "tags": json.dumps(["别的"]),
              "create_date": "2025-06-01T00:00:00+09:00"},
             {"label": 1, "label_source": "explicit_mid", "tags": json.dumps(["中评独有"]),
              "create_date": "2025-06-01T00:00:00+09:00"}],
            {"min_total": 1, "smoothing": 1.0, "recent_weight": 0.5,
             "recent_days": 90, "min_factor": 1.0, "max_factor": 3.0})
        assert "中评独有" not in wq and "共同" in wq, f"中评泄漏进收藏率统计: {wq}"
        print(f"{PASS_MARK} 中等评价不进收藏率统计（训练计入、统计排除）")

        # odds 语义：倍率 = 收藏率 odds / 全库 odds，与 apply_boost 的 odds 乘法同量纲。
        # 全收藏标签能顶到 max_factor——旧 risk-ratio 会被 1/r0 压死在高收藏率库下
        _d = "2025-06-01T00:00:00+09:00"
        w_odds, _ = tune_boost.compute_weights(
            [{"label": 1, "label_source": "bookmark_public",
              "tags": json.dumps(["满命中"]), "create_date": _d}] * 10
            + [{"label": 0, "label_source": "new_unbookmarked",
                "tags": json.dumps([]), "create_date": _d}] * 10
            + [{"label": 1, "label_source": "bookmark_public",
                "tags": json.dumps(["七成"]), "create_date": _d}] * 8
            + [{"label": 0, "label_source": "new_unbookmarked",
                "tags": json.dumps(["七成"]), "create_date": _d}] * 2,
            {"min_total": 5, "smoothing": 5.0, "recent_weight": 0.5,
             "recent_days": 90, "min_factor": 1.0, "max_factor": 3.0})
        # 全库 18 正 / 12 负（r0=0.6）；"七成" p=8,q=2 → rate=11/15，odds 比 = 2.75/1.5 = 1.83
        assert w_odds["满命中"] == 3.0, f"全收藏标签应顶到上限（旧实现最多 ≈1.25）: {w_odds}"
        assert abs(w_odds["七成"] - 1.83) < 1e-9, f"odds 倍率计算错误: {w_odds['七成']}"
        # 全正库（无负样本）odds 无定义：不生成权重而不是除零崩溃
        assert tune_boost.compute_weights(
            [{"label": 1, "label_source": "bookmark_public", "tags": json.dumps(["甲"]),
              "create_date": _d}],
            {"min_total": 1, "smoothing": 1.0, "recent_weight": 0.5,
             "recent_days": 90, "min_factor": 1.0, "max_factor": 3.0}) == ({}, [])
        print(f"{PASS_MARK} 自动调权 odds 语义：全收藏标签顶到上限、odds 比精确、全正库安全跳过")

        meta2 = train.main(cfg, db_path=db_path, model_path=model_path)
        assert meta2["temporal_auc"] is not None and meta2["n_dislike"] >= 1, \
            f"含 👎 的训练失败: {meta2}"
        print(f"{PASS_MARK} 含 👎 标签的训练通过（时间切分 AUC={meta2['temporal_auc']:.3f}）")

        db.record_impressions(conn, [34001])
        conn.execute("UPDATE impressions SET first_seen='2024-01-01T00:00:00' "
                     "WHERE novel_id=34001")
        conn.execute("INSERT INTO novels(novel_id, title, tags, label, label_source, "
                     "first_seen) VALUES(36001, '', '[]', NULL, 'impression', '2024-01-01')")
        conn.execute("INSERT INTO impressions(novel_id, first_seen, last_seen, times) "
                     "VALUES(36001, '2024-01-01T00:00:00', '2024-01-01T00:00:00', 1)")
        conn.commit()
        converted = db.age_impressions(conn, 3)
        row_conv = conn.execute(
            "SELECT label, label_source FROM novels WHERE novel_id=34001").fetchone()
        row_skel = conn.execute(
            "SELECT label FROM novels WHERE novel_id=36001").fetchone()
        assert converted >= 1 and row_conv["label"] == 0 \
            and row_conv["label_source"] == "title_skipped", \
            f"曝光转负失败: {converted}, {dict(row_conv)}"
        assert row_skel["label"] is None, "空特征骨架行不应被转换"
        print(f"{PASS_MARK} 标题跳过：曝光过窗→弱负样本（空元数据行不转换）")

        # 报告点击 = 更强的已读信号：点开链接读过的转 clicked_unbookmarked
        # （替代不可用的网页版阅读历史通道），只曝光未点击的仍是 title_skipped
        db.upsert_novel(conn, fake_novel(36002, ["奇幻"], 101), label=None,
                        label_source="recommended_recent")
        db.record_click(conn, 36002)
        conn.execute("UPDATE impressions SET first_seen='2024-01-01T00:00:00' "
                     "WHERE novel_id=36002")
        conn.commit()
        assert conn.execute("SELECT clicked FROM impressions WHERE novel_id=36002") \
            .fetchone()["clicked"] == 1, "点击未写入 impressions.clicked"
        db.age_impressions(conn, 3)
        row_click = conn.execute(
            "SELECT label, label_source FROM novels WHERE novel_id=36002").fetchone()
        assert row_click["label"] == 0 \
            and row_click["label_source"] == "clicked_unbookmarked", \
            f"点开读过的应转 clicked_unbookmarked: {dict(row_click)}"
        row_only = conn.execute(
            "SELECT label_source FROM novels WHERE novel_id=34001").fetchone()
        assert row_only["label_source"] == "title_skipped", \
            f"只曝光未点击的应保持 title_skipped: {dict(row_only)}"
        w_click = db.sample_weights(
            [{"label": 0, "label_source": "clicked_unbookmarked"}],
            cfg["train"]["negative_weights"])
        assert w_click == [0.7], f"clicked_unbookmarked 权重应为 0.7: {w_click}"
        print(f"{PASS_MARK} 报告点击：点开链接读过→clicked_unbookmarked（权重 0.7，"
              "强于仅曝光的 title_skipped），不依赖 Premium 阅读历史")

        # ---- 批量登记与防御（独立小库，避免给后面的推荐候选池塞入意外作品）----
        conn_b = db.connect(tmp / "batch.db")
        try:
            db.record_score(conn_b, 1, 0.4, None)
            row_ns = conn_b.execute(
                "SELECT score, blocked, blocked_by FROM scores WHERE novel_id=1").fetchone()
            assert row_ns and row_ns["blocked"] == 0 and row_ns["blocked_by"] == "[]", \
                f"blocked_by=None 应按未屏蔽入库而不是崩溃: {dict(row_ns) if row_ns else None}"
            db.upsert_novel(conn_b, fake_novel(11, ["奇幻"], 101), label=None,
                            label_source="recommended_recent")
            db.upsert_novel(conn_b, fake_novel(12, ["校园"], 102), label=None,
                            label_source="recommended_recent")
            n_new = db.record_impressions(conn_b, [11, "11", 12, "非法id"])
            assert n_new == 2, f"批量曝光新记录数应为 2（重复 id 去重、非法值跳过）: {n_new}"
            assert db.record_impressions(conn_b, [11, 12]) == 0, "重复上报不应计为新记录"
            times_b = {r["novel_id"]: r["times"] for r in conn_b.execute(
                "SELECT novel_id, times FROM impressions WHERE novel_id IN (11, 12)")}
            assert times_b == {11: 2, 12: 2}, f"重复曝光 times 应累加: {times_b}"
            assert db.record_shown(conn_b, [11, 12, "x"]) == 2, "展示登记应跳过非法 id"
            tags_b = db.tags_of(conn_b, [11, 12, 99999999])
            assert tags_b == {"奇幻", "校园"}, f"标签并集错误: {tags_b}"
        finally:
            conn_b.close()
        print(f"{PASS_MARK} 批量曝光/展示/标签并集一次落库"
              "（重复 id 去重、非法值跳过、blocked_by=None 防御）")

        import http.client
        import server as srv
        import threading
        import urllib.error
        import urllib.parse
        import urllib.request
        httpd = srv.make_server(port=0, db_path=db_path, report_path=tmp / "report.html",
                                app_dir=tmp / "app")
        port = httpd.server_address[1]
        password = srv._load_password()
        base = f"http://127.0.0.1:{port}"
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        try:
            def _post(path, obj, cookie=""):
                req = urllib.request.Request(
                    f"{base}{path}", data=json.dumps(obj).encode(),
                    headers={"Content-Type": "application/json"})
                if cookie:
                    req.add_header("Cookie", cookie)
                return urllib.request.urlopen(req).read()

            def _injected(html_text, name):
                """取页面里注入的 window.<name> 的值（同一段脚本里可能注入了多个变量）。"""
                chunk = html_text.split(f"window.{name}=", 1)[1]
                return json.loads(chunk.split("</script>", 1)[0].split(";window.", 1)[0])

            # 未登录：接口 403；报告页直接给登录表单（网址固定，不再带 token）
            try:
                _post("/api/feedback", {"novel_id": 30005, "verdict": "dislike"})
                assert False, "未登录接口应被拒绝"
            except urllib.error.HTTPError as e:
                assert e.code == 403, f"未登录应 403: {e.code}"
            login_html = urllib.request.urlopen(f"{base}/").read().decode("utf-8")
            assert 'action="/api/login"' in login_html and "登录" in login_html, \
                "未登录访问报告页应返回登录表单"

            # 密码错误：403 并回显错误（不泄露任何 token）
            try:
                _post("/api/login", {"password": "wrong", "next": "/"})
                assert False, "错误密码应被拒绝"
            except urllib.error.HTTPError as e:
                assert e.code == 403 and "密码错误" in e.read().decode("utf-8"), \
                    "错误密码应返回登录页并提示"

            # 插件式直连：请求体带 password 即可调用接口
            _post("/api/feedback", {"novel_id": 30005, "verdict": "dislike",
                                    "password": password})
            assert conn.execute("SELECT label FROM novels WHERE novel_id=30005") \
                .fetchone()["label"] == -1, "密码鉴权反馈未入库"
            _post("/api/impression", {"ids": [35001], "password": password})
            assert conn.execute("SELECT 1 FROM impressions WHERE novel_id=35001").fetchone(), \
                "插件曝光未入库"
            # 报告页点开链接 → 已读信号（clicked=1，老化后转 clicked_unbookmarked）
            _post("/api/click", {"novel_id": 35002, "password": password})
            row_clk = conn.execute(
                "SELECT clicked FROM impressions WHERE novel_id=35002").fetchone()
            assert row_clk and row_clk["clicked"] == 1, "报告点击未入库"

            # 浏览器登录：表单 POST 密码 → 303 跳转 + 下发 HttpOnly 会话 Cookie
            c = http.client.HTTPConnection("127.0.0.1", port)
            c.request("POST", "/api/login",
                      body=urllib.parse.urlencode({"password": password, "next": "/m"}),
                      headers={"Content-Type": "application/x-www-form-urlencoded"})
            lr = c.getresponse()
            set_cookie = lr.getheader("Set-Cookie") or ""
            lr.read()
            c.close()
            assert lr.status == 303 and lr.getheader("Location") == "/m", \
                f"登录应 303 跳转: {lr.status} {lr.getheader('Location')}"
            assert "pnr_session=" in set_cookie and "HttpOnly" in set_cookie, \
                f"登录未下发 HttpOnly 会话 Cookie: {set_cookie!r}"
            cookie = "pnr_session=" + set_cookie.split("pnr_session=", 1)[1].split(";", 1)[0]

            # 会话 Cookie 可读报告页（电脑版 + 手机版），且页面不再依赖注入的 token
            html_srv = urllib.request.urlopen(urllib.request.Request(
                f"{base}/", headers={"Cookie": cookie})).read().decode("utf-8")
            assert "sendFb" in html_srv and "测试小说" in html_srv, "服务器返回的报告异常"
            assert "window.FB_TOKEN" not in html_srv, "报告不应再注入 token"
            assert 'id="moblink" href="/m"' in html_srv, "电脑版缺少手机版固定链接"
            html_m = urllib.request.urlopen(urllib.request.Request(
                f"{base}/m", headers={"Cookie": cookie})).read().decode("utf-8")
            assert 'name="viewport"' in html_m and "测试小说" in html_m, "/m 未返回手机版报告"
            assert 'id="desklink" href="/"' in html_m, "/m 页面缺少电脑版固定链接"
            # 带 Cookie 的会话可调用接口（页面打分走这条路，无需密码）
            _post("/api/feedback", {"novel_id": 30005, "verdict": "like"}, cookie=cookie)
            assert conn.execute("SELECT label FROM novels WHERE novel_id=30005") \
                .fetchone()["label"] == 1, "会话 Cookie 反馈未入库"

            # 批量打分：🚫 不感兴趣应用于多部作品
            _post("/api/feedback_batch",
                  {"ids": [34001, 46001], "verdict": "not_interested",
                   "password": password})
            labs = {r["novel_id"]: (r["label"], r["label_source"]) for r in conn.execute(
                "SELECT novel_id, label, label_source FROM novels WHERE novel_id IN (34001, 46001)")}
            assert labs[34001] == (-1, "not_interested") and labs[46001] == (-1, "not_interested"),                 f"批量不感兴趣未生效: {labs}"

            # 撤销：打分前快照 label/label_source，撤销后原样写回。
            # 严重度只升不降（👎 之后没有任何档位能降回），所以撤销必须走快照，
            # 不能"反向再打一档"。
            r_undo = json.loads(_post("/api/feedback",
                                      {"novel_id": 34001, "verdict": "like"},
                                      cookie=cookie))
            assert r_undo.get("undo"), f"打分未返回撤销 token: {r_undo}"
            row_now = conn.execute(
                "SELECT label FROM novels WHERE novel_id=34001").fetchone()
            assert row_now["label"] == 1, "👍 未生效"
            _post("/api/undo", {"token": r_undo["undo"]}, cookie=cookie)
            row_back = conn.execute(
                "SELECT label, label_source FROM novels WHERE novel_id=34001").fetchone()
            assert (row_back["label"], row_back["label_source"]) == (-1, "not_interested"), \
                f"撤销未还原到打分前的状态: {dict(row_back)}"
            # token 一次性：重复使用应 410（不能靠重放撤销把状态改来改去）
            try:
                _post("/api/undo", {"token": r_undo["undo"]}, cookie=cookie)
                assert False, "撤销 token 应一次性"
            except urllib.error.HTTPError as e:
                assert e.code == 410, f"过期/已用的撤销应 410: {e.code}"
            print(f"{PASS_MARK} 撤销：打分前快照 → 原样还原，token 一次性")

            # 刷新不丢标记：报告 HTML 是静态文件，刷新只是重读那份文件，
            # "已标记"必须由服务端按库里的当前状态注入（window.MARKS），
            # 否则 F5 一下所有已打分作品全部复活，再点一次就是重复打分
            # （严重度只升不降，等于往训练集里塞脏样本）。
            html_marks = urllib.request.urlopen(urllib.request.Request(
                f"{base}/", headers={"Cookie": cookie})).read().decode("utf-8")
            assert "window.MARKS=" in html_marks, "报告页未注入已标记状态（window.MARKS）"
            marks_srv = _injected(html_marks, "MARKS")
            assert marks_srv.get("30005") == "like", \
                f"👍 未出现在注入的标记里: {marks_srv.get('30005')}"
            assert marks_srv.get("34001") == "not_interested", \
                f"撤销后应还原成不感兴趣: {marks_srv.get('34001')}"
            assert marks_srv.get("46001") == "not_interested", \
                f"批量打分的作品也应在注入列表里: {marks_srv.get('46001')}"
            # 非用户点的标签不该显示成"已标记"：老化转负（title_skipped）不是点了按钮
            assert "36001" not in marks_srv, \
                f"title_skipped 不该出现在已标记状态里: {marks_srv.get('36001')}"
            assert set(marks_srv.values()) <= {"like", "mid", "dislike",
                                               "not_interested"}, \
                f"注入了非法档位: {set(marks_srv.values())}"
            # 手机版同一份数据，同样要注入（/m 上刷新一样会丢）
            html_marks_m = urllib.request.urlopen(urllib.request.Request(
                f"{base}/m", headers={"Cookie": cookie})).read().decode("utf-8")
            assert "window.MARKS=" in html_marks_m and '"30005":"like"' in html_marks_m, \
                "手机版报告页未注入已标记状态"
            print(f"{PASS_MARK} 刷新不丢标记：服务端按库里当前状态注入 window.MARKS"
                  "（只含四档显式打分，不含老化转负）")
            # 🔖 稍后再看：转发到 pixiv marker（离线桩），不往库里写任何行/标签
            orig_marker = srv._marker_novel
            marker_calls = []

            def _marker_boom(nid):
                raise SystemExit("[终止] config.yaml 尚未填写 refresh_token")

            srv._marker_novel = lambda nid: marker_calls.append(nid) or {}
            try:
                _post("/api/read_later", {"novel_id": 30007, "password": password})
                assert marker_calls == [30007], \
                    f"read_later 未调用 pixiv marker: {marker_calls}"
                assert conn.execute(
                    "SELECT COUNT(*) c FROM novels WHERE novel_id=30007"
                ).fetchone()["c"] == 0, "marker 不应在 novels 表新增行（不改变训练标签）"
                # 标记成功的作品要在本地记一笔：pixiv 上标好了，但报告页刷新时
                # 拿不到这个事实，🔖 会变回未按下（下次 GET 注入 window.LATER 恢复）
                assert db.marker_ids(conn) == [30007], \
                    f"read_later 未记入 markers 表: {db.marker_ids(conn)}"
                html_later = urllib.request.urlopen(urllib.request.Request(
                    f"{base}/", headers={"Cookie": cookie})).read().decode("utf-8")
                later_srv = _injected(html_later, "LATER")
                assert 30007 in later_srv, f"报告页未注入已标记的 🔖: {later_srv}"
                # 失败的一次不能记（否则刷新后 🔖 假装标好了）
                srv._marker_novel = _marker_boom
                try:
                    _post("/api/read_later", {"novel_id": 30008, "password": password})
                    assert False, "pixiv 未登录（SystemExit）应返回 500"
                except urllib.error.HTTPError as e:
                    assert e.code == 500, f"marker 失败应 500: {e.code}"
                assert 30008 not in db.marker_ids(conn), "失败的 marker 不该记入本地"
            finally:
                srv._marker_novel = orig_marker

            # 内部异常（如数据库被占用）→ 500 JSON 而不是断开连接，
            # 页面才能显示真实原因而不是误报"需要通过本地服务器打开"
            def _db_boom(*a, **k):
                raise RuntimeError("database is locked (smoke)")

            orig_rf = srv.db.record_feedback
            srv.db.record_feedback = _db_boom
            try:
                try:
                    _post("/api/feedback", {"novel_id": 30005, "verdict": "like",
                                            "password": password})
                    assert False, "内部异常应返回 500"
                except urllib.error.HTTPError as e:
                    assert e.code == 500, f"内部异常应 500: {e.code}"
                    assert "服务器内部错误" in e.read().decode("utf-8"), \
                        "500 响应应带 JSON 错误说明"
            finally:
                srv.db.record_feedback = orig_rf

            # 标签屏蔽名单：需登录；add/remove 落盘并回传完整名单
            from core import blocklist
            _post("/api/tag_block", {"add": ["日文标签X"], "password": password})
            assert "日文标签X" in blocklist.load(), "tag_block 未落盘"
            resp_blk = json.loads(_post("/api/tag_block",
                                        {"remove": ["日文标签X"], "password": password}))
            assert "日文标签X" not in resp_blk["blocked_tags"], "tag_block 取消屏蔽失败"
            try:
                _post("/api/tag_block", {"add": ["x"]})
                assert False, "未登录 tag_block 应被拒绝"
            except urllib.error.HTTPError as e:
                assert e.code == 403, f"未登录 tag_block 应 403: {e.code}"
            # 报告页注入了当前屏蔽名单，弹窗据此标出已屏蔽标签
            _post("/api/tag_block", {"add": ["注入标签Y"], "password": password})
            html_blk = urllib.request.urlopen(urllib.request.Request(
                f"{base}/", headers={"Cookie": cookie})).read().decode("utf-8")
            assert "window.BLOCKED_TAGS" in html_blk and '"注入标签Y"' in html_blk, \
                "报告页未注入 BLOCKED_TAGS"
            blocklist.update(remove=["注入标签Y"])
            # 标签名是外部数据：含 </script> 的屏蔽标签必须转义，否则提前闭合脚本上下文
            _post("/api/tag_block", {"add": ["</script><b>x"], "password": password})
            html_esc = urllib.request.urlopen(urllib.request.Request(
                f"{base}/", headers={"Cookie": cookie})).read().decode("utf-8")
            assert "<\\/script>" in html_esc and "</script><b>x" not in html_esc, \
                "BLOCKED_TAGS 注入未转义：标签里的 </script> 会截断脚本上下文"
            blocklist.update(remove=["</script><b>x"])

            # 🌙 睡眠：报告页按钮背后的接口。真调用会让跑测试的这台机器睡过去，
            # 所以把调度函数换成记录器——只验证"鉴权 + delay 夹取 + 后台线程"。
            try:
                _post("/api/sleep", {})
                assert False, "未登录 /api/sleep 应被拒绝"
            except urllib.error.HTTPError as e:
                assert e.code == 403, f"未登录 sleep 应 403: {e.code}"
            slept = []
            gate = threading.Event()
            orig_sleep_after = srv._sleep_after
            orig_sleep_avail = srv.sleep.available

            def _fake_sleep_after(delay):
                slept.append(delay)
                gate.set()

            srv._sleep_after = _fake_sleep_after
            srv.sleep.available = lambda: True
            try:
                resp_sleep = json.loads(_post("/api/sleep",
                                              {"password": password, "delay": 2}))
                assert resp_sleep.get("ok") and resp_sleep.get("delay") == 2.0, \
                    f"sleep 响应异常: {resp_sleep}"
                assert gate.wait(2), "sleep 未在后台线程里调度"
                gate.clear()
                # delay 有上限：前端传个离谱的值不能变成"几小时后电脑突然睡过去"
                _post("/api/sleep", {"password": password, "delay": 99999})
                assert gate.wait(2), "第二次 sleep 未调度"
                assert slept == [2.0, srv._SLEEP_MAX_DELAY], \
                    f"delay 应被夹到 0–{srv._SLEEP_MAX_DELAY} 秒: {slept}"
                # 不支持的系统应返回 501
                srv.sleep.available = lambda: False
                try:
                    _post("/api/sleep", {"password": password, "delay": 1})
                    assert False, "不支持的系统 /api/sleep 应返回 501"
                except urllib.error.HTTPError as e:
                    assert e.code == 501, f"不支持睡眠时应 501: {e.code}"
            finally:
                srv._sleep_after = orig_sleep_after
                srv.sleep.available = orig_sleep_avail
            print(f"{PASS_MARK} 睡眠接口：需登录；delay 夹到 0–{srv._SLEEP_MAX_DELAY:g} 秒；"
                  f"真睡眠调用被桩替换")

            # HTTP/1.1 + Content-Length：浏览器可复用连接、明确响应体长度
            #（HTTP/1.0 每次请求重开 TCP，且靠读到 EOF 判定结束）
            resp_h = urllib.request.urlopen(f"{base}/health")
            body_h = resp_h.read()
            assert resp_h.version == 11, f"响应应为 HTTP/1.1: {resp_h.version}"
            assert resp_h.getheader("Content-Length") == str(len(body_h)), \
                "响应缺少正确的 Content-Length"

            # 超大 Content-Length 直接 413 并断开：局域网内恶意请求不能撑爆进程内存
            c_big = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
            c_big.request("POST", "/api/impression", body=b"",
                          headers={"Content-Type": "application/json",
                                   "Content-Length": str(srv.MAX_BODY + 1)})
            r_big = c_big.getresponse()
            r_big.read()
            c_big.close()
            assert r_big.status == 413, f"超大请求体应 413: {r_big.status}"
            print(f"{PASS_MARK} 请求体超过上限（{srv.MAX_BODY} 字节）→ 413 并断开连接")

            # 客户端中途断连（手机锁屏/切网/关页面）是正常现象，不能打印 traceback：
            # 否则手机端每关一次页面就刷一整段异常，看着像服务器崩了
            import contextlib
            import io
            import socket as _socket
            import struct
            import time
            buf_err = io.StringIO()
            try:
                raise ConnectionResetError(10054, "An existing connection was "
                                                  "forcibly closed by the remote host")
            except ConnectionResetError:
                with contextlib.redirect_stderr(buf_err):
                    httpd.handle_error(None, ("192.168.178.49", 38740))
            assert buf_err.getvalue() == "", \
                f"客户端断连不应打印 traceback: {buf_err.getvalue()[:200]!r}"
            # 真实 socket 验证：半截请求后 RST 断开，服务器线程不该往 stderr 吐异常
            buf_sock = io.StringIO()
            try:
                with contextlib.redirect_stderr(buf_sock):
                    s = _socket.create_connection(("127.0.0.1", port), timeout=2)
                    s.sendall(b"GET /health HTTP/1.1\r\nHost: x\r\n")
                    # SO_LINGER=0：close 直接发 RST（模拟浏览器/手机被强杀），
                    # 而不是优雅的 FIN（优雅关闭 readline 只会返回空行）
                    s.setsockopt(_socket.SOL_SOCKET, _socket.SO_LINGER,
                                 struct.pack("ii", 1, 0))
                    s.close()
                    # readline 抛 ConnectionResetError 需要一点时间；等不到也不误判
                    time.sleep(0.5)
            except OSError:
                pass
            assert "ConnectionResetError" not in buf_sock.getvalue(), \
                f"RST 断连不应打印 traceback: {buf_sock.getvalue()[:200]!r}"
            # 但真实异常仍要照旧打印，别把 bug 一起吞掉
            buf_bug = io.StringIO()
            try:
                raise RuntimeError("服务器真崩了 (smoke)")
            except RuntimeError:
                with contextlib.redirect_stderr(buf_bug):
                    httpd.handle_error(None, ("192.168.178.49", 38740))
            assert "RuntimeError" in buf_bug.getvalue(), \
                "非断连异常仍应打印 traceback（否则会掩盖真实 bug）"

            # ---- 安卓离线客户端：快照下发 + 断网排队回传 ----
            # 手机端不解析 report.html，改为拉 /api/sync/snapshot 的结构化快照；
            # 断网期间打的分/点击先排队，联网后 POST /api/sync/push 整批回传。
            from datetime import datetime as _dt

            for nid, lab, src in ((61001, None, "recommended_recent"),
                                  (61002, None, "recommended_recent"),
                                  (61003, 1, "bookmark_public")):
                db.upsert_novel(conn, fake_novel(nid, ["奇幻"], 610), label=lab,
                                label_source=src)
            conn.commit()
            snap_items = [{"novel_id": nid, "title": f"测试小说{nid}", "author": "作者",
                           "tags": ["奇幻"], "score": 0.6, "tier": "可看",
                           "rank": i + 1, "label_source": "recommended_recent",
                           "source_badge": "推荐流"}
                          for i, nid in enumerate((61001, 61002, 61003))]
            report_json.write(report_json.build(snap_items, generated_at="2026-10-29 12:00"),
                              report_json.path_for(tmp / "report.html"))

            def _get(path, pw=None):
                req = urllib.request.Request(f"{base}{path}")
                if pw:
                    req.add_header("X-PNR-Password", pw)
                return json.loads(urllib.request.urlopen(req).read())

            ping = _get("/api/sync/ping")     # 探测端点：不需要登录（只回版本/时间）
            assert ping["ok"] and ping["app"] == "pixiv-novel-recommender", ping
            assert ping["items"] == 3 and ping["revision"], f"ping 未回快照信息: {ping}"
            try:
                _get("/api/sync/snapshot")
                assert False, "快照未登录应被拒绝"
            except urllib.error.HTTPError as e:
                assert e.code == 403, f"未登录快照应 403: {e.code}"
            snap = _get("/api/sync/snapshot", password)
            assert [i["novel_id"] for i in snap["items"]] == [61001, 61002], \
                f"快照应过滤掉已标注作品: {snap['items']}"
            assert snap["filtered"] == 1, "快照未报告过滤数量"

            # 来源视图也要进快照：App 点来源 chip 时靠 source_rank 按**该通道**重排
            # 名次，靠 source_items 拿到没挤进混排的那批卡。只按徽标过滤会多出一倍
            # （推荐流混排 141 部、它自己的榜单只有 50 部），数字必须跟网页 chip 一致。
            _sv_main = [{"novel_id": 62001, "title": "同好榜内", "tags": [],
                         "label_source": "peer_recent", "source_badge": "同好收藏",
                         "score": .7, "tier": "强推", "rank": 1,
                         "source_rank": 3, "source_tier": "可看"}]
            _sv_extra = [{"novel_id": 62002, "title": "同好榜外", "tags": [],
                          "label_source": "peer_recent", "source_badge": "同好收藏",
                          "score": .6, "source_rank": 4, "source_tier": "略过",
                          "source_only": True}]
            _sv = report_json.build(_sv_main, generated_at="2026-10-29 12:00",
                                    source_facets=[{"source": "peer_recent",
                                                    "badge": "同好收藏", "n": 50}],
                                    source_extra=_sv_extra)
            assert _sv["count"] == 1 and _sv["source_count"] == 1, \
                f"混排条数与来源视图条数必须分开统计: {_sv['count']}/{_sv['source_count']}"
            assert _sv["source_facets"][0]["n"] == 50, "chip 数字应等于来源榜单条数"
            assert _sv["items"][0]["source_rank"] == 3, "混排卡也要带通道名次"
            assert _sv["source_items"][0]["source_only"] is True, \
                "来源视图专用卡要标 source_only（客户端默认不渲染）"
            # 同一部作品两边都有时只留混排那份，否则客户端列表 key 会重复
            assert report_json.build(_sv_main, source_extra=_sv_main)["source_count"] == 0, \
                "混排里已有的作品不该再进 source_items"
            print(f"{PASS_MARK} 安卓快照：来源视图（source_rank / source_items / chip 条数）")

            # 应用内更新：电脑上 ./gradlew exportApk 产出 data/app/{pnr-x.y.apk,latest.json}，
            # 手机在设置页点「检查更新 / 下载并安装」，不用再插数据线 adb install
            try:
                _get("/api/app/version", password)
                assert False, "没导出过 APK 时应回 404"
            except urllib.error.HTTPError as e:
                assert e.code == 404 and "exportApk" in e.read().decode("utf-8"), \
                    "未导出 APK 应给出可操作的提示"
            try:
                _get("/api/app/version")
                assert False, "版本接口未登录应被拒绝"
            except urllib.error.HTTPError as e:
                assert e.code == 403, f"未登录版本接口应 403: {e.code}"

            app_dir = tmp / "app"
            app_dir.mkdir(parents=True, exist_ok=True)
            apk_bytes = b"PK\x03\x04fake-apk" + bytes(range(256)) * 4
            (app_dir / "pnr-9.9.apk").write_bytes(apk_bytes)
            (app_dir / "latest.json").write_text(json.dumps({
                "app": "pixiv-novel-recommender", "version_code": 99,
                "version_name": "9.9", "file": "pnr-9.9.apk",
                "size": len(apk_bytes),
                "sha256": hashlib.sha256(apk_bytes).hexdigest(),
                "built_at": "2026-10-30T00:00:00Z"}), encoding="utf-8")
            ver = _get("/api/app/version", password)
            assert ver["version_code"] == 99 and ver["version_name"] == "9.9", ver
            assert ver["size"] == len(apk_bytes), "size 应取文件实际大小，不信 latest.json"
            assert ver["download"] == "/api/app/download", ver
            req_apk = urllib.request.Request(f"{base}/api/app/download")
            req_apk.add_header("X-PNR-Password", password)
            with urllib.request.urlopen(req_apk) as resp_apk:
                assert resp_apk.headers["Content-Type"] == \
                    "application/vnd.android.package-archive", resp_apk.headers["Content-Type"]
                assert resp_apk.read() == apk_bytes, "下载内容与导出的 APK 不一致"
            # latest.json 的 file 只取 basename：写 ../ 也逃不出 data/app/
            # （这里指向仓库里的 server.py，取完 basename 后 data/app/server.py 不存在）
            (app_dir / "latest.json").write_text(
                json.dumps({"version_code": 99, "file": "../../server.py"}),
                encoding="utf-8")
            try:
                _get("/api/app/version", password)
                assert False, "latest.json 指向目录外时应 404"
            except urllib.error.HTTPError as e:
                assert e.code == 404, f"路径穿越应 404: {e.code}"
            print(f"{PASS_MARK} 应用内更新：版本接口 / APK 下发 / 未导出与路径穿越都挡住")

            old_ts = int(_dt(2026, 10, 20, 9, 0).timestamp() * 1000)
            ops = [
                {"id": "smoke-op-1", "kind": "feedback", "novel_id": 61001,
                 "verdict": "like", "ts": old_ts},
                {"id": "smoke-op-2", "kind": "click", "novel_id": 61002, "ts": old_ts},
                {"id": "smoke-op-3", "kind": "tag_block", "add": ["离线屏蔽标签"]},
                {"id": "smoke-op-4", "kind": "feedback", "novel_id": 61002,
                 "verdict": "not-a-verdict"},
            ]
            res = json.loads(_post("/api/sync/push",
                                   {"ops": ops, "password": password}))
            assert res["applied"] == 3, f"回传成功数错误: {res}"
            by_id = {r["id"]: r for r in res["results"]}
            assert by_id["smoke-op-1"]["ok"] and by_id["smoke-op-1"]["label"] == 1
            assert by_id["smoke-op-2"]["ok"]
            assert by_id["smoke-op-4"]["ok"] is False and by_id["smoke-op-4"]["permanent"]
            assert conn.execute("SELECT label_source FROM novels WHERE novel_id=61001") \
                .fetchone()["label_source"] == "explicit_like", "离线打分未入库"
            # 点击按**原始时间**入库：老化窗口从点击时刻算，不是回传时刻
            clicked_at = conn.execute(
                "SELECT clicked_at FROM impressions WHERE novel_id=61002").fetchone()
            assert clicked_at["clicked_at"] == _dt(2026, 10, 20, 9, 0).isoformat(), \
                f"离线点击未按原始时间入库: {dict(clicked_at)}"
            assert "离线屏蔽标签" in blocklist.load(), "离线屏蔽标签未落盘"

            # 幂等：同一批 op 重发（网络抖动 / 客户端没收到响应）不能重复生效
            res2 = json.loads(_post("/api/sync/push",
                                    {"ops": ops, "password": password}))
            assert all(r.get("duplicate") for r in res2["results"]), \
                f"重复回传未被识别: {res2['results']}"
            assert res2["results"][0]["label"] == 1, "重复回传应回放首次结果"
            # 回传后的作品再拉快照就不该出现（手机上不会重复打分同一部）
            snap2 = _get("/api/sync/snapshot", password)
            assert [i["novel_id"] for i in snap2["items"]] == [61002], \
                f"已回传作品仍在快照里: {snap2['items']}"
            blocklist.update(remove=["离线屏蔽标签"])
            print(f"{PASS_MARK} 安卓同步：快照过滤已标注项 / 点击按原始时间入库 / "
                  f"重复回传幂等 / 回传后不再下发")
        finally:
            httpd.shutdown()
        print(f"{PASS_MARK} 反馈服务器：密码登录 / 会话 Cookie / 插件密码上报 / 标签屏蔽 / 异常转 500 / 电脑版+手机版报告页全部可用")
        print(f"{PASS_MARK} 反馈服务器：客户端断连（手机锁屏/切网/关页面）静默处理，不刷 traceback，真实异常照旧打印")

        # ---- 3.46 订阅标签：增量抓取 + 独立区块推荐 ----
        import subscribe
        cfg_sub = deepcopy(cfg)
        cfg_sub["subscribe"]["tags"] = ["奇幻"]
        tags = subscribe.resolve_tags(cfg_sub["subscribe"], {})
        assert tags == ["奇幻"], f"订阅标签解析错误: {tags}"
        tags2 = subscribe.resolve_tags(
            {"tags": ["手动"], "auto_from_boost": 5, "min_factor": 1.3},
            {"甲": 1.5, "乙": 1.2, "丙": 1.4})
        assert tags2 == ["手动", "甲", "丙"], f"订阅标签解析错误: {tags2}"

        # users入り 人气徽章不是内容标签，任何来源（手动/调权/train/画像）都不纳入
        tags_badge = subscribe.resolve_tags(
            {"tags": ["手动", "オリジナルR-18小説100users入り"],
             "auto_from_boost": 5, "min_factor": 1.0, "from_train": 5, "from_taste": 5},
            {"オリジナルR-18小説100users入り": 2.0, "甲": 1.5},
            train_tags=["100users入り", "乙"], taste_tags=["丙", "オリジナルR-18小説1000users入り"])
        assert tags_badge == ["手动", "甲", "乙", "丙"], \
            f"users入り 徽章混入订阅标签: {tags_badge}"
        # 读取自动权重文件时同样剔除徽章（防老文件/手改残留）
        boost_p = tmp / "auto_boost_badge.yaml"
        boost_p.write_text("オリジナルR-18小説100users入り: 1.4\n甲: 1.2\n", encoding="utf-8")
        assert recommend.load_auto_boost(boost_p) == {"甲": 1.2}, \
            "load_auto_boost 未剔除 users入り 徽章"

        tags3 = subscribe.resolve_tags(
            {"tags": ["手动"], "auto_from_boost": 1, "min_factor": 1.3, "from_train": 2},
            {"甲": 1.5}, train_tags=["甲", "乙", "丙"])
        assert tags3 == ["手动", "甲", "乙", "丙"], f"三来源合并错误: {tags3}"

        # 口味画像（口味塔）来源：from_taste 控制名额，不占 from_train 配额
        tags4 = subscribe.resolve_tags(
            {"tags": ["手动"], "auto_from_boost": 1, "min_factor": 1.3,
             "from_train": 1, "from_taste": 2},
            {"甲": 1.5}, train_tags=["甲", "乙"], taste_tags=["丙", "丁", "戊"])
        assert tags4 == ["手动", "甲", "乙", "丙", "丁"], f"四来源合并错误: {tags4}"
        tags5 = subscribe.resolve_tags(
            {"tags": [], "auto_from_boost": 0, "from_train": 1, "from_taste": 0},
            {}, train_tags=["甲"], taste_tags=["丙"])
        assert tags5 == ["甲"], f"from_taste=0 应关闭口味画像来源: {tags5}"

        class FakeSubClient:
            def __init__(self):
                self.calls = []
            def search_novels(self, word, **kw):
                self.calls.append((word, kw))
                return iter([fake_novel(37001, ["奇幻", "战斗"], 101,
                                        create_date="2026-09-01T00:00:00+09:00"),
                             fake_novel(37002, ["校园", "R-18"], 202,
                                        create_date="2026-09-02T00:00:00+09:00")])

        fc = FakeSubClient()
        n_crawled = subscribe.crawl_new(conn, fc, cfg_sub, tags)
        assert n_crawled == 2, f"订阅抓取数量错误: {n_crawled}"
        word, kw = fc.calls[0]
        assert word == "奇幻" and kw.get("sort") == "date_desc"             and kw.get("search_target") == "exact_match_for_tags", f"搜索参数错误: {kw}"
        from datetime import date, timedelta
        _today = date.today()
        lookback = int(cfg_sub["subscribe"]["lookback_days"])
        assert kw.get("start_date") == \
            (_today - timedelta(days=lookback)).isoformat() \
            and kw.get("end_date") == _today.isoformat(), \
            f"首次抓取应为回看 {lookback} 天的窗口: {kw}"
        row = conn.execute(
            "SELECT label, label_source FROM novels WHERE novel_id=37001").fetchone()
        assert row["label"] is None and row["label_source"] == "subscription",             f"订阅作品应保持未标注: {dict(row)}"
        last = db.get_tag_last_crawl(conn, "奇幻")
        assert last, "游标未记录"
        subscribe.crawl_new(conn, fc, cfg_sub, tags)
        # 天天跑也固定回看整段窗口，而不是"上次抓取之后"（否则报告只剩最近一天）
        assert fc.calls[-1][1].get("start_date") == \
            (_today - timedelta(days=lookback)).isoformat(),             f"窗口未回看整段 lookback_days: {fc.calls[-1][1]}"

        # 游标更早（隔很久没跑）时窗口再往前推，不漏抓
        db.set_tag_last_crawl(conn, "奇幻",
                              (_today - timedelta(days=100)).isoformat() + "T00:00:00")
        subscribe.crawl_new(conn, fc, cfg_sub, tags)
        assert fc.calls[-1][1].get("start_date") == \
            (_today - timedelta(days=100)).isoformat(),             f"旧游标应把窗口往前推: {fc.calls[-1][1]}"
        print(f"{PASS_MARK} 订阅窗口：固定回看 {lookback} 天（非「上次抓取之后」），"
              "旧游标自动往前推不漏抓")


        import joblib
        model_t = joblib.load(model_path)
        sub_items = subscribe.score_and_render_items(conn, model_t, ["R-18"], {})
        sub_ids = [i["novel_id"] for i in sub_items]
        assert sub_ids == [37001], f"订阅展示错误（37002 应被 R-18 屏蔽）: {sub_ids}"
        html_sub = recommend.render_report(cfg, [], [], 0, None, sub_items)
        # 订阅作品不再有自己的面板标题，靠卡片徽标标明来源
        assert "订阅标签" in html_sub and "sendFb" in html_sub
        assert 'data-v="not_interested"' in html_sub, "订阅区块缺少 🚫 不感兴趣按钮"
        assert "sendLater" in html_sub, "订阅区块缺少 🔖 稍后再看按钮"

        # 已给过反馈（🚫）的订阅候选不再被推荐（即使还没打过分、不在 scores 表）
        conn.execute("INSERT INTO novels(novel_id, title, tags, label, label_source, first_seen) "
                     "VALUES(37003, '被否掉的订阅作', '[\"奇幻\"]', -1, 'subscription', '2024-01-01')")
        conn.commit()
        sub_after = subscribe.score_and_render_items(conn, model_t, ["R-18"], {})
        assert all(i["novel_id"] != 37003 for i in sub_after), \
            "已标 🚫 的订阅候选不应再被推荐"

        # 所有来源混排在同一个列表里：不再有可切换面板，订阅作品和推荐作品同池排序
        from recommend import to_item as _to_item
        _rec = {"novel_id": 38001, "title": "推荐作", "user_name": "作者甲",
                "tags": json.dumps(["奇幻"]), "text_length": 1000,
                "total_bookmarks": 10, "total_view": 100,
                "is_series": False, "r18": False, "series_title": None}
        rec_items = [_to_item(_rec, 0.8, [])]
        rec_items[0].update(rank=1, tier="强推", beat_pct=90, boosted=False,
                            boost_tags=[])
        html_mix = recommend.render_report(cfg, rec_items, [], 0, None, sub_items)
        assert 'class="tabs"' not in html_mix and "panel-sub" not in html_mix, \
            "推荐/订阅仍被拆成两个面板"
        assert 'id="panel-items" class="panel active"' in html_mix, "混排面板未激活"
        # 两批作品在同一个 panel 里
        _panel = html_mix.split('id="panel-items"')[1]
        assert "推荐作" in _panel and sub_items[0]["title"] in _panel, \
            "订阅作品没有和推荐作品混在同一个列表"
        # 同一部作品同时出现在两个通道时只渲染一次
        _dup = recommend.merge_items(rec_items, rec_items, sub_items)
        assert len(_dup) == 1 + len(sub_items), f"混排未去重: {[i['novel_id'] for i in _dup]}"
        assert recommend.merge_items(rec_items, [rec_items[0]])[0]["rank"] == 1, \
            "去重应保留先出现（带名次）的那一份"
        html_mix_m = recommend.render_report(cfg, rec_items, [], 0, None, sub_items,
                                             mobile=True)
        assert "panel-sub" not in html_mix_m and 'id="panel-items"' in html_mix_m, \
            "手机版仍在分面板"

        # 标签筛选：卡片带 data-tags，筛选栏按标签出现次数聚合
        assert 'data-tags=' in html_mix, "卡片缺少 data-tags，标签筛选无法工作"
        assert 'id="tagfilter"' in html_mix and 'class="tfchip"' in html_mix, \
            "报告缺少标签筛选栏"
        _facets = recommend.tag_facets([{"tags_content": ["奇幻", "战斗"]},
                                        {"tags_content": ["奇幻"]},
                                        {"tags_content": ["冷门"]}])
        assert _facets[0] == {"tag": "奇幻", "n": 2}, f"标签聚合错误: {_facets}"
        assert all(f["tag"] != "冷门" for f in _facets), \
            "只出现一次的标签不该进筛选栏（长尾标签用关键词搜）"
        print(f"{PASS_MARK} 订阅标签：增量抓取/游标窗口/四档打分按钮")
        print(f"{PASS_MARK} 报告混排：所有来源同池排序（无面板切换）+ 标签筛选栏（电脑版+手机版）")

        # 来源筛选栏：混排后「同好收藏今天给了几部」在 200 张卡里靠肉眼找徽标找不到，
        # 必须能一键筛出来。卡片带 data-source，筛选栏按 label_source 聚合、单选。
        assert 'data-source=' in html_mix, "卡片缺少 data-source，来源筛选无法工作"
        assert 'id="srcfilter"' in html_mix and 'class="tfchip sfchip"' in html_mix, \
            "电脑版缺少来源筛选栏"
        assert 'id="srcfilter"' in html_mix_m, "手机版缺少来源筛选栏"
        _src_items = [
            {"novel_id": 1, "label_source": "recommended_recent", "tags": []},
            {"novel_id": 2, "label_source": "recommended_recent", "tags": []},
            {"novel_id": 3, "label_source": "peer_recent", "tags": []},
            {"novel_id": 4, "label_source": "subscription", "tags": []},
            {"novel_id": 5, "label_source": None, "tags": []},   # 无来源：不进筛选栏
        ]
        _sf = recommend.source_facets(_src_items)
        assert [f["source"] for f in _sf] == ["subscription", "peer_recent",
                                              "recommended_recent"], \
            f"来源聚合/排序错误（应排除空来源、按固定顺序）: {_sf}"
        assert _sf[1] == {"source": "peer_recent", "badge": "同好收藏", "n": 1}, \
            f"来源徽标文案错误: {_sf[1]}"
        # 来源徽标必须是可见的胶囊，不能只是元信息行尾的一串绿字
        _css = recommend.render_report(cfg, _src_items, [], 0, None)
        assert ".meta .src{" in _css and "border-radius" in _css.split(".meta .src{")[1][:200], \
            "来源徽标缺少胶囊样式（混在元信息里认不出来）"
        print(f"{PASS_MARK} 来源筛选：data-source + 单选 chip（同好收藏/订阅标签可一键筛出）")

        # 来源视图：点来源 chip 切到该通道自己的榜单（各取分数最高的 N 部，
        # 名次/档位按本通道重算）。混排 top_n 部不受影响，专用卡默认 hidden。
        _pool = ([{"novel_id": 100 + i, "label_source": "peer_recent", "score": 1 - i * .01,
                   "tags": []} for i in range(60)]
                 + [{"novel_id": 200 + i, "label_source": "subscription", "score": .5,
                     "tags": []} for i in range(3)])
        _sl = recommend.source_lists(_pool, 50)
        assert len(_sl["peer_recent"]) == 50, f"来源榜单应按 N 截断: {len(_sl['peer_recent'])}"
        assert [i["source_rank"] for i in _sl["peer_recent"][:3]] == [1, 2, 3], \
            "source_rank 应从 1 开始按分数顺序编号"
        assert len(_sl["subscription"]) == 3, "池子里不够就有多少取多少（系列续章常常只有个位数）"
        assert recommend.source_facets([], {"peer_recent": 50})[0]["n"] == 50, \
            "chip 上的数字应等于来源视图条数，而不是混排里的条数"

        _sv_items = ([{"novel_id": 300 + i, "label_source": "peer_recent",
                       "score": 1 - i * .02, "rank": i + 1, "tier": "略过",
                       "source_rank": i + 1, "source_tier": "强推" if i == 0 else "略过",
                       "tags": [], "title": f"同好{i}"} for i in range(2)]
                     + [{"novel_id": 400, "label_source": "recommended_recent",
                         "score": .9, "rank": 1, "tier": "强推", "tags": [],
                         "title": "推荐流作品"}])
        _html_sv = recommend.render_report(cfg, _sv_items[:2], [], 0, None,
                                           source_extra=[_sv_items[2]],
                                           source_sizes={"peer_recent": 2,
                                                         "recommended_recent": 1})
        assert 'data-extra="1"' in _html_sv and "hidden data-extra" in _html_sv, \
            "来源视图专用卡必须默认 hidden（否则默认页会多于 top_n 部）"
        assert 'data-srank="1"' in _html_sv and 'data-stier="强推"' in _html_sv, \
            "来源视图需要 source_rank / source_tier 才能在切视图时重排名次"
        assert 'id="viewhint"' in _html_sv and 'id="viewback"' in _html_sv, \
            "缺少「正在看某来源」的提示条与返回入口"
        _hdr = re.search(r"混排展示 (\d+) 部", _html_sv)
        assert _hdr and _hdr.group(1) == "2", \
            f"头部「混排展示」应只数混排主体（2 部），不含来源视图专用卡: {_hdr and _hdr.group(0)}"
        print(f"{PASS_MARK} 来源视图：每来源 top N + 名次/档位重算 + 专用卡默认隐藏")

        # 新作品来源配额：质量塔对刚发布的作品有系统性偏差（订阅通道口味塔与推荐流
        # 持平、质量塔只有 1/3），纯按分数混排时几乎进不了报告，配额给保底席位
        def _qi(nid, src, score, author="甲", explore=False):
            return {"novel_id": nid, "label_source": src, "score": score,
                    "author": author, "tags": [], "title": f"作品{nid}",
                    "explore": explore}

        _qpool = [_qi(1, "recommended_recent", 0.9), _qi(2, "recommended_recent", 0.8),
                  _qi(3, "subscription", 0.20), _qi(4, "subscription", 0.10),
                  _qi(5, "subscription", 0.05), _qi(6, "recommended_recent", 0.7),
                  _qi(7, "recommended_recent", 0.6)]
        _qsel = [_qi(1, "recommended_recent", 0.9), _qi(2, "recommended_recent", 0.8),
                 _qi(6, "recommended_recent", 0.7), _qi(7, "recommended_recent", 0.6)]
        _qout = recommend.apply_source_quota(_qpool, _qsel, {"subscription": 2}, 2)
        assert sum(1 for i in _qout if i["label_source"] == "subscription") == 2, \
            f"配额未补足: {[(i['novel_id'], i['label_source']) for i in _qout]}"
        assert len(_qout) == len(_qsel), "配额应等量替换，不能改变报告长度"
        assert _qout == sorted(_qout, key=lambda i: -i["score"]), "配额后未按分数重排"
        # 分数已经够的时候不干预
        assert recommend.apply_source_quota(_qpool, _qout, {"subscription": 1}, 2) == _qout, \
            "该来源已达标时配额不该动手"
        # 探索位是刻意保留的反馈采样，不能被挤掉
        _qsel2 = [_qi(1, "recommended_recent", 0.9),
                  _qi(2, "recommended_recent", 0.8, explore=True)]
        _qout2 = recommend.apply_source_quota(_qpool, _qsel2, {"subscription": 1}, 2)
        assert any(i["explore"] for i in _qout2), "配额挤掉了探索位"
        # 另一个来源也才刚够保底时，不能拿它去换
        _qout3 = recommend.apply_source_quota(
            _qpool, [_qi(1, "new_recent", 0.9), _qi(2, "new_recent", 0.8),
                     _qi(6, "recommended_recent", 0.7)],
            {"new_recent": 2, "subscription": 1}, 2)
        assert sum(1 for i in _qout3 if i["label_source"] == "new_recent") == 2, \
            f"另一个保底来源被挤掉了: {[i['label_source'] for i in _qout3]}"
        assert "source_quota" in cfg["recommend"], "默认配置缺少 recommend.source_quota"
        print(f"{PASS_MARK} 来源配额：按分数不足时补位、等量替换、不挤探索位/其他保底来源")

        # record=False：混排模式下不在这里记分——订阅候选并进大池子后可能一部都
        # 进不了 top_n，在这里全记分等于把它们标成"已展示"，下一轮排到队尾永远轮不到
        for _nid in (37007, 37008):
            db.upsert_novel(conn, fake_novel(_nid, ["奇幻"], 101),
                            label=None, label_source="subscription")
        conn.commit()
        mixed = subscribe.score_and_render_items(conn, model_t, ["R-18"], {},
                                                 record=False)
        assert all("scored" in i for i in mixed), \
            "record=False 应保留 scored 标记，供调用方判断该不该记分"
        assert not conn.execute(
            "SELECT 1 FROM scores WHERE novel_id IN (37007, 37008)").fetchone(), \
            "record=False 时不该记分（没进报告的作品不能被当成已展示）"
        conn.execute("DELETE FROM novels WHERE novel_id IN (37007, 37008)")
        conn.commit()

        # max_items 展示上限：候选多于上限时按分数取前 N（回看窗口拉长后防报告过长）
        for _nid in (37005, 37006):
            db.upsert_novel(conn, fake_novel(_nid, ["奇幻", "战斗"], 101),
                            label=None, label_source="subscription")
        conn.commit()
        capped = subscribe.score_and_render_items(conn, model_t, ["R-18"], {},
                                                  max_items=1)
        assert len(capped) == 1, f"max_items=1 未截断: {[i['novel_id'] for i in capped]}"
        # 只有进入报告的作品才算已曝光：被截断的不能记分，否则下次再也看不到
        scored = {r["novel_id"] for r in conn.execute(
            "SELECT novel_id FROM scores WHERE novel_id IN (37005, 37006)")}
        assert scored == {capped[0]["novel_id"]},             f"只有展示的作品应记分（截断的留待下次）: 展示={capped[0]['novel_id']} 记分={scored}"
        # 清理：临时候选及其评分记录只服务于本断言，避免影响后续段
        conn.execute("DELETE FROM scores WHERE novel_id IN (37005, 37006)")
        conn.execute("DELETE FROM novels WHERE novel_id IN (37005, 37006)")
        conn.commit()
        print(f"{PASS_MARK} 订阅展示上限：max_items 按分数取前 N")

        # 订阅候选不再只看"没展示过的"：展示过但一直没处理的按分数补位
        # （37001 在前面的断言里已被记分，正好是"展示过但没处理"）
        sub_re = [i["novel_id"] for i in
                  subscribe.score_and_render_items(conn, model_t, [], {},
                                                   window_days=30)]
        assert 37001 in sub_re,             "已展示但未处理的订阅作品应继续展示（否则报告只剩新抓的一两条）"
        # 没展示过的新订阅作品排在最前（新作品优先于积压的）
        db.upsert_novel(conn, fake_novel(37011, ["奇幻"], 101), label=None,
                        label_source="subscription")
        conn.commit()
        sub_new = subscribe.score_and_render_items(conn, model_t, [], {},
                                                   window_days=30)
        assert sub_new[0]["novel_id"] == 37011,             f"没展示过的订阅作品应优先: {[i['novel_id'] for i in sub_new[:3]]}"
        # 窗口外的旧订阅作品不再出现（订阅的是"新作"）
        conn.execute("UPDATE novels SET first_seen='2020-01-01' WHERE novel_id=37011")
        conn.commit()
        sub_old = [i["novel_id"] for i in
                   subscribe.score_and_render_items(conn, model_t, [], {},
                                                    window_days=30)]
        assert 37011 not in sub_old, "窗口外的订阅作品不应再展示"
        conn.execute("DELETE FROM scores WHERE novel_id=37011")
        conn.execute("DELETE FROM novels WHERE novel_id=37011")
        conn.commit()
        print(f"{PASS_MARK} 订阅候选：没展示过的优先，展示过未处理的补位，"
              "窗口外的不再出现")

        # 作品级缓存：抓到的旧作品若已标注（收藏/反馈）或已评分（展示过），
        # 直接用库里的缓存跳过写入——搜索照常，省下的是重复处理
        db.upsert_novel(conn, fake_novel(37007, ["奇幻"], 101),
                        label=None, label_source="subscription")
        db.record_feedback(conn, 37007, "like")        # 已标注 → 命中缓存
        db.upsert_novel(conn, fake_novel(37008, ["奇幻"], 101),
                        label=None, label_source="subscription")
        db.record_score(conn, 37008, 0.5, [])          # 已评分 → 命中缓存

        class FakeSubClientCached(FakeSubClient):
            def search_novels(self, word, **kw):
                self.calls.append((word, kw))
                return iter([fake_novel(37007, ["奇幻"], 101),
                             fake_novel(37008, ["奇幻"], 101),
                             fake_novel(37009, ["奇幻"], 101)])   # 未入库 → 应写入

        fc_c = FakeSubClientCached()
        written = []
        orig_upsert = db.upsert_novel
        db.upsert_novel = lambda *a, **k: (
            written.append(int(a[1]["id"])), orig_upsert(*a, **k))[1]
        try:
            n_written = subscribe.crawl_new(conn, fc_c, cfg_sub, tags)
        finally:
            db.upsert_novel = orig_upsert
        assert written == [37009], f"已缓存的作品不应重复写入: {written}"
        assert n_written == 1, f"返回值应为实际写入数: {n_written}"
        row_c = conn.execute(
            "SELECT label, label_source FROM novels WHERE novel_id=37007").fetchone()
        assert row_c["label"] == 1 and row_c["label_source"] == "explicit_like",             f"缓存作品被误改写: {dict(row_c)}"
        print(f"{PASS_MARK} 作品级缓存：已标注/已评分的旧作品抓到即跳过写入，只处理新作")

        # 推荐补充：已曝光但未处理（label NULL）的历史推荐作品继续进报告，
        # 已处理（反馈/收藏/老化转负）或命中当前屏蔽名单的不补
        for _nid, _tags in ((39001, ["奇幻", "战斗"]), (39002, ["奇幻"])):
            db.upsert_novel(conn, fake_novel(_nid, _tags, 101),
                            label=None, label_source="recommended_recent")
            db.record_score(conn, _nid, 0.5, [])
        conn.commit()
        pend_ids = [i["novel_id"] for i in
                    recommend.pending_recommend_items(conn, model_t, [], {})]
        assert 39001 in pend_ids and 39002 in pend_ids,             f"历史未处理作品未补充进展示池: {pend_ids}"
        pend_blocked = recommend.pending_recommend_items(conn, model_t, ["奇幻"], {})
        assert all(i["novel_id"] not in (39001, 39002) for i in pend_blocked),             "命中当前屏蔽名单的作品不应补充（屏蔽变动即时生效）"
        pend_ex = recommend.pending_recommend_items(
            conn, model_t, [], {}, exclude_ids={39001, 39002})
        assert all(i["novel_id"] not in (39001, 39002) for i in pend_ex),             "本次已展示过的作品不应重复补充"
        # 关注/新作候选在采集时没有 scores，也必须能进报告并带来源徽标。
        db.upsert_novel(conn, fake_novel(39003, ["奇幻"], 101),
                        label=None, label_source="follow_recent")
        db.upsert_novel(conn, fake_novel(39004, ["校园"], 101),
                        label=None, label_source="new_recent")
        pend_items = recommend.pending_recommend_items(conn, model_t, [], {})
        pending_sources = {i["novel_id"]: i["source_badge"] for i in pend_items}
        assert pending_sources[39003] == "关注作者" and pending_sources[39004] == "新作采样", \
            f"未评分候选未进报告或来源徽标错误: {pending_sources}"
        # 徽标要真的渲染进报告（桌面版与手机版一致）
        html_badge = recommend.render_report(cfg, pend_items, [], 0, None)
        mhtml_badge = recommend.render_report(cfg, pend_items, [], 0, None, mobile=True)
        assert "关注作者" in html_badge and "新作采样" in html_badge, \
            "桌面版报告未渲染来源徽标"
        assert "关注作者" in mhtml_badge and "新作采样" in mhtml_badge, \
            "手机版报告未渲染来源徽标"
        print(f"{PASS_MARK} 来源徽标：推荐流/关注作者/新作采样在电脑版与手机版报告都渲染")
        db.record_feedback(conn, 39001, "dislike")     # 处理过 → 退出补充
        pend_after = [i["novel_id"] for i in
                      recommend.pending_recommend_items(conn, model_t, [], {})]
        assert 39001 not in pend_after, "已反馈的作品不应再补充"
        conn.execute("DELETE FROM scores WHERE novel_id IN (39001, 39002, 39003, 39004)")
        conn.execute("DELETE FROM novels WHERE novel_id IN (39001, 39002, 39003, 39004)")
        conn.commit()
        print(f"{PASS_MARK} 推荐补充：已曝光未处理的推荐作品继续进报告，"
              "已处理/已屏蔽/本次已展示的不重复补")

        # 新作采样的发布日期下限：跨时间采样捞到的老作品不进推荐池（否则
        # 2010~2013 的采样结果会按收藏数霸占「新作采样」榜单前排）
        db.upsert_novel(conn, fake_novel(39021, ["奇幻"], 101,
                                         create_date="2012-08-14T00:00:00+09:00"),
                        label=None, label_source="new_recent")
        db.upsert_novel(conn, fake_novel(39022, ["奇幻"], 101,
                                         create_date="2026-10-20T00:00:00+09:00"),
                        label=None, label_source="new_recent")
        conn.commit()
        pend_all = [i["novel_id"] for i in
                    recommend.pending_recommend_items(conn, model_t, [], {})]
        assert 39021 in pend_all and 39022 in pend_all, "不设下限时新旧都应进池"
        pend_new = [i["novel_id"] for i in recommend.pending_recommend_items(
            conn, model_t, [], {}, new_recent_since="2025-11-01")]
        assert 39021 not in pend_new and 39022 in pend_new, \
            f"发布日期下限未生效: {pend_new}"
        # 其他来源不受这条下限影响（同好收藏本来就偏旧，不该被一起砍掉）
        db.upsert_novel(conn, fake_novel(39023, ["奇幻"], 101,
                                         create_date="2019-03-01T00:00:00+09:00"),
                        label=None, label_source="peer_recent")
        conn.commit()
        pend_new2 = [i["novel_id"] for i in recommend.pending_recommend_items(
            conn, model_t, [], {}, new_recent_since="2025-11-01")]
        assert 39023 in pend_new2, "发布日期下限只应作用于 new_recent"
        conn.execute("DELETE FROM scores WHERE novel_id IN (39021, 39022, 39023)")
        conn.execute("DELETE FROM novels WHERE novel_id IN (39021, 39022, 39023)")
        conn.commit()
        print(f"{PASS_MARK} 新作采样发布日期下限：跨时间采样捞到的老作品不进推荐池，"
              "其他来源不受影响")

        # 点击才算曝光：推荐流来源只有点开读过才转负，没点击的留在池里
        db.upsert_novel(conn, fake_novel(39011, ["奇幻"], 101,
                                         create_date="2024-01-01T00:00:00+09:00"),
                        label=None, label_source="recommended_recent")   # 未展示
        db.upsert_novel(conn, fake_novel(39013, ["奇幻"], 101,
                                         create_date="2024-01-01T00:00:00+09:00"),
                        label=None, label_source="recommended_recent")   # 展示过
        db.record_click(conn, 39013)                  # 点开读过
        conn.execute("UPDATE impressions SET clicked_at="
                     "'2024-01-01T00:00:00' WHERE novel_id="
                     "39013")
        conn.commit()
        db.age_unlabeled(conn, {"recommended_recent": 7})
        lab_unshown = conn.execute(
            "SELECT label FROM novels WHERE novel_id=39011").fetchone()["label"]
        lab_shown = conn.execute(
            "SELECT label, label_source FROM novels WHERE novel_id=39013").fetchone()
        assert lab_unshown is None, "没展示过的作品不应被判负（你没机会看到）"
        assert lab_shown["label"] == 0 \
            and lab_shown["label_source"] == "recommended_unbookmarked", \
            f"展示过且过窗的应转负: {dict(lab_shown)}"

        # 轮换：没展示过的排在展示过的前面（否则高分老作品永远占位）
        db.upsert_novel(conn, fake_novel(39012, ["奇幻"], 101, create_date=now_iso),
                        label=None, label_source="recommended_recent")   # 展示过、未过窗
        db.record_shown(conn, [39012])
        db.record_score(conn, 39011, 0.1, [])         # 未展示的故意给低分
        db.record_score(conn, 39012, 0.9, [])
        order = [i["novel_id"] for i in
                 recommend.pending_recommend_items(conn, model_t, [], {})]
        assert order.index(39011) < order.index(39012), \
            f"没展示过的应优先于展示过的（轮换）: {order}"
        conn.execute("DELETE FROM scores WHERE novel_id IN (39011, 39012, 39013)")
        conn.execute("DELETE FROM impressions WHERE novel_id IN (39011, 39012, 39013)")
        conn.execute("DELETE FROM novels WHERE novel_id IN (39011, 39012, 39013)")
        conn.commit()
        print(f"{PASS_MARK} 点击才算曝光：只有点开链接读过的作品才老化，"
              "没点击的留在池里并优先下一轮展示")
        conn.execute("DELETE FROM scores WHERE novel_id IN (37007, 37008, 37009)")
        conn.execute("DELETE FROM novels WHERE novel_id IN (37007, 37008, 37009)")
        conn.commit()

        # ---- 标签屏蔽名单：报告页 🏷 按钮写入 data/blocked_tags.yaml，与 config 合并 ----
        from core import blocklist
        assert blocklist.update(add=["甲", "乙"]) == ["甲", "乙"]
        assert blocklist.update(add=["乙", "丙"]) == ["甲", "乙", "丙"], "去重失败"
        assert blocklist.update(remove=["乙"]) == ["甲", "丙"], "删除失败"
        assert blocklist.load() == ["甲", "丙"]
        cfg_blk = deepcopy(cfg)
        cfg_blk["recommend"]["blocked_tags"] = ["R-18"]
        assert recommend.resolve_blocked_tags(cfg_blk) == ["R-18", "甲", "丙"], \
            "config 与补充名单未合并"
        blocklist.update(remove=["甲", "丙"])
        html_btn = recommend.render_report(cfg, rec_items, [], 0, None, [])
        assert "openTagModal" in html_btn and 'id="tagmodal"' in html_btn \
            and "屏蔽标签" in html_btn, "报告缺少 🏷 标签屏蔽按钮/弹窗"
        html_btn_m = recommend.render_report(cfg, rec_items, [], 0, None, [], mobile=True)
        assert "openTagModal" in html_btn_m and 'id="tagmodal"' in html_btn_m, \
            "手机版缺少 🏷 标签屏蔽按钮/弹窗"
        print(f"{PASS_MARK} 标签屏蔽名单：🏷 弹窗写入 + 与 config.blocked_tags 合并生效")

        # ---- 3.47 采集分页：search_novels 参数正确、novel_new 游标翻页（不联网）----
        from core.pixiv_client import PixivClient
        c = PixivClient({"proxy": "", "request_delay_min": 0, "request_delay_max": 0})
        search_calls = []

        def fake_search(**kw):
            search_calls.append(kw)

            class R:
                novels = []
            return R()

        c.api.search_novel = fake_search
        list(c.search_novels("物語", max_pages=1))
        assert search_calls and search_calls[0].get("word") == "物語" \
            and search_calls[0].get("sort") == "date_asc", \
            f"search_novels 调用参数错误（可能重复绑定 word/sort）: {search_calls}"

        pages = {None: [{"id": 30}, {"id": 29}],
                 29: [{"id": 28}, {"id": 27}],
                 27: []}
        new_calls = []

        def fake_new(**kw):
            new_calls.append(kw)

            class R:
                novels = pages.get(kw.get("max_novel_id"), [])
            return R()

        c.api.novel_new = fake_new
        ids = [int(n["id"]) for n in c.new_novels(max_pages=3)]
        assert ids == [30, 29, 28, 27], f"novel_new 游标翻页错误: {ids}"
        assert new_calls[0] == {} and new_calls[1] == {"max_novel_id": 29}, \
            f"novel_new 游标参数错误: {new_calls}"
        print(f"{PASS_MARK} 采集分页：search_novels 参数正确、novel_new 游标翻页")

        def fake_bm(**kw):
            class R:
                novels = [{"id": 1}]
                next_url = "https://app-api.pixiv.net/v1/user/bookmarks/novel?offset=30"
            return R()

        c.api.user_bookmarks_novel = fake_bm
        got = list(c.bookmarks(1, "public", max_pages=5))
        assert got == [{"id": 1}], f"bookmarks 去重/停滞保护失败: {got}"
        print(f"{PASS_MARK} bookmarks 翻页保护：去重 + 页数上限 + 停滞检测")

        # 瞬时网络故障（DNS/超时/重置）重试一次：通道不被单次失败截断（不联网）
        flaky = {"calls": 0}

        def flaky_search(**kw):
            flaky["calls"] += 1
            if flaky["calls"] == 1:
                raise ConnectionError("simulated reset")

            class R:
                novels = [{"id": 77}]
            return R()

        c.api.search_novel = flaky_search
        got_flaky = [int(n["id"]) for n in c.search_novels("奇幻", max_pages=1)]
        assert got_flaky == [77] and flaky["calls"] == 2, \
            f"瞬时失败应重试一次并继续: {got_flaky}, calls={flaky['calls']}"
        print(f"{PASS_MARK} 接口瞬时失败自动重试一次，采集通道不被截断")

        # ---- 3.47b 限流识别：pixivpy 不抛异常，返回 {'error': {'message': 'Rate Limit'}} ----
        # 出报告解析系列第一章会连调上百次接口，中途被限流后每次调用都"正常返回一个
        # 没有数据的响应"。若只按字段缺失判断，就会把限流当成"这部作品没有系列"，
        # 静默丢掉整批解析结果（实测 152 部系列里有 21 部这样被漏掉）。
        from core.pixiv_client import _is_rate_limited
        c.retry_base_delay = 0  # 退避不真等（真实值是 8s 起，见 retry_base_delay）
        rl = {"error": {"message": "Rate Limit", "reason": "",
                        "user_message": "", "user_message_details": {}}}
        assert _is_rate_limited(rl), "限流响应未被识别"
        assert _is_rate_limited({"error": {"message": "", "reason": "Rate Limit"}}), \
            "限流信息在 reason 里时未识别"
        assert not _is_rate_limited({"error": {"message": "Not Found"}}), \
            "404 不该被当成限流（重试没用）"
        assert not _is_rate_limited({"novel": {"id": 1}}), "正常响应被误判为限流"
        assert not _is_rate_limited(None), "None 被误判为限流"

        # 限流后重试拿到真数据：模拟"第一次限流、第二次成功"
        seq = {"n": 0}

        def rl_detail(nid):
            seq["n"] += 1
            if seq["n"] == 1:
                return rl

            class R:  # 真实响应是 pixivpy 的 JsonDict，同时支持 .novel 属性访问
                novel = {"id": nid, "series": {"id": 4242}}
            return R()

        c.api.novel_detail = rl_detail
        sid = c.novel_series_id(999)
        assert sid == 4242 and seq["n"] == 2, \
            f"限流后应退避重试并拿到 series_id: sid={sid}, calls={seq['n']}"

        # 持续限流：用完重试次数后返回 None，而不是抛异常把整份报告打挂
        seq2 = {"n": 0}

        def rl_forever(nid):
            seq2["n"] += 1
            return rl

        c.api.novel_detail = rl_forever
        assert c.novel_series_id(998) is None, "持续限流应返回 None"
        assert seq2["n"] == 3, f"持续限流应重试 3 次: {seq2['n']}"

        # 非限流错误（作品已删除）不该重试：一次就放弃
        seq3 = {"n": 0}

        def gone(nid):
            seq3["n"] += 1
            return {"error": {"message": "Not Found"}}

        c.api.novel_detail = gone
        assert c.novel_series_id(997) is None and seq3["n"] == 1, \
            f"404 不该重试: calls={seq3['n']}"

        # series_first 同样走重试路径
        seq4 = {"n": 0}

        def rl_series(sid_):
            seq4["n"] += 1
            if seq4["n"] == 1:
                return rl

            class R:
                novel_series_first_novel = {"id": 50001, "title": "第一章"}
                novel_series_detail = {"content_count": 12}
            return R()

        c.api.novel_series = rl_series
        info = c.series_first(4242)
        assert info and info["first_novel_id"] == 50001 \
            and info["chapter_count"] == 12 and seq4["n"] == 2, \
            f"series_first 限流重试失败: {info}, calls={seq4['n']}"
        print(f"{PASS_MARK} 限流识别：退避重试拿到数据，持续限流/404 不炸报告")

        # ---- 3.47c 新作/检索候选：自动补充"过于频繁"的标签为检索词（不联网）----
        # 语料 100 行（60 正 / 40 负，p0=0.6，中性带 [0.5,1.2]×p0 → 收藏率 [0.3,0.72]）：
        #   短篇 100/60（篇幅标记，现被 is_content_tag 排除）｜通用A/通用B 40/18（应入选）
        #   屏蔽名 20/8（中性带，验证屏蔽名显式排除）｜心头好 30/30（>上界，排除）
        #   讨厌词 30/3（<下界，排除）｜零收藏 25/0（lift=0，排除）
        #   罕见 10/6（在带内但 <min_support，排除）｜50users入り 40/18（徽章，排除）
        conn_e = db.connect(tmp / "easy.db")
        for i in range(60):
            tags = ["短篇", "心头好"] + (["通用A", "通用B", "50users入り"] if i < 18 else []) \
                + (["屏蔽名"] if i >= 52 else []) + (["罕见"] if i >= 54 else []) \
                + (["讨厌词"] if i >= 57 else [])
            db.upsert_novel(conn_e, fake_novel(60000 + i, tags, 701),
                            label=1, label_source="bookmark_public")
        for i in range(40):
            tags = ["短篇"] + (["通用A", "50users入り"] if i < 22 else []) \
                + (["通用B"] if i >= 18 else []) + (["屏蔽名"] if i < 12 else []) \
                + (["讨厌词"] if i < 27 else []) + (["零收藏"] if i < 25 else []) \
                + (["罕见"] if i >= 36 else [])
            db.upsert_novel(conn_e, fake_novel(61000 + i, tags, 801),
                            label=0, label_source="new_unbookmarked")
        conn_e.commit()
        rows_a = db.load_labeled(conn_e, exclude_blocked=True, blocked_tags=[])
        assert len(rows_a) == 100, f"语料行数错误: {len(rows_a)}"
        cc = {"easy_negative_auto_tags": 5, "easy_negative_auto_ratio": 0.2,
              "easy_negative_auto_min_support": 20, "easy_negative_auto_max_lift": 1.2,
              "easy_negative_auto_min_lift": 0.5}
        got = collect_data.auto_negative_tags(rows_a, {"collect": cc}, [])
        assert got == ["通用A", "通用B", "屏蔽名"], f"自动检索词挑选错误: {got}"
        assert collect_data.auto_negative_tags(rows_a, {"collect": cc}, []) == got, \
            "同一输入两次结果应同序（确定性）"
        got2 = collect_data.auto_negative_tags(
            rows_a, {"collect": dict(cc, easy_negative_auto_tags=2)}, [])
        assert got2 == ["通用A", "通用B"], f"n_auto 截断错误: {got2}"
        # 小语料冷启动：N=10 时 ratio×N=2 没有意义，min_support=20 应挡住全部
        # （load_labeled 走 label 索引不保证行序，按 novel_id 显式取前 10 部正样本）
        rows_small = [r for r in rows_a if 60000 <= r["novel_id"] < 60010]
        assert len(rows_small) == 10
        assert collect_data.auto_negative_tags(
            rows_small, {"collect": cc}, []) == [], "小语料应被 min_support 挡住"
        got3 = collect_data.auto_negative_tags(
            rows_small, {"collect": dict(cc, easy_negative_auto_min_support=1)}, [])
        assert got3 == ["心头好", "通用A", "通用B"], \
            f"降低 min_support 后应放行（证明上一步是下限在起作用）: {got3}"
        # 屏蔽标签名显式排除：blocked_tags_as_negatives=true 时屏蔽作品进统计，
        # 屏蔽名本身（在带内）也不能入选
        got4 = collect_data.auto_negative_tags(rows_a, {"collect": cc}, ["屏蔽名"])
        assert got4 == ["通用A", "通用B"], f"屏蔽名应被显式排除: {got4}"
        rows_l = db.load_labeled(conn_e, exclude_blocked=True, blocked_tags=["屏蔽名"])
        assert len(rows_l) == 80 and "屏蔽名" not in \
            collect_data.auto_negative_tags(rows_l, {"collect": cc}, ["屏蔽名"]), \
            "屏蔽作品应被剔除且屏蔽名不入候选"

        def _words(manual, n_auto, rows=None, blocked=None):
            cfg_e = deepcopy(cfg)
            cfg_e["collect"]["easy_negative_words"] = manual
            cfg_e["collect"]["easy_negative_auto_tags"] = n_auto
            return collect_data.easy_negative_search_words(
                cfg_e, rows_a if rows is None else rows, blocked or [])

        assert _words(["短篇"], 3) == ["短篇", "通用A", "通用B", "屏蔽名"], \
            "检索词池合并错误（手写词在前、自动词去重）"
        assert _words(["短篇"], 0) == ["短篇"], "auto=0 应关闭自动补充"
        assert _words([], 3) == ["通用A", "通用B", "屏蔽名"], \
            "无手写词时全部自动补充（合格标签不足 n_auto 时有多少给多少）"
        conn_e.close()
        print(f"{PASS_MARK} 新作/检索候选：自动补充高频通用标签为检索词"
              "（中性带+支持度下限+确定性；心头好/讨厌词/徽章/屏蔽名均排除）")

        # ---- 3.48 稍后再看：web_client.marker_add 走网页版 rpc_marker.php（不联网）----
        from core import web_client

        class _FakeJar:
            def __init__(self):
                self._d = {}
            def set(self, k, v, domain=None):
                self._d[k] = v
            def get(self, k, default=None):
                return self._d.get(k, default)

        class _FakeResp:
            def __init__(self, status, text):
                self.status_code, self.text = status, text
            def json(self):
                return json.loads(self.text)

        class _FakeSession:
            def __init__(self, home_text=None):
                self.cookies = _FakeJar()
                self.proxies = {}
                self.posts = []
                # 新版 pixiv 的登录页：token 在转义内联 JSON 里，不再有 tt cookie
                self.home_text = home_text if home_text is not None else (
                    '<script>x={\\"api\\":{\\"token\\":\\"tok:abc123\\"}}</script>'
                    '<script id="__NEXT_DATA__">{"userId":"77"}</script>')
            def get(self, url, **kw):
                return _FakeResp(200, self.home_text)
            def post(self, url, data=None, headers=None, timeout=None):
                self.posts.append({"url": url, "data": dict(data or {}),
                                   "headers": dict(headers or {})})
                return _FakeResp(200, '{"error":false,"page":1}')

        fake_sess = _FakeSession()
        orig_session = web_client.requests.Session
        orig_sleep = web_client.time.sleep
        web_client.requests.Session = lambda: fake_sess
        web_client.time.sleep = lambda s: None
        try:
            res = web_client.marker_add("sessid-x", 99999, user_id=88)
        finally:
            web_client.requests.Session = orig_session
            web_client.time.sleep = orig_sleep
        assert fake_sess.cookies.get("PHPSESSID") == "sessid-x", "PHPSESSID 未写入会话"
        p = fake_sess.posts[0]
        assert p["url"] == web_client.MARKER_URL, f"端点错误: {p['url']}"
        # u_id 必须取网页登录态里的 userId（77），而不是入参 88（账号可能不同→400）
        assert p["data"] == {"mode": "save", "i_id": 99999, "u_id": 77, "page": 1}, \
            f"rpc_marker.php 表单参数错误（page=1 添加/u_id 取页面值）: {p}"
        assert isinstance(p["data"], dict) and "page" in p["data"], \
            "必须用表单体（JSON 体会被服务端静默忽略）"
        assert p["headers"].get("x-csrf-token") == "tok:abc123", \
            f"缺少 x-csrf-token（应从登录页内联 JSON 提取）: {p['headers']}"
        assert p["headers"].get("x-user-id") == "77", f"x-user-id 应为页面 userId: {p['headers']}"
        assert res.get("error") is False, f"成功响应应原样返回: {res}"

        # 页面取不到 userId 时用入参兜底；入参也缺 → 不发请求直接失败
        sess_no_uid = _FakeSession(
            home_text='<script>x={\\"api\\":{\\"token\\":\\"tok:abc123\\"}}</script>')
        web_client.requests.Session = lambda: sess_no_uid
        web_client.time.sleep = lambda s: None
        try:
            web_client.marker_add("sessid-x", 99999, user_id=88)
            none_uid = web_client.marker_add("sessid-x", 99999)
        finally:
            web_client.requests.Session = orig_session
            web_client.time.sleep = orig_sleep
        assert sess_no_uid.posts[0]["data"]["u_id"] == 88, "无页面 userId 时应用入参兜底"
        assert none_uid is None, "无任何 user_id 时不应发请求"

        class _FailSession(_FakeSession):
            def post(self, url, **kw):
                return _FakeResp(400, '{"error":true,"message":"不正确的请求。","body":[]}')

        fs2 = _FailSession()
        web_client.requests.Session = lambda: fs2
        web_client.time.sleep = lambda s: None
        try:
            res2 = web_client.marker_add("sessid-x", 99999, user_id=88, page=0)
        finally:
            web_client.requests.Session = orig_session
            web_client.time.sleep = orig_sleep
        assert res2 is None, "pixiv 报错（如 u_id 不匹配）时应返回 None"

        # JSON 体的空 200 是假成功：无 page 字段必须判定为失败
        class _EmptySession(_FakeSession):
            def post(self, url, **kw):
                return _FakeResp(200, '')

        fs3 = _EmptySession()
        web_client.requests.Session = lambda: fs3
        web_client.time.sleep = lambda s: None
        try:
            res3 = web_client.marker_add("sessid-x", 99999, user_id=88)
        finally:
            web_client.requests.Session = orig_session
            web_client.time.sleep = orig_sleep
        assert res3 is None, "空 200 响应（JSON 体假成功）应判为失败"
        print(f"{PASS_MARK} 稍后再看：marker_add 走 POST /novel/rpc_marker.php"
              "（page=1 添加 / 0 删除，x-csrf-token 自动提取）")

        # ---- 3.47b 语言过滤：抓取只保留中文作品 ----
        from core.langfilter import is_chinese, keep_novel
        assert is_chinese({"title": "测试小说", "caption": "这是中文简介"})
        assert is_chinese({"title": "【咒术回战】五条悟之死",
                           "caption": "原作：鬼滅の刃，OOC 注意，雷点自避"}), \
            "简介引用日文原名的中文作品不应被误杀"
        assert is_chinese({"title": "哨向同人集",
                           "caption": "原作：鬼滅の刃 / ヒロアカ，无CP，OOC注意"}), \
            "短简介引用多个日文原名也不应误杀"
        assert not is_chinese({"title": "ようこそ！", "caption": "日本語の小説です。"})
        assert not is_chinese({"title": "novel", "caption": "This is an English novel."})
        assert not is_chinese({"title": "東京喰種:re",
                               "caption": "二次創作です、よろしくお願いします！"})
        assert not is_chinese({"title": "ﾃｽﾄ小説", "caption": ""}), "半角片假名也应识别"
        assert is_chinese({"title": "", "caption": ""}), "标题简介全空无法判定，应保留"
        # 标题假名规则：简介为空时比例规则没有分母，只能靠标题本身判
        assert not is_chinese({"title": "あるTS兵の誕生", "caption": ""}), \
            "标题 3 个平假名 + 空简介，应判日文（否则会进新作采样榜单前排）"
        assert not is_chinese({"title": "少年戦士ジリオン最大の危機第６話",
                               "caption": "第６話です"}), \
            "标题平假名+片假名混用，应判日文"
        assert not is_chinese({"title": "甘い甘いキス100％", "caption": ""}), \
            "标题 2 个平假名，无中文标签时应判日文"
        # 中文语种标签翻案：中文作者爱用日文原题，但会挂 中文 标签
        assert is_chinese({"title": "甘い甘いキス100％", "caption": "",
                           "tags": [{"name": "中文"}, {"name": "R-18"}]}), \
            "挂了中文语种标签的作品不能被假名规则误杀"
        assert is_chinese({"title": "甘い甘いキス100％", "caption": "",
                           "tags": ["中國語"]}), "库内字符串形态的标签也要认"
        # 残留缺口：标题只有 1 个平假名、简介又被片假名稀释时判不出来
        # （真实案例：「俺の仔猫」/「バンガゼ裏小説」）。单个 の 与「鬼滅の刃」
        # 这类中文引用无法区分，宁可放过——这类残留约占 new_recent 候选的 0.5%
        assert is_chinese({"title": "俺の仔猫", "caption": "バンガゼ裏小説"}), \
            "单个 の 与「鬼滅の刃」这类引用无法区分，宁可放过"
        assert keep_novel({"title": "ようこそ", "caption": "日本語です。",
                           "is_bookmarked": True}), "已收藏作品无条件保留"
        print(f"{PASS_MARK} 语言过滤：中文/引用日文原名的中文保留，日文英文剔除"
              f"（含标题假名规则 + 中文语种标签翻案）")

        c_lang = PixivClient({"proxy": "", "request_delay_min": 0, "request_delay_max": 0})
        assert c_lang.only_chinese, "only_chinese 应默认开启"
        lang_feed = [
            {"id": 61001, "title": "中文作品", "caption": "简介"},
            {"id": 61002, "title": "ようこそ", "caption": "日本語の小説です。"},
            {"id": 61003, "title": "English only", "caption": "no cjk"},
            {"id": 61004, "title": "日本語の作品", "caption": "日本語です。",
             "is_bookmarked": True},
        ]

        def fake_rec_lang(**kw):
            class R:
                novels = lang_feed
                next_url = None
            return R()

        c_lang.api.novel_recommended = fake_rec_lang
        got_lang = [int(n["id"]) for n in c_lang.recommended(max_pages=1)]
        assert got_lang == [61001, 61004], \
            f"推荐流语言过滤错误（应只留中文+已收藏）: {got_lang}"
        c_all = PixivClient({"proxy": "", "request_delay_min": 0, "request_delay_max": 0,
                             "collect": {"only_chinese": False}})
        c_all.api.novel_recommended = fake_rec_lang
        assert [int(n["id"]) for n in c_all.recommended(max_pages=1)] == \
            [61001, 61002, 61003, 61004], "关闭 only_chinese 后不应过滤"

        # 整页日文不算"停滞"：翻页要继续到有中文的一页
        lang_pages = ([{"id": 62001, "title": "ようこそ", "caption": "日本語の小説です。"}],
                      [{"id": 62002, "title": "中文作品", "caption": "简介"}])

        def fake_seq(**kw):
            class R:
                novels = lang_pages[1 if kw else 0]
                next_url = None if kw else \
                    "https://app-api.pixiv.net/v1/novel/recommended?offset=30"
            return R()

        c_lang.api.novel_recommended = fake_seq
        got_seq = [int(n["id"]) for n in c_lang.recommended(max_pages=2)]
        assert got_seq == [62002], f"日文页不应中断翻页: {got_seq}"
        print(f"{PASS_MARK} 客户端语言过滤：推荐流只留中文（已收藏除外），整页日文不中断翻页")

        # ---- 3.47c 语言过滤跳过明细落盘（人工复核误判用）----
        from core.langfilter import filter_feed
        skip_path = tmp / "skipped_lang.json"
        assert skip_path.exists(), "语言过滤跳过明细文件未生成"
        works = json.loads(skip_path.read_text(encoding="utf-8"))["works"]
        by_id = {w["novel_id"]: w for w in works}
        assert sorted(by_id) == [61002, 61003, 62001], \
            f"明细应只含被过滤的日文/英文作品: {sorted(by_id)}"
        w1 = by_id[61002]
        assert w1["title"] == "ようこそ" and w1["channels"] == ["recommended"] \
            and w1["times"] == 1 and w1["reason"] \
            and "show.php?id=61002" in w1["url"], f"明细字段不完整: {w1}"
        # 同一作品跨通道去重合并（times/channels/runs 累加），不产生重复条目
        hist_feed = [{"id": 61002, "title": "ようこそ", "caption": "日本語の小説です。"},
                     {"id": 63001, "title": "テスト", "caption": "日本語の作品です。",
                      "user": {"id": 7, "name": "作者"}}]
        assert list(filter_feed(iter(hist_feed), channel="history", run_id="R1")) == [], \
            "filter_feed 应滤掉日文作品并记明细"
        works2 = json.loads(skip_path.read_text(encoding="utf-8"))["works"]
        by_id2 = {w["novel_id"]: w for w in works2}
        assert sorted(by_id2) == [61002, 61003, 62001, 63001], \
            f"新作品应新增条目，旧作品应去重: {sorted(by_id2)}"
        w2 = by_id2[61002]
        assert w2["times"] == 2 and w2["channels"] == ["history", "recommended"] \
            and w2["runs"] == ["R1"], f"跨通道去重合并失败: {w2}"
        assert by_id2[63001]["user_name"] == "作者" \
            and by_id2[63001]["channels"] == ["history"], \
            f"新条目字段不完整: {by_id2[63001]}"
        print(f"{PASS_MARK} 语言过滤跳过明细：落盘 data/skipped_lang.json"
              "（标题/依据/链接/通道/批次，跨通道去重合并）")

        # ---- 3.47d 字数过滤：低于 collect.min_text_length 的短篇不入库 ----
        from core.langfilter import skip_reason
        assert keep_novel({"title": "中文短篇", "caption": "简介", "text_length": 1499,
                           "is_bookmarked": True}, min_text_length=1500), \
            "已收藏短篇无条件保留（收藏语义优先于字数过滤）"
        assert not keep_novel({"title": "中文短篇", "caption": "简介", "text_length": 1499},
                              min_text_length=1500), "不足 1500 字应被过滤"
        assert keep_novel({"title": "中文作品", "caption": "简介", "text_length": 1500},
                          min_text_length=1500), "恰好 1500 字应保留（少于才过滤）"
        assert keep_novel({"title": "中文作品", "caption": "简介"}, min_text_length=1500), \
            "字数未知（字段缺失/0）不误杀"
        assert skip_reason({"title": "中文短篇", "caption": "简介", "text_length": 800},
                           only_chinese=False, min_text_length=1500).startswith(
            "字数 800 < 1500"), "字数丢弃依据复算错误"
        # 系列作品不受字数限制：单章 800 字的系列仍要保留（否则会断掉追更）
        assert keep_novel({"title": "中文系列第3章", "caption": "简介", "text_length": 800,
                           "series": {"id": 77, "title": "某系列"}},
                          min_text_length=1500), "系列作品不应被字数过滤"
        assert keep_novel({"title": "中文系列第3章", "caption": "简介", "text_length": 300,
                           "series": {"title": "只有标题也算系列"}},
                          min_text_length=1500), "series 只有 title 时也应视为系列"
        assert not keep_novel({"title": "中文单篇", "caption": "简介", "text_length": 800,
                               "series": {}}, min_text_length=1500), \
            "series 为空 dict（单篇）仍应被字数过滤"
        assert not keep_novel({"title": "中文单篇", "caption": "简介", "text_length": 800,
                               "series": None}, min_text_length=1500), \
            "series 为 None（单篇）仍应被字数过滤"
        # 系列的可选下限（min_text_length_series，默认 0 = 完全不筛）：
        # 用来挡「作者的话」「新书公告」这类几十字的占位章
        _s_short = {"title": "中文系列作者的话", "caption": "简介", "text_length": 60,
                    "series": {"id": 5, "title": "某系列"}}
        assert keep_novel(_s_short, min_text_length=1000), "默认不筛系列（哪怕 60 字）"
        assert not keep_novel(_s_short, min_text_length=1000, min_text_length_series=300), \
            "设了系列下限后，占位章应被挡掉"
        assert keep_novel({"title": "中文系列第2章", "caption": "简介", "text_length": 600,
                           "series": {"id": 5, "title": "某系列"}},
                          min_text_length=1000, min_text_length_series=300), \
            "正常章节（600 字）不受系列下限影响"
        assert skip_reason(_s_short, only_chinese=False, min_text_length=1000,
                           min_text_length_series=300).endswith("（系列占位章）"), \
            "系列下限的丢弃依据说明错误"
        # 语言过滤对系列照常生效：它判的是"这门语言你读不读"，与篇幅无关
        assert not keep_novel({"title": "ようこそ", "caption": "日本語の小説です。",
                               "text_length": 800, "series": {"id": 9, "title": "系列"}},
                              min_text_length=1500), "系列作品不豁免语言过滤"
        # 网页版阅读历史的对象没有 series 字段，若接口给了 seriesId/seriesTitle 要带上，
        # 否则系列短章会被字数过滤误杀
        from core.web_client import _norm_novel
        _n_web = _norm_novel({"id": 65001, "title": "中文系列第2章", "textLength": 800,
                              "seriesId": 88, "seriesTitle": "某系列"})
        assert _n_web["series"] == {"id": 88, "title": "某系列"}, _n_web
        assert keep_novel(_n_web, min_text_length=1000), "网页版系列的短章也应豁免字数过滤"
        assert _norm_novel({"id": 65002, "title": "中文单篇",
                            "textLength": 800})["series"] is None, \
            "网页版没有系列信息时应视为单篇"
        assert keep_novel({"title": "ようこそ", "caption": "日本語の小説です。",
                           "text_length": 3000}, only_chinese=False,
                          min_text_length=1500), \
            "关闭语言过滤后日文长篇应保留（两项过滤相互独立）"
        assert not keep_novel({"title": "ようこそ", "caption": "日本語の小説です。",
                               "text_length": 800}, only_chinese=False,
                              min_text_length=1500), \
            "关闭语言过滤后日文短篇仍应因字数被过滤"

        c_len = PixivClient({"proxy": "", "request_delay_min": 0, "request_delay_max": 0,
                             "collect": {"min_text_length": 1500}})
        len_feed = [
            {"id": 64001, "title": "中文长篇", "caption": "简介", "text_length": 5000},
            {"id": 64002, "title": "中文短篇", "caption": "简介", "text_length": 800},
            {"id": 64003, "title": "中文短收藏", "caption": "简介", "text_length": 500,
             "is_bookmarked": True},
            {"id": 64004, "title": "ようこそ", "caption": "日本語の小説です。",
             "text_length": 800},
            # 系列作品：单章 800 字也保留（追更不能断）
            {"id": 64005, "title": "中文系列第3章", "caption": "简介", "text_length": 800,
             "series": {"id": 77, "title": "某系列"}},
        ]

        def fake_rec_len(**kw):
            class R:
                novels = len_feed
                next_url = None
            return R()

        c_len.api.novel_recommended = fake_rec_len
        got_len = [int(n["id"]) for n in c_len.recommended(max_pages=1)]
        assert got_len == [64001, 64003, 64005], \
            f"推荐流字数过滤错误（应只留达标作品+已收藏短篇+系列短章）: {got_len}"
        c_len2 = PixivClient({"proxy": "", "request_delay_min": 0, "request_delay_max": 0,
                              "collect": {"only_chinese": False,
                                          "min_text_length": 1500}})
        c_len2.api.novel_recommended = fake_rec_len
        assert [int(n["id"]) for n in c_len2.recommended(max_pages=1)] == [64001, 64003, 64005], \
            "关闭语言过滤后 800 字日文短篇仍应因字数被过滤（系列短章不受限）"

        got_ff = list(filter_feed(iter([dict(len_feed[1]), dict(len_feed[0])]),
                                  channel="history", run_id="R2",
                                  min_text_length=1500))
        assert [n["id"] for n in got_ff] == [64001], \
            "filter_feed 应滤掉不足字数的阅读历史作品并记明细"
        w_len = next(w for w in json.loads(
            skip_path.read_text(encoding="utf-8"))["works"] if w["novel_id"] == 64002)
        assert "字数" in w_len["reason"] and "history" in w_len["channels"], \
            f"字数过滤明细应含字数依据与来源通道: {w_len}"
        print(f"{PASS_MARK} 字数过滤：单篇不足字数不入库（系列豁免/收藏与未知字数保留，独立于语言过滤，明细含字数依据）")

        # ---- 3.47e 历史短篇清理 + 展示侧兜底 ----
        # 入库过滤只挡新数据：规则上线前抓到的短篇会一直躺在候选池里被反复推荐
        # （本机实测 210 部，全部是 2026-09-26 及更早入库的）。
        _now3 = datetime.now(timezone.utc).isoformat()
        _short = {"text_length": 600}
        _specs = [
            (66001, dict(_short), None, "recommended_recent"),          # 未标注短篇单篇 → 删
            (66002, {**_short, "series": True}, None, "recommended_recent"),  # 系列 → 留
            (66003, dict(_short), 1, "bookmark_public"),                # 收藏 → 留
            (66004, dict(_short), 0, "read_unbookmarked"),              # 已定案负样本 → 留
            (66005, {"text_length": 1200}, None, "recommended_recent"),  # 达标单篇 → 留
        ]
        for _nid, _kw, _lab, _src in _specs:
            db.upsert_novel(conn, fake_novel(_nid, ["奇幻"], 101, create_date=_now3, **_kw),
                            label=_lab, label_source=_src)
        conn.commit()
        assert db.purge_short_unlabeled(conn, 1000, dry_run=True) == 1, "试运行计数错误"
        assert db.purge_short_unlabeled(conn, 1000) == 1, "应只删 1 部未标注短篇单篇"
        _left = {r["novel_id"] for r in conn.execute(
            "SELECT novel_id FROM novels WHERE novel_id BETWEEN 66001 AND 66005")}
        assert _left == {66002, 66003, 66004, 66005}, \
            f"清理误删（系列/收藏/负样本必须保留）: {_left}"
        assert db.purge_short_unlabeled(conn, 1000) == 0, "清理应幂等"
        # 展示侧兜底：库里残留的短篇单篇不进候选池（min_text_length=0 时不做限制）
        db.upsert_novel(conn, fake_novel(66006, ["奇幻"], 101, create_date=_now3,
                                         text_length=600),
                        label=None, label_source="recommended_recent")
        conn.commit()
        _model = joblib.load(model_path)
        _pool_ids = {i["novel_id"] for i in
                     recommend.pending_recommend_items(conn, _model, [], {},
                                                       min_text_length=1000)}
        assert 66006 not in _pool_ids, "短篇单篇不该进候选池"
        _pool_all = {i["novel_id"] for i in
                     recommend.pending_recommend_items(conn, _model, [], {},
                                                       min_text_length=0)}
        assert 66006 in _pool_all, "关闭阈值时应进池（证明是阈值在起作用）"
        conn.execute("DELETE FROM novels WHERE novel_id BETWEEN 66001 AND 66006")
        conn.execute("DELETE FROM scores WHERE novel_id BETWEEN 66001 AND 66006")
        conn.commit()
        print(f"{PASS_MARK} 短篇清理：只删未标注的单篇（系列/收藏/负样本保留，幂等）；"
              "候选池按当前阈值兜底")

        # ---- 3.48 recommend 交互模式应启动反馈服务器（回归：feed 重赋值后仍能识别交互）----
        import webbrowser
        import recommend as rec_mod
        import server as srv_mod
        served = {}
        orig_client = rec_mod.PixivClient
        orig_serve = srv_mod.serve_blocking
        orig_urls = srv_mod.access_urls
        orig_open = webbrowser.open

        class _FakeClient:
            def __init__(self, cfg):
                self.user_id = 1

            def login(self):
                pass

            def recommended(self, pages):
                return iter([fake_novel(38001, ["奇幻", "战斗"], 101)])

            def search_novels(self, word, **kw):
                return iter([])

        rec_mod.PixivClient = _FakeClient
        srv_mod.access_urls = lambda port=None: [f"http://127.0.0.1:{port}/"]
        srv_mod.serve_blocking = \
            lambda port=None, db_path=None, report_path=None: served.update(ok=True)
        webbrowser.open = lambda *a, **k: False
        try:
            st_srv = rec_mod.main(cfg, db_path=db_path, model_path=model_path,
                                  open_browser=True)
        finally:
            rec_mod.PixivClient = orig_client
            srv_mod.serve_blocking = orig_serve
            srv_mod.access_urls = orig_urls
            webbrowser.open = orig_open
        assert served.get("ok") and st_srv["new"] == 1, \
            f"交互模式未启动反馈服务器: served={served}, stats={st_srv}"
        print(f"{PASS_MARK} recommend 交互模式：feed 未注入时正确启动反馈服务器")

        # ---- 3.48b 局域网地址终端二维码（可选依赖 qrcode，未装则优雅跳过）----
        qr = srv_mod.qr_text("http://192.168.1.5:8765/")
        if qr is None:
            print(f"{PASS_MARK} 二维码：未安装 qrcode 时返回 None（由调用方打印安装提示）")
        else:
            lines = [ln for ln in qr.splitlines() if ln.strip()]
            chars = {c for ln in lines for c in ln.strip()}
            assert chars <= {"█", " ", "▀", "▄"}, f"二维码出现异常字符: {chars}"
            assert len(lines) >= 15 and any("▀" in ln or "▄" in ln for ln in lines), \
                f"二维码应为半块字符渲染的多行输出: {len(lines)} 行"
            # 静区（边框）必须是浅色模块：invert=True 首行全为 █（前景色=深色终端的浅色）
            assert set(lines[0].strip()) == {"█"}, f"二维码静区极性错误: {lines[0]!r}"
            print(f"{PASS_MARK} 二维码：局域网地址渲染为终端半块字符（未装 qrcode 则优雅跳过）")

        # ---- 3.5 标签调权（boost_tags）：双向倍率 ----
        from recommend import apply_boost, normalize_boost, split_boost_tags
        assert abs(apply_boost(0.5, {"X": 3.0}, ["X"]) - 0.75) < 1e-9
        assert abs(apply_boost(0.5, {"X": 2.0, "Y": 3.0}, ["X", "Y"]) - 6 / 7) < 1e-9
        assert apply_boost(0.5, {"X": 3.0}, []) == 0.5
        # 减分：倍率 <1 必须真的把分数压下去（旧实现用 max(prob, ...) 夹回原分）
        assert abs(apply_boost(0.5, {"X": 0.5}, ["X"]) - 1 / 3) < 1e-9
        assert apply_boost(0.5, {"X": 0.4}, ["X"]) < 0.5
        assert apply_boost(0.9, {"X": 0.5}, ["X"]) < 0.9
        # 加减混合：倍率连乘，2.0 × 0.5 = 1 → 原分不变
        assert abs(apply_boost(0.5, {"X": 2.0, "Y": 0.5}, ["X", "Y"]) - 0.5) < 1e-9
        assert normalize_boost({"boost_tags": ["A", "B"], "boost_factor": 2.5}) == \
            {"A": 2.5, "B": 2.5}
        assert normalize_boost({"boost_tags": {"A": 3.0}}) == {"A": 3.0}
        assert normalize_boost({"boost_tags": {"A": 0.4}}) == {"A": 0.4}, "减分倍率必须被接受"
        assert normalize_boost({"boost_tags": [{"A": 3.0}, {"B": 5.0}]}) == ({"A": 3.0, "B": 5.0}), "字典列表写法应逐项合并（否则会变成假标签名）"
        assert normalize_boost({"boost_tags": {"A": 3.0, "bad": "high"}}) == {"A": 3.0}, "dict 写法的非法倍率应跳过并提示，而不是让推荐崩溃"
        # 0 / 负数会让 odds 归零或变号 → 必须拒绝（屏蔽请用 blocked_tags）
        assert normalize_boost({"boost_tags": {"A": 3.0, "Z": 0}}) == {"A": 3.0}, "倍率 0 应被拒绝"
        assert normalize_boost({"boost_tags": {"A": 3.0, "N": -2}}) == {"A": 3.0}, "负倍率应被拒绝"
        assert normalize_boost({"boost_tags": ["A"], "boost_factor": 0}) == {"A": 1.0}, \
            "boost_factor<=0 应退化为 1.0（无效果）而不是把分数清零"
        # 展示层方向拆分：加分/减分标签必须分开，否则被降权的作品会挂上 ★
        up, down = split_boost_tags({"A": 3.0, "B": 0.4, "C": 1.0}, ["A", "B", "C"])
        assert up == ["A"] and down == ["B"], f"方向拆分错误: {up} / {down}"
        print(f"{PASS_MARK} boost 赔率调权（加分/减分/混合/非法倍率容错）")

        # ---- 3.52 slate 多样性（MMR+作者配额）与分档 ----
        from recommend import apply_diversity, tier_for
        mk = lambda nid, score, tags, author="甲": {
            "novel_id": nid, "score": score, "tags": tags, "author": author}
        pool = [mk(1, 0.9, ["a", "b"]), mk(2, 0.85, ["a", "b"]),
                mk(3, 0.8, ["c"]), mk(4, 0.6, ["d"], author="乙")]
        picked = apply_diversity(pool, top_n=3, mmr_lambda=0.7, max_per_author=2)
        ids = [i["novel_id"] for i in picked]
        assert ids == [1, 3, 4], f"MMR 重排错误: {ids}"

        flood = [mk(11, 0.9, ["a"]), mk(12, 0.85, ["b"]), mk(13, 0.8, ["c"]),
                 mk(14, 0.6, ["d"], author="乙")]
        ids2 = [i["novel_id"] for i in
                apply_diversity(flood, top_n=3, mmr_lambda=0.7, max_per_author=2)]
        assert 14 in ids2 and ids2[:2] == [11, 12],             f"作者配额失效: {ids2}"
        assert all(
            sum(1 for i in picked if i["author"] == a) <= 2
            for a in {i["author"] for i in picked})

        assert [tier_for(x, [0.9, 0.5, 0.1]) for x in (0.9, 0.5, 0.1)] ==             ["强推", "可看", "略过"]
        assert [tier_for(x, [0.9, 0.9, 0.1]) for x in (0.9, 0.9, 0.1)] ==             ["强推", "强推", "略过"], "并列分数应取更优档（与线性扫描口径一致）"
        print(f"{PASS_MARK} slate 多样性：MMR 去冗余 + 同作者配额；分档 前20%强推/前50%可看")

        # ---- 3.53 探索位：中游分位带补进报告尾部，打破纯按分的反馈闭环 ----
        from recommend import exploration_items
        epool = [mk(100 + i, round(0.9 - i * 0.05, 4), ["t"]) for i in range(20)]
        epicks = exploration_items(epool, epool[:5], 2)
        # 20 部的 30%~70% 分位 = 第 6~14 名；头部 5 部已展示，应从第 6 名开始取
        assert [i["novel_id"] for i in epicks] == [105, 106], \
            f"探索位应取 30%~70% 分位带: {[i['novel_id'] for i in epicks]}"
        assert all(i.get("explore") for i in epicks), "探索项缺 explore 标记"
        assert not any(i.get("explore") for i in epool[:5]), "头部作品不应被标记为探索"
        # 分位带与已展示完全重叠（小池子）时不补，不重复展示
        small = [mk(200 + i, 0.5, ["t"]) for i in range(4)]
        assert exploration_items(small, small, 2) == [], "分位带全部已展示时应返回空"
        _exp = dict(rec_items[0])
        _exp["explore"] = True
        html_exp = recommend.render_report(cfg, [_exp], [], 0, None)
        html_exp_m = recommend.render_report(cfg, [_exp], [], 0, None, mobile=True)
        assert "🧪 探索" in html_exp and "🧪 探索" in html_exp_m, \
            "报告未渲染探索位徽章（电脑版/手机版）"
        print(f"{PASS_MARK} 探索位：中游分位带补进报告尾部并渲染徽章（电脑版+手机版）")

        assert "days_since_publish" not in features.FEATURE_COLUMNS,             "时间混淆特征应已移除"
        print(f"{PASS_MARK} 评分特征已移除发布时间（老化逻辑不受影响）")

        # ---- 系列/简介特征 ----
        rec = db.parse_novel(fake_novel(47001, ["奇幻"], 101, series=True))
        assert rec["series_title"] == "某系列"
        sl = db.series_like_counts(conn)
        assert isinstance(sl, dict)
        X_f = features.build_frame([rec], set(), series_likes={"某系列": 3})
        assert X_f["series_likes"].iloc[0] == 3.0, "同系列加分未生效"
        assert X_f["series_likes"].iloc[0] >= 0 and "caption" in X_f.columns
        cap = features.clean_caption("<br>测试<b>简介</b>  第二行")
        assert cap == "测试 简介 第二行", f"简介清洗错误: {cap!r}"
        X_n = features.build_frame([rec], set())
        assert X_n["series_likes"].iloc[0] == 0.0, "未传映射时应为 0"
        print(f"{PASS_MARK} 系列/简介特征：同系列已收藏数=3、caption 清洗入列")

        # ---- 比值特征与作者收藏数：线性模型学不出的交互直接入模 ----
        rec_r = db.parse_novel(fake_novel(48301, ["奇幻"], 101, text_length=2000,
                                          total_bookmarks=100, total_view=5000))
        X_r2 = features.build_frame([rec_r], set(), series_likes={"某系列": 2},
                                    author_likes={"101": 7, "999": 1})
        assert X_r2["bookmark_density"].iloc[0] == 0.05, \
            f"收藏密度错误: {X_r2['bookmark_density'].iloc[0]}"
        assert X_r2["view_bookmark_rate"].iloc[0] == 0.02, \
            f"收藏转化率错误: {X_r2['view_bookmark_rate'].iloc[0]}"
        assert X_r2["author_likes"].iloc[0] == 7.0, "作者收藏数未生效"
        assert features.build_frame([rec_r], set())["author_likes"].iloc[0] == 0.0, \
            "未传映射时作者收藏数应为 0"
        # 分母为 0 不炸：无浏览/无字数按分母下限 1.0 退化，不产生除零
        rec_z = db.parse_novel(fake_novel(48302, ["奇幻"], 101, text_length=0,
                                          total_bookmarks=30, total_view=0))
        X_z = features.build_frame([rec_z], set())
        assert X_z["view_bookmark_rate"].iloc[0] == 30.0 \
            and X_z["bookmark_density"].iloc[0] == 30.0, "分母为 0 时应按 1.0 退化"
        # 行内版作者收藏数统计（时间切分防泄漏用）：只数正样本
        alr = features.author_like_counts_from_rows(
            [{"label": 1, "user_id": 101}, {"label": 1, "user_id": 101},
             {"label": 0, "user_id": 101}, {"label": 1, "user_id": 102}])
        assert alr == {"101": 2, "102": 1}, f"作者收藏数统计错误: {alr}"
        alc = db.author_like_counts(conn)
        assert alc.get("101", 0) >= 1, "db.author_like_counts 未统计到收藏作者"
        print(f"{PASS_MARK} 比值/个性化特征：收藏密度=0.05、转化率=0.02、作者收藏数=7"
              "（分母 0 退化、未传映射为 0）")

        # ---- 标签对（共现）特征：组合信号显式成词，tag_pair_min_df 开关 ----
        _dp = "2025-06-01T00:00:00+09:00"
        rows_pair = [
            {"label": 1, "user_id": 301, "user_name": "作者",
             "tags": json.dumps(["催眠", "洗脑"]), "text_length": 100,
             "total_bookmarks": 10, "total_view": 10, "create_date": _dp},
            {"label": 1, "user_id": 302, "user_name": "作者",
             "tags": json.dumps(["催眠", "洗脑"]), "text_length": 100,
             "total_bookmarks": 10, "total_view": 10, "create_date": _dp},
            {"label": 0, "user_id": 303, "user_name": "作者",
             "tags": json.dumps(["校园"]), "text_length": 100,
             "total_bookmarks": 10, "total_view": 10, "create_date": _dp},
            {"label": 0, "user_id": 304, "user_name": "作者",
             "tags": json.dumps(["催眠"]), "text_length": 100,
             "total_bookmarks": 10, "total_view": 10, "create_date": _dp},
        ]
        X_pair = features.build_frame(rows_pair, set())
        assert X_pair["tag_pairs_str"].iloc[0] == "催眠\x1e洗脑", \
            f"标签对构造错误: {X_pair['tag_pairs_str'].iloc[0]!r}"
        pipe_pair = features.build_pipeline({"model": "logreg", "tag_pair_min_df": 2})
        pipe_pair.fit(X_pair, [1, 1, 0, 0])
        pos_pair, _ = features.taste_profile(pipe_pair, rows_pair, top_pos=50, top_neg=0)
        assert any(n.startswith("标签对:") for n, _ in pos_pair), \
            f"标签对特征未入模: {pos_pair[:5]}"
        # 0 = 关闭：管道不含 tag_pairs 块
        pipe_off = features.build_pipeline({"model": "logreg", "tag_pair_min_df": 0})
        assert "tag_pairs" not in {t[0] for t in pipe_off.named_steps["prep"].transformers}, \
            "tag_pair_min_df=0 应关闭标签对特征"
        print(f"{PASS_MARK} 标签对特征：共现显式成词入模（tag_pair_min_df 开关，0 关闭）")

        # ---- users入り 人气徽章：不进内容标签，单独作数值特征 ----
        rec_b = db.parse_novel(fake_novel(
            48001, ["オリジナルR-18小説100users入り", "纯爱"], 101))
        X_b = features.build_frame([rec_b], set())
        assert X_b["users_badge"].iloc[0] == 100.0, f"徽章阈值未提取: {X_b['users_badge'].iloc[0]}"
        toks = X_b["tags_str"].iloc[0].split(features.TAG_SEP)
        assert "オリジナルR-18小説100users入り" not in toks and "纯爱" in toks,             f"徽章应从内容标签中剔除: {toks}"
        cands_b = train.high_value_tag_candidates(
            [{"label": 1, "label_source": "bookmark_public",
              "tags": json.dumps(["100users入り"])},
             {"label": 1, "label_source": "bookmark_public",
              "tags": json.dumps(["100users入り"])}],
            min_pos=1, min_total=1)
        assert all("users入り" not in t for t, *_ in cands_b),             f"人气徽章不应进高价值候选: {cands_b}"
        print(f"{PASS_MARK} users入り 徽章：不进内容标签/候选，阈值单独作为热度特征")

        # ---- 続編希望 等读者愿望标签：同属"非内容标签"，另作 wish_badge 特征 ----
        assert not features.is_content_tag("続編希望"), "続編希望 不应算内容标签"
        assert features.is_content_tag("純愛"), "普通内容标签不应被愿望标签规则误伤"
        rec_w = db.parse_novel(fake_novel(48101, ["続編希望", "纯爱"], 101))
        X_w = features.build_frame([rec_w], set())
        assert X_w["wish_badge"].iloc[0] == 1.0, \
            f"wish_badge 未提取: {X_w['wish_badge'].iloc[0]}"
        toks_w = X_w["tags_str"].iloc[0].split(features.TAG_SEP)
        assert "続編希望" not in toks_w and "纯爱" in toks_w, \
            f"続編希望 混进了内容标签: {toks_w}"
        X_w0 = features.build_frame(
            [db.parse_novel(fake_novel(48102, ["纯爱"], 101))], set())
        assert X_w0["wish_badge"].iloc[0] == 0.0, "无愿望标签时 wish_badge 应为 0"
        cands_w = train.high_value_tag_candidates(
            [{"label": 1, "label_source": "bookmark_public",
              "tags": json.dumps(["続編希望"])}] * 2, min_pos=1, min_total=1)
        assert all("続編希望" not in t for t, *_ in cands_w), \
            f"続編希望 不应进高价值候选: {cands_w}"
        tags_w = subscribe.resolve_tags(
            {"tags": ["続編希望", "纯爱"], "auto_from_boost": 1, "min_factor": 1.0,
             "from_train": 1, "from_taste": 1},
            {"続編希望": 2.0, "奇幻": 1.5}, train_tags=["続編希望", "校园"],
            taste_tags=["続編希望", "恋爱"])
        assert "続編希望" not in tags_w and "纯爱" in tags_w and "奇幻" in tags_w, \
            f"続編希望 混进订阅标签（四个来源都应过滤）: {tags_w}"
        print(f"{PASS_MARK} 続編希望：非内容标签（不进 tags_str/高价值候选/订阅源），"
              "另作 wish_badge 特征")

        # R-18 / R-18G 是年龄分级标记，不是内容题材（与徽章/愿望标签同类）：
        # 不进 tags_str、订阅源与候选，分级信息由独立的 r18 特征承载
        assert not features.is_content_tag("R-18") \
            and not features.is_content_tag("R-18G"), "分级标记不应算内容标签"
        assert not features.is_content_tag("R18"), "R18 变体写法也要识别"
        assert features.is_content_tag("R-18x"), "以 R-18 开头的题材标签不应误伤"
        rec_r = db.parse_novel(fake_novel(48201, ["R-18", "纯爱"], 101))
        assert rec_r["r18"] == 1, "R-18 作品仍应标为 r18 特征"
        X_r = features.build_frame([rec_r], set())
        toks_r = X_r["tags_str"].iloc[0].split(features.TAG_SEP)
        assert "R-18" not in toks_r and "纯爱" in toks_r, \
            f"R-18 混进内容标签: {toks_r}"
        assert X_r["r18"].iloc[0] == 1, "r18 特征丢失"
        assert db.parse_novel(fake_novel(48202, ["R18", "奇幻"], 101))["r18"] == 1, \
            "R18 变体应识别为 r18"
        tags_r = subscribe.resolve_tags(
            {"tags": ["R-18", "纯爱"], "auto_from_boost": 1, "min_factor": 1.0,
             "from_train": 1, "from_taste": 0},
            {"R-18": 3.0, "奇幻": 2.0}, train_tags=["R-18", "校园"])
        assert "R-18" not in tags_r and "纯爱" in tags_r and "奇幻" in tags_r, \
            f"R-18 混进订阅标签: {tags_r}"
        print(f"{PASS_MARK} R-18/R-18G：年龄分级标记（非内容标签，兼容 R18 写法），"
              "不进 tags_str/订阅源/候选，分级由 r18 特征承载")

        # 元数据标记（语言/篇幅/原创/时代设定）不是内容题材；配置可追加自己的
        for _t in ("中國語", "創作", "現代", "短編", "オリジナル", "長編", "完結"):
            assert not features.is_content_tag(_t), f'{_t} 应算元数据标记'
        assert features.is_content_tag("NTR") and features.is_content_tag("純愛"), \
            "真题材标签不应被元数据规则误伤"
        features.set_non_content_tags(["自定义标记"])
        assert not features.is_content_tag("自定义标记"), "配置追加的非内容标签未生效"
        assert features.is_content_tag("純愛"), "追加不应影响其他标签"
        features.set_non_content_tags([])     # 复位，避免影响后续断言
        assert features.is_content_tag("自定义标记"), "复位失败"
        print(f"{PASS_MARK} 元数据标记：语言/篇幅/原创/时代（中國語/創作/現代/短編 等）"
              "不算内容标签，train.non_content_tags 可追加")

        cfg_boost = deepcopy(cfg)
        cfg_boost["recommend"]["boost_tags"] = ["校园"]  # 负样本侧标签，效果可观察
        feed_boost = [fake_novel(31001, ["校园", "日常"], 201)]
        recommend.main(cfg_boost, db_path=db_path, model_path=model_path,
                       feed=feed_boost, open_browser=False)
        report_b = (tmp / "report.html").read_text(encoding="utf-8")
        # 高价值标签不再单独占一个徽章（每张卡都有徽章时等于没有信息），
        # 改为在对应标签 chip 上加 ★ 前缀 + tag--boost 样式，鼠标悬停看说明
        assert 'class="tag tag--boost"' in report_b and ">★ 校园<" in report_b, \
            "报告未把高价值标签标在 chip 上"
        s_boost = conn.execute("SELECT score FROM scores WHERE novel_id=31001").fetchone()["score"]

        conn.execute("DELETE FROM scores WHERE novel_id=31001")
        conn.commit()
        recommend.main(cfg, db_path=db_path, model_path=model_path,
                       feed=feed_boost, open_browser=False)
        s_plain = conn.execute("SELECT score FROM scores WHERE novel_id=31001").fetchone()["score"]
        assert s_boost > s_plain, f"boost 未生效：加权后 {s_boost} 未高于原始 {s_plain}"
        print(f"{PASS_MARK} boost 生效：加权 {s_boost:.4f} > 原始 {s_plain:.4f}，"
              "命中标签在卡片上带 ★ 标记")

        # 减分方向：倍率 <1 必须真的压低分数，并在卡片上标 ↓（不是 ★）
        cfg_pen = deepcopy(cfg)
        cfg_pen["recommend"]["boost_tags"] = {"校园": 0.4}
        feed_pen = [fake_novel(31003, ["校园", "日常"], 201)]
        recommend.main(cfg_pen, db_path=db_path, model_path=model_path,
                       feed=feed_pen, open_browser=False)
        s_pen = conn.execute("SELECT score FROM scores WHERE novel_id=31003").fetchone()["score"]
        report_p = (tmp / "report.html").read_text(encoding="utf-8")
        assert s_pen < s_plain, f"降权未生效：降权后 {s_pen} 未低于原始 {s_plain}"
        assert 'class="tag tag--penalty"' in report_p and ">↓ 校园<" in report_p, \
            "报告未把降权标签标在 chip 上（或被误标成 ★）"
        print(f"{PASS_MARK} 降权生效：降权 {s_pen:.4f} < 原始 {s_plain:.4f}，"
              "命中标签在卡片上带 ↓ 标记")
        conn.execute("DELETE FROM scores WHERE novel_id=31003")
        conn.commit()

        # ---- 报告页信息设计：标签分层 / 分档口径 / 「命中」解释 / 折叠 ----
        _rec = {"novel_id": 60001, "title": "分层测试", "user_name": "作者Z",
                "tags": json.dumps(["R-18", "中文", "中国語", "奇幻", "冒险",
                                    "战斗", "校园", "日常"]),
                "text_length": 12000, "total_bookmarks": 1500, "total_view": 20000,
                "is_series": False, "r18": True, "series_title": None}
        _it = recommend.to_item(_rec, 0.9, [])
        assert _it["tags_content"] == ["奇幻", "冒险", "战斗", "校园", "日常"], \
            f"内容标签筛选错误: {_it['tags_content']}"
        assert {"R-18", "中文", "中国語"} <= set(_it["meta_tags"]), \
            f"元数据标签未分离: {_it['meta_tags']}"
        # 字数按万缩写（与 ♥ 1.5 万 / 👁 2.0 万 同一量纲），系列名不重复套书名号
        assert recommend._fmt_len(12000) == "1.2 万字" and recommend._fmt_len(900) == "900 字"
        assert recommend._fmt_num(1500) == "1500" and recommend._fmt_num(20000) == "2.0 万"
        assert recommend._fmt_series("《人偶女仆》") == "《人偶女仆》", \
            "系列名自带书名号时不应再套一层（线上出现过《《…》》）"
        assert recommend._fmt_series("时代公司") == "《时代公司》"

        # 分档按**展示集合**算：10 部里必然出现「略过」（按整个候选池算会全员强推）
        _items = []
        for _i in range(10):
            _x = recommend.to_item({**_rec, "novel_id": 60100 + _i},
                                   0.9 - _i * 0.05, [])
            _x.update(rank=_i + 1, tier="", boosted=False, boost_tags=[], explore=False)
            _items.append(_x)
        _scores = sorted((x["score"] for x in _items), reverse=True)
        for _x in _items:
            _x["tier"] = recommend.tier_for(_x["score"], _scores)
        _tiers = [x["tier"] for x in _items]
        assert _tiers.count("强推") == 2 and _tiers.count("可看") == 3 \
            and _tiers.count("略过") == 5, f"分档口径错误: {_tiers}"

        # 「命中」= 模型对这部作品贡献最大的标签；标签多于 3 个时折叠成 +N
        _items[0]["why_tags"] = ["奇幻", "冒险"]
        _html_tags = recommend.render_report(cfg, _items, [], 0, None)
        assert ">命中<" in _html_tags and "tag--hit" in _html_tags, "报告未渲染「命中」标签"
        assert 'data-more' in _html_tags and 'class="tags-rest" hidden' in _html_tags, \
            "标签未折叠（应默认只显示前几个 + 展开）"
        assert "《《" not in _html_tags, "系列名出现双层书名号"
        print(f"{PASS_MARK} 报告信息设计：元数据标签出 chip 行、命中标签高亮、"
              "标签折叠、分档按展示集合算")

        # 解释：线性模型逐特征贡献 → top-k 正向标签（不用重训）
        _m = joblib.load(model_path)
        _rows = [dict(r) for r in conn.execute(
            "SELECT * FROM novels WHERE label IS NOT NULL LIMIT 8")]
        _exp = features.explain_records(_m, _rows)
        assert len(_exp) == len(_rows) and all(isinstance(x, list) for x in _exp), \
            "解释结果应与记录一一对应"
        assert any(_exp), "至少应有一条记录能给出正向标签贡献"
        _flat = set(t for x in _exp for t in x)
        assert not (_flat & {"R-18", "中文", "短篇", "中國語"}), \
            f"元数据标签混入了解释: {_flat}"
        # 模型不可解释时（例如将来的非线性格）只降级、不抛错
        assert features.explain_records({"pipeline": None}, _rows) == [[] for _ in _rows], \
            "不可解释的模型应返回等长空列表，而不是让报告崩掉"
        print(f"{PASS_MARK} 命中解释：{len(_rows)} 条记录全部给出 top-k 标签贡献，"
              "元数据标签不参与")

        # 屏蔽优先于加权：同时命中屏蔽与高价值标签时仍被屏蔽
        feed_bb = [fake_novel(32001, ["校园", "R-18"], 201)]
        st_bb = recommend.main(cfg_boost, db_path=db_path, model_path=model_path,
                               feed=feed_bb, open_browser=False)
        # 未点击候选会持续补充进报告，shown 不再恒为 0；断言本批命中屏蔽的作品
        # 既没被加权放进正文，也确实落在屏蔽明细里
        assert st_bb["blocked"] == 1, f"屏蔽未压过加权: {st_bb}"
        report_bb = (tmp / "report.html").read_text(encoding="utf-8")
        assert "测试小说32001" not in report_bb.split("<details>")[0], "加权作品绕过了屏蔽"
        assert "测试小说32001" in report_bb, "被屏蔽作品未进入屏蔽明细"
        print(f"{PASS_MARK} 屏蔽优先：同时命中屏蔽+高价值标签时仍被屏蔽")

        # ---- 3.6 自动调权（tune_boost）与 recommend 合并 ----
        import tune_boost
        w = tune_boost.main(cfg, db_path=db_path, out_path=tmp / "auto_boost.yaml",
                            verbose=False)
        assert (tmp / "auto_boost.yaml").exists(), "自动权重文件未生成"
        assert all(1.0 <= v <= 3.0 for v in w.values()), f"倍率越界: {w}"
        assert w["奇幻"] > 1.0, f"正样本侧标签倍率应高于下限: {w}"
        assert "校园" not in w, f"倍率恰为下限的标签不应写入: {w.get('校园')}"
        print(f"{PASS_MARK} 自动调权：奇幻={w['奇幻']}（高于均值），下限倍率标签不写入文件")

        feed_auto = [fake_novel(33001, ["奇幻", "战斗"], 101)]
        recommend.main(cfg, db_path=db_path, model_path=model_path,
                       feed=feed_auto, open_browser=False)
        s_auto = conn.execute(
            "SELECT score FROM scores WHERE novel_id=33001").fetchone()["score"]

        # 对照组：移除自动权重文件后取原始分
        (tmp / "auto_boost.yaml").rename(tmp / "auto_boost.bak")
        conn.execute("DELETE FROM scores WHERE novel_id=33001")
        conn.commit()
        recommend.main(cfg, db_path=db_path, model_path=model_path,
                       feed=feed_auto, open_browser=False)
        s_raw = conn.execute(
            "SELECT score FROM scores WHERE novel_id=33001").fetchone()["score"]
        expect = recommend.apply_boost(
            s_raw, {"奇幻": w["奇幻"], "战斗": w["战斗"]}, ["奇幻", "战斗"])
        assert abs(s_auto - expect) < 1e-9, f"自动权重未按倍率生效: {s_auto} != {expect}"

        # 手动配置覆盖同名的自动权重
        (tmp / "auto_boost.bak").rename(tmp / "auto_boost.yaml")
        cfg_manual = deepcopy(cfg)
        cfg_manual["recommend"]["boost_tags"] = {"奇幻": 10.0}
        conn.execute("DELETE FROM scores WHERE novel_id=33001")
        conn.commit()
        recommend.main(cfg_manual, db_path=db_path, model_path=model_path,
                       feed=feed_auto, open_browser=False)
        s_man = conn.execute(
            "SELECT score FROM scores WHERE novel_id=33001").fetchone()["score"]
        expect_m = recommend.apply_boost(s_raw, {"奇幻": 10.0, "战斗": w["战斗"]},
                                         ["奇幻", "战斗"])
        assert abs(s_man - expect_m) < 1e-9, f"手动覆盖未生效: {s_man} != {expect_m}"

        print(f"{PASS_MARK} recommend 合并自动权重（多标签倍率连乘），手动配置优先")

        # ---- 3.7 评分接口抽象（P0）：旧/新格式统一走 score_records ----
        # 默认模型已改为 two_tower，旧格式（仅 pipeline）兼容需显式训练一个单模型来验证
        cfg_lr = deepcopy(cfg)
        cfg_lr["train"]["model"] = "logreg"
        model_lr_path = tmp / "model_lr.joblib"
        train.main(cfg_lr, db_path=db_path, model_path=model_lr_path)
        model_lr = joblib.load(model_lr_path)
        assert model_lr["model_type"] == "single", \
            f"logreg 应保存单模型: {model_lr.get('model_type')}"
        rec_p0 = db.parse_novel(fake_novel(48001, ["奇幻"], 101))
        # 偏好率特征来自模型自带的 stats（训练时算好、打分时复用），
        # 手工构帧时也要带上，否则拿中性值算出的概率自然对不上
        X_p0 = features.build_frame([rec_p0], set(model_lr["top_authors"]),
                                    stats=model_lr.get("stats"))
        old_pred = float(model_lr["pipeline"].predict_proba(X_p0)[0, 1])
        new_pred = float(features.score_records(model_lr, [rec_p0])[0])
        assert abs(old_pred - new_pred) < 1e-9, \
            f"score_records 旧格式兼容失败: {old_pred} != {new_pred}"
        # 不带 stats 的旧模型（dict 里没有该字段）应退化为中性偏好率，而不是报错
        no_stats_pred = float(features.score_records(
            {"scorer": features.PipelineScorer(model_lr["pipeline"]),
             "top_authors": model_lr["top_authors"]}, [rec_p0])[0])
        expect_no_stats = float(model_lr["pipeline"].predict_proba(
            features.build_frame([rec_p0], set(model_lr["top_authors"])))[0, 1])
        assert abs(no_stats_pred - expect_no_stats) < 1e-9, "缺 stats 时应退化为中性值"
        print(f"{PASS_MARK} 评分接口：旧/新格式统一 score_records，结果一致"
              f"（缺 stats 时退化为中性偏好率）")

        # ---- 3.8 两塔模型（P1）：训练 + 打分链路 ----
        cfg_tt = deepcopy(cfg)
        cfg_tt["train"]["model"] = "two_tower"
        model_tt_path = tmp / "model_tt.joblib"
        meta_tt = train.main(cfg_tt, db_path=db_path, model_path=model_tt_path)
        assert meta_tt is not None, "两塔训练失败"
        assert "quality_auc" in meta_tt and "taste_auc" in meta_tt \
            and "blend_auc" in meta_tt, f"两塔 meta 缺字段: {meta_tt}"
        model_tt = joblib.load(model_tt_path)
        assert model_tt["model_type"] == "two_tower", \
            f"合成数据口味塔强，应保存两塔: {model_tt.get('model_type')}, meta={meta_tt}"
        assert meta_tt["taste_auc"] > 0.9 and meta_tt["blend_auc"] > 0.9, meta_tt
        assert meta_tt["temporal_auc"] == meta_tt["blend_auc"], "temporal_auc 应取融合 AUC"
        scorer_tt = model_tt["scorer"]
        assert hasattr(scorer_tt, "taste_pipeline") and hasattr(scorer_tt, "quality_pipeline")
        # 融合权重：默认 taste_weight=0.5（等权会放大口味塔噪声），且 meta 有记录
        assert abs(scorer_tt.b - float(cfg["train"]["two_tower"]["taste_weight"])) < 1e-9, \
            f"口味塔融合权重未生效: {scorer_tt.b}"
        assert abs(meta_tt["taste_weight"] - scorer_tt.b) < 1e-9, meta_tt.get("taste_weight")
        assert "blend_equal_auc" in meta_tt, f"缺等权参照 AUC: {meta_tt.keys()}"
        # stats 与模型一起保存：打分端直接复用训练时的收藏率统计
        assert isinstance(model_tt.get("stats"), features.PreferenceStats), \
            f"模型未保存偏好率统计: {type(model_tt.get('stats'))}"
        prof_pos, prof_neg = features.taste_profile(
            scorer_tt.taste_pipeline, db.load_labeled(conn))
        assert prof_pos or prof_neg, "两塔口味画像为空（特征名与系数错位）"
        p_tt = float(features.score_records(
            model_tt, [db.parse_novel(fake_novel(49002, ["奇幻"], 101))])[0])
        assert 0.0 < p_tt < 1.0, f"两塔概率越界: {p_tt}"
        st_tt = recommend.main(cfg, db_path=db_path, model_path=model_tt_path,
                               feed=[fake_novel(49001, ["奇幻", "战斗"], 101)],
                               open_browser=False)
        assert st_tt["new"] == 1, f"两塔模型打分链路失败: {st_tt}"
        print(f"{PASS_MARK} 两塔模型：质量 {meta_tt['quality_auc']:.3f} / 口味 "
              f"{meta_tt['taste_auc']:.3f} / 融合 {meta_tt['blend_auc']:.3f}，打分链路通")

        # ---- 3.9 run_id 采集批次 + schema v2 迁移（P2）----
        import sqlite3
        rid = db.new_run_id()
        assert rid
        db.upsert_novel(conn, fake_novel(50001, ["奇幻"], 101, bookmarked=True),
                        label=1, label_source="bookmark_public", run_id=rid)
        r_rid = conn.execute("SELECT run_id FROM novels WHERE novel_id=50001").fetchone()
        assert r_rid["run_id"] == rid, f"run_id 未写入: {dict(r_rid)}"
        db.upsert_novel(conn, fake_novel(50001, ["奇幻"], 101),
                        label=None, label_source="recommended_recent", run_id="OTHER")
        r_rid2 = conn.execute("SELECT run_id FROM novels WHERE novel_id=50001").fetchone()
        assert r_rid2["run_id"] == rid, f"run_id 被更新改写: {dict(r_rid2)}"
        conn.commit()  # 释放写锁，避免 recommend 的新连接 "database is locked"
        recommend.main(cfg, db_path=db_path, model_path=model_path,
                       feed=[fake_novel(50002, ["奇幻", "战斗"], 101)], open_browser=False)
        r_rid3 = conn.execute("SELECT run_id FROM novels WHERE novel_id=50002").fetchone()
        assert r_rid3["run_id"], "recommend 链路未写入 run_id"

        legacy = tmp / "legacy.db"
        lc = sqlite3.connect(legacy)
        lc.executescript(
            "CREATE TABLE novels (novel_id INTEGER PRIMARY KEY, title TEXT, tags TEXT, "
            "label INTEGER, label_source TEXT, first_seen TEXT);"
            "CREATE TABLE impressions (novel_id INTEGER PRIMARY KEY, clicked_at TEXT);"
            "INSERT INTO novels VALUES(51001, '', '[]', 0, 'recommended_unbookmarked', '2024-01-01');"
            "INSERT INTO novels VALUES(51002, '', '[]', 0, 'recommended_unbookmarked', '2024-01-01');"
            "INSERT INTO novels VALUES(51003, '', '[]', 0, 'follow_unbookmarked', '2024-01-01');"
            "INSERT INTO novels VALUES(51004, '', '[]', 0, 'new_unbookmarked', '2024-01-01');"
            "INSERT INTO novels VALUES(51005, '', '[]', 0, 'new_unbookmarked', '2024-01-01');"
            # v9 语种清理：未标注的日文候选删掉；有点击证据的、中文的保留
            "INSERT INTO novels VALUES(51006, 'ようこそ', '[]', NULL, 'new_recent', '2024-01-01');"
            "INSERT INTO novels VALUES(51007, 'ようこそ', '[]', NULL, 'new_recent', '2024-01-01');"
            "INSERT INTO novels VALUES(51008, '中文作品', '[]', NULL, 'new_recent', '2024-01-01');"
            "INSERT INTO impressions VALUES(51002, '2024-01-01T00:00:00');"
            "INSERT INTO impressions VALUES(51005, '2024-01-01T00:00:00');"
            "INSERT INTO impressions VALUES(51007, '2024-01-01T00:00:00');"
            "PRAGMA user_version=1;")
        lc.commit()
        lc.close()
        lc2 = db.connect(legacy)
        cols = {row["name"] for row in lc2.execute("PRAGMA table_info(novels)")}
        assert "run_id" in cols, f"迁移未补 run_id: {cols}"
        legacy_labels = {r["novel_id"]: (r["label"], r["label_source"]) for r in
                         lc2.execute("SELECT novel_id, label, label_source FROM novels")}
        assert legacy_labels[51001] == (None, "recommended_recent") \
            and legacy_labels[51002] == (0, "recommended_unbookmarked") \
            and legacy_labels[51003] == (0, "follow_unbookmarked"), legacy_labels
        # v7：无点击证据的历史 new_unbookmarked 同样撤销；有点击证据的保留
        assert legacy_labels[51004] == (None, "new_recent") \
            and legacy_labels[51005] == (0, "new_unbookmarked"), legacy_labels
        # v8：补 novels.series_id（系列第一章跳转用）
        assert "series_id" in cols, f"迁移未补 series_id: {cols}"
        # v9：清掉未标注的非中文历史候选（有 clicked 曝光证据的保留）
        left = {r["novel_id"] for r in lc2.execute("SELECT novel_id FROM novels")}
        assert 51006 not in left, "未标注的日文候选应被 v9 清理"
        assert 51007 in left, "有点击证据的非中文行不能删"
        assert 51008 in left, "中文候选不能被误删"
        # v10：补 impressions.channel 并从存量 label_source 回填候选通道
        imp_cols = {row["name"] for row in lc2.execute("PRAGMA table_info(impressions)")}
        assert "channel" in imp_cols, f"迁移 v10 未补 impressions.channel: {imp_cols}"
        imp_chs = {r["novel_id"]: r["channel"] for r in
                   lc2.execute("SELECT novel_id, channel FROM impressions")}
        assert imp_chs[51002] == "recommended_recent" and imp_chs[51005] == "new_recent", \
            f"迁移 v10 未从存量 label_source 回填曝光通道: {imp_chs}"
        assert lc2.execute("PRAGMA user_version").fetchone()[0] == 10, "user_version 未升到 10"
        lc2.close()
        print(f"{PASS_MARK} run_id 与 v6/v7/v9/v10 迁移：撤销无点击证据的历史负例、"
              f"清理未标注的非中文候选、回填曝光通道")

        # ---- 4. 去重：同一批 feed 再跑一次应零新增 ----
        stats2 = recommend.main(cfg, db_path=db_path, model_path=model_path,
                                feed=feed, open_browser=False)
        assert stats2["new"] == 0, f"去重失败，第二次仍评了 {stats2['new']} 部"
        print(f"{PASS_MARK} 去重：重复运行新评分 0 部")

        # ---- 5. 曝光通道溯源 + 来源配额多臂老虎机（§4.4）+ 分来源 Logit 校准（§4.3）----
        conn_b = db.connect(tmp / "bandit_cal.db")
        # 5.1 通道溯源：作品展示后即便被 👍/👎/老化改写了 novels.label_source，
        # impressions.channel 仍保留最初的候选通道
        db.upsert_novel(conn_b, fake_novel(70001, ["奇幻"], 101),
                        label=None, label_source="peer_recent")
        db.upsert_novel(conn_b, fake_novel(70002, ["奇幻"], 102),
                        label=None, label_source="peer_recent")
        db.upsert_novel(conn_b, fake_novel(70003, ["奇幻"], 103),
                        label=None, label_source="subscription")
        conn_b.commit()
        db.record_shown(conn_b, [70001, 70002, 70003])
        # 70001 点了 👍（label_source 变成 explicit_like）
        db.record_feedback(conn_b, 70001, "like")
        # 70002 点开链接读过，但觉得是雷回来点了 👎（不应算进正向 hits！）
        db.record_click(conn_b, 70002)
        db.record_feedback(conn_b, 70002, "dislike")
        # 70003 点开链接读过，随后老化成 clicked_unbookmarked
        db.record_click(conn_b, 70003)
        conn_b.execute("UPDATE novels SET label=0, label_source='clicked_unbookmarked' "
                       "WHERE novel_id=70003")
        conn_b.commit()
        ch_st = db.channel_engagement_stats(conn_b)
        assert ch_st["peer_recent"]["shown"] == 2, f"peer_recent 曝光统计错误: {ch_st['peer_recent']}"
        assert ch_st["peer_recent"]["likes"] == 1 and ch_st["peer_recent"]["dislikes"] == 1, \
            f"peer_recent 显式反馈归因丢失: {ch_st['peer_recent']}"
        assert ch_st["peer_recent"]["hits"] == 1, \
            f"点开后点 👎 的作品不应计入正向 hits: {ch_st['peer_recent']}"
        assert ch_st["subscription"]["shown"] == 1 and ch_st["subscription"]["clicks"] == 1 \
            and ch_st["subscription"]["hits"] == 1, \
            f"老化成 clicked_unbookmarked 后仍应归因回 subscription: {ch_st['subscription']}"
        print(f"{PASS_MARK} 曝光通道溯源：打分/老化覆盖 label_source 后仍精确归因原候选通道")

        # 5.2 来源配额多臂老虎机（compute_bandit_quotas）：
        #   - 池中有候选但 0 点击的通道仍拿 min_quota 探索席位（不被饿死）
        #   - 高命中率通道分到的席位严格高于低命中率通道
        #   - respect_manual_floor=True 时尊重手写保底下限
        b_pool = (
            [{"novel_id": 71000 + i, "label_source": "peer_recent", "score": 0.5} for i in range(15)]
            + [{"novel_id": 72000 + i, "label_source": "subscription", "score": 0.5} for i in range(15)]
            + [{"novel_id": 73000 + i, "label_source": "author_recent", "score": 0.5} for i in range(15)]
        )
        b_stats = {
            "peer_recent": {"shown": 40, "clicks": 12, "hits": 16},     # 40% 命中率（高）
            "subscription": {"shown": 40, "clicks": 2, "hits": 2},      # 5% 命中率（低）
            "author_recent": {"shown": 0, "clicks": 0, "hits": 0},      # 冷启动 0 曝光
        }
        q_mean = recommend.compute_bandit_quotas(
            b_pool, b_stats, top_n=50,
            bandit_cfg={"enabled": True, "mode": "posterior_mean", "budget_ratio": 0.30,
                        "min_quota": 2, "respect_manual_floor": False},
            manual_quotas={"subscription": 8},
        )
        assert q_mean["author_recent"] >= 2, f"冷启动通道应至少拿到探索保底席位: {q_mean}"
        assert q_mean["peer_recent"] > q_mean["subscription"], \
            f"高命中率通道应分到更多席位: {q_mean}"
        assert sum(q_mean.values()) == 15, f"总席位应等于 top_n * budget_ratio (15): {q_mean}"
        # 开启 respect_manual_floor 时，subscription 保底不低于手写的 8
        q_floor = recommend.compute_bandit_quotas(
            b_pool, b_stats, top_n=50,
            bandit_cfg={"enabled": True, "mode": "posterior_mean", "budget_ratio": 0.30,
                        "min_quota": 2, "respect_manual_floor": True},
            manual_quotas={"subscription": 8},
        )
        assert q_floor["subscription"] >= 8, f"手写保底下限未生效: {q_floor}"
        # Thompson 采样模式：固定随机种子可复现，且同样遵守探索下限
        q_ts1 = recommend.compute_bandit_quotas(
            b_pool, b_stats, top_n=50,
            bandit_cfg={"enabled": True, "mode": "thompson", "budget_ratio": 0.30,
                        "min_quota": 1, "seed": 42, "respect_manual_floor": False},
        )
        q_ts2 = recommend.compute_bandit_quotas(
            b_pool, b_stats, top_n=50,
            bandit_cfg={"enabled": True, "mode": "thompson", "budget_ratio": 0.30,
                        "min_quota": 1, "seed": 42, "respect_manual_floor": False},
        )
        assert q_ts1 == q_ts2 and all(v >= 1 for v in q_ts1.values()), \
            f"Thompson 采样应遵守探索下限且固定种子可复现: {q_ts1}"
        print(f"{PASS_MARK} 来源配额多臂老虎机：Beta 后验分配 + 冷启动探索下限 + 手写保底兼容")

        # 5.3 分来源 Logit 校准（compute_channel_logit_biases & apply_channel_calibration）：
        #   - 未满门槛（<300 曝光 或 <15 点击）强制 b_c = 0.0，绝不乱动分数
        #   - 达标后高于全局 CTR 的通道加分、低于全局 CTR 的通道减分，且受 max_abs_bias 截断
        cal_sparse = {
            "recommended_recent": {"shown": 821, "clicks": 3, "hits": 3},   # 曝光够但点击 <15
            "peer_recent": {"shown": 27, "clicks": 0, "hits": 0},           # 曝光点击都不够
            "follow_recent": {"shown": 120, "clicks": 20, "hits": 20},      # 点击够但曝光 <300
        }
        biases_zero = recommend.compute_channel_logit_biases(
            cal_sparse, {"enabled": True, "min_impressions": 300, "min_clicks": 15}
        )
        assert all(v == 0.0 for v in biases_zero.values()), \
            f"未满门槛（≥300 曝光且 ≥15 点击）的通道偏置必须强制为 0: {biases_zero}"

        cal_mature = {
            "recommended_recent": {"shown": 1000, "clicks": 20, "hits": 20},  # CTR 2.0%（低）
            "peer_recent": {"shown": 400, "clicks": 40, "hits": 40},          # CTR 10.0%（高）
            "subscription": {"shown": 100, "clicks": 5, "hits": 5},           # 未达门槛 → 0.0
        }
        biases_mat = recommend.compute_channel_logit_biases(
            cal_mature,
            {"enabled": True, "prior_strength": 100.0, "min_impressions": 300,
             "min_clicks": 15, "max_abs_bias": 0.8},
        )
        assert biases_mat["subscription"] == 0.0, "未达门槛的通道应保持 0 偏置"
        assert biases_mat["peer_recent"] > 0.0 and biases_mat["recommended_recent"] < 0.0, \
            f"高 CTR 通道应获正偏置、低 CTR 通道应获负偏置: {biases_mat}"
        assert all(abs(v) <= 0.8 + 1e-9 for v in biases_mat.values()), \
            f"偏置应受 max_abs_bias 截断: {biases_mat}"
        cal_items = [
            {"novel_id": 1, "label_source": "peer_recent", "score": 0.5, "score_pct": 50},
            {"novel_id": 2, "label_source": "subscription", "score": 0.5, "score_pct": 50},
        ]
        recommend.apply_channel_calibration(cal_items, biases_mat)
        assert cal_items[0]["score"] > 0.5 and "channel_bias" in cal_items[0], \
            f"达标通道的校准偏置未生效: {cal_items[0]}"
        assert cal_items[1]["score"] == 0.5 and "channel_bias" not in cal_items[1], \
            f"0 偏置通道的分数不应被改动: {cal_items[1]}"
        conn_b.close()
        print(f"{PASS_MARK} 分来源 Logit 校准：未满 300 曝光/15 点击强制 0 偏置，达标后经验贝叶斯校准生效")

        # ---- 5.4 推荐核心算法增强：留一法防自泄露（LOO）、木桶短板 tag_rate_min、MMR 内容标签去噪、分层探索 ----
        loo_rows = [
            # 独苗正样本作者 888、独苗系列 "独苗系列"、独苗标签 "孤本神作"
            {"label": 1, "label_source": "bookmark", "user_id": 888, "is_series": 1,
             "series_title": "独苗系列", "tags": ["百合", "孤本神作"]},
            {"label": 1, "label_source": "bookmark", "user_id": 801, "is_series": 0,
             "series_title": "", "tags": ["百合"]},
            {"label": 0, "label_source": "dislike", "user_id": 802, "is_series": 0,
             "series_title": "", "tags": ["NTR"]},
            {"label": 0, "label_source": "dislike", "user_id": 803, "is_series": 0,
             "series_title": "", "tags": ["NTR"]},
            # explicit_mid 不应计入收藏率统计
            {"label": 0, "label_source": "explicit_mid", "user_id": 801, "is_series": 0,
             "series_title": "", "tags": ["百合"]},
        ]
        st_loo = features.PreferenceStats.from_rows(loo_rows, k_tag=4.0, k_author=4.0, k_series=4.0)
        assert abs(st_loo.prior - 0.5) < 1e-9, f"explicit_mid 应排除在 prior 统计外: {st_loo.prior}"
        sl_loo = features.series_like_counts_from_rows(loo_rows)
        al_loo = features.author_like_counts_from_rows(loo_rows)

        # 训练态（leave_one_out=True）：独苗正样本扣除自身后应回落到中性先验与 0 计数，杜绝自泄露
        row_train = features.record_to_feature_row(
            loo_rows[0], set(), series_likes=sl_loo, author_likes=al_loo,
            stats=st_loo, leave_one_out=True,
        )
        assert row_train["author_likes"] == 0.0 and row_train["series_likes"] == 0.0, \
            f"LOO 训练态下独苗作者/系列收藏数应归零: {row_train}"
        assert row_train["author_n"] == 0.0 and abs(row_train["author_rate"] - st_loo.prior) < 1e-9, \
            f"LOO 训练态下独苗作者收藏率应回落 prior: {row_train}"
        assert abs(row_train["series_rate"] - st_loo.prior) < 1e-9, \
            f"LOO 训练态下独苗系列收藏率应回落 prior: {row_train}"
        # 推理态（leave_one_out=False）：同作者/同系列新作打分时正常享受历史收藏信号
        row_infer = features.record_to_feature_row(
            loo_rows[0], set(), series_likes=sl_loo, author_likes=al_loo,
            stats=st_loo, leave_one_out=False,
        )
        assert row_infer["author_likes"] == 1.0 and row_infer["series_likes"] == 1.0, \
            f"推理态下应保留历史作者/系列收藏计数: {row_infer}"
        assert row_infer["author_n"] == 1.0 and row_infer["author_rate"] > st_loo.prior, \
            f"推理态下应保留历史作者收藏率: {row_infer}"
        # build_frame 支持按索引集合指定 LOO（供时间切分仅对 tr_idx 启用 LOO）
        df_mixed = features.build_frame(loo_rows[:2], set(), sl_loo, al_loo, st_loo, leave_one_out={0})
        assert df_mixed["author_likes"].iloc[0] == 0.0 and df_mixed["author_likes"].iloc[1] == 1.0, \
            f"按索引集合控制 LOO 失败: {df_mixed['author_likes'].tolist()}"

        # 木桶短板特征 tag_rate_min：好标签 + 雷标签混合时，min 能敏锐捕捉雷区短板
        mixed_rec = {"tags": ["百合", "NTR"], "user_id": 999}
        f_mix = st_loo.features(mixed_rec)
        assert f_mix["tag_rate_min"] < st_loo.prior < f_mix["tag_rate_max"], \
            f"tag_rate_min 应低于 prior 且低于 tag_rate_max: {f_mix}"
        assert f_mix["tag_rate_min"] < f_mix["tag_rate_mean"] < f_mix["tag_rate_max"], \
            f"好坏标签混合时应满足 min < mean < max: {f_mix}"

        # MMR 内容标签去噪：共享非内容元数据标签（中文/オリジナル/短編）但题材完全不同的作品不应被误判相似
        mmr_pool = [
            {"novel_id": 901, "score": 0.90, "tags": ["中文", "オリジナル", "短編", "百合"], "author": "甲"},
            {"novel_id": 902, "score": 0.89, "tags": ["中文", "オリジナル", "短編", "机甲"], "author": "乙"},
            {"novel_id": 903, "score": 0.80, "tags": ["奇幻"], "author": "丙"},
        ]
        mmr_picked = recommend.apply_diversity(mmr_pool, top_n=2, mmr_lambda=0.5, max_per_author=2)
        assert [x["novel_id"] for x in mmr_picked] == [901, 902], \
            f"MMR 应忽略非内容元数据标签，不误伤不同题材高分作品: {[x['novel_id'] for x in mmr_picked]}"

        # 分层分位数探索：stratified=True 时均匀跨越 30%~70% 分位带首尾与中段
        exp_pool = [{"novel_id": 1000 + i, "score": round(0.95 - i * 0.03, 4), "tags": ["奇幻"]}
                    for i in range(20)]
        exp_strat = recommend.exploration_items(exp_pool, exp_pool[:5], 3, stratified=True)
        assert [x["novel_id"] for x in exp_strat] == [1005, 1009, 1013], \
            f"分层探索应均匀覆盖 30%~70% 分位带首中尾: {[x['novel_id'] for x in exp_strat]}"
        print(f"{PASS_MARK} 推荐算法增强：LOO 留一法防自泄露 + tag_rate_min 雷区短板 + MMR 内容标签去噪 + 分位数分层探索")

        conn.close()
        print("\n全部冒烟测试通过 ✔")
    finally:
        settings.DATA_DIR = old_dd
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
