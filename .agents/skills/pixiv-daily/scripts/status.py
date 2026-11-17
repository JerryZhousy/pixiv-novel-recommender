"""查看推荐器当前状态（只读，不访问网络）。

用法（项目根目录）：
  python .agents/skills/pixiv-daily/scripts/status.py

输出样本量与来源分布、老化窗口内待定作品、模型/报告/调权文件的新鲜度，
以及 config.yaml 关键凭据"是否已配置"（只报有无，绝不显示值）。
"""
import sqlite3
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]  # .agents/skills/<name>/scripts/ 的上四级
DATA = ROOT / "data"
DB = DATA / "pixiv.db"
# model.joblib 里 pickle 了项目模块（features.TwoTowerScorer 等），加载前要可导入
sys.path.insert(0, str(ROOT))


def _s(path):
    if not path.exists():
        return "不存在"
    age = (time.time() - path.stat().st_mtime) / 86400
    return f"{time.strftime('%Y-%m-%d %H:%M', time.localtime(path.stat().st_mtime))}（{age:.1f} 天前）"


def main():
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8")
        except Exception:
            pass

    if not DB.exists():
        print(f"[状态] 数据库不存在：{DB}\n       先运行 python collect_data.py 采集数据")
        return
    conn = sqlite3.connect(f"file:{DB.as_posix()}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row

    c = conn.execute(
        """SELECT COUNT(*) total,
                  SUM(label=1) pos, SUM(label=0) neg, SUM(label=-1) dislike,
                  SUM(label IS NULL) pending
           FROM novels""").fetchone()
    print(f"[样本] 共 {c['total']} 部 ｜ 正样本 {c['pos'] or 0} ｜ 负样本 {(c['neg'] or 0) + (c['dislike'] or 0)}"
          f"（含 👎 {c['dislike'] or 0}）｜ 未标注 {c['pending'] or 0}")

    rows = conn.execute(
        "SELECT label_source src, COUNT(*) n FROM novels GROUP BY label_source "
        "ORDER BY n DESC").fetchall()
    if rows:
        print("[来源] " + " ｜ ".join(f"{r['src'] or 'NULL'}:{r['n']}" for r in rows))

    pend = conn.execute(
        "SELECT label_source src, COUNT(*) n FROM novels WHERE label IS NULL "
        "GROUP BY label_source").fetchall()
    recent = {r["src"]: r["n"] for r in pend if (r["src"] or "").endswith("_recent")}
    if recent:
        print(f"[窗口] 老化窗口内待定（到期后由 collect_data/recommend 自动转负）："
              + " ｜ ".join(f"{k}:{v}" for k, v in recent.items()))

    s = conn.execute("SELECT COUNT(*) n, MAX(scored_at) t FROM scores").fetchone()
    print(f"[评分] 已评分 {s['n'] or 0} 部 ｜ 最近一次：{s['t'] or '—'}")

    imp = conn.execute(
        """SELECT COUNT(*) n FROM impressions i JOIN novels n ON n.novel_id=i.novel_id
           WHERE n.label IS NULL""").fetchone()
    total_imp = conn.execute("SELECT COUNT(*) n FROM impressions").fetchone()
    print(f"[曝光] 插件上报 {total_imp['n'] or 0} 部，其中未标注 {imp['n'] or 0} 部"
          f"（曝光超过 title_skip_aging_days（默认 3 天）未点开将转弱负样本）")

    subs = conn.execute("SELECT tag, last_crawl FROM tag_crawls ORDER BY tag").fetchall()
    if subs:
        print(f"[订阅] {len(subs)} 个标签有游标：" + " ｜ ".join(
            f"{r['tag']}@{r['last_crawl'][:10] if r['last_crawl'] else '—'}" for r in subs))
    conn.close()

    print(f"[文件] 模型 model.joblib：{_s(DATA / 'model.joblib')}")
    print(f"[文件] 报告 report.html：{_s(DATA / 'report.html')}")
    print(f"[文件] 自动调权 auto_boost.yaml：{_s(DATA / 'auto_boost.yaml')}")

    model = DATA / "model.joblib"
    if model.exists():
        try:
            import joblib
            meta = joblib.load(model).get("meta", {})
            parts = [f"model={meta.get('model')}"]
            for k in ("temporal_auc", "quality_auc", "taste_auc", "blend_auc", "taste_gain"):
                if meta.get(k) is not None:
                    parts.append(f"{k}={meta[k]:.3f}")
            if meta.get("taste_weight") is not None:
                parts.append(f"taste_weight={meta['taste_weight']:.2f}")
            if meta.get("logit_cap") is not None:
                cap = meta["logit_cap"]
                parts.append(f"logit_cap={'off' if not cap else f'{cap:.2f}'}")
            if meta.get("trained_at"):
                parts.append(f"trained_at={meta['trained_at']}")
            print("[模型] " + " ｜ ".join(parts))
            # 顶部指标：这才是"报告前几名对不对口"的直接度量，AUC 回答不了
            tk = meta.get("topk_pool") or meta.get("topk")
            if tk and tk.get("neg_rate_at_k") is not None:
                print(f"[模型] top-10 负样本率 {tk['neg_rate_at_k']:.0%}"
                      f"（同子集基线 {tk['base_neg_rate']:.0%}）"
                      f"｜ P@10 {tk['p_at_k']:.0%} ｜ NDCG@10 {tk['ndcg_at_k']:.3f}"
                      f"  ← 越低越好，与基线持平说明头部等于随机")
        except Exception as e:
            print(f"[模型] meta 读取失败（sklearn 版本不匹配？重新 train.py 可修复）：{e}")

    try:
        import yaml
        cfg = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8")) or {}
        flags = []
        for path, label in ((("refresh_token",), "refresh_token"),
                            (("user_id",), "user_id"),
                            (("proxy",), "proxy"),
                            (("web", "phpsessid"), "web.phpsessid"),
                            (("output", "password"), "output.password")):
            v = cfg
            for k in path:
                v = (v or {}).get(k) if isinstance(v, dict) else None
            flags.append(f"{label}={'已配置' if v else '未配置'}")
        listen = ((cfg.get("output") or {}).get("listen") or "localhost")
        model_kind = ((cfg.get("train") or {}).get("model") or "logreg")
        flags.append(f"listen={listen}")
        flags.append(f"train.model={model_kind}")
        print("[配置] " + " ｜ ".join(flags))
    except FileNotFoundError:
        print("[配置] config.yaml 不存在（参考 README 初始化）")


if __name__ == "__main__":
    main()
