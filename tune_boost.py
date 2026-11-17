"""自动调权脚本：按「含该标签作品的收藏倾向 vs 全库平均」的 odds 倍率生成高价值标签权重。

统计口径（每个标签各算两份）：
  - 总体：库中所有已标注作品里，含该标签的出现数量 N 与其中被你收藏的数量 P
  - 近期：只统计近 recent_days 天内发布的作品（捕捉口味变化）

计算：收藏率 = P / N（贝叶斯平滑，防小样本虚高）
      混合收藏率 = recent_weight × 近期收藏率 + (1-recent_weight) × 总体收藏率
      倍率 = 混合收藏率的 odds ÷ 全局收藏率的 odds（odds ratio），
      裁剪到 [min_factor, max_factor]

倍率用 odds ratio 而不是收藏率之比（risk ratio），两个原因：
  1. recommend.apply_boost 把倍率当作 odds 乘数使用（p=0.5、倍率 3 → 0.75），
     生成端用同量纲的 odds ratio 才语义一致；
  2. risk ratio 数学上 ≤ 1/全局收藏率：收藏库全量导入后全局收藏率普遍偏高，
     任何标签的倍率都会被压死在 ≈1.25 以内，自动权重形同虚设；
     odds ratio 没有这个上限，真爱标签能用满 [min_factor, max_factor] 区间。

即：含某标签的作品被你收藏的可能性越高于全局平均，该标签倍率越高；
低于平均的标签裁剪到下限。下限默认 1.0（不惩罚）；把 auto_boost.min_factor
调到 0.5~0.8 就能让自动调权**也降权**——低于下限的标签仍然不写文件，
所以不会把整库标签都压一遍。

注意：自动降权依赖的样本量比自动加分更苛刻（一个标签出现 5 次、收藏 0 次
的"倍率很低"可能只是没被推荐过），想用这条通道建议先把 min_total 提到 15~20。

结果写入 data/auto_boost.yaml，recommend.py 运行时自动加载合并；
config.yaml 手写的 boost_tags 优先级更高。

用法：python tune_boost.py（建议在 collect_data.py / train.py 之后运行）
"""
import json
from pathlib import Path

import yaml

from core import db, features, settings


def compute_weights(rows, acfg):
    """输入已标注行（label 0/1/-1），返回 ({tag: factor}, 排序后的明细列表）。

    倍率是 odds ratio：含该标签作品的收藏率 odds ÷ 全库收藏率的 odds，
    与 apply_boost 的 odds 乘法同量纲。中等评价（explicit_mid）不算"收藏"：
    与每标签统计同口径，先整体排除（全局基准 r0 也用排除后的池子）。
    """
    rows = [r for r in rows if r.get("label_source") != "explicit_mid"]
    total = len(rows)
    total_pos = sum(1 for r in rows if r["label"] == 1)
    # 全库必须同时有正负样本 odds 才有定义（全正库说明还没采到负样本）
    if total == 0 or total_pos == 0 or total_pos == total:
        return {}, []
    r0 = total_pos / total  # 全局收藏率，作为"平均水平"基准
    odds_r0 = r0 / (1.0 - r0)

    m = float(acfg.get("smoothing", 5.0))
    w = float(acfg.get("recent_weight", 0.5))
    recent_days = float(acfg.get("recent_days", 90))
    min_total = int(acfg.get("min_total", 5))
    lo = float(acfg.get("min_factor", 1.0))
    hi = float(acfg.get("max_factor", 3.0))

    # tag -> [P总体, N总体, P近期, N近期]
    stats = {}
    for r in rows:
        tags = json.loads(r["tags"]) if isinstance(r["tags"], str) else (r["tags"] or [])
        is_recent = features.days_since_publish(r.get("create_date")) <= recent_days
        lab = r["label"]
        for t in set(tags):
            if not t or not features.is_content_tag(t):
                continue  # users入り 等人气徽章不是内容标签
            s = stats.setdefault(t, [0, 0, 0, 0])
            s[1] += 1
            if lab == 1:
                s[0] += 1
            if is_recent:
                s[3] += 1
                if lab == 1:
                    s[2] += 1

    def smooth(p, n):
        return (p + m * r0) / (n + m)

    def odds_factor(rate):
        """混合收藏率 → odds 倍率；rate 逼近 1 时 odds 发散，直接给上限。"""
        if rate >= 1.0 - 1e-9:
            return hi
        return (rate / (1.0 - rate)) / odds_r0

    weights, detail = {}, []
    for t, (p, n, pr, nr) in stats.items():
        if n < min_total:
            continue
        rate_all = smooth(p, n)
        rate_recent = smooth(pr, nr) if nr > 0 else None
        blended = rate_all if rate_recent is None else w * rate_recent + (1 - w) * rate_all
        factor = round(min(max(odds_factor(blended), lo), hi), 2)
        if factor <= lo:
            continue  # 倍率没有高于下限的标签不值得写文件（默认 1.0 = 无效果）
        weights[t] = factor
        detail.append((t, p, n, pr, nr, rate_all, rate_recent, factor))
    detail.sort(key=lambda x: -x[-1])
    return weights, detail


def main(cfg=None, db_path=None, out_path=None, verbose=True):
    cfg = cfg or settings.load_config()
    acfg = cfg.get("auto_boost") or {}
    # 与训练保持一致：屏蔽标签默认不参与统计
    exclude_blocked = not bool(cfg["recommend"].get("blocked_tags_as_negatives"))
    blocked_tags = list(cfg["recommend"].get("blocked_tags") or [])

    conn = db.connect(db_path)
    rows = db.load_labeled(conn, exclude_blocked=exclude_blocked,
                           blocked_tags=blocked_tags if exclude_blocked else None)
    conn.close()

    weights, detail = compute_weights(rows, acfg)

    out_path = Path(out_path) if out_path else settings.DATA_DIR / "auto_boost.yaml"
    if not weights:
        # 数据不足或全部低于下限时，保留上一次的有效权重文件
        if verbose:
            print("[自动调权] 无有效权重，保留原有权重文件不动")
        return weights
    out_path.parent.mkdir(parents=True, exist_ok=True)
    from core.files import atomic_write_text
    atomic_write_text(out_path,
                      yaml.safe_dump(weights, allow_unicode=True, sort_keys=False))

    if verbose:
        if not detail:
            print("[自动调权] 已标注数据不足，未生成有效权重。请先运行 collect_data.py")
        else:
            print(f"[自动调权] 共 {len(weights)} 个标签达到最小样本量（min_total={acfg.get('min_total', 5)}），"
                  f"按倍率降序（最多显示 30 条）：")
            print(f"  {'标签':<22}{'总体(藏/现)':>16}{'近期(藏/现)':>16}{'倍率':>8}")
            for t, p, n, pr, nr, ra, rr, f in detail[:30]:
                all_s = f"{p}/{n}={ra:.0%}"
                rec_s = f"{pr}/{nr}={rr:.0%}" if nr else "—"
                print(f"  {t:<22}{all_s:>16}{rec_s:>16}{f:>8.2f}")
            print(f"[自动调权] 已写入 {out_path}")
            print("[自动调权] recommend.py 会自动加载；config.yaml 手写的 boost_tags 优先级更高")
    return weights


if __name__ == "__main__":
    main()
