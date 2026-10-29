"""训练口味分类器。

标签语义（PU 式）：已收藏=正样本；feed 未收藏是"难但带噪"的负样本，
训练时按 label_source 降权（PU 启发式），详情见 db.py。

评估体系与目标对齐——本工具的实际用途是"对同源推荐流重排"：
  1) 时间切分：用较早约 80% 的作品训练，在较晚 20% 留出集上算
     AUC / Precision@10 / NDCG@10（模拟"模型对新作品的排序能力"）
  2) 仅元数据基线：只用字数/热度/年龄特征跑同样评估——若与全特征接近，
     说明时间/热度混淆主导，标签特征没学到东西
  3) 随机 CV AUC 仅作参考（随机混合下时间/热度捷径会虚高）

输出：data/model.joblib（特征管道 + 模型 + 元信息）与终端评估报告。
"""
import json
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np

from core import db, features, settings
from core.files import atomic_write_text


def _ts(create_date):
    if not create_date:
        return 0.0
    try:
        dt = datetime.fromisoformat(str(create_date).replace("Z", "+00:00"))
        return dt.timestamp()
    except ValueError:
        return 0.0


def precision_at_k(y_true, scores, k=10):
    k = min(k, len(y_true))
    if k == 0:
        return None
    idx = np.argsort(-scores)[:k]
    return float(y_true[idx].mean())


def ndcg_at_k(y_true, scores, k=10):
    """二值相关性的 NDCG@k：留出集内无正样本时返回 None。"""
    k = min(k, len(y_true))
    n_ideal = min(k, int(y_true.sum()))
    if n_ideal == 0:
        return None
    idx = np.argsort(-scores)[:k]
    dcg = float(np.sum(y_true[idx] / np.log2(np.arange(len(idx)) + 2)))
    idcg = float(np.sum(np.ones(n_ideal) / np.log2(np.arange(n_ideal) + 2)))
    return dcg / idcg


def high_value_tag_candidates(rows, min_pos=2, min_total=5, pseudo=5.0, top=15):
    """统计每个标签的"含该标签作品的收藏率"（贝叶斯平滑，防小样本虚高）。

    收藏率高且出现次数少的标签即"高价值标签"候选——你很喜欢但作品稀少，
    适合加入 config.yaml 的 boost_tags（或交给 tune_boost.py 自动赋权）。
    """
    from collections import defaultdict
    # 中等评价不算"收藏"：与每标签统计同一口径，先整体排除
    rows = [r for r in rows if r.get("label_source") != "explicit_mid"]
    stats = defaultdict(lambda: [0, 0])  # 标签 -> [收藏数, 出现总数]
    for r in rows:
        tags = json.loads(r["tags"]) if isinstance(r["tags"], str) else (r["tags"] or [])
        lab = r["label"]
        for t in set(tags):
            if not t or not features.is_content_tag(t):
                continue  # users入り 等人气徽章不是内容标签，不进候选
            s = stats[t]
            s[1] += 1
            if lab == 1:
                s[0] += 1
    total_pos = sum(1 for r in rows if r["label"] == 1)
    total = len(rows)
    if total == 0 or total_pos == 0:
        return []
    prior = total_pos / total
    scored = []
    for t, (p, tot) in stats.items():
        if p < min_pos or tot < min_total:
            continue
        rate = (p + pseudo * prior) / (tot + pseudo)
        scored.append((t, rate, p, tot))
    scored.sort(key=lambda x: (-x[1], x[3]))
    return scored[:top]


def _temporal_split(times, eval_frac=0.2):
    """按时间排序切分：返回 (train_idx, eval_idx)，较早训练、较晚留出。"""
    order = np.argsort(times, kind="stable")
    n_train = int(len(order) * (1 - eval_frac))
    return order[:n_train], order[n_train:]


def _logit(p):
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1.0 - 1e-6)
    return np.log(p / (1.0 - p))


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def _combine_logits(lq, lt, a, b, c):
    return a * lq + b * lt + c


def _exposure_auc(rows, ev_idx, y_bin, proba):
    """留出集里"非回溯负样本"子集的 AUC（与真实推荐场景对齐的诊断指标）。

    时间切分留出集被「关注作者旧作回溯」的负样本主导（上万条），这类作品是
    "作者你关注、但旧作长期没收"——与推荐流里"新作是否要读"的分布并不相同。
    只看留出集里非 follow_backfill 的部分，更接近"给新作重排"的实际任务。
    子集里只有一类样本时返回 None。
    """
    from sklearn.metrics import roc_auc_score
    src = np.array([(rows[i].get("label_source") or "") for i in ev_idx])
    m = np.array([not s.startswith("follow_backfill") for s in src])
    if m.sum() < 10 or len(np.unique(y_bin[ev_idx][m])) < 2:
        return None
    return float(roc_auc_score(y_bin[ev_idx][m], np.asarray(proba)[m]))


def temporal_eval(rows, tcfg, y_bin, times, w, eval_frac=0.2, k=10, numeric_only=False):
    """时间切分评估：较早 (1-eval_frac) 训练，较晚 eval_frac 留出。

    去泄漏：作者 one-hot 的 top_authors 名单只从训练段计算（与部署时"模型只能
    见到过去"的设定一致），评估段作者按训练段名单映射，未上榜归入 OTHER。
    返回 dict(auc, p_at_k, ndcg_at_k, cutoff, n_eval, n_pos_eval)；
    留出集缺类别时返回 None。
    """
    from sklearn.base import clone
    from sklearn.metrics import roc_auc_score

    tr_idx, ev_idx = _temporal_split(times, eval_frac)
    if len(ev_idx) < 10 or len(np.unique(y_bin[tr_idx])) < 2 \
            or len(np.unique(y_bin[ev_idx])) < 2:
        return None

    tr_rows = [rows[i] for i in tr_idx]
    top = set() if numeric_only else features.top_author_ids(tr_rows, int(tcfg["top_authors"]))
    sl = None if numeric_only else features.series_like_counts_from_rows(tr_rows)
    al = None if numeric_only else features.author_like_counts_from_rows(tr_rows)
    # 偏好率统计只从训练段构建（用全量会让留出期标签泄漏进特征）
    st = None if numeric_only else features.PreferenceStats.from_rows(tr_rows)
    X = features.build_frame(rows, top, sl, al, st)
    pipe = clone(features.build_pipeline(tcfg, numeric_only=numeric_only))
    pipe.fit(X.iloc[tr_idx], y_bin[tr_idx], clf__sample_weight=w[tr_idx])
    proba = pipe.predict_proba(X.iloc[ev_idx])[:, 1]

    cutoff = datetime.fromtimestamp(times[ev_idx[0]])
    return {
        "auc": float(roc_auc_score(y_bin[ev_idx], proba)),
        "auc_exposure": _exposure_auc(rows, ev_idx, y_bin, proba),
        "p_at_k": precision_at_k(y_bin[ev_idx], proba, k),
        "ndcg_at_k": ndcg_at_k(y_bin[ev_idx], proba, k),
        "cutoff": cutoff.strftime("%Y-%m-%d"),
        "n_eval": int(len(ev_idx)),
        "n_pos_eval": int(y_bin[ev_idx].sum()),
    }


def _fit_combiner(p_q, p_t, y, w, tcfg):
    """在 OOF 概率上确定 logit 组合器，返回 (a, b, c, mode, oof_auc)。

    默认用**固定权重** a=1、b=taste_weight（默认 0.5）、c=0：它低方差、稳健。
    本机实测：学习到的组合器在 OOF 上占优，但留出段反而更低——OOF 选择会被分布
    漂移误导。故 fixed_fallback=true（默认）时一律用固定权重；想用学习组合器
    （权重裁剪为非负）可设 fixed_fallback: false。

    taste_weight 为什么不是 1.0（等权）：口味塔变强之后（加入偏好率特征），
    等权会过度信任它的噪声。三个时间切点实测，b≈0.5 的融合 AUC 稳定高于 b=1
    （0.787 vs 0.777 @80%；0.823 vs 0.807 @90%）。b 越小越偏向"热度/质量塔"，
    调大则更看重个人口味。
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score

    two = tcfg.get("two_tower") or {}
    C = float(two.get("combiner_c", 1.0))
    tw = float(two.get("taste_weight", 0.5))
    lq, lt = _logit(p_q), _logit(p_t)
    fixed = (1.0, tw, 0.0)
    fixed_auc = float(roc_auc_score(y, _combine_logits(lq, lt, *fixed)))
    if bool(two.get("fixed_fallback", True)) or len(np.unique(y)) < 2:
        return fixed[0], fixed[1], fixed[2], "fixed", fixed_auc

    lr = LogisticRegression(C=C, max_iter=1000)
    lr.fit(np.column_stack([lq, lt]), y, sample_weight=w)
    a = max(0.0, float(lr.coef_[0][0]))
    b = max(0.0, float(lr.coef_[0][1]))
    c = float(lr.intercept_[0])
    lr_auc = float(roc_auc_score(y, _combine_logits(lq, lt, a, b, c)))
    return a, b, c, "lr", lr_auc


def _oof_tower_probs(pipeline, X, y_bin, w, n_splits):
    """用同一套 StratifiedKFold 折划分产出 OOF 概率（两塔共用保证样本对齐）。"""
    from sklearn.base import clone
    from sklearn.model_selection import StratifiedKFold

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    oof = np.zeros(len(y_bin))
    for tr, ev in skf.split(X, y_bin):
        m = clone(pipeline)
        m.fit(X.iloc[tr], y_bin[tr], clf__sample_weight=w[tr])
        oof[ev] = m.predict_proba(X.iloc[ev])[:, 1]
    return oof


def temporal_eval_two_tower(rows, tcfg, y_bin, times, w, eval_frac=0.2, k=10):
    """时间切分评估两塔：质量塔 / 口味塔 / 融合 / 固定融合 的 AUC 对比。

    两塔 OOF 用同一套折划分；top_authors / series_likes 只从训练段算。
    """
    from sklearn.base import clone
    from sklearn.metrics import roc_auc_score

    tr_idx, ev_idx = _temporal_split(times, eval_frac)
    if len(ev_idx) < 10 or len(np.unique(y_bin[tr_idx])) < 2 \
            or len(np.unique(y_bin[ev_idx])) < 2:
        return None

    tr_rows = [rows[i] for i in tr_idx]
    top = features.top_author_ids(tr_rows, int(tcfg["top_authors"]))
    sl = features.series_like_counts_from_rows(tr_rows)
    al = features.author_like_counts_from_rows(tr_rows)
    st = features.PreferenceStats.from_rows(tr_rows)
    X = features.build_frame(rows, top, sl, al, st)

    quality = features.build_pipeline(tcfg, numeric_only=True)
    taste = features.build_pipeline(tcfg, taste_only=True)

    y_tr, w_tr = y_bin[tr_idx], w[tr_idx]
    X_tr = X.iloc[tr_idx]
    n_splits = min(int(tcfg["cv_folds"]),
                   int((y_tr == 1).sum()), int((y_tr == 0).sum()))
    if n_splits >= 2:
        p_q = _oof_tower_probs(quality, X_tr, y_tr, w_tr, n_splits)
        p_t = _oof_tower_probs(taste, X_tr, y_tr, w_tr, n_splits)
        a, b, c, mode, comb_oof_auc = _fit_combiner(p_q, p_t, y_tr, w_tr, tcfg)
    else:
        a, b, c, mode, comb_oof_auc = 1.0, 1.0, 0.0, "fixed", None

    # 用全训练段重训两塔，在留出段评估
    q = clone(quality)
    q.fit(X.iloc[tr_idx], y_tr, clf__sample_weight=w_tr)
    t = clone(taste)
    t.fit(X.iloc[tr_idx], y_tr, clf__sample_weight=w_tr)
    q_ev = q.predict_proba(X.iloc[ev_idx])[:, 1]
    t_ev = t.predict_proba(X.iloc[ev_idx])[:, 1]
    lq_ev, lt_ev = _logit(q_ev), _logit(t_ev)
    blend_ev = _sigmoid(_combine_logits(lq_ev, lt_ev, a, b, c))
    # 参照组：等权（a=b=1）融合。它不是默认值，但能直观看出 taste_weight 调低
    # 到底带来了多少增益（b 由 two_tower.taste_weight 决定）
    equal_ev = _sigmoid(_combine_logits(lq_ev, lt_ev, 1.0, 1.0, 0.0))

    cutoff = datetime.fromtimestamp(times[ev_idx[0]])
    return {
        "quality_auc": float(roc_auc_score(y_bin[ev_idx], q_ev)),
        "taste_auc": float(roc_auc_score(y_bin[ev_idx], t_ev)),
        "blend_auc": float(roc_auc_score(y_bin[ev_idx], blend_ev)),
        "blend_equal_auc": float(roc_auc_score(y_bin[ev_idx], equal_ev)),
        "auc_exposure": _exposure_auc(rows, ev_idx, y_bin, blend_ev),
        "combiner": {"a": a, "b": b, "c": c, "mode": mode, "oof_auc": comb_oof_auc},
        "p_at_k": precision_at_k(y_bin[ev_idx], blend_ev, k),
        "ndcg_at_k": ndcg_at_k(y_bin[ev_idx], blend_ev, k),
        "cutoff": cutoff.strftime("%Y-%m-%d"),
        "n_eval": int(len(ev_idx)),
        "n_pos_eval": int(y_bin[ev_idx].sum()),
    }


def fit_two_tower(rows, tcfg, y_bin, w, top_authors, series_likes, author_likes=None,
                  stats=None):
    """全量数据拟合两塔 + 全量 OOF 拟合组合器，返回 TwoTowerScorer。"""
    from sklearn.base import clone

    X = features.build_frame(rows, top_authors, series_likes, author_likes, stats)
    quality = features.build_pipeline(tcfg, numeric_only=True)
    taste = features.build_pipeline(tcfg, taste_only=True)
    n_splits = min(int(tcfg["cv_folds"]),
                   int((y_bin == 1).sum()), int((y_bin == 0).sum()))
    if n_splits >= 2:
        p_q = _oof_tower_probs(quality, X, y_bin, w, n_splits)
        p_t = _oof_tower_probs(taste, X, y_bin, w, n_splits)
        a, b, c, mode, _ = _fit_combiner(p_q, p_t, y_bin, w, tcfg)
    else:
        a, b, c, mode = 1.0, 1.0, 0.0, "fixed"
    quality.fit(X, y_bin, clf__sample_weight=w)
    taste.fit(X, y_bin, clf__sample_weight=w)
    return features.TwoTowerScorer(quality, taste, a, b, c, mode)


def main(cfg=None, db_path=None, model_path=None):
    cfg = cfg or settings.load_config()
    tcfg = cfg["train"]
    model_name = (tcfg.get("model") or "logreg").lower()
    is_two_tower = model_name == "two_tower"
    # 屏蔽标签的作品默认不参与训练（视为"不想看到的信息"而非"厌恶样本"）
    exclude_blocked = not bool(cfg["recommend"].get("blocked_tags_as_negatives"))
    blocked_tags = list(cfg["recommend"].get("blocked_tags") or [])

    db_path = Path(db_path) if db_path else settings.DB_PATH
    model_path = Path(model_path) if model_path else settings.MODEL_PATH

    conn = db.connect(db_path)
    rows = db.load_labeled(conn, exclude_blocked=exclude_blocked,
                           blocked_tags=blocked_tags if exclude_blocked else None)
    conn.close()

    y = np.array([r["label"] for r in rows])
    pos = int((y == 1).sum())
    dislike = int((y == -1).sum())
    neg = int((y == 0).sum())
    mid = sum(1 for r in rows if r.get("label_source") == "explicit_mid")
    print(f"[数据] 正样本（收藏/👍）{pos} ｜ 负样本 {neg}（含降权的推荐流未收藏）"
          f" ｜ 👎 显式负样本 {dislike} ｜ 😐 中评 {mid}")
    if pos == 0 or (neg + dislike) == 0:
        print("[终止] 正负样本至少各需 1 条。请先运行 python collect_data.py 采集数据，"
              "或在报告里点 👍/👎。")
        return None
    if pos < 30:
        print(f"[提示] 正样本只有 {pos} 条（<30），模型效果可能有限；"
              f"多收藏、多使用一段时间后重跑训练会明显更好。")

    # 训练目标是二分类：👎(-1) 与 0 都算负类，权重区分可信度
    y_bin = (y == 1).astype(int)

    # 样本权重 = 类平衡系数 × PU 来源权重（config 里的数值是负类内的字面相对强度）
    w_src = np.array(db.sample_weights(
        rows, tcfg.get("negative_weights") or {},
        half_life_days=float(tcfg.get("time_decay_half_life_days", 365) or 0),
        min_decay=float(tcfg.get("time_decay_min", 0.2))))
    n_total, n_pos_cls = len(y_bin), int(y_bin.sum())
    n_neg_cls = n_total - n_pos_cls
    balance = np.where(y_bin == 1, n_total / (2.0 * n_pos_cls),
                       n_total / (2.0 * n_neg_cls))
    w = balance * w_src

    top_authors = features.top_author_ids(rows, int(tcfg["top_authors"]))
    series_likes = features.series_like_counts_from_rows(rows)
    author_likes = features.author_like_counts_from_rows(rows)
    # 偏好率统计：全量已标注数据（部署时的口径——打分阶段就是拿这份统计算特征）
    stats = features.PreferenceStats.from_rows(
        rows,
        k_tag=float(tcfg.get("pref_smoothing_tags", 8.0)),
        k_author=float(tcfg.get("pref_smoothing_authors", 4.0)),
        k_series=float(tcfg.get("pref_smoothing_series", 4.0)),
    )
    X = features.build_frame(rows, top_authors, series_likes, author_likes, stats)
    pipeline = features.build_pipeline(tcfg)
    times = np.array([_ts(r.get("create_date")) for r in rows])

    # ---- 评估一：时间切分（与"对推荐流重排"的目标对齐；top_authors 只取训练段）----
    te = temporal_eval(rows, tcfg, y_bin, times, w)
    te_base = temporal_eval(rows, tcfg, y_bin, times, w, numeric_only=True)
    te_tt = temporal_eval_two_tower(rows, tcfg, y_bin, times, w) if is_two_tower else None
    baseline_ge_full = False
    if is_two_tower and te_tt:
        gain = te_tt["blend_auc"] - te_tt["quality_auc"]
        old_s = f"{te['auc']:.3f}" if te else "—"
        print(f"[评估·时间切分·两塔] 训练截至 {te_tt['cutoff']}，留出集 {te_tt['n_eval']} 部"
              f"（正样本 {te_tt['n_pos_eval']}）")
        print(f"[评估·时间切分·两塔] 质量塔 AUC {te_tt['quality_auc']:.3f} ｜ "
              f"口味塔 AUC {te_tt['taste_auc']:.3f} ｜ 融合 AUC {te_tt['blend_auc']:.3f}"
              f"（taste_gain {gain:+.3f}）｜ 等权融合 {te_tt['blend_equal_auc']:.3f} ｜ "
              f"旧单模型 {old_s}")
        if te_tt.get("auc_exposure") is not None:
            print(f"[评估·时间切分·两塔] 留出集里排除「关注旧作回溯」负样本后的 AUC "
                  f"{te_tt['auc_exposure']:.3f}  ← 更接近'给推荐流新作重排'的真实任务")
        baseline_ge_full = te_tt["quality_auc"] >= te_tt["blend_auc"]
    elif te:
        print(f"[评估·时间切分] 训练截至 {te['cutoff']}，留出集 {te['n_eval']} 部"
              f"（正样本 {te['n_pos_eval']}）")
        p10s = f"{te['p_at_k']:.0%}" if te["p_at_k"] is not None else "—"
        ndcgs = f"{te['ndcg_at_k']:.3f}" if te["ndcg_at_k"] is not None else "—"
        print(f"[评估·时间切分] 全特征：AUC {te['auc']:.3f} ｜ P@10 {p10s} ｜ NDCG@10 {ndcgs}")
        if te.get("auc_exposure") is not None:
            print(f"[评估·时间切分] 排除「关注旧作回溯」负样本后的 AUC "
                  f"{te['auc_exposure']:.3f}  ← 更接近'给推荐流新作重排'的真实任务")
        if te_base:
            print(f"[评估·时间切分] 仅元数据基线：AUC {te_base['auc']:.3f}"
                  f"  ← 接近全特征则说明时间/热度混淆主导，标签特征没学到东西")
        baseline_ge_full = bool(te_base and te_base["auc"] >= te["auc"])
    else:
        print("[评估·时间切分] 时间分布无法切出含两类样本的留出集，已跳过")

    # 两塔：只有融合确实优于质量塔才保存两塔，否则自动回退单模型（避免"复杂但无增益"）
    saved_two_tower = False
    if is_two_tower:
        if te_tt is None:
            print("[两塔] 时间切分无法评估，仍保存两塔模型（质量塔保证不劣于纯元数据）")
            saved_two_tower = True
        elif te_tt["blend_auc"] > te_tt["quality_auc"]:
            saved_two_tower = True
            print(f"[两塔] 融合优于质量塔（taste_gain {gain:+.3f}），保存两塔模型")
        else:
            print("[两塔] 融合未优于质量塔（口味塔无增益），自动回退保存单模型；"
                  "可继续积累数据后重试，或把 train.model 改回 logreg。")

    if not is_two_tower and baseline_ge_full:
        print("[警告] 元数据基线 AUC ≥ 全特征 AUC：标签/作者等口味特征未跑赢热度捷径。"
              "常见原因：①热度/收藏数随作品变老而增长，天然与\"更可能被收藏\"相关（时间混淆）；"
              "②口味特征在时间留出集上泛化弱。可尝试：关闭 train.caption_features、"
              "积累更多数据、调低 train.logreg_c，或改用两塔（train.model: two_tower）。"
              "注意：该指标偏低不代表推荐不可用——实际用途是在同一批新作内重排。")

    # ---- 评估二：随机 CV（仅参考，易被时间/热度捷径抬高）----
    n_splits = max(2, min(int(tcfg["cv_folds"]), pos, neg + dislike))
    cv_auc, cv_auc_std = None, None
    if min(pos, neg + dislike) >= 2:
        from sklearn.base import clone
        from sklearn.metrics import roc_auc_score
        from sklearn.model_selection import StratifiedKFold
        cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
        aucs = []
        for tr, ev in cv.split(X, y_bin):
            m = clone(pipeline)
            m.fit(X.iloc[tr], y_bin[tr], clf__sample_weight=w[tr])
            aucs.append(roc_auc_score(y_bin[ev], m.predict_proba(X.iloc[ev])[:, 1]))
        cv_auc, cv_auc_std = float(np.mean(aucs)), float(np.std(aucs))
        print(f"[评估·随机CV] AUC {cv_auc:.3f} ± {cv_auc_std:.3f}（仅参考）")
    else:
        print("[评估·随机CV] 某一类样本不足 2 条，跳过")

    # ---- 全量训练（带样本权重）----
    scorer = None
    q_pos, q_neg = [], []
    if saved_two_tower:
        scorer = fit_two_tower(rows, tcfg, y_bin, w, top_authors, series_likes,
                               author_likes, stats)
        pos_profile, neg_profile = features.taste_profile(scorer.taste_pipeline, rows)
        q_pos, q_neg = features.taste_profile(scorer.quality_pipeline, rows)
    else:
        pipeline.fit(X, y_bin, clf__sample_weight=w)
        pos_profile, neg_profile = features.taste_profile(pipeline, rows)

    if not pos_profile and not neg_profile:
        print("\n[提示] 当前模型不提供线性权重（如 LightGBM），跳过口味画像")
    else:
        title = "口味画像（口味塔）" if saved_two_tower else "你的口味画像"
        print(f"\n===== {title}（模型学到的高分信号）=====")
        for name, c in pos_profile:
            print(f"  + {name:<28} 权重 {c:+.3f}")
        print("----- 反向信号（模型学到的低分信号）-----")
        for name, c in neg_profile:
            print(f"  - {name:<28} 权重 {c:+.3f}")
    if saved_two_tower and (q_pos or q_neg):
        # 质量塔特征少（<top_pos），q_pos/q_neg 会重复列同一批特征，这里去重后统一排序
        merged = {name: c for name, c in (list(q_pos) + list(q_neg))}
        print("\n===== 质量塔（外部元数据）系数 =====")
        for name, c in sorted(merged.items(), key=lambda kv: -kv[1]):
            print(f"  {name:<28} 权重 {c:+.3f}")

    # 作者口味榜：偏好率特征把"作者收藏率"做成了可学习信号，但线性系数只有一个，
    # 看不出具体是哪位作者。这里直接按平滑收藏率列出（至少 min_works 部作品，
    # 防"1 部全收"的巧合霸榜），比 one-hot 的权重更可读。
    au_rows = stats.top_authors(10, min_works=int(tcfg.get("pref_author_min_works", 3)))
    if au_rows:
        name_of = {str(r["user_id"]): r.get("user_name") or str(r["user_id"])
                   for r in rows if r.get("user_id")}
        print(f"\n===== 作者口味榜（平滑收藏率，至少 {tcfg.get('pref_author_min_works', 3)} 部作品）=====")
        for uid, n_works, p_works, rate in au_rows:
            print(f"  {name_of.get(uid, uid):<24} 收藏率 {rate:>5.0%}"
                  f"（{p_works}/{n_works} 部）")

    # ---- 高价值标签候选（你喜欢但稀少的标签）----
    cands = high_value_tag_candidates(rows)
    if cands:
        print("\n===== 高价值标签候选（收藏率高、作品稀少，适合加入 boost_tags）=====")
        for t, rate, p, tot in cands:
            print(f"  ★ {t:<24} 收藏率 {rate:>5.0%}（{p}/{tot} 部）")

    # ---- 订阅源：把口味前几名标签交给订阅通道（recommend.py 读取）----
    sub_cfg = cfg.get("subscribe") or {}
    from_train = int(sub_cfg.get("from_train", 5) or 0)
    min_support = int(sub_cfg.get("min_train_support", 20) or 0)
    from_taste = int(sub_cfg.get("from_taste", 10) or 0)
    if from_train > 0 or from_taste > 0:
        merged = []
        # 高价值候选（收藏率高）优先，但要求足够支持度，避免 2~5 部的稀有噪音标签
        for t, _rate, _p, tot in cands:
            if tot >= min_support and t not in merged:
                merged.append(t)
        for name, _ in pos_profile:  # 其次是口味画像的正向标签
            if name.startswith("标签:") and name[3:] not in merged:
                merged.append(name[3:])
        top_tags = merged[:from_train]

        # 口味画像（口味塔）的正向标签前 N 名也并入订阅源：只取"标签:"特征，
        # 作者/系列等其他特征不要，且只取正权重（负权重=模型学到的"不喜欢"，
        # 不该订阅）。画像默认只回前 15 个特征，名额可能被作者占掉，这里取
        # 更深的前 200 名再过滤，保证凑够 N 个"标签"。
        # 单独存 taste_tags 字段，subscribe.resolve_tags 保证不被 from_train 截掉
        taste_tags = []
        if from_taste > 0:
            pipe_taste = scorer.taste_pipeline if saved_two_tower else pipeline
            pos_deep, _ = features.taste_profile(pipe_taste, rows, top_pos=200)
            for name, c in pos_deep:
                if c <= 0:
                    break  # 按权重降序，到这里已无非负权重特征
                if not name.startswith("标签:"):
                    continue
                t = name[3:]
                if t not in taste_tags:
                    taste_tags.append(t)
                if len(taste_tags) >= from_taste:
                    break
        out = settings.DATA_DIR / "train_top_tags.json"
        atomic_write_text(
            out,
            json.dumps({"generated_at": db.now_iso(), "tags": top_tags,
                        "taste_tags": taste_tags},
                       ensure_ascii=False))
        print(f"[订阅] 已写入订阅源：train 口味标签 {top_tags} ｜ "
              f"口味画像（口味塔）标签前 {len(taste_tags)} 名：{taste_tags}")

    from sklearn import __version__ as sklearn_version
    effective_model = "two_tower" if saved_two_tower else (
        "logreg" if is_two_tower else model_name)
    if saved_two_tower:
        meta = {
            "cv_auc": cv_auc, "cv_auc_std": cv_auc_std,
            "temporal_auc": te_tt["blend_auc"],
            "temporal_p_at_10": te_tt["p_at_k"],
            "temporal_ndcg_at_10": te_tt["ndcg_at_k"],
            "baseline_auc": te_tt["quality_auc"],
            "quality_auc": te_tt["quality_auc"],
            "taste_auc": te_tt["taste_auc"],
            "blend_auc": te_tt["blend_auc"],
            "blend_equal_auc": te_tt["blend_equal_auc"],
            "taste_weight": float((tcfg.get("two_tower") or {}).get("taste_weight", 0.5)),
            "auc_exposure": te_tt.get("auc_exposure"),
            "taste_gain": te_tt["blend_auc"] - te_tt["quality_auc"],
            "combiner": te_tt["combiner"],
            "old_single_auc": te["auc"] if te else None,
            "baseline_ge_full": te_tt["quality_auc"] >= te_tt["blend_auc"],
            "n_pos": pos, "n_neg": neg, "n_dislike": dislike, "n_mid": mid,
            "trained_at": db.now_iso(),
            "model": effective_model, "sklearn_version": sklearn_version,
        }
    else:
        meta = {
            "cv_auc": cv_auc, "cv_auc_std": cv_auc_std,
            "temporal_auc": te["auc"] if te else None,
            "temporal_p_at_10": te["p_at_k"] if te else None,
            "temporal_ndcg_at_10": te["ndcg_at_k"] if te else None,
            "baseline_auc": te_base["auc"] if te_base else None,
            "auc_exposure": te.get("auc_exposure") if te else None,
            "baseline_ge_full": baseline_ge_full,
            "old_single_auc": te["auc"] if te else None,
            "n_pos": pos, "n_neg": neg, "n_dislike": dislike, "n_mid": mid,
            "trained_at": db.now_iso(),
            "model": effective_model, "sklearn_version": sklearn_version,
        }
    model_path.parent.mkdir(parents=True, exist_ok=True)
    # stats 与模型一起保存：打分时（recommend/subscribe）直接复用训练时的收藏率
    # 统计，调用方不需要再算一遍，也不会出现"训练用 A 口径、打分用 B 口径"的错位
    if saved_two_tower:
        joblib.dump({"model_type": "two_tower", "scorer": scorer, "stats": stats,
                     "top_authors": sorted(top_authors), "meta": meta}, model_path)
    else:
        joblib.dump({"model_type": "single", "pipeline": pipeline, "stats": stats,
                     "top_authors": sorted(top_authors), "meta": meta}, model_path)
    print(f"\n[完成] 模型已保存：{model_path}（{effective_model}）")
    print("下一步：python tune_boost.py（可选）→ python recommend.py")
    return meta


if __name__ == "__main__":
    main()
