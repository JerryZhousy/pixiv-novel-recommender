"""抓取推荐流 → 打分 → 标签屏蔽 → 渲染 HTML 报告。

已评分过的作品（scores 表）自动跳过，重复运行不会重复展示。
被屏蔽标签命中的作品仍会打分并记录，只是不进报告。
"""
import bisect
import json
import math
import re
import webbrowser
from collections import Counter
from datetime import datetime, timedelta
from pathlib import Path

import joblib
import yaml
from jinja2 import Environment, FileSystemLoader

from core import blocklist, db, features, report_json, settings
from core.pixiv_client import PixivClient


_JP_KANA_RE = re.compile(r"[\u3040-\u30ff]")


def _is_japanese(text):
    """标签里出现平假名/片假名 → 当作日文，模板给它加 lang="ja"。

    只用假名判断：日文标签离不开假名（送假名、助词、片假名词），而中文标签
    （含「中文」「百合」这类汉字词）不含假名。中文作品挂日文系列标签（鬼滅の刃）
    也会被正确标成日文——这正是我们想要的字形。
    """
    return bool(_JP_KANA_RE.search(str(text or "")))


def _fmt_len(n):
    """字数：过万就换"万字"，跟卡片上其它数字（♥ 1.0 万）保持同一套量纲。"""
    try:
        n = int(n or 0)
    except (TypeError, ValueError):
        return "–"
    return f"{n / 10000:.1f} 万字" if n >= 10000 else f"{n} 字"


def _fmt_num(n):
    try:
        n = int(n or 0)
    except (TypeError, ValueError):
        return "–"
    return f"{n / 10000:.1f} 万" if n >= 10000 else str(n)


def _fmt_series(name):
    """系列名补书名号，但名字里**已经**带《》时不再套一层。

    Pixiv 的 series_title 有时就是作品名（《人偶女仆》），直接套会渲染成
    《《人偶女仆》》——线上报告里出现过 8 处。
    """
    s = str(name or "").strip()
    if not s:
        return ""
    return s if s[0] in "《（(" else f"《{s}》"


def resolve_blocked_tags(cfg):
    """屏蔽标签 = config.yaml 的 recommend.blocked_tags + 报告页「🏷」点选的补充名单。"""
    tags = [t.strip() for t in (cfg["recommend"].get("blocked_tags") or [])
            if t and t.strip()]
    for t in blocklist.load():
        if t not in tags:
            tags.append(t)
    return tags


def normalize_boost(rec_cfg):
    """boost_tags 支持三种写法，返回 {标签: 倍率}：

      - 列表 + boost_factor：["A", "B"] → {A: f, B: f}（统一倍率）
      - 映射：{A: 3.0, B: 0.4}（各自倍率：>1 加分、<1 减分、=1 无效果）
      - 映射的列表：[{A: 3.0}, {B: 0.4}]——宽容写法，逐项合并；
        否则 dict 会被 str() 成 "{'A': 3.0}" 这种假标签名，倍率静默失效

    倍率必须 > 0：0 或负数会让 odds 归零/变号，分数变成 0 或 NaN，
    语义上等于"屏蔽"——那件事交给 blocked_tags，别用乘法表达。
    """
    def _ok(k, v):
        """校验单个倍率；非法时打印一次警告并返回 None。"""
        try:
            f = float(v)
        except (TypeError, ValueError):
            print(f"[警告] boost_tags 的倍率 {k}: {v!r} 不是数字，已忽略")
            return None
        if f <= 0:
            print(f"[警告] boost_tags 的倍率 {k}: {v!r} 必须 >0"
                  f"（<1 表示降权，想屏蔽请用 blocked_tags），已忽略")
            return None
        return f

    bt = rec_cfg.get("boost_tags") or []
    if isinstance(bt, dict):
        out = {}
        for k, v in bt.items():
            k = str(k).strip()
            if not k:
                continue
            f = _ok(k, v)
            if f is not None:
                out[k] = f
        return out
    try:
        factor = float(rec_cfg.get("boost_factor", 2.0))
    except (TypeError, ValueError):
        factor = 2.0
    if factor <= 0:
        print(f"[警告] boost_factor={rec_cfg.get('boost_factor')!r} 必须 >0，已按 1.0（无效果）处理")
        factor = 1.0
    out = {}
    for item in bt:
        if isinstance(item, dict):
            for k, v in item.items():
                k = str(k).strip()
                if not k:
                    continue
                f = _ok(k, v)
                if f is not None:
                    out[k] = f
            continue
        t = str(item).strip()
        if t:
            out[t] = factor
    return out


def apply_boost(prob, boost_map, matched):
    """按赔率（odds）乘数调整分数：**倍率 >1 加分、<1 减分**。

    在赔率空间做乘法是保持概率语义的合规方式：p=0.5、倍率 3 → p'=0.75；
    p=0.5、倍率 0.5 → p'=0.33。命中多个标签时倍率连乘。

    旧实现末尾有 `max(prob, ...)`，导致倍率 <1 时被静默夹回原分——也就是说
    "我讨厌这个标签"根本表达不出来，只能靠 blocked_tags 硬过滤（一刀切，
    连带屏蔽掉这个标签下你其实喜欢的作品）。现在允许减分，倍率就是纯粹的
    odds 乘数，方向由数值本身决定。

    倍率必须 >0（见 normalize_boost）：0 会让 odds 归零、分数变成 0，
    语义上等于"屏蔽"，那件事应该交给 blocked_tags，而不是一个乘法。
    """
    if not matched:
        return prob
    p = min(max(prob, 1e-6), 1.0 - 1e-6)
    odds = p / (1.0 - p)
    for t in matched:
        odds *= boost_map[t]
    return min(max(odds / (1.0 + odds), 1e-6), 0.999)


def split_boost_tags(boost_map, matched):
    """把命中的标签按方向拆成 (加分标签, 减分标签)。

    展示层要区分方向：加分挂「★ 高价值标签（已加权）」，减分挂
    「↓ 已降权」。混在一起会让一部被降权的作品看起来像被推荐加权了。
    """
    up, down = [], []
    for t in matched or []:
        f = boost_map.get(t, 1.0)
        if f > 1:
            up.append(t)
        elif f < 1:
            down.append(t)
    return up, down


def apply_diversity(candidates, top_n, mmr_lambda=0.7, max_per_author=2):
    """slate 级重排：MMR（相关性-多样性权衡）+ 同作者配额。

    candidates 须已按分数降序。先按 MMR 贪心选择（λ·分数 − (1−λ)·与已选的最大
    相似度，相似度 = 0.7·标签 Jaccard + 0.3·同作者），作者命中配额的作品跳过；
    若配额把候选全部卡死则放开兜底，保证报告不为空。
    """
    n = len(candidates)
    if n == 0 or top_n <= 0:
        return []
    lam = float(mmr_lambda)

    # 性能：原实现对每个候选反复 set(tags)、并对整条 picked 重算最大相似度，
    # 4268 部候选 × 45 席要算 420 万次（本机实测 7.3s，占整次出报告的 2/3）。
    # 这里把标签集合/作者/分数摊平成并列数组（每个候选只 set 一次），
    # 并用 pen[i] 增量维护"与已选集合的最大相似度"——每选出一部只更新一遍，
    # 数学上与原式 max(sim(i, p) for p in picked) 完全等价。
    def _mmr_tags(it):
        tc = it.get("tags_content")
        if tc:
            return set(tc)
        raw = it.get("tags") or ()
        ct = {t for t in raw if features.is_content_tag(t)}
        return ct if ct else set(raw)

    tag_sets = [_mmr_tags(it) for it in candidates]
    authors = [it.get("author") for it in candidates]
    scores = [it["score"] for it in candidates]
    pen = [0.0] * n
    alive = [True] * n
    picked, author_cnt = [], {}
    for _ in range(min(int(top_n), n)):
        best, best_val = -1, None
        for i in range(n):
            if not alive[i]:
                continue
            a = authors[i]
            if a and author_cnt.get(a, 0) >= max_per_author:
                continue
            val = lam * scores[i] - (1 - lam) * pen[i]
            if best_val is None or val > best_val:
                best, best_val = i, val
        if best < 0:  # 配额卡死兜底：取剩余最高分（candidates 已按分数降序）
            best = next(i for i in range(n) if alive[i])
        alive[best] = False
        a = authors[best]
        if a:
            author_cnt[a] = author_cnt.get(a, 0) + 1
        picked.append(candidates[best])
        sb = tag_sets[best]
        for i in range(n):
            if not alive[i]:
                continue
            si = tag_sets[i]
            inter = len(si & sb)
            union = len(si) + len(sb) - inter
            jac = inter / union if union else 0.0
            s = 0.7 * jac + (0.3 if (authors[i] and authors[i] == a) else 0.0)
            if s > pen[i]:
                pen[i] = s
    return picked


def exploration_items(pool, shown, n_slots, stratified=False):
    """探索位：从候选池 30%~70% 分位带挑 n_slots 部，补进报告尾部。

    纯按分展示只会收集头部反馈，模型永远不知道中游作品喜不喜欢（反馈闭环）。
    探索项打上 explore 标记（模板渲染「🧪 探索」徽章）；被点开后走
    clicked_unbookmarked / 收藏 等通道，比头部作品的反馈更有信息量。
    pool 必须已按分数降序；已在 shown 里的不重复选；分位带不足时有多少给多少。
    stratified=True 时在 30%~70% 分位带内等距分层抽样，避免探索槽位全部挤在 30% 上界。
    """
    if n_slots <= 0:
        return []
    n = len(pool)
    lo = max(1, math.ceil(n * 0.3))
    hi = max(1, math.ceil(n * 0.7))
    shown_ids = {i["novel_id"] for i in shown}
    band = [it for rank, it in enumerate(pool, 1)
            if lo <= rank <= hi and it["novel_id"] not in shown_ids]
    if not band:
        return []
    if stratified and len(band) > n_slots:
        if n_slots == 1:
            indices = [len(band) // 2]
        else:
            indices = []
            for k in range(n_slots):
                idx = int(round(k * (len(band) - 1) / (n_slots - 1)))
                if idx not in indices:
                    indices.append(idx)
        chosen = [band[idx] for idx in indices]
    else:
        chosen = band[:n_slots]
    for it in chosen:
        it["explore"] = True
    return chosen


def dedupe_series(items):
    """同一系列只保留分数最高的一章。items 须已按分数降序（先出现的就是最高分）。

    报告会把系列作品的标题和链接都换成「第 1 章 …」，所以同系列的第 2、3 章在报告
    里显示成**完全一样**的标题，看起来像重复卡片（实测 50 部里有 3 个系列各出现
    两次）。而"这个系列值不值得读"的信息，在分数最高的那一章里已经包含了。

    归并键：优先 series_id；老库的行还没有 series_id（要等 enrich_series 解析），
    用系列标题兜底。但两种键**必须能对上**——否则"有 id 的新行"和"只有标题的老行"
    会被当成两个不同系列，重复照样存在（实测漏掉一对）。所以先扫一遍建立
    标题 → series_id 的映射，让老行也能归到同一个 id 下。
    """
    def as_int(v):
        try:
            return int(v)
        except (TypeError, ValueError):
            return None

    # 第一遍：同一 (标题, 作者) 下只要有一行带 series_id，这个系列就认这个 id。
    # 带上作者是因为系列标题是用户自己起的，不同作者完全可能都叫「短編集」——
    # 只按标题归并会把两个无关系列错并成一个。
    title_to_id = {}
    for it in items:
        sid = as_int(it.get("series_id"))
        title = (it.get("series_title") or "").strip()
        if sid and title:
            title_to_id.setdefault((title, it.get("author")), sid)

    seen = set()
    out = []
    for it in items:
        title = (it.get("series_title") or "").strip()
        sid = as_int(it.get("series_id")) or title_to_id.get((title, it.get("author")))
        if sid:
            key = ("id", sid)
        elif title:
            key = ("title", title, it.get("author"))
        else:
            key = ("novel", it["novel_id"])   # 不同作品同名不算同一系列
        if key in seen:
            continue
        seen.add(key)
        out.append(it)
    return out


def apply_source_quota(pool, selected, quotas, max_per_author=0):
    """给指定来源保底若干席位（下限，不是上限）。返回按分数降序的新展示列表。

    为什么需要：质量塔靠收藏/浏览数判断"值不值得看"，刚发布的作品还没有热度
    信号，分数被系统性压低。实测订阅通道的口味塔中位 0.55（与推荐流 0.56 持平），
    质量塔只有 0.15（推荐流 0.48）——两塔权重是质量 1.0 / 口味 0.5，于是 50 部的
    报告里只能进 2 部。纯按分数混排是诚实的，但等于把这个通道关掉。

    只在"该来源进得太少"时才动手：从池子里取该来源分数最高、尚未被选中的作品，
    挤掉列表里分数最低、且**不属于任何保底来源**的作品（别的来源也才刚够保底时
    不能挤）。探索位（explore）不参与挤占——它是刻意保留的反馈采样。
    被挤掉的作品这次没有展示，仍在候选池里，下次运行照样有机会。
    """
    if not quotas:
        return list(selected)
    order = sorted(selected, key=lambda i: -i["score"])
    if not order:
        return order

    def count(src):
        return sum(1 for i in order if i.get("label_source") == src)

    def pick_victim():
        """分数最低、可以挤掉的展示项：非保底来源，或该来源已超额。"""
        for it in sorted(order, key=lambda i: i["score"]):
            if it.get("explore"):
                continue                       # 探索位是刻意留的反馈采样，不挤
            src = it.get("label_source")
            need = int(quotas.get(src) or 0)
            if need > 0 and count(src) <= need:
                continue                       # 这个来源也才刚够保底
            return it
        return None

    for src, need in quotas.items():
        need = int(need or 0)
        if need <= 0:
            continue
        missing = need - count(src)
        if missing <= 0:
            continue                           # 自然排名已经够了，配额不干预
        chosen = {i["novel_id"] for i in order}
        cands = sorted(
            (i for i in pool
             if i.get("label_source") == src and i["novel_id"] not in chosen),
            key=lambda i: -i["score"])
        # 先按同作者上限挑；挑不满再放开——配额的意义是让这个来源露面，
        # 宁可破一次作者上限，也不要把保底席位空着
        for respect_author in (True, False):
            for cand in cands:
                if missing <= 0:
                    break
                if cand["novel_id"] in chosen:
                    continue
                if respect_author and max_per_author and \
                        sum(1 for i in order
                            if i.get("author") == cand.get("author")) >= max_per_author:
                    continue
                victim = pick_victim()
                if victim is None:
                    missing = 0          # 没有可挤的了（列表里全是保底/探索位）
                    break
                order.remove(victim)
                order.append(cand)
                chosen.discard(victim["novel_id"])
                chosen.add(cand["novel_id"])
                missing -= 1
            if missing <= 0:
                break
    order.sort(key=lambda i: -i["score"])
    return order


# 老虎机默认调节的非推荐流通道：推荐流供给最大且质量塔天然占优，不需要保底；
# 其余 6 个通道要么刚发布没热度（订阅/关注/新作），要么供给少易被淹没（同好/同作者/系列续章）
_BANDIT_DEFAULT_CHANNELS = (
    "subscription",
    "peer_recent",
    "series_recent",
    "author_recent",
    "follow_recent",
    "new_recent",
)


def compute_channel_logit_biases(stats, cal_cfg=None):
    """分来源 Logit 校准偏置估计（docs/source-as-weight-20261031.md §4.3）。

    公式：
        b_c = logit((signal_c + α·p₀) / (shown_c + α)) - logit(p₀)
    安全门槛：
        单通道需同时满足 shown_c >= min_impressions（默认 300）且
        signal_c >= min_clicks（默认 15）才允许 b_c != 0，否则强制返回 0.0。
        数据不足时绝不凭几条点击移动整个通道的排序。
    """
    cal_cfg = cal_cfg or {}
    if not cal_cfg.get("enabled", True):
        return {ch: 0.0 for ch in (stats or {})}
    alpha = max(0.0, float(cal_cfg.get("prior_strength", 100.0) or 0.0))
    min_imp = max(1, int(cal_cfg.get("min_impressions", 300) or 300))
    min_clk = max(1, int(cal_cfg.get("min_clicks", 15) or 15))
    max_bias = max(0.0, float(cal_cfg.get("max_abs_bias", 1.0) or 1.0))
    sig_key = "hits" if cal_cfg.get("use_hits", False) else "clicks"

    total_shown = sum(int((v or {}).get("shown", 0) or 0) for v in (stats or {}).values())
    total_sig = sum(int((v or {}).get(sig_key, 0) or 0) for v in (stats or {}).values())
    if total_shown <= 0 or total_sig <= 0 or total_sig >= total_shown:
        return {ch: 0.0 for ch in (stats or {})}

    p0 = min(max(total_sig / total_shown, 1e-6), 1.0 - 1e-6)
    logit_p0 = math.log(p0 / (1.0 - p0))
    out = {}
    for ch, st in (stats or {}).items():
        shown = int((st or {}).get("shown", 0) or 0)
        sig = min(shown, max(0, int((st or {}).get(sig_key, 0) or 0)))
        if shown < min_imp or sig < min_clk:
            out[ch] = 0.0
            continue
        p_c = (sig + alpha * p0) / (shown + alpha)
        p_c = min(max(p_c, 1e-6), 1.0 - 1e-6)
        b_c = math.log(p_c / (1.0 - p_c)) - logit_p0
        if max_bias > 0:
            b_c = min(max(b_c, -max_bias), max_bias)
        out[ch] = float(b_c)
    return out


def apply_channel_calibration(items, biases):
    """把分来源校准偏置叠加到模型分数的 logit 上（b_c=0 时原样保持）。"""
    if not items or not biases:
        return items
    for it in items:
        src = it.get("label_source")
        b = float(biases.get(src) or 0.0)
        if abs(b) <= 1e-12:
            continue
        p = min(max(float(it["score"]), 1e-6), 1.0 - 1e-6)
        logit = math.log(p / (1.0 - p)) + b
        sc = 1.0 / (1.0 + math.exp(-logit))
        it["score"] = float(sc)
        it["score_pct"] = int(round(sc * 100))
        it["channel_bias"] = round(b, 4)
    return items


def compute_bandit_quotas(pool, stats, top_n, bandit_cfg=None, manual_quotas=None):
    """多臂老虎机动态来源配额（docs/source-as-weight-20261031.md §4.4）。

    不改动单部作品的打分，而是根据各通道历史曝光与点击/好评反馈动态分配保底席位：
      - 每个通道维护后验 Beta(α₀ + signal_c, β₀ + shown_c - signal_c)
      - mode="thompson" 时从 Beta 后验采样本轮权重；mode="posterior_mean" 时取后验均值
      - 任何在候选池里有货的通道至少获得 min_quota 席（防止冷启动 0 点击通道被压到 0 席）
      - respect_manual_floor=True 时与手写 source_quota 取 max，手写保底依然算数
    返回 {label_source: 席位数}，可直接传给 apply_source_quota。
    """
    import random as _random

    bcfg = bandit_cfg or {}
    manual = {k: int(v or 0) for k, v in (manual_quotas or {}).items() if int(v or 0) > 0}
    if not bcfg.get("enabled", False):
        return manual

    channels = tuple(bcfg.get("channels") or _BANDIT_DEFAULT_CHANNELS)
    avail = Counter(i.get("label_source") for i in (pool or []) if i.get("label_source"))
    active = [ch for ch in channels if avail.get(ch, 0) > 0]
    if not active:
        return manual

    top_n = max(1, int(top_n or 50))
    ratio = min(max(float(bcfg.get("budget_ratio", 0.30) or 0.30), 0.0), 0.90)
    min_q = max(0, int(bcfg.get("min_quota", 1) or 0))
    a0 = max(1e-3, float(bcfg.get("prior_alpha", 1.0) or 1.0))
    b0 = max(1e-3, float(bcfg.get("prior_beta", 1.0) or 1.0))
    mode = str(bcfg.get("mode") or "thompson").strip().lower()
    sig_key = "hits" if bcfg.get("use_hits", True) else "clicks"
    rng = _random.Random(bcfg.get("seed"))

    weights = {}
    for ch in active:
        st = (stats or {}).get(ch) or {}
        shown = max(0, int(st.get("shown", 0) or 0))
        sig = min(shown, max(0, int(st.get(sig_key, 0) or 0)))
        alpha = a0 + sig
        beta = b0 + max(0, shown - sig)
        if mode == "posterior_mean":
            weights[ch] = alpha / (alpha + beta)
        else:
            weights[ch] = rng.betavariate(alpha, beta)

    # 先给每个有候选的通道发探索保底席位，剩余预算按老虎机权重比例分配（最大余数法）
    quotas = {ch: min(avail[ch], min_q) for ch in active}
    total_cap = sum(avail[ch] for ch in active)
    budget = min(total_cap, max(sum(quotas.values()), int(round(top_n * ratio))))
    rem = max(0, budget - sum(quotas.values()))

    if rem > 0:
        w_sum = sum(weights.values()) or float(len(active))
        raw_extra = {
            ch: rem * (weights[ch] / w_sum)
            for ch in active
        }
        for ch in active:
            add = min(avail[ch] - quotas[ch], int(math.floor(raw_extra[ch])))
            quotas[ch] += max(0, add)
        leftover = budget - sum(quotas.values())
        # 余数从大到小补齐（相同余数按后验权重降序）
        order = sorted(
            active,
            key=lambda ch: (-(raw_extra[ch] - math.floor(raw_extra[ch])), -weights[ch], ch),
        )
        while leftover > 0:
            progressed = False
            for ch in order:
                if leftover <= 0:
                    break
                if quotas[ch] < avail[ch]:
                    quotas[ch] += 1
                    leftover -= 1
                    progressed = True
            if not progressed:
                break

    if bcfg.get("respect_manual_floor", True):
        for ch, mq in manual.items():
            quotas[ch] = max(quotas.get(ch, 0), mq)
    return {ch: int(q) for ch, q in quotas.items() if int(q) > 0}


def _better_count(pool_sorted, score):
    """降序池中分数严格高于 score 的个数（并列不算更优）。

    降序列表取负即为升序，二分求边界；避免对整个池子逐条线性扫描。
    """
    return bisect.bisect_left(pool_sorted, -score, key=lambda x: -x)


def tier_for(score, pool_sorted):
    """按传入分数集合的分位数分档（相对名次，不是概率）：前 20% 强推、前 50% 可看、其余略过。

    pool_sorted 必须是**将要展示的那批**分数（已降序），不是整个候选池——
    按池子算会让前 20% 覆盖整个面板，三档退化成一档（见 main() 里的说明）。
    调用方只排一次，避免逐条重排整个池子。
    """
    n = len(pool_sorted)
    if n == 0:
        return "可看"
    rank = _better_count(pool_sorted, score) + 1  # 并列分数取更优档
    if rank <= max(1, math.ceil(n * 0.2)):
        return "强推"
    if rank <= max(1, math.ceil(n * 0.5)):
        return "可看"
    return "略过"


def load_auto_boost(path=None):
    """读取 tune_boost.py 生成的自动权重文件（不存在或损坏则忽略）。"""
    p = Path(path) if path else settings.DATA_DIR / "auto_boost.yaml"
    if not p.exists():
        return {}
    try:
        data = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
        # users入り 人气徽章不是内容标签：老版本/手改的权重文件里可能残留，读入时剔除
        return {str(k).strip(): float(v) for k, v in data.items()
                if str(k).strip() and features.is_content_tag(k)}
    except Exception as e:
        print(f"[警告] 自动权重文件读取失败，已忽略：{e}")
        return {}


def novel_url(novel_id):
    return f"https://www.pixiv.net/novel/show.php?id={novel_id}"


_SOURCE_BADGES = {
    "recommended_recent": "推荐流",
    "follow_recent": "关注作者",
    "new_recent": "新作采样",
    "author_recent": "同作者",
    "peer_recent": "同好收藏",
    "series_recent": "系列续章",
    # 订阅标签抓来的新作以前单独占一个面板，现在并进同一个列表按分数混排；
    # 徽标是唯一还能看出"它从哪个通道来"的地方
    "subscription": "订阅标签",
}


def to_item(rec, score, matched):
    tags = rec["tags"]
    if isinstance(tags, str):
        tags = json.loads(tags)
    # 内容标签 vs 元数据标签（语言/篇幅/R-18 等）在**展示**层就分开：
    # 训练侧早已用 is_content_tag 排除它们，报告却曾把「中文/中国语/Chinese/中國語」
    # 逐条渲染成 chip——一部作品能挂 5 个同义语言标记，把真正的口味标签挤下去。
    content_tags = [t for t in tags if features.is_content_tag(t)]
    meta_tags = [t for t in tags if not features.is_content_tag(t)]
    return {
        "novel_id": rec["novel_id"],
        "title": rec["title"],
        "author": rec["user_name"],
        "url": novel_url(rec["novel_id"]),
        "tags": tags,
        "tags_content": content_tags,
        "meta_tags": meta_tags,
        "text_length": rec["text_length"],
        "total_bookmarks": rec["total_bookmarks"],
        "total_view": rec["total_view"],
        "is_series": bool(rec["is_series"]),
        "r18": bool(rec["r18"]),
        "series_title": rec["series_title"],
        "series_id": rec.get("series_id"),
        "score": float(score),
        "score_pct": int(round(float(score) * 100)),
        "blocked_by": list(matched),
        "source_badge": _SOURCE_BADGES.get(rec.get("label_source"), ""),
        # 来源本身也带出去：面板合并后徽标文案可能改，统计"这批里有多少订阅作品"
        # 之类的判断不该依赖展示文案
        "label_source": rec.get("label_source"),
    }


def attach_explanations(model, pairs, series_likes=None, author_likes=None,
                        top_k=3):
    """给展示项补「命中」标签（模型 top-k 正贡献），失败只降级不报错。

    pairs 是 [(item, rec)]：rec 是数据库行（特征来源），item 是渲染用的展示项。
    解释来自同一个模型的同一份特征，因此与排序结果天然一致；旧模型/非线性格
    （如 lightgbm）不支持时 explain_records 返回空列表，报告只是少一行。
    """
    if not pairs:
        return
    try:
        expl = features.explain_records(
            model, [r for _, r in pairs], top_k=top_k,
            series_likes=series_likes, author_likes=author_likes)
    except Exception as e:                      # noqa: BLE001 —— 解释是锦上添花
        print(f"[提示] 「命中」标签生成失败，报告将不显示解释：{e}")
        return
    for (item, _), tags in zip(pairs, expl):
        item["why_tags"] = tags



def enrich_series(conn, client, items, max_lookups=60):
    """系列作品改指向该系列的第一章（报告里点进去从第 1 章开始读）。

    推荐命中的常是系列中间某章（"第 16 章 …"），直接点会从半截开始。这里解析出
    系列第一章，报告就把标题/链接换成第一章，并标注共几章。

    **例外：系列续章通道（series_recent）不改指向。** 那条通道专门捞"你收藏过的
    系列里还没读的新章节"，把标题换成「第 1 章」等于让你从已经读过的地方重新开始，
    把最关键的信息（这是第几章新更的）也抹掉了。这类作品保留原章节的标题和链接，
    只补一个总章数（"系列《X》· 共 29 章"）。

    series_id 的解析顺序（越往后越贵）：
      1. 行内已有 series_id —— 新采集的数据都有
      2. 同系列标题下已解析过的兄弟行 —— 同一系列往往有多个章节在库里，免费
      3. 接口 novel_detail 查一次 —— 老库的历史行（series_id 为 NULL），结果写回库
    第一章信息缓存在 series_first 表，同一系列终身只查一次接口。

    max_lookups 限制本次最多做几次接口调用（报告可能有几百条，全查太慢），
    没轮到的下次出报告时接着补。返回本次补上"第一章"的条目数（不含续章）。

    client 为 None 时（离线出报告 / 调用方自己传 feed）不做任何接口调用，但**仍然
    用 series_first 缓存**把已知系列补上——以前这里直接 return 0，离线重出报告会
    让所有系列卡片退化成"只有系列名、没有章节数"。
    """
    if not items:
        return 0
    budget = max(0, int(max_lookups or 0))
    can_call = client is not None
    total_budget = budget
    cache = {}       # series_id -> {"first_novel_id", "first_title", "chapter_count"} | None
    title_map = {}   # 系列标题 -> series_id（同一批里多个章节共用，省一次查库/接口）
    hits = 0
    for it in items:
        if not it.get("is_series"):
            continue
        # 续章：保留自己那一章，只补总章数（见 docstring）
        is_continuation = it.get("label_source") == "series_recent"
        title = it.get("series_title") or ""
        sid = (it.get("series_id") or title_map.get(title)
               or db.series_id_by_title(conn, title))
        if not sid and budget > 0 and can_call:
            budget -= 1
            if (total_budget - budget) % 25 == 0:
                print(f"  系列解析中…（本次已调用 {total_budget - budget} 次接口）")
            sid = client.novel_series_id(it["novel_id"])
            if sid:
                db.set_novel_series_id(conn, it["novel_id"], sid)
        if not sid:
            continue
        it["series_id"] = sid
        if title:
            title_map[title] = sid
        if sid not in cache:
            info = db.get_series_first(conn, sid)
            if not info and budget > 0 and can_call:
                budget -= 1
                info = client.series_first(sid)
                if info:
                    db.save_series_first(conn, sid, info["first_novel_id"],
                                         info.get("first_title"),
                                         info.get("chapter_count"))
            cache[sid] = info
        info = cache[sid]
        if not info or not info.get("first_novel_id"):
            continue
        if is_continuation:
            # 只要总章数，标题/链接保持原章节
            it["chapter_count"] = int(info.get("chapter_count") or 0)
            continue
        it["first_novel_id"] = int(info["first_novel_id"])
        it["first_title"] = info.get("first_title") or ""
        it["chapter_count"] = int(info.get("chapter_count") or 0)
        it["first_url"] = novel_url(it["first_novel_id"])
        it["is_first_chapter"] = it["first_novel_id"] == it["novel_id"]
        hits += 1
    conn.commit()
    return hits


def score_feed(conn, feed, model, blocked_tags, boost_map=None, feed_aging_days=7,
               series_likes=None, author_likes=None, run_id=None):
    """对推荐流中的新作品打分并入库，返回 (shown, blocked_list, new_count)。

    标签语义（PU 式）：打分只表示"进了报告"，训练标签要等你真的点开读过：
    首次入库的未收藏新作一律 label=NULL（recommended_recent，不参与训练），
    点开链接读过且满老化窗口仍未收藏才转负（recommended_unbookmarked，训练时降权）。
    之后你收藏了它，收藏永远赢。boost_map 为高价值标签 → 倍率。
    """
    boost_map = boost_map or {}
    already = db.get_scored_ids(conn)
    warned = False

    # 先收集本批新作品，整批构建特征、一次 predict（feed 大时显著快于逐条预测）
    pending, pending_ids = [], set()
    for n in feed:
        try:
            nid = int(n["id"])
        except (KeyError, TypeError, ValueError):
            continue
        if nid in already or nid in pending_ids:
            continue
        pending.append((nid, n))
        pending_ids.add(nid)

    if not pending:
        return [], [], 0

    recs = [db.parse_novel(n) for _, n in pending]
    probs = features.score_records(model, recs, series_likes=series_likes,
                                   author_likes=author_likes)

    shown, blocked_list, new_count = [], [], 0
    score_rows = []                             # 批量记分（见 db.record_scores）
    for (nid, n), rec, raw in zip(pending, recs, probs):
        if "is_bookmarked" not in n and not warned:
            warned = True
            print("[提示] 推荐流响应缺少 is_bookmarked 字段，已收藏作品漏网时无法识别"
                  "（后续会被收藏数据自动纠正）")
        label, source = db.classify_feed_item(n, feed_aging_days, "recommended")
        bookmarked = label == 1
        db.upsert_novel(conn, n, label=label, label_source=source, run_id=run_id)

        score = float(raw)
        tag_set = json.loads(rec["tags"])
        matched = [t for t in blocked_tags if t in tag_set]
        matched_boost = [t for t in tag_set if t in boost_map]
        if matched_boost:
            score = apply_boost(score, boost_map, matched_boost)
        score_rows.append((nid, score, matched))
        new_count += 1

        item = to_item({**rec, "label_source": source}, score, matched)
        up, down = split_boost_tags(boost_map, matched_boost)
        item["boost_tags"] = up
        item["penalty_tags"] = down
        item["boosted"] = bool(up)
        item["penalized"] = bool(down)
        if bookmarked:
            continue  # 已收藏过的不需要再推荐
        if matched:
            blocked_list.append(item)
        else:
            # 「命中」标签延迟到"最终展示集合"再算（见 main）：这一步对整池候选
            # 都要跑一遍特征与稀疏矩阵，而报告只取 top_n 部，先算等于白算
            item["_rec"] = rec
            shown.append(item)
    db.record_scores(conn, score_rows)
    conn.commit()
    return shown, blocked_list, new_count


def pending_recommend_items(conn, model, blocked_tags, boost_map=None,
                            series_likes=None, author_likes=None, exclude_ids=None,
                            limit=5000, min_text_length=0, new_recent_since=None):
    """补充尚未处理的历史候选，返回展示项（格式同 score_feed）。

    报告不应只含本次新抓的：窗口内曝光过、你还没处理的（label=NULL——没点链接
    去读、没打过分、没收藏、也还没过老化窗）更该留在报告里等处理。
    已处理过的天然被排除：读过/打过分→label 或来源变化，收藏→label=1，
    超老化窗→转 0，插件"看过标题"→title_skipped。

    分数用当前模型重算（与本次新作品同尺度混排），并同步刷新 scores；
    屏蔽按**当前**名单重判——所以取消屏蔽后，原本被屏蔽的作品会重新出现。

    limit 是"本次参与重算的候选上限"（recommend.pool_limit，默认 5000）：
    重算整池只要几秒（本机 4400 部约 3.7s），而按**旧分数**截断会让新采集的候选
    （还没有分数 → COALESCE 成 0）永远排在后面、进不了池子——同作者通道刚捞回来的
    作品就这样被无声吞掉了。排序改成"没展示过的优先 → 没评过分的优先 → 新的优先"，
    万一池子超过上限，先算的也是真正没看过的新候选。

    min_text_length：**展示侧**的字数兜底（与入库过滤同口径：只卡单篇，系列豁免）。
    入库过滤只挡新数据，历史残留（规则上线前抓到的短篇）仍躺在库里，所以这里再挡一次。

    new_recent_since：`new_recent` 通道的**发布日期下限**（"YYYY-MM-DD" 或 None）。
    新作采样里有一半是"跨时间采样"——用中文关键词按 date_asc 取到的老作品，目的是给
    训练补老负样本，不是给人看的。它们没有点击就永远不会老化成负样本，于是长期以
    候选身份占着池子：实测 909 部候选里 595 部是 2010~2013 年的作品，按收藏数排序
    直接霸占「新作采样」榜单前排（那个年代 Pixiv 几乎没有中文作品，所以前排还全是
    日文）。这里按发布日期把它们挡在**报告**之外——库里保留，不进推荐池。
    """
    boost_map = boost_map or {}
    exclude_ids = exclude_ids or set()
    age_sql, age_args = "", []
    if new_recent_since:
        # create_date 是 ISO 串（2012-01-01T18:26:49+09:00），字典序即时间序
        age_sql = ("\n             AND NOT (n.label_source = 'new_recent'"
                   " AND n.create_date IS NOT NULL AND n.create_date < ?)")
        age_args = [str(new_recent_since)]
    rows = conn.execute(
        """SELECT n.* FROM novels n
           LEFT JOIN scores s ON s.novel_id = n.novel_id
           LEFT JOIN impressions i ON i.novel_id = n.novel_id
           WHERE n.label IS NULL
             AND n.label_source IN ('recommended_recent', 'follow_recent', 'new_recent',
                                    'author_recent', 'peer_recent', 'series_recent')
             AND NOT (n.text_length > 0 AND n.text_length < ? AND n.is_series = 0)"""
        + age_sql +
        """
           ORDER BY (i.shown_at IS NOT NULL) ASC, (s.novel_id IS NULL) DESC,
                    n.first_seen DESC
           LIMIT ?""", (int(min_text_length or 0), *age_args, int(limit))).fetchall()
    recs = [dict(r) for r in rows if r["novel_id"] not in exclude_ids]
    if not recs:
        return []
    probs = features.score_records(model, recs, series_likes=series_likes,
                                   author_likes=author_likes)

    items = []
    score_rows = []                            # 批量记分（见 db.record_scores）
    for rec, raw in zip(recs, probs):
        score = float(raw)
        tags = json.loads(rec["tags"]) if rec["tags"] else []
        matched = [t for t in blocked_tags if t in tags]
        matched_boost = [t for t in tags if t in boost_map]
        if matched_boost:
            score = apply_boost(score, boost_map, matched_boost)
        score_rows.append((rec["novel_id"], score, matched))   # 刷新分数/屏蔽标记
        if matched:
            continue
        item = to_item(rec, score, matched)
        up, down = split_boost_tags(boost_map, matched_boost)
        item["boost_tags"] = up
        item["penalty_tags"] = down
        item["boosted"] = bool(up)
        item["penalized"] = bool(down)
        item["_rec"] = rec
        items.append(item)
    db.record_scores(conn, score_rows)
    conn.commit()
    return items


def merge_items(*groups):
    """把多个展示项列表并成一个（同一 novel_id 只留最先出现的那份）。

    报告以前把"推荐流"和"订阅标签"拆成两个面板，两批作品永远不会互相比较；
    现在所有通道的作品进同一个列表按分数排序，来源只体现在卡片上的徽标里。
    去重是必需的：订阅作品也可能同时被推荐流/同好通道捞到，重复出现会被算两次。
    """
    seen = set()
    out = []
    for group in groups:
        for it in group or ():
            nid = it.get("novel_id")
            if nid in seen:
                continue
            seen.add(nid)
            out.append(it)
    return out


def tag_facets(items, limit=48, min_count=2):
    """标签筛选栏的候选标签：按出现次数降序，取前 limit 个。

    min_count 过滤只出现一次的标签——50 部作品能挂出上百个长尾标签，
    全铺出来反而找不到想筛的那个（这类少数标签仍可用关键词搜索命中）。
    """
    cnt = Counter()
    for it in items:
        for t in (it.get("tags_content") or ()):
            cnt[t] += 1
    return [{"tag": t, "n": n}
            for t, n in cnt.most_common(limit) if n >= min_count]


# 来源在筛选栏里的顺序：按"用户主动圈定的程度"排，而不是按条数。
# 订阅标签/同好收藏/系列续章都是你显式配置或收藏过的通道，混进 200 部里以后
# 最容易被推荐流淹没——它们排在前面，一眼就能点进去看"这条通道今天给了什么"。
_SOURCE_ORDER = ("subscription", "peer_recent", "series_recent",
                 "author_recent", "new_recent", "follow_recent",
                 "recommended_recent")


def source_facets(items, sizes=None):
    """来源筛选栏：只列本次报告里实际出现的来源（含条数），按固定顺序排。

    sizes 传入时用它作为每个来源的数字（= 点进去能看到的条数，即该来源自己的
    top N）；不传则退回"这批 items 里各来源各有几部"。两者含义不同：
    混排 200 部里推荐流有 142 部，但它的来源视图只给 50 部，点进去看到 50 部，
    所以 chip 上的数字必须跟来源视图一致，否则点进去会"少了一半"。
    """
    if sizes:
        cnt = {s: int(n) for s, n in sizes.items() if int(n or 0) > 0}
    else:
        cnt = Counter(i.get("label_source") for i in items if i.get("label_source"))
    order = {s: n for n, s in enumerate(_SOURCE_ORDER)}
    return [{"source": s, "badge": _SOURCE_BADGES.get(s, s), "n": n}
            for s, n in sorted(cnt.items(),
                               key=lambda kv: (order.get(kv[0], 99), -kv[1]))]


def source_lists(pool, per_source=50):
    """每个来源各取 top N（按分数降序），给报告里的「来源视图」用。

    pool 已按分数降序、且已做同系列归并，所以这里"先到先得"就等于"分数最高的 N 部"。
    只从池子里取，不去别的通道凑数：系列续章一次通常只产出个位数，
    它的来源视图就只有几部——这是通道本身的供给，不是 bug。
    给每项写上 source_rank（该来源内的名次，从 1 开始），返回 {来源: [item, ...]}。
    """
    out = {}
    for it in pool:
        src = it.get("label_source")
        if not src:
            continue
        lst = out.setdefault(src, [])
        if len(lst) >= per_source:
            continue
        it["source_rank"] = len(lst) + 1
        lst.append(it)
    return out


def render_report(cfg, shown, blocked_list, new_count, auc, sub_items=None,
                  auc_detail=None, mobile=False, generated_at=None,
                  source_extra=None, source_sizes=None):
    """渲染报告 HTML。mobile=True 时用手机版布局（同数据，触屏优化的另一套模板）。

    sub_items 只为兼容旧调用方保留：正常流程里订阅作品已经在 main() 并入 shown，
    这里再并一次是无害的（merge_items 会去重），单独传 sub_items 也能正常出图。

    source_extra 是「来源视图」专用卡（每个来源的 top N 里没进混排 200 部的那部分），
    渲染进 DOM 但带 hidden，点来源 chip 才显示。所以默认页面仍是 200 部，
    文件会变大（多出来的卡在 HTML 里），换来"每个来源都能翻到自己的一页"。

    generated_at 由调用方传入时，电脑版/手机版/JSON 快照三份产物共用同一个时间戳
    （否则同一批数据在三个文件里显示成三个不同时刻，排查时容易误判）。
    """
    # 混排主体（top_n 部）与来源视图专用卡分开：模板里的"混排展示 N 部"、
    # 订阅计数都只看主体，否则 371 张卡会让头部显示成"混排展示 371 部"。
    main_items = merge_items(shown, sub_items or [])
    main_ids = {it["novel_id"] for it in main_items}
    extra = []
    for it in source_extra or []:
        if it["novel_id"] in main_ids:
            continue                      # 已经在混排里，不再重复渲染
        it["source_only"] = True          # 默认 hidden，点来源 chip 才显示
        extra.append(it)
    items = main_items + extra
    env = Environment(
        loader=FileSystemLoader(settings.PACKAGE_DIR), autoescape=True
    )
    # 日文标签（入れ替わり / 立場逆転）在中文 lang 下会用中文字形渲染，假名与汉字
    # 都变形。给它们单独标 lang="ja"，浏览器就会挑正确的日文字体回退。
    env.filters["ja"] = _is_japanese
    env.filters["fmtlen"] = _fmt_len
    env.filters["fmtnum"] = _fmt_num
    env.filters["series"] = _fmt_series
    # 卡片上的 data-tags 用 tojson 输出：默认 ensure_ascii 会把中文标签写成
    # \uXXXX，几百张卡下来页面体积翻倍且没法人工排查，这里保留原字符
    env.policies["json.dumps_kwargs"] = {"ensure_ascii": False, "sort_keys": False}
    tpl = env.get_template("report.mobile.html.j2" if mobile else "report.html.j2")
    return tpl.render(
        generated_at=generated_at or datetime.now().strftime("%Y-%m-%d %H:%M"),
        auc=f"{auc:.3f}" if auc else "–",
        auc_detail=auc_detail,
        total_scored=new_count,
        items=items,
        main_count=len(main_items),
        # 混排后仍想知道"这批里有多少是订阅通道捞的"：按来源统计，不看徽标文案
        sub_count=sum(1 for i in main_items if i.get("label_source") == "subscription"),
        tag_facets=tag_facets(items),
        # 来源筛选栏：混排后想知道"同好通道今天给了几部"，只能靠点来源 chip 筛出来——
        # 200 张卡里 15 张同好作品，靠肉眼找徽标基本找不到
        source_facets=source_facets(items, source_sizes),
        blocked_items=blocked_list,
        # 手机版：点击作品优先唤起 Pixiv App（pixiv://novels/<id>），失败回落网页版
        open_app=bool((cfg.get("output") or {}).get("mobile_open_app", True)),
    )


def main(cfg=None, db_path=None, model_path=None, feed=None, open_browser=None,
         auto_boost_path=None):
    cfg = cfg or settings.load_config()
    model_path = Path(model_path) if model_path else settings.MODEL_PATH
    db_path = Path(db_path) if db_path else settings.DB_PATH

    if not model_path.exists():
        raise SystemExit("[终止] 未找到模型文件，请先运行: python train.py")
    try:
        model = joblib.load(model_path)
    except Exception as e:
        raise SystemExit(
            f"[终止] 模型加载失败：{e}。通常是 sklearn 版本变化导致反序列化不兼容，"
            "请重新运行 python train.py")
    import sklearn
    mver = model.get("meta", {}).get("sklearn_version")
    if mver and mver != sklearn.__version__:
        print(f"[提示] 模型由 sklearn {mver} 训练，当前 {sklearn.__version__}；"
              f"如出现异常请重新运行 python train.py")

    # interactive 必须在 feed 被重新赋值前确定：feed 一旦是生成器就不再是 None，
    # 若在下面用 `feed is None` 判断会永远为假，导致反馈服务器分支成为死代码。
    interactive = feed is None
    client = None
    if feed is None:
        client = PixivClient(cfg)
        client.login()
        feed = client.recommended(int(cfg["recommend"]["pages"]))

    blocked_tags = resolve_blocked_tags(cfg)
    if blocked_tags:
        print(f"[屏蔽] 生效的屏蔽标签：{blocked_tags}")
    manual = normalize_boost(cfg["recommend"])
    auto = load_auto_boost(auto_boost_path)
    boost_map = {**auto, **manual}  # 手动配置覆盖同名的自动权重
    if boost_map:
        origin = f"手动覆盖：{manual}" if manual else "全部来自自动调权（tune_boost.py）"
        print(f"[高价值标签] 生效 {len(boost_map)} 条（{origin}）")

    conn = db.connect(db_path)
    run_id = db.new_run_id()  # 本次推荐运行批次号，随首次入库写入 novels.run_id
    series_likes = db.series_like_counts(conn)
    author_likes = db.author_like_counts(conn)
    shown, blocked_list, new_count = score_feed(
        conn, feed, model, blocked_tags, boost_map,
        feed_aging_days=float(cfg["collect"].get("feed_aging_days", 7)),
        series_likes=series_likes, author_likes=author_likes, run_id=run_id,
    )
    # 顺带做老化转正：窗口内未标注的作品到期后转为负样本
    aged = db.age_unlabeled(conn, {
        "recommended_recent": float(cfg["collect"].get("feed_aging_days", 7)),
        "follow_recent": float(cfg["collect"].get("follow_aging_days", 7)),
        "new_recent": float(cfg["collect"].get("feed_aging_days", 7)),
        "author_recent": float(cfg["collect"].get("feed_aging_days", 7)),
        "peer_recent": float(cfg["collect"].get("feed_aging_days", 7)),
        "series_recent": float(cfg["collect"].get("feed_aging_days", 7)),
    })
    if aged:
        print(f"[老化] {aged} 部过窗未标注作品已转为负样本，下次训练生效")

    # ---- 订阅标签：喜欢的标签的新作，单独成一个区块推荐 ----
    sub_items = []
    scfg = cfg.get("subscribe") or {}
    if scfg.get("enabled", False):
        import subscribe
        train_top = subscribe.read_train_top()
        tags = subscribe.resolve_tags(scfg, auto, train_top["tags"],
                                      train_top["taste_tags"])
        if tags:
            print(f"[订阅] 生效标签：{tags}")
            if client is not None:
                crawled = subscribe.crawl_new(conn, client, cfg, tags, run_id=run_id)
                print(f"[订阅] 新抓取 {crawled} 部")
            sub_items = subscribe.score_and_render_items(
                conn, model, blocked_tags, boost_map,
                max_items=scfg.get("max_items"),
                window_days=scfg.get("lookback_days", scfg.get("first_days", 30)),
                min_text_length=int(cfg["collect"].get("min_text_length") or 0),
                # 记分交给下面"最终展示集合"统一做：混排后这几百部里可能只有几部
                # 进得了 top_n，在这里全记分等于把没露面的作品标成"已展示"
                record=False)
            print(f"[订阅] {len(sub_items)} 部订阅候选参与混排")
        else:
            print("[订阅] 未配置订阅标签（subscribe.tags 或 auto_from_boost）")
    # 补充历史未处理作品：报告不只有本次新抓的，上次没处理的这次还在
    _new_age = int(cfg["recommend"].get("new_recent_max_age_days") or 0)
    _new_since = (datetime.now() - timedelta(days=_new_age)).strftime("%Y-%m-%d") \
        if _new_age > 0 else None
    extra = pending_recommend_items(
        conn, model, blocked_tags, boost_map, series_likes=series_likes,
        author_likes=author_likes, exclude_ids={i["novel_id"] for i in shown},
        limit=int(cfg["recommend"].get("pool_limit", 5000)),
        min_text_length=int(cfg["collect"].get("min_text_length") or 0),
        new_recent_since=_new_since)
    if extra:
        print(f"[推荐] 补充 {len(extra)} 部历史未处理作品（未读/未评分/未收藏）")
        shown = shown + extra

    # 所有来源（推荐流/关注/新作/同作者/同好/系列续章/订阅标签）并进同一个列表。
    # 以前订阅作品单独占一个面板，永远不和推荐流作品比分数，两批各自排序——
    # 结果是"看起来订阅更准"或"推荐更多"，但没人知道混在一起谁该排前面。
    merged = merge_items(shown, sub_items)
    if merged and len(merged) < len(shown) + len(sub_items):
        print(f"[推荐] {len(shown) + len(sub_items) - len(merged)} 部同时出现在多个通道，已去重")
    shown = merged

    dcfg = cfg["recommend"]
    ch_stats = db.channel_engagement_stats(conn)
    cal_cfg = dcfg.get("channel_calibration") or {}
    if cal_cfg.get("enabled", True):
        ch_biases = compute_channel_logit_biases(ch_stats, cal_cfg)
        active_biases = {k: v for k, v in ch_biases.items() if abs(v) > 1e-12}
        if active_biases:
            apply_channel_calibration(shown, ch_biases)
            b_str = " ｜ ".join(f"{k} {v:+.2f}" for k, v in sorted(active_biases.items()))
            print(f"[校准] 分来源 Logit 偏置已生效：{b_str}")

    pool = [i for i in shown if i["score"] >= float(dcfg["min_score"])]
    pool.sort(key=lambda i: -i["score"])
    # 同一系列只留分数最高的一章：报告统一把系列作品指向「第 1 章」，同系列的多个
    # 章节会显示成一模一样的标题（看起来像重复卡片）。放在多样性/探索/配额之前，
    # 腾出来的位置让后面的选片逻辑自己填满，报告长度不受影响。
    raw_pool = len(pool)
    pool = dedupe_series(pool)
    if len(pool) < raw_pool:
        print(f"[系列] {raw_pool - len(pool)} 部同系列章节已合并"
              f"（每个系列只留分数最高的一章，候选池 {raw_pool} → {len(pool)}）")

    top_n = int(dcfg.get("top_n", 50))
    # 来源视图：每个来源自己的 top N（默认 50）。从**已归并的候选池**里取，
    # 与下面按分数/多样性/配额选出的 200 部互不影响——混排决定"今天先看哪 200 部"，
    # 来源视图回答"同好通道今天最好的 50 部是什么"。
    src_n = int(dcfg.get("source_view_n", 50) or 50)
    src_lists = source_lists(pool, src_n)
    # 探索位：从候选池中游（30%~70% 分位）刻意挑几部补进报告尾部——纯按分展示
    # 只会收集头部反馈，模型永远不知道中游作品喜不喜欢（反馈闭环）
    explore_n = int(dcfg.get("explore_slots", 0) or 0)
    explore_n = max(0, min(explore_n, top_n // 2))  # 主体仍是高分，探索位最多占一半
    main_n = max(1, top_n - explore_n)
    if dcfg.get("diversity", True):
        shown = apply_diversity(pool, main_n,
                                float(dcfg.get("mmr_lambda", 0.7)),
                                int(dcfg.get("max_per_author", 2)))
    else:
        shown = pool[:main_n]
    if explore_n and len(pool) > len(shown):
        shown = shown + exploration_items(pool, shown, explore_n)

    # 新作品来源保底席位：质量塔对"刚发布、还没有收藏/浏览"的作品有系统性偏差，
    # 纯按分数混排会让这些通道几乎进不了报告（见 apply_source_quota 的实测数据）。
    # 开启 source_quota_bandit 时按各通道 Beta(α, β) 后验动态分配保底席位。
    manual_quotas = dcfg.get("source_quota") or {}
    bandit_cfg = dcfg.get("source_quota_bandit") or {}
    if bandit_cfg.get("enabled", False):
        quotas = compute_bandit_quotas(pool, ch_stats, top_n, bandit_cfg, manual_quotas)
    else:
        quotas = manual_quotas
    if quotas:
        before = Counter(i.get("label_source") for i in shown)
        shown = apply_source_quota(pool, shown, quotas,
                                   int(dcfg.get("max_per_author", 2)))
        after = Counter(i.get("label_source") for i in shown)
        for src, need in quotas.items():
            if int(need or 0) > 0 and after[src] != before[src]:
                mode_tag = "（Bandit 动态配额）" if bandit_cfg.get("enabled", False) else ""
                print(f"[配额] {src} 保底 {int(need)} 席{mode_tag}："
                      f"按分数 {before[src]} 部 → 补到 {after[src]} 部")

    # 「命中」标签（模型 top-k 正贡献）只给**最终展示**的这几十部算。score_feed /
    # pending_recommend_items 只把数据库行挂在 item["_rec"] 上带出来，解释统一在这里
    # 一次算完——原实现对整池几千部都跑了特征与稀疏矩阵（本机实测 1.3s），
    # 而其中 99% 根本进不了报告。
    # 来源视图里的卡（source_extra）也会被看到，所以一起算；它们总共百来部，成本可忽略。
    shown_ids = {it["novel_id"] for it in shown}
    source_extra = []
    for src, lst in src_lists.items():
        # 来源视图内的档位要按**本来源**的分数分布算：混排第 180 名在同好通道里
        # 可能排第 3，沿用混排档位会让"同好榜第 3 名"顶着「略过」徽标。
        s_scores = sorted((i["score"] for i in lst), reverse=True)
        for it in lst:
            it["source_tier"] = tier_for(it["score"], s_scores)
            if it["novel_id"] not in shown_ids:
                it["source_only"] = True      # 默认隐藏，点来源 chip 才出现
                source_extra.append(it)

    explain_pairs = [(it, it.pop("_rec"))
                     for it in list(shown) + source_extra if "_rec" in it]
    if explain_pairs:
        attach_explanations(model, explain_pairs, series_likes, author_likes)

    # 分档按**展示集合**算，不是整个候选池：池子通常有几百部，而报告只取前 top_n，
    # 按池子算会导致「前 20%」几乎覆盖整个面板（实测 50 部里 43 部都是「强推」，
    # 「略过」永远不出现，三档退化成一种）。按展示集合算，档位才等于"它在这批里的位置"。
    shown_scores = sorted((i["score"] for i in shown), reverse=True)
    for rank, it in enumerate(shown, 1):
        it["rank"] = rank
        it["tier"] = tier_for(it["score"], shown_scores)
        it["pool_total"] = len(pool)
    blocked_list.sort(key=lambda i: -i["score"])

    # 订阅候选混排后只有少数进得了报告：只给真正展示的记分（"已展示"标记决定
    # 下一轮的新旧排序），没露面的留待下次——与 subscribe 里 max_items 的取舍同一口径
    for it in shown:
        if it.get("label_source") == "subscription" and not it.get("scored"):
            db.record_score(conn, it["novel_id"], it["score"], it.get("blocked_by") or [])

    # 系列作品：展示项改成指向该系列第一章（避免点进去从中间某章开始读）
    series_hits = enrich_series(
        conn, client, shown,
        max_lookups=int(dcfg.get("series_lookup_max", 150)))
    series_items = sum(1 for i in shown if i.get("is_series"))
    cont_items = sum(1 for i in shown
                     if i.get("is_series") and i.get("label_source") == "series_recent")
    if series_hits:
        print(f"[系列] {series_hits}/{series_items} 部系列作品已改为指向第一章"
              f"（其余是系列续章、没有系列 id，或超出本次解析预算 series_lookup_max）")
    if cont_items:
        print(f"[系列] {cont_items} 部系列续章保持原章节（直接指向你还没读的那一章）")
    # 来源视图里的卡也要补系列信息，但**只吃缓存**（client=None）：给它们单独花
    # 接口预算不值当，缓存里有的先补上，没有的显示成"系列《X》"等下次
    if source_extra:
        enrich_series(conn, None, source_extra, max_lookups=0)

    # 登记"在报告里出现过"（只影响下轮轮换与通道统计，不算插件曝光）：曝光 = 你点开链接去读过
    # 或打过分（见 db._AGING_NEEDS_CLICKED / record_click）——只是展示过不算
    shown_channels = {
        i["novel_id"]: i.get("label_source")
        for i in list(shown) + list(blocked_list)
        if i.get("label_source")
    }
    db.record_shown(conn, [i["novel_id"] for i in shown]
                    + [i["novel_id"] for i in blocked_list],
                    channels=shown_channels)
    conn.close()

    meta = model.get("meta", {})
    auc = meta.get("temporal_auc") or meta.get("cv_auc")
    auc_detail = None
    if meta.get("model") == "two_tower" and meta.get("quality_auc") is not None:
        auc_detail = (f"质量塔 {meta['quality_auc']:.3f} ｜ "
                      f"口味塔 {meta['taste_auc']:.3f}")
    gen_at = datetime.now().strftime("%Y-%m-%d %H:%M")
    facets = tag_facets(shown)
    src_sizes = {s: len(v) for s, v in src_lists.items()}
    html = render_report(cfg, shown, blocked_list, new_count, auc,
                         auc_detail=auc_detail, generated_at=gen_at,
                         source_extra=source_extra, source_sizes=src_sizes)
    out_path = settings.report_path(cfg)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html, encoding="utf-8")
    # 手机版：同一份报告数据的触屏布局，server.py 的 /m 路由与启动二维码指向它
    mobile_path = settings.mobile_report_path(out_path)
    mobile_path.write_text(
        render_report(cfg, shown, blocked_list, new_count, auc,
                      auc_detail=auc_detail, mobile=True, generated_at=gen_at,
                      source_extra=source_extra, source_sizes=src_sizes),
        encoding="utf-8")
    # 结构化快照：安卓离线客户端的数据源（server.py 的 /api/sync/snapshot 直接发它）。
    # 与两份 HTML 同批同源，客户端不必解析 HTML；PC 不在线时客户端就用这份的本地缓存。
    # 来源视图一并下发：chip 上的数字用 src_sizes（与网页同一份），
    # source_extra 是没挤进混排的那批卡——否则 App 点"推荐流"只能看到混排里的
    # 141 部，而网页上是 50 部，数字对不上。
    json_path = report_json.write(
        report_json.build(
            shown, generated_at=gen_at, total_scored=new_count,
            pool_total=len(pool), auc=auc, auc_detail=auc_detail,
            blocked_tags=blocked_tags, tag_facets=facets,
            source_facets=source_facets(shown, src_sizes),
            source_extra=source_extra),
        report_json.path_for(out_path))

    sub_n = sum(1 for i in shown if i.get("label_source") == "subscription")
    mix = f"（其中订阅标签 {sub_n} 部）" if sub_n else ""
    print(f"[完成] 本次新评分 {new_count} 部 ｜ 屏蔽 {len(blocked_list)} 部 ｜ "
          f"混排展示 {len(shown)} 部{mix}")
    print(f"[完成] 报告已生成：{out_path}")
    print(f"[完成] 手机版报告已生成：{mobile_path}（server.py 的 /m 路由使用）")
    print(f"[完成] 离线快照已生成：{json_path}（安卓客户端的同步接口发它）")
    if open_browser is None:
        open_browser = bool(cfg["output"]["open_browser"])
    if open_browser and new_count + len(blocked_list) > 0:
        use_server = bool(cfg["output"].get("local_server", True))
        if interactive and use_server:
            # 交互模式：起本地服务器（👍/👎 打分、插件曝光上报、手机远程访问），Ctrl+C 停止
            from server import serve_blocking, access_urls
            port = int(cfg["output"].get("serve_port", 8765))
            print("[提示] 报告中的 👍/👎 打分需要在本地服务器模式下才能保存")
            try:
                # 访问地址由 serve_blocking 的启动横幅统一打印，这里只负责打开浏览器
                webbrowser.open(access_urls(port)[0])
            except Exception:
                pass
            serve_blocking(port, db_path=db_path, report_path=out_path)
            return {"new": new_count, "blocked": len(blocked_list), "shown": len(shown)}
        try:
            webbrowser.open(out_path.as_uri())
        except Exception:
            pass
    return {"new": new_count, "blocked": len(blocked_list), "shown": len(shown)}


if __name__ == "__main__":
    main()
