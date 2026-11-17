---
name: pixiv-tuning
description: 诊断和调优 Pixiv 小说推荐器的模型质量：解读 train.py 的评估指标（时间切分 AUC、元数据基线、两塔对比、随机 CV），决定该采集更多数据还是调整 negative_weights / 老化窗口 / 模型结构。只要用户说推荐不准、问"这些 AUC 数字什么意思"、看到元数据基线警告、想调 negative_weights 或换模型、问两塔为什么回退，都使用本 skill——即使没提"调参"两个字。
---

# Pixiv 推荐器模型诊断与调参

核心约束：本工具的实际用途是**对同一批推荐流候选重排**，不是通用分类器。
所有评估和调参决策都围绕这个目标；绝对 AUC 偏低不代表不可用。

## 第一步：把数字读对

跑 `python .agents/skills/pixiv-daily/scripts/status.py` 可以直接看到上次训练的指标，
无需重新训练。重新训练后 `train.py` 的输出按以下优先级解读：

1. **时间切分（主指标）**：较早约 80% 训练、较晚 20% 留出，算 AUC / P@10 /
   NDCG@10——模拟"模型对新作品的排序能力"。留出集正样本数（`n_pos_eval`）太小时
   数字抖动大，先积累数据再下结论。
2. **顶部指标（`[评估·顶部]` 行）**：`top-10 负样本率` 是"前几名对不对口"的
   **直接**度量，越低越好，要和同行的**基线负样本率**比。两套口径：
   `留出集`（被回溯负样本主导，只看趋势）与 `候选池口径`（主口径，排除回溯负样本
   和 `bookmark_public`，基线约 91%）。附带 `👎 率` = top-k 里你显式点过不喜欢的
   比例，这是唯一直接对应"我不喜欢"的信号。
   **AUC 回答不了这个问题**：前 10 名错 6 个，AUC 照样可以很高。
3. **仅元数据基线 / 质量塔**：只用字数/热度/系列特征跑同样评估。它代表
   "不学口味能到多少"，是判断口味特征是否有效的参照。
4. **两塔对比（`train.model: two_tower`）**：`taste_gain = 融合 AUC − 质量塔 AUC`
   是口味特征的净增益。**融合 ≤ 质量塔时 train.py 自动回退单模型**——这是设计好的
   防御行为（不留"复杂但无增益"的模型），不是 bug，不要试图"修"它。
5. **融合参数扫描**：`taste_weight × logit_cap` 表，只重算融合层不重训两塔。
   选参看 top-10/20/50 是否**同向**变好；多个切点同向才写进配置。
6. **随机 CV AUC（仅参考）**：随机混合切分下时间/热度捷径会抬高数字，永远不要
   拿它证明"模型变好了"。

## 第二步：按症状走决策树

### 症状 A：出现「元数据基线 AUC ≥ 全特征 AUC」警告

含义：口味特征没跑赢"作品越老热度越高、越老越容易被收藏"的时间混淆捷径。
按顺序尝试（每改一项都要重新 collect→train 对比，别一次全改）：

1. **先加数据，不是先调参**。正样本 <30 时 train.py 本身会提示效果有限；
   多在报告里点 👍😐👎🚫、多收藏，是最便宜的增益来源。
2. 检查 `train.caption_features` 是否为 true——实测对时间切分 AUC 无增益且略负
   （高维稀疏易过拟合），保持默认 false。
3. 调低 `train.negative_weights.recommended_unbookmarked`（默认 0.5）：推荐流
   "未收藏"带噪最多，噪声大就再压。
4. 调大 `collect.follow_aging_days`（默认 7）：关注作者"没看上"的作品是最可靠的
   难负样本，窗口太短会把"还没看"误判成负。
5. 以上都无效再考虑模型结构：确认 `train.model: two_tower`（质量塔吸收热度信号、
   口味塔专注偏好）；也可尝试调低 `train.logreg_c` 增强正则。

### 症状 B：两塔回退成单模型（「融合未优于质量塔」）

说明当前数据量下口味塔没有净增益。处理：继续积累显式反馈（👍👎）和收藏数据后
重跑；数据多了仍不行，就接受单模型（`train.model: logreg`）。不要为了"让两塔被
保存"去调 `two_tower.fixed_fallback: false`——学习组合器在 OOF 上占优但留出段
更差（分布漂移误导 OOF 选择）；固定权重融合（`two_tower.taste_weight`，默认 0.5）
是实测更稳健的默认值。

### 症状 C：报告推荐"感觉不准"但指标正常

先看 `[评估·顶部]` 的**候选池口径 top-10 负样本率**：这是"前几名是不是我不喜欢的"
唯一直接度量。若它接近基线（91%），说明头部没生效；若已明显低于基线（如 40~50%），
剩下的差距属于"候选池本身供给差"或"你只看了更靠后的位置"，不是排序问题。

再看是排序问题还是覆盖问题：

- 前几名总是"标签堆满但不合口味" → 口味塔 logit 过度外推。检查
  `train.two_tower.logit_cap`（默认 2.5）：关掉它会退化成旧行为，截得太狠
  （1.5）反而更差（排序会掉回校准很差的质量塔）。调参用「融合参数扫描」表，
  按 top-10/20/50 同向变好来选
- 前几名全是"最热门但不对口" → 说明质量塔在主导，此时提高
  `taste_weight`（0.8→1.0/1.2）并配合 `logit_cap` 一起试（两者耦合，
  单独调 b 几乎没收益）
- 同质化刷屏 → 调 `recommend.diversity` / `mmr_lambda` / `max_per_author`（不用重训）
- 喜欢的稀少题材排不上来 → 用 `tune_boost.py` 或手写 `recommend.boost_tags`
  （赔率乘数：>1 加分、<1 减分；不需要重训）
- 某个题材看着就烦、但不想一刀切屏蔽 → `recommend.boost_tags: {"标签": 0.4}`
  降权（比 `blocked_tags` 温和，该标签下的好作品仍排得回来；倍率必须 >0）
- 不想看的内容常出现 → 加 `recommend.blocked_tags`（不需要重训）；想让模型也学进去
  则开 `recommend.blocked_tags_as_negatives: true`（需要重训）
- 整体分数段不对 → 检查模型 meta 里的 `trained_at` 是否太旧（status.py 可见），
  先补一轮 collect→train

### 症状 D：想主动优化数据构成

- `collect.negative_ratio`（默认 2.0，推荐 2~3）：负样本总量 ≈ 收藏数 × 系数
- 老化窗口三个值：`feed_aging_days` / `follow_aging_days`（默认各 7）、
  `title_skip_aging_days`（默认 3）。改动只影响之后的转负行为，不追溯
- 反馈信号强度排序：👍收藏(1.0) > 👎(1.5) > 已读未收藏(0.7) > 🚫(0.8，弱负) >
  😐(0.4，弱正) > 标题跳过(0.3)。最缺的不是数据量而是**明确信号**，鼓励用户用
  四档打分和 Premium 阅读历史通道

## 改动生效条件（容易搞错）

| 改什么 | 生效条件 |
|---|---|
| `recommend.blocked_tags` / `boost_tags` / `min_score` / `diversity` / 订阅标签 | 只影响之后的报告，**不需要重训** |
| `train.negative_weights` / `train.model` / `caption_features` / `top_authors` / `logreg_c` / `pref_smoothing_*` / `two_tower.taste_weight` / `two_tower.logit_cap` | 需要 `python train.py` |
| `collect.*`（老化窗口、negative_ratio、only_chinese 等） | 需要重新 `collect_data.py`；只影响之后采集/转负，不追溯清理已入库数据 |

## 权重与标签语义

`train.negative_weights` 是**同负类内部的相对强度**；类平衡系数（正负类数量差）
在 train.py 里单独折算后与它相乘。各来源默认值、标签粘性、老化窗口的完整规则表
在 `references/label-semantics.md`——**改任何权重、标签逻辑或诊断"某作品为什么被
标成负样本"之前，先读它**。
