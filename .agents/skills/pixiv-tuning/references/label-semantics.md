# 标签语义与权重完整参考

来源：`core/db.py` 模块注释与实现（upsert_novel / classify_feed_item / sample_weights /
record_feedback / age_unlabeled / age_impressions）。本文是这些代码行为的忠实摘要，
两者不一致时以代码为准。

## 一句话原则

**「未收藏」只等于「没有收藏」，不等于「不喜欢」**——Pixiv 收藏大量是"稍后读"，
所以负样本按来源分可信度（PU 式），而不是把所有未收藏都当 dislikes。

## label 取值与来源

| label | 含义 | label_source | 默认训练权重 |
|---|---|---|---|
| 1 | 正样本（可靠） | `bookmark_public` / `bookmark_private`（收藏）、`bookmark_feed`（通道里发现已收藏）、`follow_bookmark`、`explicit_like`（👍） | 1.0 |
| 1 | 弱正样本 | `explicit_mid`（😐 中评） | 0.4 |
| -1 | 显式强负样本 | `explicit_dislike`（👎） | 1.5 |
| -1 | 弱负样本 | `not_interested`（🚫） | 0.8 |
| 0 | 可靠难负样本 | `follow_unbookmarked`（关注新作首次抓取后过窗未收藏） | 1.0 |
| 0 | 带噪难负样本 | `new_unbookmarked`（新作/检索采样点击后过窗；历史行可保留） | 1.0 |
| 0 | 可靠负样本 | `read_unbookmarked`（已读未收藏，Premium 阅读历史） | 0.7 |
| 0 | 可靠负样本 | `clicked_unbookmarked`（报告页点开链接读过、过窗未收藏；`age_impressions` 转正） | 0.7 |
| 0 | 带噪难负样本 | `recommended_unbookmarked`（推荐流点击后过窗未收藏） | 0.5 |
| 0 | 最弱负样本 | `title_skipped`（插件曝光过窗未点开） | 0.3 |
| NULL | 待处理候选 | `recommended_recent` / `follow_recent` / `new_recent`（首次发现一律 NULL，等点击或首次抓取满窗）、`subscription`（订阅抓取） | 不参与训练 |

## 合并优先级（upsert_novel 的标签粘性）

同一作品被多个通道再次处理时，标签按以下优先级合并：

**1（正样本）> -1（👎）> 窗口保护 > 0 > NULL**

- 一旦 `label=1` 永久保留，任何后续信号（包括👎）都不能降级；
- 一旦 `label=-1` 粘性保留，只有 👍 能覆盖；
- **窗口保护**：`label_source` 以 `_recent` 结尾（NULL）的作品，弱负样本通道不能把它
  转成 0——防止"还没来得及看"经由其他通道绕过老化窗口。到期由
  `age_unlabeled`（collect_data.py 与 recommend.py 每次运行时执行）统一转负；
- 能越过窗口的强信号只有两个（`db.STRONG_NEGATIVE_SOURCES`）：
  `read_unbookmarked`（真的打开读过）和 `explicit_dislike`（真的点了👎）。

## 老化窗口规则

- 三个窗口：`collect.feed_aging_days`（推荐流/全站新作的点击后窗口，默认 7）、
  `collect.follow_aging_days`（关注流首次抓取后窗口，默认 7）、
  `collect.title_skip_aging_days`（插件曝光，默认 3）
- 首次抓取未收藏 → 保持 NULL（`*_recent`）；推荐/新作点击后过窗、关注首次抓取后过窗才转 0
  （`*_unbookmarked`），转正在每次 collect_data.py / recommend.py 运行时自动完成
- 推荐/新作的 `create_date` 不参与老化判定，缺失日期也不能绕过点击保护

## 已曝光 ≠ 已标注（解耦）

- `scores` 表（recommend.py 打分即写入）决定**去重与是否再展示**；
- `novels.label` 决定**是否参与训练**。打分入库的新作在窗口内 label=NULL，
  不进训练集；两套状态独立演化，互不覆盖。

## 订阅作品特殊规则

订阅标签抓来的作品 label=NULL、source=`subscription`：它们是主动抓取的候选，
**永不参与训练、永不被老化窗口转负**，直到用户收藏或打分才变成正式样本。

## 权重的两层结构（train.py）

```
实际样本权重 = 类平衡系数 × 来源权重
```

- 类平衡系数在 train.py 里按正负类数量折算（少数类更高）；
- `train.negative_weights` 配置的是上表的**来源权重**，语义是"同负类内部的相对强度"，
  不是全局权重；
- 未配置的来源按 1.0。类别合并：训练目标是二分类，`-1`（👎/🚫）与 `0` 都算负类，
  仅靠权重区分可信度。

## 反馈严重度规则（record_feedback）

四档打分按严重度 `👍(3) > 👎(2) > 🚫(1) > 😐(0)`，**只升不降**：

- 👍 覆盖一切（含收藏状态外的任何旧标签）；
- 👎 可覆盖 🚫/😐/NULL/0，不能降级已有的 👍；
- 🚫 不能削弱已有的 👎；
- 😐 不改动已标记的负向；😐→👍 可升级来源（explicit_mid → explicit_like）；
- 已收藏的作品保持正样本不变；
- 😐（explicit_mid）参与训练但**不计入** tune_boost 与口味画像的"收藏率"统计。
