---
name: pixiv-daily
description: 运行 Pixiv 小说口味推荐器的日常流程：采集数据 → 训练模型 → 自动调权 → 生成推荐报告，并解读每步输出。只要用户想跑推荐、刷新报告、重新训练、看"今天有什么新的"，或报告/打分/本地服务器出问题时使用——即使没说"pixiv"两个字，提到"跑一遍""更新模型""推荐""报告"也要触发。
---

# Pixiv 推荐器日常运行

本仓库是一个个人口味推荐器：从 Pixiv 收藏训练分类器，给推荐流打分，生成本地 HTML
报告。四个脚本必须按依赖顺序运行，输出里的数字有明确含义，见下文逐节说明。

## 运行前检查

所有命令都在项目根目录 `D:\Projects\pixiv-novel-recommender` 下执行（`python <脚本>`，
Windows，Git Bash 或 cmd 均可）。

1. `config.yaml` 已填 `refresh_token`、`user_id`、`proxy`——只检查键是否存在，
   **绝不把凭据值打印到对话或文件里**（refresh_token、PHPSESSID、打分登录密码
   `output.password`/`data/password` 都是敏感信息，config.yaml 含凭据且在 .gitignore
   中，不得提交或外传）。
2. `python collect_data.py` 首次运行前必须完成上一步；`recommend.py` 需要先有
   `data/model.joblib`（没有会提示先跑 `python train.py`）。
3. 采集/推荐走真实网络且每请求随机延迟 1~2 秒，一次可能要几分钟。用
   `run_in_background` 跑并轮询输出，不要因"卡住"而中断它。

## 四个脚本，按序运行

日常只需第 4 步；每周（或收藏明显变多后）跑一遍 1→2→(3)。

### 1. `python collect_data.py` — 采集样本（增量，可反复跑）

拉全量收藏（公开+私密）做正样本，再走 6 个候选通道（推荐流、关注新作、同作者、
同好收藏、系列续章、新作/检索）和 2 个直接负样本通道（阅读历史、标题跳过），最后做
老化转正。候选通道首次入库一律 `NULL`（未收藏 ≠ 不喜欢），要等点开读过满窗或首次
抓取满窗才转负。看输出：

- `[完成] 本次处理收藏 X（新增 Y）｜推荐流新增候选 Z`
- `[候选⑧] 新增同好候选 N 部` —— 口味相近用户的公开收藏，实测是增量最大的新源
- `[候选⑨] 新增系列续章候选 N 部` —— 收藏过的系列里还没收藏的章节（多数系列已抓全，
  产出为 0 属正常）
- `[完成] 库中现有：正样本 A ｜ 负样本 B ｜ 共 C 部` —— 正样本增长是模型变准的主来源
- `第 i 条已入库…提前结束 X 通道` —— **正常**：书签按收藏时间倒序，命中旧书签即提前结束
- `[负样本④] 未配置 web.phpsessid…` —— 没配 Premium 阅读历史，该通道跳过属正常；
  要启用见 pixiv-auth skill
- `[提示] feed 响应缺少 is_bookmarked 字段` —— 一次性防御警告，可忽略
- `[负样本⑤] N 部"曝光后一直未点开"转为弱负样本` —— 浏览器插件的曝光转化结果

### 2. `python train.py` — 训练 + 评估

输出解读（详见 pixiv-tuning skill，那里有完整诊断决策树）：

- `[数据] 正样本 X ｜ 负样本 Y ｜ 👎 Z ｜ 😐 W` —— 正负都为 0 时会终止并提示先采集
- `[评估·时间切分·两塔] 质量 AUC / 口味 AUC / 融合 AUC（taste_gain）/ 等权融合（参照）/ 旧单模型`
  —— 这是**主指标**；融合 > 质量塔才会保存两塔，否则自动回退单模型（不是 bug）
- `[警告] 元数据基线 AUC ≥ 全特征 AUC` —— 口味特征没跑赢热度捷径，处理方案见
  pixiv-tuning skill，不要盲目调参
- `[评估·随机CV]` —— 仅参考，时间/热度捷径会虚高，不能当质量证明
- 结尾打印口味画像（正向/反向信号）和高价值标签候选，保存 `data/model.joblib`

### 3. `python tune_boost.py` — 自动调权（可选）

按"标签收藏率 vs 全局平均"生成标签倍率，写入 `data/auto_boost.yaml`。
倍率不超过下限（默认 1.0）的标签不写入；config.yaml 手写的 `boost_tags` 对同名标签优先。
把 `auto_boost.min_factor` 调到 0.5~0.8 就会同时产出**降权**标签（<1 = 减分）。
随时可重跑，不影响模型、不需要重新训练。

### 4. `python recommend.py` — 抓推荐流 → 打分 → 报告

- 默认本地服务器模式（`output.local_server: true`）：生成 `data/report.html` 后起
  反馈服务器并打开浏览器，**Ctrl+C 停止**；启动横幅里打印一次本机和局域网访问地址
  与登录密码（`output.password`，留空则自动生成于 `data/password`），手机同一 Wi-Fi
  打开局域网地址、输入密码登录，或扫旁边打印的终端二维码（可选依赖 `qrcode`，
  未装则提示安装）即可远程打分。首次运行 Windows 防火墙弹窗请允许。
- 已评分过的作品自动去重，不会重复出现；被屏蔽标签命中的作品仍打分入库，只在
  报告底部折叠区可见。
- 报告分档是**相对名次**不是概率：前 20%「强推」、前 50%「可看」、其余「略过」。
- 报告顶部和卡片有 👍😐👎🚫 四档打分（强信号，建议用）：👍 正样本 / 😐 弱正 /
  👎 强负（粘性，不会被降级）/ 🚫 弱负；打分即时入库，下次 `train.py` 生效。
- 卡片「🏷 屏蔽标签」按钮可看该作品全部标签并点选屏蔽（写 `data/blocked_tags.yaml`），
  适合把只有日文作品会用的标签一次性挡掉；下次 `recommend.py` 生效。
- 单独常驻服务器：`python server.py`。

## 定期节奏建议

- 每天有空：`python recommend.py`，顺手对报告打分（👍👎越多模型越准）
- 每周一次：`python collect_data.py` → `python train.py` → `python tune_boost.py`
- 改了 `blocked_tags` / `boost_tags` / `min_score` / 订阅标签：只影响之后的报告，
  **不需要重新训练**；改了 `train.*` 权重才需要重训

## 常见故障速查

| 症状 | 处理 |
|---|---|
| `[终止] Pixiv 登录失败` | 检查 proxy 可用、refresh_token 有效；失效 → pixiv-auth skill |
| `[终止] 正负样本至少各需 1 条` | 先跑 `python collect_data.py` |
| `[终止] 未找到模型文件` | 先跑 `python train.py` |
| `模型加载失败`（反序列化错误） | sklearn 版本变了，重新 `python train.py` |
| 报告里打分按钮提示需要服务器 | 必须用 `python recommend.py`（默认）或 `python server.py` 打开，不能直接双击 report.html 文件 |
| 手机打不开局域网地址 | 确认同一 Wi-Fi、`output.listen: "lan"`、防火墙放行；打开后需输入启动横幅里的登录密码 |
| 关注流没拉到数据 | 确认已关注且近期有更新；刚启用时靠老化窗口慢慢积累，一两天内没数据属正常 |
| 阅读历史拉不到 | Premium 专有 + PHPSESSID 可能过期 → pixiv-auth skill |

## 辅助脚本：查当前状态

写代码前/排查时先跑一次，了解库和模型的新鲜度（只读，不访问网络）：

```bash
python .agents/skills/pixiv-daily/scripts/status.py
```

输出：各 label_source 样本量、老化窗口内待定作品数、模型训练时间与当时的评估指标、
报告/调权文件的新鲜度。凭据只报告"已配置/未配置"，不显示值。

## 与 Git 的边界

日常运行只产生 `data/` 下的变更（已在 .gitignore 中），不需要提交。如果你在此过程中
顺带改了代码或配置结构，完成一个阶段性更改并跑过 `python tests_smoke.py` 后，按
pixiv-dev skill 的「Git 提交纪律」提交：只 add 本次任务相关的文件，不整包暂存。
