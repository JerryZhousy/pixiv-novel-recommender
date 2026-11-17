---
name: pixiv-dev
description: 在 Pixiv 小说推荐器仓库里做开发时的必守规则与操作配方：新增采集/负样本通道、新增反馈信号或打分档位、改标签语义、改数据库 schema、改报告模板或 server 接口、改特征，以及跑冒烟测试。只要用户要求修改本仓库代码（加通道、加按钮、修 bug、改训练逻辑、动 core/db.py、core/features.py、server.py、core/report.html.j2 等）就使用本 skill。
---

# Pixiv 推荐器开发指南

改这个仓库最大的风险不是写错代码，而是**无意中破坏 PU 标签语义**——所有采集、
打分、反馈路径都汇聚到 `db.upsert_novel` / `db.record_feedback` 的粘性规则上。
动手前先读下面的不变量；碰标签/权重逻辑时另读
`.agents/skills/pixiv-tuning/references/label-semantics.md`（同一套规则的展开）。

## 模块地图

根目录只放直接运行的入口脚本；共享库在 `core/` 包（入口脚本用 `from core import ...`，
包内部用相对导入）。

| 文件 | 职责 | 改动注意 |
|---|---|---|
| `core/settings.py` | 配置默认值 + 路径 | 新配置键必须加进 `DEFAULTS`（用户 yaml 缺键时靠它补齐） |
| `core/db.py` | SQLite + **全部标签语义** | upsert/反馈/权重/老化的粘性规则都在这，改动要过测试 |
| `core/features.py` | 特征管道、拼串标签拆分（/ 与 #）、两塔 scorer | 评分特征已**移除发布距今**（防时间混淆），不要加回来 |
| `core/langfilter.py` | 抓取准入过滤：中文语言（标题假名规则 + 平假名占比）+ 单篇最低字数（collect.min_text_length，默认 1000） | 只用于抓取通道，**收藏永不过滤**；**系列作品豁免字数过滤**（`features.is_series_novel`，series 带 id/title 即算系列）；标题/简介判不准时不看标签，唯一例外是中文语种标记（`中文`/`中国語`/`Chinese`）——它只在"已判日文"之后翻案；字数未知（缺失/0）不误杀；规则收紧后靠 `db` 迁移 v9 清历史残留 |
| `core/blocklist.py` | 报告页「🏷」点选的补充屏蔽标签（data/blocked_tags.yaml） | 与 config.blocked_tags 在 `recommend.resolve_blocked_tags` 合并 |
| `core/pixiv_client.py` | App API 封装、限速、分页迭代器 | 三个通道的翻页方式不同（next_url/游标/停滞兜底） |
| `core/web_client.py` | 网页 ajax（PHPSESSID 阅读历史） | 解析尽量宽容，历史格式未公开 |
| `collect_data.py` | 正样本 + 6 个候选通道（推荐/关注/同作者/同好收藏/系列续章/新作，首次入库一律 NULL）+ 2 个直接负样本通道 + 老化转正 | 各通道顺序、`break` 提前结束逻辑有依赖；同好/系列续章必须进 `db._AGING_NEEDS_CLICKED`（候选偏旧，按发布日期计会在入库那刻就过窗判负） |
| `train.py` | 训练、时间切分评估、口味画像、模型保存 | 评估的"去泄漏"（top_authors 只取训练段）不能破坏 |
| `recommend.py` | 打分、屏蔽/加权、MMR 重排、渲染报告 | 打分即"进报告"（scores 表管去重/展示），与 label 解耦 |
| `subscribe.py` | 订阅标签增量抓取 | 作品 label=NULL/source=subscription，永不参与训练 |
| `tune_boost.py` | 按收藏率自动生成标签倍率 | 中评不计入收藏率统计（与 train 口径一致） |
| `server.py` | 反馈服务器（密码登录/会话 Cookie/曝光上报） | CORS 只允许 `https://www.pixiv.net` |
| `core/report.html.j2` | 报告模板（手机版 `core/report.mobile.html.j2`，由 server 的 `/m` 路由返回） | 打分按钮要和 server.py 的 verdict 取值对应 |
| `tests_smoke.py` | 冒烟测试（合成数据，零网络） | 每个行为一个 ✅ 小节，见"测试"节 |

## 不变量（动代码前逐条对照）

1. **标签合并优先级**：`1 > -1 > 窗口保护(*_recent NULL) > 0 > NULL`。👍 永久保留、
   👎 粘性（只有👍能覆盖）、窗口内 NULL 不能被弱负通道转 0。能越窗的强信号只有
   `read_unbookmarked` 和 `explicit_dislike`（`db.STRONG_NEGATIVE_SOURCES`）。
2. **已曝光 ≠ 已标注**：`scores` 表管去重/展示，`novels.label` 管训练，两者解耦。
   打分入库的候选在点击（或关注首次抓取）满窗口前必须保持 NULL——首次发现绝不直接判负。
3. **反馈严重度只升不降**：`👍(3) > 👎(2) > 🚫(1) > 😐(0)`，规则见
   `db.record_feedback`。新增档位必须接入这套 severity 比较而不是另写覆盖逻辑。
4. **样本权重两层**：实际权重 = 类平衡系数（train.py 算）× 来源权重
   （`train.negative_weights`）。新增 label_source 是 0 时必须在 `DEFAULTS` 里给默认权重。
5. **限速不可调小**：`pixiv_client._wait` 与 web_client 的 1~2 秒随机延迟是合规底线；
   任何新网络通道都必须走同样的限速。
6. **订阅行永不训练**：label 保持 NULL、source=`subscription`，不进老化转正。
7. **run_id 只在首次 INSERT 写入**（记录首次入库批次，更新不改写）。
8. **`create_date` 缺失视为已过窗**（否则作品永久滞留 NULL）。
9. **拼串标签拆分**（`features.split_tag`）在入库时自动做：`#` 无条件拆，
   `/` 在任一片段含空格时视为系列名不拆（如 `Fate/Grand Order`）；
   老库靠 `PRAGMA user_version` 迁移（规则变化要追加新版本号重跑 `_normalize_stored_tags`）。
10. **凭据红线**：`config.yaml` 含凭据不得提交/打印；refresh_token、PHPSESSID、
    打分登录密码（`output.password` / `data/password`）的值不能出现在代码、日志或
    对话里（服务器启动横幅向本机用户打印密码属于正常 UX，但不要把它抄进对话/文件）。

## 配方：新增一个负样本通道

1. 在 `core/pixiv_client.py`（或 `core/web_client.py`）加迭代器——沿用 `_iter_novel_pages`
   （自带去重/限速/停滞保护），不要自己裸写分页循环。
2. 用 `db.classify_feed_item(n, aging_days, channel)` 得到 (label, source)；新通道名
   会生成 `<channel>_unbookmarked` / `<channel>_recent` 两个 source。
3. 入库**必须**走 `db.upsert_novel`（它实现全部粘性规则），禁止对 novels 裸 INSERT/UPDATE。
4. `core/settings.py` 的 `DEFAULTS → train.negative_weights` 加该来源的默认权重；README 的
   「标签语义」表同步加一行。
5. 若有独立老化窗口，把 `<channel>_recent: 天数` 同时加进 `collect_data.py` 末尾和
   `recommend.py` 里的两处 `age_unlabeled` 规则字典。
6. `collect_data.py main()` 里按现有通道的打印风格输出统计行。
7. 在 `tests_smoke.py` 加一个小节（见下）。

## 配方：新增反馈档位/打分按钮

1. `db.record_feedback`：加 verdict → (label, source, severity)，接入现有 severity
   比较逻辑（只升不降）。
2. `core/settings.py` 的 `DEFAULTS → train.negative_weights` 加来源权重（若有训练语义）。
3. `server.py` 的 verdict 白名单（`/api/feedback` 与 `/api/feedback_batch` 两处）放行。
4. `core/report.html.j2` 加按钮（卡片与顶部批量操作栏都要），POST 到对应接口。
5. 注意统计口径：非"收藏"档（如 😐）要排除在 tune_boost / 口味画像的收藏率之外
   （现有代码按 `label_source == "explicit_mid"` 排除，新档位同样处理）。

## 配方：改数据库 schema

在 `db.connect` 里追加 `if version < N:` 块，做幂等迁移后
`PRAGMA user_version = N`。参考 `_ensure_run_id_column`（先 `PRAGMA table_info`
查列再 ALTER）。不要在 SCHEMA 之外写一次性 ALTER——老库和新库都要能走到同一状态。

## 配方：改报告/接口

- 模板由 `recommend.render_report` 用 jinja2 渲染，`autoescape=True` 别关；
- 报告只有**一个**列表（`#panel-items`）：所有来源的作品由 `recommend.merge_items`
  并起来、按分数混排，来源靠卡片徽标区分，不再有可切换面板。批量选择/全选只看
  当前可见的卡片（`report.script.j2` 的 `activePanel()` / `visibleBoxes()`）；
- 卡片上的 `data-tags`（内容标签 JSON）是标签筛选栏的数据源：`tojson` 输出、
  属性用**单引号**包，改 `_card.j2` 时别换成双引号或手拼字符串（标签里可能有引号）。
  标签筛选栏的候选由 `recommend.tag_facets` 聚合（出现 ≥2 次、按次数取前 48）；
- 报告页打分靠会话 Cookie 鉴权（浏览器在 `/api/login` 输密码后服务器下发
  `pnr_session`），页面脚本不再需要注入 token；插件等直连客户端在请求体里带
  `password`。新 POST 端点记得走 `_authorized`（内部已同时支持 Cookie 和 password）；
- 卡片「🏷 屏蔽标签」弹窗展示全部标签并 POST `/api/tag_block`（写 `data/blocked_tags.yaml`，
  经 `recommend.resolve_blocked_tags` 与 config 合并）；已屏蔽名单由 server.py 注入
  `window.BLOCKED_TAGS`（`</head>` 前插 script）；弹窗逻辑在 `report.script.j2`，两版模板共用；
- 标题右侧「🌙 睡眠」按钮走 `POST /api/sleep`（`core/sleep.py`：ctypes 调
  `powrprof.SetSuspendState(False,…)`，调用前先给令牌加 `SE_SHUTDOWN_NAME`）。
  `SetSuspendState` 会阻塞到机器被唤醒，所以 server.py 把它丢进后台线程，并把 `delay`
  夹到 0–60 秒（给响应留出写回时间）。**测试里必须把 `srv._sleep_after` 换成桩**，
  否则 `python tests_smoke.py` 会把开发机睡过去；
- CORS 只放行 `https://www.pixiv.net`（插件上报用），不要放宽为 `*`。

## 测试（改完必须跑）

```bash
python tests_smoke.py
```

- 零网络、合成数据，直接断言 db→train→recommend 全流程；末尾全部 ✅ 才算过。
- 惯例：用 `fake_novel()` 造作品、临时目录建库建模型、每段行为一个小节并打印
  `✅ 说明`；新增行为必须配测试小节，标签粘性/权重类的改动尤其要
  （现成断言可参考「标签粘性」「PU 式样本权重」「四档严重度」等小节）。
- 网络相关逻辑（翻页、语言/字数过滤）也有离线测试段（mock 迭代器），照抄现有模式。

## Git 提交纪律

完成一个**阶段性更改**后立即 commit——"一个阶段" = 一个自包含的改动（新通道、
新档位、一次 schema 迁移、一个 bug 修复或一次重构），且 `python tests_smoke.py`
全部 ✅。不要攒多个阶段最后一起提交，也不要把做到一半的改动提交进去。

- **只 add 本次任务涉及的文件**（含改过的 `.agents/skills/` 下的 skill）——工作区里
  可能同时存在用户自己的半成品改动，禁止用 `git add -A` / `git add .` 整包暂存；
  提交前用 `git status --short` 和 `git diff --cached --stat` 核对暂存内容。
- `config.yaml` 与 `data/`（pixiv.db、model.joblib、password 等）已被 .gitignore
  排除，永不入库；若它们出现在暂存区，先停下核对 ignore 规则再继续。
- message 沿用仓库现有格式 `Type: 一句话摘要`（Type 取 Add/Fix/Refactor/Docs/Test），
  摘要用中文，如 `Add: 新增稍后再看打分档位`。
- README 是用户文档，改配置键/新增通道/新增打分档位时要同步更新对应章节和
  「目录结构」，与代码放进同一次提交；代码注释解释"为什么"（尤其 PU 语义），
  与现有风格保持一致。

## 拆分提交：工作区堆了多个功能时

用户要求"按模块拆成几个 commit"时按此流程（已实践验证）：

1. **逐文件读 diff，按功能聚类**。归属原则：新文件与引用它的代码必须进同一个
   commit（否则中间状态是坏的——如新模板和 `include` 它的模板、新函数和调用点）；
   每个功能对应的 `tests_smoke.py` 小节、README 段落、skill 文档跟着功能走；
   README 和 tests 常被两个功能同时改到，这类文件按 hunk 拆分归属。
2. **hunk 拆分用非交互手法**：本环境没有交互式 `git add -p`。先 `git diff <file>`
   导出补丁，按 hunk 内的特征文字挑出目标 hunk，写成独立 patch 后
   `git apply --cached`。注意：单独应用的 hunk 要把新文件起始行重置为旧起始行
   （它前面没有其它 hunk 的偏移），否则可能套不上。
3. **先整体验证再动手**：拆分提交前对整个工作区跑一次 `python tests_smoke.py`
   （工作区必须整体健康，拆分只负责切分，不负责修）。
4. **每个中间 commit 都要自洽**：提交一个阶段后，`git stash push` 暂存其余改动，
   在该 commit 状态再跑一次 `python tests_smoke.py`，通过后 `git stash pop` 恢复。
   中间 commit 必须自己就能通过测试，而不是只有最终态能跑；pop 出现冲突时停下
   排查，不要强行继续。
5. 每个 commit 的 message 沿用「Git 提交纪律」的 `Type: 一句话摘要`，一次只装
   一个功能；未参与本次拆分的改动保持原样，不要顺手打包。
