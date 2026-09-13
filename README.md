# Pixiv 小说口味推荐器

根据你在 Pixiv 上**收藏的小说**训练一个个人口味分类器，然后抓取**个性化推荐流**中的作品打分，
生成本地 HTML 报告（按匹配度排序），并支持**屏蔽特定标签**。

```
收藏小说（正样本）────┬─→ 标签/作者/元数据特征 → 逻辑回归（负样本按来源降权）→ 口味模型
推荐流未收藏（难负①·降权）┤
关注新作未收藏（难负②）──┤                              │
全站新作（简单负③）──────┘                              ▼
                        推荐流新作 → 打分（已曝光）→ 屏蔽/加权 → report.html
```

- 不需要 GPU，纯 CPU 训练，几千条数据几秒完成
- 默认只抓取中文作品（`collect.only_chinese`，日文等非中文不入库；收藏不受影响）
- 数据全部保存在本机 `data/` 目录（SQLite），不外传

---

## 环境要求

- Python 3.9+（本项目在 3.14 上验证通过）
- 可用的代理（中国大陆访问 Pixiv 必需）
- 有收藏记录的 Pixiv 账号

## 安装

```bash
cd pixiv-novel-recommender
python -m pip install -r requirements.txt
```

---

## 第一步：获取 refresh_token

refresh_token 相当于长期有效的登录凭据，**只需获取一次**，请妥善保管。

### 方法一：gppt（自动，推荐）

需要已安装 Google Chrome，且**系统代理已开启**（浏览器要能打开 pixiv.net）。

```bash
pip install gppt
gppt login-interactive
```

会弹出浏览器让你登录 Pixiv，成功后在终端输出 JSON，其中的 `refresh_token` 字段即所需。

也可以直接账号密码登录（开启了两步验证需加 `-t 两步验证密钥`）：

```bash
gppt login -u 你的pixiv账号 -p 你的密码
```

### 方法二：get_token.py（手动，无浏览器自动化）

```bash
python get_token.py
# 会生成登录链接并用默认浏览器打开（需代理）；在该页面登录 Pixiv
# 登录成功后浏览器会跳到一个打不开的 app:// 地址，从地址栏复制 code= 后面的参数
python get_token.py --code 刚复制的code
```

成功后终端会直接打印可填入 config.yaml 的 `refresh_token` 和 `user_id` 两行。

> code 是一次性且时效很短的，如果提示过期，重新运行第 1 步即可。

### 获取 user_id

网页版登录 [pixiv.net](https://www.pixiv.net)，打开自己的个人主页，URL 形如
`https://www.pixiv.net/users/12345678`，其中的数字就是 user_id。
（`get_token.py` 成功时也会自动输出。）

## 第二步：填写 config.yaml

至少填好 `refresh_token`、`user_id`、`proxy` 三项。常用配置说明：

| 字段 | 说明 |
|---|---|
| `proxy` | 代理地址，如 `http://127.0.0.1:7890`（Clash）|
| `collect.negative_ratio` | 推荐流负样本数量 ≈ 收藏数 × 该系数，推荐 2~3 |
| `collect.only_chinese` | **只抓取中文作品**（默认开）：按标题/简介判语言，非中文不入库，见「中文过滤」 |
| `collect.feed_aging_days` / `follow_aging_days` | 两个 feed 通道的老化窗口（天），见「标签语义」|
| `collect.easy_negatives` | 是否拉取简单负样本（默认开，100 部）|
| `collect.easy_negative_words` | 简单负样本跨时间采样的检索词（date_asc 取老作品），默认 `["短篇"]`——only_chinese 下日文检索词的结果会被全部过滤，请用中文高频词 |
| `collect.easy_negative_auto_tags` | **自动高频检索词**：从已标注语料把「过于频繁」的通用标签自动并入 `easy_negative_words`（默认 3 个，0 关闭），每次运行的补充结果会打印在采集日志里 |
| `collect.easy_negative_auto_ratio` / `easy_negative_auto_min_support` | 「过于频繁」判定：出现数 ≥ max(min_support, ratio×语料量)，默认 max(20, 20%)——比例阈值配绝对下限，防小语料冷启动误选 |
| `collect.easy_negative_auto_max_lift` / `easy_negative_auto_min_lift` | 收藏率中性带 [0.5×, 1.2×]×全局均值：高于上界是心头好标签（检索来对口作品会被误标为负），低于下界是高频讨厌词（采样集中在你讨厌的题材上，不再近似随机采样）；`min_lift: 0` 关闭下界 |
| `collect.follow_feed` | 是否启用关注作者新作负样本通道（默认开）|
| `collect.title_skip_aging_days` | 插件曝光转为弱负样本的老化窗口（默认 3 天）|
| `train.negative_weights` | 各来源样本的训练权重（PU 式降权 + 👎/🚫 严重度），见「标签语义」|
| `train.model` | `two_tower`（默认，质量塔+口味塔）/ `logreg` / `lightgbm`（需 `pip install lightgbm`）|
| `web.phpsessid` | 网页版 Cookie，启用阅读历史通道（Premium）与报告「稍后再看」，见「反馈闭环」|
| `recommend.pages` | 每次运行拉多少页推荐流（每页约 30 部）|
| `recommend.top_n` / `min_score` | 报告展示条数 / 分数阈值（0~1）|
| `subscribe.tags` / `auto_from_boost` / `from_train` / `from_taste` | **订阅标签**：手动列表 + 自动调权 top N + train 口味前 N + 口味画像（口味塔）标签前 N，见「订阅标签」 |
| `recommend.blocked_tags` | **标签屏蔽名单**，见下文 |
| `recommend.diversity` / `mmr_lambda` / `max_per_author` | 整屏多样性：MMR 重排 + 同作者配额，避免同题材/同作者刷屏 |
| `recommend.boost_tags` | **高价值标签**，见下文 |
| `output.local_server` / `serve_port` | 报告以本地服务器打开（👍/👎 可用）/ 端口 |
| `output.listen` | `"lan"` 允许手机局域网远程打分（token 鉴权）/ `"localhost"` 仅本机 |

> 评分特征已移除「发布距今」：它是"推荐流偏新→易被标负"时间混淆的主要载体；
> 老化窗口逻辑使用独立的日期计算，不受影响。
>
> **简介与系列特征**：简介（caption）可选（`train.caption_features`，默认 **false**——
> 实测对时间切分 AUC 无增益且略负，高维稀疏易过拟合；开启后可用 `caption_min_df` 抑制）。
> 同系列已收藏部数（`series_likes`）作为"同系列加分"特征——你追更并收藏过同系列前几部，
> 后续部数自然获得更高先验。诊断基线不含这两项，保证"仅元数据基线"仍只测时间/热度捷径。
>
> **users入り 人气徽章**：`100users入り` 这类标签是社区收藏数阈值标记，不是内容描述
> ——不进内容标签特征，阈值单独作为 `users_badge` 数值特征由模型自行学权重
> （当前学到的权重约 +0.05，即温和的正向信号）；tune_boost / 高价值候选 /
> 口味画像的标签统计同样排除徽章。
>
> 若 `train.py` 提示"元数据基线 AUC ≥ 全特征 AUC"，说明口味特征没跑赢热度捷径
> （热度随作品变老而增长，天然与"更可能被收藏"相关），这不代表推荐不可用——实际用途是
> 在同一批新作内重排；但可作为"该多积累数据 / 该换排序损失"的信号。
>
> **两塔模型（`train.model: two_tower`，默认）**：把评分拆成**质量塔**（字数/热度/
> 是否系列等外部元数据）与**口味塔**（标签/作者/同系列），在 logit 空间**等权融合**
> （`p=sigmoid(logit(p_q)+logit(p_t))`）。这样口味噪声不会淹没可泛化的热度信号，
> 也避免单模型里两类特征互相干扰。`train.py` 会打印四组 AUC 对比：质量塔 / 口味塔 /
> 融合 / 旧单模型；**只有融合确实优于质量塔才保存两塔，否则自动回退单模型**（不会
> 留下"复杂但无增益"的模型）。本机实测：质量 0.668 ｜ 口味 0.688 ｜ 融合 **0.731** ｜
> 旧单模型 0.627。

## 第三步：使用

```bash
python collect_data.py   # 首次运行拉全量收藏 + 各通道负样本；之后随时增量
python train.py          # 训练 + 时间切分评估 + 口味画像 + 高价值标签候选
python tune_boost.py     # 可选：按标签收藏率自动生成高价值标签权重
python recommend.py      # 抓推荐流 → 打分 → 屏蔽过滤/加权 → 生成 data/report.html 并打开
```

日常使用只需 `recommend.py`；建议每周跑一次 `collect_data.py` + `train.py`，
让模型跟上你口味的变化。被屏蔽、已收藏的作品不会重复出现在报告里。

---

## 标签语义与负样本来源

核心认知：**「未收藏」只等于「没有收藏」，不等于「不喜欢」**。Pixiv 收藏大量是「稍后读」，
把所有没收藏的作品都当负样本会引入标签噪声。因此本项目采用 PU（Positive-Unlabeled）式处理：

| 数据 | 标签 | 训练处理 |
|---|---|---|
| 你的收藏 / 报告点 👍 | 1（正样本，可靠） | 权重 1.0；最高优先级，任何信号都不能降级 |
| **报告点 👎** | -1（显式强负样本，**粘性**） | 最高权重（默认 1.5）；只有 👍 能覆盖 |
| **已读未收藏**（④，Premium） | 0 | 权重 0.7：history 只证明"打开过"，略低于可靠负样本 |
| 关注新作未收藏（②） | 过老化窗口 → 0 | 默认权重 1.0（作者对口 + 过窗，可靠难负样本） |
| 推荐流未收藏（①） | 过老化窗口 → 0 | 训练时**降权**（默认 0.5，可配置） |
| 全站新作/检索抽样（③） | 过老化窗口 → 0 | 默认权重 1.0；与难负样本混合，缓解选择偏差 |
| **标题跳过**（⑤，插件上报） | 曝光过窗仍未点开 → 0 | 最弱信号，低权重（默认 0.3） |
| 老化窗口内的新作 | NULL（已曝光但未标注） | 不参与训练，到期后由后续运行自动转负 |

- **标签粘性**：`👍(1) > 👎(-1) > 窗口保护 > 0 > NULL`——👎 不会被任何弱信号降级；
  处于老化窗口的作品（`*_recent` NULL）不会被未经曝光确认的负样本通道转负
  （防止"还没来得及看"经由 novel_new 等通道绕过窗口），只有"已读"这类直接接触
  信号可以越过窗口
- **权重语义**：`train.negative_weights` 是**同负类内部的相对强度**；类平衡系数
  （正负类数量差）在 train.py 里单独折算进权重，二者相乘后才是实际样本权重
- **老化窗口**（`feed_aging_days` / `follow_aging_days`，默认各 7 天）：作品出现超过 N 天且仍未
  收藏才转负，避免「还没来得及看」被误判成「不喜欢」；转正由 `collect_data.py` /
  `recommend.py` 每次运行自动完成
- **已曝光 ≠ 已标注**：作品一旦评分就进去重库不再重复展示，但「是否参与训练」由标签语义
  独立决定，二者解耦

> **关于推荐流机制的确认**：Pixiv 官方与社区的使用观察均表明，App 与网页的推荐流
> （基于你的收藏生成）正常情况下**不含已收藏作品**。代码保留了对响应 `is_bookmarked`
> 字段的防御判断；若接口某天不再返回该字段，运行时会打印一次性警告提示这一前提失效。

## 中文过滤（只抓取中文作品）

Pixiv 是日本平台，推荐流、全站新作与标签搜索都会混入大量日文作品。`collect.only_chinese`
默认开启：所有采集通道（推荐流 / 关注流 / 全站新作 / 标签搜索（含订阅）/ 阅读历史）在
**入库前**按标题与简介判定语言，非中文作品直接丢弃，不进库也不进报告。

- **判定规则**：标题+简介里没有汉字和假名 → 英文/韩文等其它语言；平假名占比高
  → 日文（日文正文离不开助词/送假名，占比通常远超 0.25）；片假名为主 → 日文标题等；
  其余视为中文。中文简介引用日文原名（「原作：鬼滅の刃」「ヒロアカ」）不会被误杀；
  判定不用标签（中文同人也常挂日文系列标签）
- **收藏不受影响**：你自己的收藏（以及各通道里已收藏的作品）无论什么语言都保留入库，
  「收藏 = 正样本」的语义优先于语言过滤
- **跳过明细可复核**：被过滤的作品会记录到 `data/skipped_lang.json`（标题/作者/链接/
  判定依据/来源通道），供人工检查是否误判；同一作品跨通道跨批次只记一条
- 已入库的历史数据不做回溯清理；设为 `false` 可整体关闭

## 评估体系（怎么读 train.py 输出的数字）

本工具的实际用途是**对同源推荐流重排**，评估也按这个目标设计：

- **时间切分（主要指标）**：用较早约 80% 的作品训练，在较晚 20% 留出集上算
  AUC / Precision@10 / NDCG@10——模拟"模型对新作品的排序能力"
- **仅元数据基线**：只用字数/热度特征跑同样评估。若基线 AUC 接近全特征 AUC，
  说明模型在走「新作品=没收藏」的时间/热度捷径而不是学口味——这时应积累更多数据或
  检查特征
- **两塔对比（`two_tower`）**：同时输出质量塔 / 口味塔 / 融合 / 旧单模型的 AUC。
  融合应高于质量塔（否则自动回退单模型）；`taste_gain = 融合 − 质量塔` 即口味特征的净增益
- **随机 CV AUC（仅参考）**：随机混合切分下，时间/热度捷径会抬高数字，不要把它当
  推荐质量的证明

## 反馈闭环（已读 / 标题跳过 / 手动打分）

模型最缺的不是更多数据，而是**更明确的信号**。三个反馈通道按信号强度递增：

### 👍/😐/👎/🚫 手动打分（最强信号，强烈建议用）

`python recommend.py` 默认以本地服务器方式打开报告（`output.local_server: true`）。
卡片与顶部批量操作栏（勾选作品，含全选）都有四档标记：

- 👍 **喜欢** → 正样本（与收藏同级，权重 1.0）
- 😐 **一般** → 弱正样本（label=1，权重 `explicit_mid` 默认 0.4；设 0 则只标记已看）
- 👎 **不喜欢** → 强负样本（label=-1，权重 `explicit_dislike` 默认 1.5）
- 🚫 **不感兴趣** → 弱负样本（label=-1，权重 `not_interested` 默认 0.8）
  ——看到但不想再被推类似内容，严重度低于主动讨厌
- 严重度只升不降：👍 覆盖一切；👎 可覆盖 🚫/😐；🚫/😐 不会削弱已有的 👎；
  已收藏的作品保持正样本不变
- 打分即时入库，下次 `train.py` 生效；已收藏的作品不会因 👎 被降级；
  中评不计入 tune_boost / 口味画像的"收藏率"统计
- 静态文件方式打开时按钮不可用；定时任务请保持 `local_server` 配合手动查看，
  或单独 `python server.py` 常驻

**🔖 稍后再看**：卡片上的 🔖 按钮把作品加入 pixiv 官方「标记」（marker，
即 pixiv 端的稍后再读列表，**不是书签**）。它只写入 pixiv，不产生任何本地
训练样本——读完觉得喜欢请收藏或点 👍。

标记走网页版接口（官方前端同款 `rpc_marker.php`；App API 的小说标记端点已
废弃），因此需要 `web.phpsessid`：浏览器登录 pixiv 后 F12 → Application →
Cookies → 复制 `PHPSESSID` 填入 config（与「已读未收藏」通道共用）。未配置
时点击会弹窗提示；Cookie 失效同样弹窗，重新抓取填入即可。

**手机远程打分**：`output.listen` 默认 `"lan"`，同一 Wi-Fi 下的手机/平板可直接打开
启动输出里的局域网地址（形如 `http://192.168.x.x:8765/?token=...`）打分，
或用启动时打印的终端二维码扫码打开（依赖可选包 `qrcode`，未安装则只显示地址并
给出安装提示；二维码按深色背景终端渲染，浅色主题下可能需要反色才能扫）。
所有内容接口都带 token 鉴权（自动生成于 `data/remote_token`），局域网内其他人
无法访问；只想本机使用可改为 `"localhost"`。首次运行 Windows 防火墙可能弹窗，请允许。

### 📖 已读未收藏（负样本④，需要 Premium）

「点开读过却没收藏」是很强的负样本。实现走网页版阅读历史
（`https://www.pixiv.net/history.php?type=novel`，**Pixiv Premium 专有**）：

1. 浏览器登录 pixiv 后，F12 → Application → Cookies → 复制 `PHPSESSID` 填入
   config 的 `web.phpsessid`
2. 阅读历史的 ajax 地址未公开，默认值若拉不到数据：F12 → Network → 打开阅读历史页 →
   找到返回 JSON 的请求 → 把 URL 填入 `web.history_url`（`{last_id}` 为翻页占位符）
3. 之后每次 `collect_data.py` 自动拉取；已收藏的作品自动按正样本处理

### 🖱️ 标题跳过（负样本⑤，浏览器插件）

安装 `extension/` 目录的浏览器插件（加载已解压的扩展程序），它会记录你在 pixiv
页面上**看到过**的小说链接（包括推荐里看到标题但没点开的），上报给本地服务器。
**插件默认关闭**：安装后点工具栏图标手动开启「上报"看到过"的作品」才会工作，
开启状态显示在图标角标（ON）。曝光超过 `title_skip_aging_days`（默认 3 天）仍未
点开、收藏、打分的作品转为弱负样本（`title_skipped`，权重 0.3）。之后你点开/
收藏/打分的作品会被更强的信号覆盖，不会被弱信号冤枉。详见 `extension/README.md`。

## 订阅标签（喜欢的标签的新作，单独区块推荐）

除了等 Pixiv 推荐流投喂，还可以**主动圈定口味**：把你看重的标签订阅起来，
每次运行 `recommend.py` 时自动用标签精确搜索抓取"上次抓取之后"的全部新作，
打分后在报告的「📬 订阅标签新作」独立区块里展示（不与主推荐流混排）。

```yaml
subscribe:
  enabled: true
  tags: ["无限", "安科"]       # 手动订阅（写组件名即可，斜杠拼标签已自动拆分）
  auto_from_boost: 10          # 自动取自动调权倍率最高的前 10 个标签
  from_train: 5                # 自动并入 train.py 输出的口味前 5 名
  from_taste: 10               # 口味画像（口味塔）正向标签前 10 名也并入（只取标签特征）
  min_factor: 1.3              # 自动模式的倍率门槛
  first_days: 30               # 首次抓取回看 30 天
  max_pages_per_tag: 2         # 每标签每次最多抓 2 页
```

- 抓取是**增量的**：每个标签记录游标（`tag_crawls` 表），之后只抓上次之后的新作
- train.py 会把「口味画像（口味塔）」正向标签的前 N 名（`from_taste`，默认 10）一并写入
  订阅源：**只取"标签"特征，作者/系列等其他特征不进**，且单独存储，不会被
  高价值候选或 `from_train` 截掉；设 0 关闭
- 订阅作品**不参与训练**（label=NULL，source=subscription）：它们是主动抓取的候选，
  不是"曝光后未收藏"，不会污染 PU 标签语义；你收藏/打分后才成为正式样本
- 屏蔽标签对订阅区块同样生效；👍/😐/👎/🚫 四档打分按钮通用
- 标签匹配用**精确匹配**（`search_target=exact_match_for_tags`），排序按发布时间倒序

## 标签屏蔽功能

在 `config.yaml` 中：

```yaml
recommend:
  blocked_tags: ["R-18", "百合", "RP"]   # 含任一标签的作品一律不进报告
```

- **精确匹配**：区分大小写，必须与作品标签完全一致（如 `R-18`、`R-18G`）
- **斜杠拼标签自动拆分**：Pixiv 上大量 `催眠/洗脑/改造` 这类拼串标签会被拆成独立标签
  再参与匹配/训练（含空格的系列名如 `Fate/Grand Order` 不拆），因此屏蔽组件名即可命中
  含该组件的拼串标签
- 被屏蔽的作品**仍然会打分并入库**，在报告底部的折叠区可以看到它们和命中的标签，方便核对名单
- `blocked_tags_as_negatives: true` 时，命中屏蔽标签且未收藏的作品在训练时也算负样本
  （把你的显式厌恶喂给模型）；默认关闭，避免与行为负样本混淆
- 屏蔽名单随时改，只影响之后的报告，不需要重新训练

## 高价值标签功能（boost_tags）

有些标签你很喜欢但作品稀少，普通模型给它的权重不足以让它挤进报告前列。
`boost_tags` 让这些标签在打分时获得**赔率乘数**（odds multiplier），命中越多提升越大：

```yaml
recommend:
  # 简单形式：每个命中的标签统一乘 boost_factor（默认 2.0）
  boost_tags: ["稀有题材", "冷门神作"]

  # 或各自指定倍率：
  # boost_tags:
  #   "稀有题材": 3.0
  #   "冷门神作": 5.0
```

- **分档展示**：报告不显示"概率百分比"（带权重的模型输出没有校准语义），按本次候选池
  分位数分档——前 20%「强推」、前 50%「可看」、其余「略过」，并标注「优于本次 X% 候选」
  的相对位置
- **整屏多样性**：`diversity: true` 时用 MMR 重排（`mmr_lambda` 平衡分数与多样性），
  同作者最多 `max_per_author` 部，避免一屏全是同一作者/同一题材
- 加权发生在赔率空间（p=0.5、倍率 3 → 0.75），保持概率语义；命中多个标签时倍率连乘
- 分数只会被抬升、不会被拉低；**屏蔽优先**：同时命中屏蔽标签和高价值标签时仍被屏蔽
- 报告中命中的作品带「★ 高价值：标签名」徽章，方便辨认
- 不知道该加哪些？`train.py` 会自动输出**高价值标签候选**：收藏率高、作品稀少的标签清单
  （含平滑处理，防小样本虚高），照着抄进 config 即可
- 改 boost 名单只影响之后的打分，不需要重新训练

## 自动调权（tune_boost.py）

不想手动挑标签？独立脚本 `tune_boost.py` 按「标签出现数量 vs 其中被你收藏数」的比例
自动生成高价值标签权重：

```bash
python tune_boost.py    # 建议 collect_data.py / train.py 之后运行
```

对每个标签统计两个口径（输出表格里都能看到）：

- **总体**：库中所有已标注作品里，含该标签的出现数量 N 与其中被收藏的数量 P
- **近期**：只统计近 `recent_days` 天（默认 90）发布的作品，捕捉口味变化

计算：收藏率 = P/N（贝叶斯平滑防小样本虚高）→ 近期与总体按 `recent_weight` 混合 →
除以全局平均收藏率得到相对倍率，裁剪到 `[min_factor, max_factor]`（默认 1.0~3.0，只加分不减分）。
含某标签的作品被你收藏的比例越高于平均水平，该标签倍率越高；出现次数少于 `min_total` 的
标签不自动赋权。

- 倍率恰为下限（默认 1.0，无实际效果）的标签**不写入**权重文件，报告里的「生效 N 条」只统计真正加权的标签
- 结果写入 `data/auto_boost.yaml`，`recommend.py` 运行时**自动加载合并**
- `config.yaml` 手写的 `boost_tags` 对同名标签**优先级更高**（手动精调 + 自动兜底可以共存）
- 权重可随时重算，不影响模型，不需要重新训练

## 定时运行（可选）

Windows（任务计划程序，每天 21:00 运行；`python` 路径用 `where python` 查询）：

```bat
schtasks /create /tn "PixivNovelRecommend" ^
  /tr "\"C:\Python314\python.exe\" \"C:\你的路径\pixiv-novel-recommender\recommend.py\"" ^
  /sc daily /st 21:00
```

定时无人值守时建议把 `output.open_browser` 设为 `false`，自己有空再打开 `data/report.html`。

Linux / macOS（crontab -e）：

```cron
0 21 * * * cd /你的路径/pixiv-novel-recommender && /usr/bin/python3 recommend.py >> data/cron.log 2>&1
```

## 常见问题

- **登录失败 / 请求超时**：检查 `config.yaml` 的 `proxy` 是否可用；refresh_token 失效就按第一步重新获取。
- **提示"正负样本至少各需 1 条"**：先运行 `collect_data.py`。
- **推荐不准**：收藏越多越准；负样本随使用累积，多跑几轮 `collect_data.py` + `train.py`。
  判断模型是否可靠看「时间切分」指标，而不是随机 CV AUC。
- **元数据基线接近/高于全特征**：说明单模型被时间/热度混淆主导。默认的 `two_tower`
  已用质量塔吸收热度信号、口味塔专注个人偏好，通常能拉开差距；仍不理想就多积累数据、
  调低 `negative_weights.recommended_unbookmarked`、或把 `follow_aging_days` 调大。
- **运行时打印"缺少 is_bookmarked 字段"**：说明推荐流响应结构变了，已收藏作品漏网时无法
  自动识别（后续仍会被收藏数据纠正）；此时应检查 pixivpy3 是否需要更新。
- **收藏数很少（<30）**：能训练但效果有限，train.py 会给出提示。
- **想比较其它模型**：把 `train.model` 改为 `logreg`（单模型对照）或 `lightgbm`
  （需 `pip install lightgbm`）；默认 `two_tower` 的两塔内部仍用线性塔。
- **关注流没拉到数据**：确认已关注作者且他们近期有小说更新；关注流负样本靠老化窗口
  慢慢积累，刚启用时一两天内属正常现象。
- **阅读历史通道拉不到数据**：该功能是 Pixiv Premium 专有；确认账号有 Premium、
  `PHPSESSID` 未过期，并按「反馈闭环」一节抓包核对 `web.history_url`。
- **报告里点 👍/👎 提示需要本地服务器**：用 `python recommend.py`（默认服务器模式）
  或 `python server.py` 打开报告，而不是直接双击 report.html 文件。

## 目录结构

```
pixiv-novel-recommender/
├── config.yaml        # 配置（含凭据，已在 .gitignore 中）
├── get_token.py       # 获取 refresh_token 的辅助脚本
├── collect_data.py    # 采集样本入库（收藏 + 5 类负样本通道）
├── train.py           # 训练（单模型/两塔）+ 时间切分评估 + 口味画像
├── tune_boost.py      # 自动调权：按标签收藏率生成高价值标签权重
├── recommend.py       # 推荐流打分 + 标签屏蔽 + 报告（可启动反馈服务器）
├── subscribe.py       # 订阅标签：增量抓取喜欢的标签新作，单独区块推荐
├── server.py          # 本地反馈服务器（👍/😐/👎/🚫 打分、插件曝光上报、🔖 pixiv 标记）
├── tests_smoke.py     # 本地冒烟测试（不访问网络）
├── core/              # 共享库（入口脚本 import 用，不直接运行）
│   ├── settings.py    # 配置默认值 + 路径
│   ├── db.py          # SQLite + 标签语义（upsert/反馈/老化粘性规则）
│   ├── features.py    # 特征管道 + 两塔 scorer
│   ├── langfilter.py  # 中文语言过滤
│   ├── pixiv_client.py# Pixiv App API 封装（登录/限速/分页迭代）
│   ├── web_client.py  # 网页版 ajax 客户端（PHPSESSID，阅读历史 + 🔖 标记）
│   └── report.html.j2 # 报告模板（含打分 / 🔖 稍后再看按钮）
├── extension/         # 浏览器插件：上报"看到过"的作品
└── data/              # pixiv.db / model.joblib / auto_boost.yaml / report.html（运行后生成）
```

## 合规与隐私

- 仅供个人本地使用；所有请求限速（1~2 秒随机间隔），请勿调小
- 抓取的数据与模型仅保存在本机，不要二次分发
- `config.yaml` 中含登录凭据，已在 `.gitignore` 中排除，切勿提交或分享
