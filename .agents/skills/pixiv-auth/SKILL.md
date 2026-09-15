---
name: pixiv-auth
description: 获取和修复 Pixiv 小说推荐器需要的全部凭据：refresh_token（gppt 自动或 get_token.py 手动 OAuth）、user_id、网页版 PHPSESSID（Premium 阅读历史通道）、打分页面登录密码（插件上报用），以及登录失败/请求超时的排查。只要出现"登录失败""token 过期""重新登录""PHPSESSID""阅读历史拉不到数据""refresh_token 怎么填"等场景就使用本 skill。
---

# Pixiv 凭据获取与修复

本仓库需要三样凭据，全部存在 `config.yaml`（含敏感信息，已在 .gitignore 中）：

| 凭据 | 配置位置 | 用途 | 失效表现 |
|---|---|---|---|
| `refresh_token` | 顶层 | App API 登录（采集/推荐全流程） | `[终止] Pixiv 登录失败` |
| `user_id` | 顶层 | 拉自己的收藏 | 登录时报无法获取（token 正常时可自动补） |
| `web.phpsessid` | `web:` 段 | 阅读历史负样本通道（Premium 专有） | 采集时该通道报错或拉不到 |

**硬规则：绝不把 refresh_token、PHPSESSID、打分登录密码（`output.password` 或
`data/password`）的值打印到对话、日志或任何文件里**；检查凭据只判断"是否已配置"（可用
`.agents/skills/pixiv-daily/scripts/status.py`）。让用户自己把值填进 config.yaml，
或引导用户粘贴时提醒其打码。

## refresh_token

前提：系统代理已开启，浏览器能打开 pixiv.net（中国大陆访问必需）。

### 方法一：gppt（自动，推荐，需已装 Chrome）

```bash
pip install gppt
gppt login-interactive          # 弹浏览器登录，成功后终端输出 JSON
# 或账号密码：gppt login -u 账号 -p 密码    （开了两步验证加 -t 两步验证密钥）
```

取 JSON 里的 `refresh_token` 字段填入 config.yaml。

### 方法二：get_token.py（手动，无浏览器自动化）

流程是三步，脚本会引导：

1. `python get_token.py` —— 生成 PKCE verifier（存 `data/code_verifier.txt`）
   并用默认浏览器打开登录页，在该页面登录 Pixiv。
2. 登录成功后是两种情况之一（B 更常见）：
   - **A** 浏览器跳到打不开的 `pixiv://account/login?code=...` 地址 →
     复制地址栏 `code=` 后面的参数，运行 `python get_token.py --code <code>`
   - **B** 停在 `accounts.pixiv.net/post-redirect?return_to=...` 中转页 →
     复制**整个地址栏 URL** 运行
     `python get_token.py --redirect "<整个URL>"`，脚本解出 start 地址，
     在同一浏览器打开它，页面会尝试跳转 `pixiv://...`——从（打不开的）地址栏
     或 F12 → Network → start 请求 → Response Headers 的 `Location` 里复制 code，
     再 `python get_token.py --code <code>`
3. 成功后终端直接打印 `refresh_token` 和 `user_id` 两行，填入 config.yaml。

**坑**：code 一次性且时效很短，第 2→3 步之间不要停顿；报"code 已被使用或已过期"
就重跑第 1 步（verifier 会重新生成，旧的中转页地址也要重新登录获取）。

### 排查清单

| 症状 | 原因与处理 |
|---|---|
| `[终止] Pixiv 登录失败`（运行 collect/recommend 时） | ① proxy 不可用 → 先用浏览器或 `curl -x <proxy> https://www.pixiv.net` 验证；② refresh_token 失效（改密码、长期未用）→ 按上文重新获取 |
| gppt 报错/卡住 | 需要 Chrome 且系统代理开启；不行就改走方法二 |
| code 换 token 失败 | code 已用过或已过期 → 重跑第 1 步 |
| user_id 自动获取失败 | 网页版打开 pixiv.net 个人主页，URL `/users/12345678` 里的数字填入 config |

## PHPSESSID（Premium 阅读历史通道，可选但信号价值高）

「点开读过却没收藏」是很强的负样本。不是 Premium 账号就跳过这节。

1. 浏览器登录 pixiv.net → F12 → Application → Cookies → 复制 `PHPSESSID` 的值
   → 填入 config.yaml 的 `web.phpsessid`。Cookie 会过期，失效就重新复制。
2. 重新采集验证：`python collect_data.py` 应打印 `[负样本④] 拉取网页版阅读历史…`。
3. 拉不到数据时按报错分支定位（core/web_client.py 的输出）：
   - `HTTP 4xx/5xx —— 默认端点可能已变更`：阅读历史的 ajax 地址未公开，默认值
     `https://www.pixiv.net/ajax/novel/history?limit=100&last_id={last_id}` 失效时，
     F12 → Network → 打开阅读历史页（`https://www.pixiv.net/history.php?type=novel`）
     → 找到返回 JSON 的请求 → 把完整 URL 填入 config 的 `web.history_url`
     （`{last_id}` 是翻页占位符，必须保留）。
   - `响应不是 JSON（可能被重定向到登录页）`：PHPSESSID 失效，重新复制。

## 插件上报密码（浏览器插件用）

插件（`extension/`）把"看到过"的作品上报给本地服务器，需要两个值和服务器一致：

- 端口：与 `output.serve_port`（默认 8765）一致，改了要同步改 `extension/content.js`
  顶部的 `ENDPOINT` 并重新加载插件；
- 密码：打分页面的登录密码（`config.yaml` 的 `output.password`，留空时是 `data/password`
  或启动横幅打印的那串）填入 `content.js` 顶部的 `PASSWORD`。**不要把密码贴进对话**，
  让用户自己复制。

详见 `extension/README.md`。
