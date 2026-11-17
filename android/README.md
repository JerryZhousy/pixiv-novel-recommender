# 小说推荐 · 离线客户端（Android）

电脑关机 / 不在同一个网络时也能继续刷推荐、打分、屏蔽标签；
电脑一上线，攒下的操作自动回传，电脑端重新训练时就能用上。

```
电脑在线：拉一份报告快照 → 存本地（几百部，几百 KB）
电脑离线：列表/筛选/打分/🔖/🏷 全部照常，操作进本地队列
电脑上线：队列整批推回 server.py（每条带唯一 id，重发不重复生效）→ 再拉新快照
```

## 为什么是「快照 + 队列」而不是「在线调接口」

`report.html` 是给浏览器渲染的，客户端解析它又脆又慢；而"打分"本质上就是往
SQLite 里写一行，没有必须实时完成的理由。所以：

- **读**：电脑端在生成报告时顺手写一份 `data/report.json`（结构化，字段见
  `core/report_json.py`），App 整份下载、整份替换，不做增量合并。
- **写**：打分/点击/🔖/屏蔽标签都先写手机本地队列，联网时批量推给
  `POST /api/sync/push`。服务端用 `sync_ops` 表按 op_id 去重，
  并把**点击时间**按手机上点的那一刻入库（老化窗口不会因为晚回传而重新计时）。

## 构建

需要 JDK 17 或 21、Android SDK（compileSdk 35）。两种方式：

**Android Studio**：`File → Open` 选 `android/` 目录，等 Gradle 同步完，
点 Run。首次会自动下载 Gradle 8.9 与依赖。

**命令行**：

```bash
cd android
# local.properties 指向你的 SDK（Android Studio 会自动生成）
echo "sdk.dir=D:/android-sdk" > local.properties
export JAVA_HOME="D:/android-build/jdk21_x/jdk-21.0.13+9"   # 必须是 17/21，JDK 26 跑不了 Gradle 8.9
./gradlew assembleDebug
# 产物：app/build/outputs/apk/debug/app-debug.apk
adb install -r app/build/outputs/apk/debug/app-debug.apk
```

> 装过一次之后就不用再走 `adb install` 了：`./gradlew exportApk` 把包放到
> `data/app/`，手机在 App 里点「检查更新 → 下载并安装」即可（见下文「应用内更新」）。

> 本机已经装好一套命令行工具链：SDK 在 `D:\android-sdk`（platform 35 + build-tools 35），
> JDK21 在 `D:\android-build\jdk21_x`。上面的 `local.properties` 已按这个路径写好，
> 直接 `./gradlew assembleDebug` 即可。

## 首次配对

1. 电脑上跑 `python server.py`（或 `python recommend.py` 自动拉起），
   启动横幅里找这两行：
   ```
   [反馈服务器]   登录密码：xxxxxx
   [反馈服务器]   电脑版页面（局域网）：http://192.168.178.10:8765/
   ```
2. 手机连**同一个 Wi-Fi**，打开 App → 右上角 ⚙ → 填 IP、端口（默认 8765）、密码
   → 「测试连接」应显示「已连接」→「保存并同步」。
3. 回到列表：顶部状态带变绿（已连接），列表里就是这次报告的作品。

地址可以填多个（一行一个），比如 `192.168.178.10` 和 `192.168.178.24`：
路由器重启后 IP 变了，App 会挨个探测，不用改配置。

> 电脑端 `output.listen` 必须是 `lan`（默认就是），否则只有电脑本机能访问。
> Windows 防火墙首次会弹窗，允许"专用网络"。

## 离线时的行为

| 操作 | 离线时 | 回传后电脑端发生什么 |
| --- | --- | --- |
| 👍 / 😐 / 👎 / 🚫 | 立刻写入本地队列，列表里立刻标成"已打分·待回传" | 写 `novels.label/label_source`（严重度只升不降，与网页端同一套规则） |
| 点标题去读 | 记录一次点击（带点击时刻） | 写 `impressions.clicked_at`，老化窗口从这一刻算起 |
| 🔖 稍后再看 | 排队 | 调 pixiv 网页接口加 marker（需要 `web.phpsessid`） |
| 🏷 屏蔽标签 | 本机立刻隐藏该标签的作品 | 写 `data/blocked_tags.yaml`，下次报告不再出现 |
| 撤销 | 从队列里撤掉那条 | 已回传的不能撤（服务端的 6 秒撤销窗口已过） |

回传是**幂等**的：同一条操作重发多少次，效果都只发生一次（服务端
`sync_ops` 表按 op_id 去重）。所以网络抖动、App 被系统杀掉、重复点「立即回传」
都不会把数据写乱。

队列为空时不会有任何后台请求；有待回传且离线时，App 在前台每 60 秒静默重试一次，
后台由 WorkManager 每 6 小时探一次（失败按指数退避重试）。

## 来源视图

混排 200 部里"同好收藏今天给了哪几部"靠肉眼找徽标基本找不到，所以筛选栏多了一排
来源 chip（`订阅标签 50`、`同好收藏 50`、`推荐流 50`…）。点一下切到**该通道自己的榜单**，
再点一次（或点「返回混排」）回到混排。

两条容易踩错的语义，客户端和服务端必须一致：

1. **chip 上的数字是该来源自己榜单的条数，不是混排里该来源的条数。**
   推荐流在混排 200 部里占 141 部，但它的榜单只有 50 部，chip 写 50。
   所以不能用"徽标等于该来源"来筛（会多出一倍，点进去"少了一半"）。
2. **名次和档位按本通道重算。** 混排第 180 名在同好通道里可能排第 3，
   顶着混排的「略过」徽标会很怪。服务端下发 `source_rank` / `source_tier`，
   客户端切视图时换成这两个字段。

数据分两批下发：`items` 是混排主体，`source_items` 是**没挤进混排的那批卡**
（本次 171 部，带 `source_only`）。默认只渲染 `items`，"还剩 N 部待看"也只数它；
切到某个来源时两边合起来、按 `source_rank` 排，才和网页端数字完全对齐。

只在来源视图里出现的作品同样能打分：本地"已打分"标记的回收逻辑把
`source_items` 也算进"服务器还在下发"，否则刚打的分会在下次同步时凭空消失。

## 应用内更新（免重装）

改完客户端不必再插数据线 `adb install`：

```bash
cd android
./gradlew exportApk
```

这条命令会 `assembleDebug` 后把产物拷到**仓库的** `data/app/`，并写一份
`latest.json`（版本号、大小、sha256、构建时间），同时把 `version.properties`
里的版本号 +1，下次导出天然是新版本。接着在手机 App 里：

**设置 → 版本更新 → 检查更新** → 看到「发现新版本 1.2（9.6 MB）」→ **下载并安装**
→ 系统安装器弹确认 → 覆盖安装完成，本地快照、队列、打分记录都还在。

服务端两个新接口（都要密码，和快照同一套 `X-PNR-Password`）：

| 接口 | 作用 |
| --- | --- |
| `GET /api/app/version` | 回 `version_code` / `version_name` / `size` / `sha256` / `built_at` |
| `GET /api/app/download` | 下发 APK 本体（`application/vnd.android.package-archive`，256 KB 分块流式写） |

几个刻意的选择：

- **导出的是 debug 包，不是 release。** release 没配签名（装不上），而且必须和手机上
  已装的那一份同签名，否则系统会拒绝覆盖安装（报"应用未安装"）。debug 包用的是
  `~/.android/debug.keystore`，前后一致。
- **版本高低看 `versionCode`**，不看 `versionName` 字符串——和系统的覆盖安装规则一致。
- **下载后校验 sha256 再交给安装器。** 局域网传十几 MB，传坏了直接装只会得到
  「解析包出错」，不如提前拦下并提示重试。
- **APK 走 FileProvider**（`res/xml/file_paths.xml` 只开放 `cache/apk/`），
  安装器拿不到应用私有目录，必须给一个临时可读的 `content://` URI。
- `latest.json` 里的 `file` 只取 basename，写 `../` 也逃不出 `data/app/`。

首次点「下载并安装」会被推到系统设置页，要求允许「安装未知应用」——这是 Android 8+
的硬性要求，App 无法代劳；允许后回来再点一次即可。

> `data/` 与 `*.apk` 都在 `.gitignore` 里，导出的安装包不会进仓库。
> `android/version.properties` 要提交：它是版本号的唯一来源。

## 代码结构

```
app/src/main/java/com/shangyang/pnr/
├── MainActivity.kt          单 Activity，套 Compose
├── data/
│   ├── Models.kt            ReportItem / Snapshot / PendingOp / Settings（org.json 解析）
│   ├── Store.kt             本地存储：快照、队列、已打分标记、屏蔽标签、设置
│   └── Repo.kt              全部业务逻辑：离线先写本地，联网时推队列 + 拉快照
├── net/SyncClient.kt        HttpURLConnection 调的同步接口 + APK 下载
├── ui/
│   ├── App.kt               列表页、状态带、筛选（表头随列表滚动）、回顶按钮
│   ├── ItemCard.kt          作品卡 + 打分条 + 标签屏蔽弹窗
│   ├── SettingsScreen.kt    地址/密码/自动同步/版本更新
│   └── Theme.kt             与网页报告同一套配色
└── work/SyncWorker.kt       WorkManager 定期回传
```

版本号在 `android/version.properties`（`exportApk` 会自增），APK 的 FileProvider
范围在 `app/src/main/res/xml/file_paths.xml`。

刻意**没有**引入的依赖：Room（数据只有"一份快照 + 一条队列"，JSON 文件更快更简单）、
OkHttp（三个接口，`HttpURLConnection` 够用）、navigation-compose（就两个页面）。
少一层依赖，少一处构建会失败的地方。

## 常见问题

**一直显示"离线"**
先确认电脑端 `http://<IP>:8765/health` 在手机浏览器里能打开。打不开＝网络/防火墙问题，
不是 App 的问题。打得开但 App 说密码错＝`config.yaml` 里 `output.password` 与填的不一致。

**手机上打的分，电脑端看不到**
看底部"N 条待回传"。数字不为 0 就是还没推上去（电脑没开机 / 不在同一 Wi-Fi）。
队列存在本地，不会丢；也可以点「立即回传」手动重试。

**换了手机 / 重装 App**
本地队列会随卸载消失。先把待回传清空再换设备（或接受丢失）。

**想重新拉一份报告**
电脑上重新跑 `python recommend.py`，然后 App 里点右上角 ⟳。
`revision` 变了就是新的一批作品。

**昨天还能连，今天说"找不到电脑"**
多半是路由器给电脑换了 DHCP 地址。`ipconfig` 看一眼当前 IPv4，把新地址加到设置里
（地址栏支持填多个，空格或换行分隔，App 会挨个探测，旧地址留着不碍事）。
