# Pixiv 小说口味采集器（浏览器插件）

把你在 pixiv.net 页面上**看到过**的小说（包括推荐位里看到标题但没点开的）上报给本地
口味模型，让模型学到「标题级的不感兴趣」——这是最弱但量最大的负向信号。

## 工作方式

- **默认关闭**：安装后不会采集任何东西。点工具栏图标，打开「上报"看到过"的作品」
  开关才会工作；关闭即时生效（角标 ON 表示开启中）
- 内容脚本运行在 `www.pixiv.net` 页面上，用 IntersectionObserver 监听指向
  `/novel/show.php?id=...` 的链接**真正进入视口**的时刻（= 你看到过它）；
  只是被渲染进 DOM、没滚动到的不算。每部作品只记一次曝光，每 30 秒批量上报到
  `http://127.0.0.1:8765/api/impression`
- 上报只是"曝光记录"，**不直接是负样本**：`collect_data.py` 会把"曝光超过
  `title_skip_aging_days`（默认 3 天）却始终没有点开、收藏、打分记录"的作品转为
  弱负样本（训练权重 `title_skipped`，默认 0.3）
- 你之后点开（进入阅读历史）、收藏或打分的作品会被更强的信号覆盖

## 安装（Chrome / Edge）

1. 确保 `python server.py` 或 `python recommend.py` 正在运行（插件需要本地服务器接收）
2. 打开 `chrome://extensions` → 右上角开启「开发者模式」
3. 「加载已解压的扩展程序」→ 选择本目录（`extension/`）
4. 点工具栏图标，把开关打开（默认是关闭的）

## 配置

- **登录密码**：点工具栏图标，在弹窗里填入打分页面的登录密码——即
  `config.yaml` 的 `output.password`（留空时见服务器启动横幅打印的密码，或
  `data/password` 文件的内容；固定不变，填一次即可）。密码保存在本机插件的
  `chrome.storage.local` 里，不写进源码，改动即时生效，无需重载插件
- **端口**：与 `config.yaml` 的 `output.serve_port` 保持一致（默认 8765）；改了端口需
  同步修改 `background.js` 顶部的 `ENDPOINT` 并重新加载插件

## 上报链路

内容脚本只负责判定"看到了哪些作品"，实际的网络上报由 `background.js`
（MV3 service worker）代理：内容脚本的 fetch 受页面 CORS 与私有网络访问
（PNA）限制，`https` 页面直连 `http://127.0.0.1` 可能被 Chrome 拦截；
service worker 拥有 `host_permissions`，可稳定直连本地服务器。

## 注意

- pixiv 页面结构可能调整导致链接捕获失效——捕获基于 URL 特征而非样式类名，相对稳健；
  如失效可在插件页手动 `scanLinks()` 排查（输出为空说明页面上没有匹配链接）
