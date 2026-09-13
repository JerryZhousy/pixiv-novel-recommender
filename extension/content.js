/**
 * Pixiv 小说口味采集器（内容脚本）
 *
 * 作用：在 pixiv 页面上监听所有"小说链接"（/novel/show.php?id=...）进入视口的时刻，
 * 即"你看到过它"（包括推荐位里看到标题但没点开的作品），批量上报给本地反馈服务器。
 *
 * 开关：默认关闭。工具栏图标弹出窗里的开关控制上报（chrome.storage.local.enabled），
 * 切换即时生效，无需刷新页面。
 *
 * 语义约定：
 *  - 上报 ≠ 负样本。服务器只记 impressions；"看到后一直没点开"的作品会在
 *    collect_data.py 的老化转换中变为弱负样本（title_skipped，低权重）。
 *  - 你之后点开、收藏或打分的作品会被更强的信号覆盖，不会被这个弱信号冤枉。
 */

// 与 config.yaml 的 output.serve_port 一致；TOKEN 与 data/remote_token 内容一致
//（服务器鉴权用，改动后需在 chrome://extensions 重新加载插件）
const ENDPOINT = "http://127.0.0.1:8765/api/impression";
const TOKEN = "";
const SEND_INTERVAL_MS = 30_000;

const NOVEL_LINK_RE = /\/novel\/show\.php\?id=(\d+)/;
let enabled = false;
let observer = null;
let timer = null;
const seen = new Set();
const pending = new Set();

function collectNovelLinks(root) {
  if (!enabled) return;
  const links = (root || document).querySelectorAll('a[href*="/novel/show.php?id="]');
  for (const a of links) {
    const m = (a.getAttribute("href") || "").match(NOVEL_LINK_RE);
    if (!m) continue;
    const id = m[1];
    if (!seen.has(id)) {
      seen.add(id);
      pending.add(id);
    }
  }
}

let warnedToken = false;

function send() {
  if (!enabled || pending.size === 0) return;
  if (!TOKEN) {
    if (!warnedToken) {
      warnedToken = true;
      console.warn("[小说口味采集器] 未配置 TOKEN：请在 content.js 顶部的 TOKEN 填入 " +
        "data/remote_token 的内容，并在 chrome://extensions 重新加载插件。上报已暂停。");
    }
    return; // 不发送也不清空，配置好 TOKEN 后自动继续
  }
  const ids = Array.from(pending);
  pending.clear();
  fetch(ENDPOINT, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ ids, token: TOKEN }),
  }).then((r) => {
    if (r.status === 403 && !warnedToken) {
      warnedToken = true;
      console.warn("[小说口味采集器] 上报被拒绝（403）：TOKEN 与 data/remote_token 不一致，" +
        "请更新 content.js 的 TOKEN 并重新加载插件。");
    }
  }).catch(() => {
    // 本地服务器没开：放回去，下个周期重试
    ids.forEach((id) => pending.add(id));
  });
}

function start() {
  if (observer) return; // 已在运行
  collectNovelLinks(document);
  observer = new MutationObserver((mutations) => {
    for (const mu of mutations) {
      for (const node of mu.addedNodes) {
        if (node.nodeType !== Node.ELEMENT_NODE) continue;
        if (node.matches && node.matches('a[href*="/novel/show.php?id="]')) {
          collectNovelLinks(node.parentElement || document);
        } else if (node.querySelectorAll) {
          collectNovelLinks(node);
        }
      }
    }
  });
  observer.observe(document.body, { childList: true, subtree: true });
  timer = setInterval(send, SEND_INTERVAL_MS);
  window.addEventListener("pagehide", send);
}

function stop() {
  if (observer) { observer.disconnect(); observer = null; }
  if (timer) { clearInterval(timer); timer = null; }
  pending.clear();
}

// 默认关闭：存储里没有 enabled 时视为 false
chrome.storage.local.get({ enabled: false }, (d) => {
  enabled = !!d.enabled;
  if (enabled) start();
});
chrome.storage.onChanged.addListener((changes) => {
  if (!changes.enabled) return;
  enabled = !!changes.enabled.newValue;
  if (enabled) start(); else stop();
});
