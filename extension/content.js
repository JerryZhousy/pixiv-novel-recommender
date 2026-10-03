/**
 * Pixiv 小说口味采集器（内容脚本）
 *
 * 作用：在 pixiv 页面上判定"小说链接"（/novel/show.php?id=...）**真正进入视口**的时刻，
 * 即"你看到过它"（包括推荐位里看到标题但没点开的作品），批量上报给本地反馈服务器。
 *
 * 两个观察者分工：
 *  - IntersectionObserver：唯一判据。链接有任何部分进入视口才算"看到过"——
 *    只是被渲染进 DOM、没滚动到的作品不算，避免把"没看到"误记成"看到后跳过"；
 *  - MutationObserver：pixiv 是 SPA，后续插入 DOM 的新链接交给它发现并纳入
 *    视口监听；节点被移除时同步解除监听，防止长会话内存累积。
 *
 * 同一部作品只记一次曝光（首次进入视口），重复滚过不重复上报。
 *
 * 开关：默认关闭。工具栏图标弹出窗里的开关控制上报（chrome.storage.local.enabled），
 * 切换即时生效，无需刷新页面。
 *
 * 语义约定：
 *  - 上报 ≠ 负样本。服务器只记 impressions；"看到后一直没点开"的作品会在
 *    collect_data.py 的老化转换中变为弱负样本（title_skipped，低权重）。
 *  - 你之后点开、收藏或打分的作品会被更强的信号覆盖，不会被这个弱信号冤枉。
 */

// 上报统一由 background.js（service worker）代理：内容脚本直连本地服务器的
// fetch 受页面 CORS 与私有网络访问（PNA）限制，见 background.js 顶部说明。
// 登录密码在插件弹窗里填写（存 chrome.storage.local），不再写进源码。
const SEND_INTERVAL_MS = 30_000;

const NOVEL_LINK_RE = /\/novel\/show\.php\?id=(\d+)/;
let enabled = false;
let io = null;          // IntersectionObserver：判定"进入视口"
let domObserver = null; // MutationObserver：发现后续插入的新链接
let timer = null;
const seen = new Set();   // 已记过曝光的作品 id（一次曝光只记一次）
const pending = new Set();

function forEachLink(root, fn) {
  if (root instanceof Element && root.matches('a[href*="/novel/show.php?id="]')) fn(root);
  if (root.querySelectorAll) {
    root.querySelectorAll('a[href*="/novel/show.php?id="]').forEach(fn);
  }
}

function watchLink(a) {
  if (!io) return;
  const m = (a.getAttribute("href") || "").match(NOVEL_LINK_RE);
  if (!m || seen.has(m[1])) return;
  io.observe(a); // 是否"看到过"由 IntersectionObserver 判定，这里只登记候选
}

function onIntersect(entries) {
  for (const e of entries) {
    if (!e.isIntersecting) continue;
    io.unobserve(e.target); // 只记首次进入视口
    const m = (e.target.getAttribute("href") || "").match(NOVEL_LINK_RE);
    if (!m || seen.has(m[1])) continue;
    seen.add(m[1]);
    pending.add(m[1]);
  }
}

// 供插件页手动排查用：扫描当前 DOM 里所有小说链接并纳入视口监听
function scanLinks(root) {
  forEachLink(root || document, watchLink);
}

let warnedNoPassword = false;
let warnedRejected = false;

function send() {
  if (!enabled || pending.size === 0) return;
  const ids = Array.from(pending);
  pending.clear();
  chrome.runtime.sendMessage({ type: "impressions", ids })
    .then((resp) => {
      resp = resp || {};
      if (resp.ok) return;
      if (resp.reason === "no_password") {
        // 未配置密码：记录扣住不发（等同旧行为），填好密码后随下个周期自动上报
        if (!warnedNoPassword) {
          warnedNoPassword = true;
          console.warn("[小说口味采集器] 未配置登录密码：请点插件图标，在弹窗里填入" +
            "服务器登录密码（config.yaml 的 output.password，或 data/password 的内容）。" +
            "已记录的曝光会保留，配置后自动上报。");
        }
        ids.forEach((id) => pending.add(id));
        return;
      }
      if (resp.status === 403) {
        // 密码不对：重试无意义且会无限循环，丢弃这批并提示
        if (!warnedRejected) {
          warnedRejected = true;
          console.warn("[小说口味采集器] 上报被拒绝（403）：弹窗里填的密码与服务器登录" +
            "密码不一致，请在弹窗中更新密码。");
        }
        return;
      }
      // 服务器临时错误（5xx 等）或 background 不在场（扩展刚重载）：放回，下个周期重试。
      // 不能像旧版那样把失败当成功丢弃——那会在服务器出错时静默丢掉整批曝光记录
      ids.forEach((id) => pending.add(id));
    })
    .catch(() => {
      // 消息通道失败（如扩展重载后旧页面还在）：放回，下个周期重试
      ids.forEach((id) => pending.add(id));
    });
}

function start() {
  if (io) return; // 已在运行
  io = new IntersectionObserver(onIntersect);
  scanLinks(document); // 页面上已有的链接（含当前视口内的）纳入监听
  domObserver = new MutationObserver((mutations) => {
    for (const mu of mutations) {
      for (const node of mu.addedNodes) {
        if (node.nodeType === Node.ELEMENT_NODE) scanLinks(node);
      }
      for (const node of mu.removedNodes) {
        // 被移除的节点解除监听：IntersectionObserver 强引用目标，不解会累积
        if (node.nodeType === Node.ELEMENT_NODE) {
          forEachLink(node, (a) => io && io.unobserve(a));
        }
      }
    }
  });
  domObserver.observe(document.body, { childList: true, subtree: true });
  timer = setInterval(send, SEND_INTERVAL_MS);
  window.addEventListener("pagehide", send);
}

function stop() {
  if (io) { io.disconnect(); io = null; }
  if (domObserver) { domObserver.disconnect(); domObserver = null; }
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
