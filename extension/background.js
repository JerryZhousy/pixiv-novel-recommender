/** 工具栏角标 + 本地服务器曝光上报代理。
 *
 * 上报必须由 service worker 发出而不是内容脚本：content script 的 fetch 跟随
 * 页面自身的网络策略，https://www.pixiv.net → http://127.0.0.1 的请求会受
 * 跨域检查与私有网络访问（PNA）限制，随时可能被 Chrome 拦截；MV3 service
 * worker 拥有 manifest.json 里声明的 host_permissions，可直连本地服务器。
 * 登录密码由弹窗（popup）写入 chrome.storage.local，不进源码。
 */

const ENDPOINT = "http://127.0.0.1:8765/api/impression"; // 与 config.yaml 的 output.serve_port 一致

/** 开关状态变化时同步工具栏角标（ON / OFF）。 */
function updateBadge(enabled) {
  chrome.action.setBadgeText({ text: enabled ? "ON" : "" });
  chrome.action.setBadgeBackgroundColor({ color: "#1a8837" });
}

// 内容脚本 → 上报代理。响应 {ok, status?, reason?}：
//   ok=true                              服务器已接收
//   reason="no_password"                 弹窗里还没填密码
//   status=403                           密码不对（服务器拒绝）
//   reason="network" / 其余非 2xx status  临时失败，调用方可稍后重试
chrome.runtime.onMessage.addListener((msg, sender, sendResponse) => {
  if (!msg || msg.type !== "impressions" || !Array.isArray(msg.ids)) return;
  chrome.storage.local.get({ password: "" }, ({ password }) => {
    if (!password) {
      sendResponse({ ok: false, reason: "no_password" });
      return;
    }
    fetch(ENDPOINT, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ ids: msg.ids, password }),
    })
      .then((r) => sendResponse({ ok: r.ok, status: r.status }))
      .catch(() => sendResponse({ ok: false, reason: "network" }));
  });
  return true; // sendResponse 异步返回：保持消息通道开启
});

chrome.runtime.onInstalled.addListener(() => {
  chrome.storage.local.get({ enabled: false }, (d) => updateBadge(d.enabled));
});
chrome.storage.onChanged.addListener((changes) => {
  if (changes.enabled) updateBadge(!!changes.enabled.newValue);
});
