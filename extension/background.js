/** 开关状态变化时同步工具栏角标（ON / OFF）。 */
function updateBadge(enabled) {
  chrome.action.setBadgeText({ text: enabled ? "ON" : "" });
  chrome.action.setBadgeBackgroundColor({ color: "#1a8837" });
}

chrome.runtime.onInstalled.addListener(() => {
  chrome.storage.local.get({ enabled: false }, (d) => updateBadge(d.enabled));
});
chrome.storage.onChanged.addListener((changes) => {
  if (changes.enabled) updateBadge(!!changes.enabled.newValue);
});
