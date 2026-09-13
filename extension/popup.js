const toggle = document.getElementById("toggle");
const state = document.getElementById("state");

function render(enabled) {
  toggle.checked = enabled;
  state.textContent = enabled ? "开启" : "关闭";
  state.className = "state " + (enabled ? "on" : "off");
}

// 默认关闭：存储里没有 enabled 时视为 false
chrome.storage.local.get({ enabled: false }, (d) => render(!!d.enabled));

toggle.addEventListener("change", () => {
  chrome.storage.local.set({ enabled: toggle.checked });
  render(toggle.checked);
});
