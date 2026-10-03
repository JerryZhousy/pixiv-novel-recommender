const toggle = document.getElementById("toggle");
const state = document.getElementById("state");
const password = document.getElementById("password");

function render(enabled) {
  toggle.checked = enabled;
  state.textContent = enabled ? "开启" : "关闭";
  state.className = "state " + (enabled ? "on" : "off");
}

// 默认关闭：存储里没有 enabled 时视为 false
chrome.storage.local.get({ enabled: false, password: "" }, (d) => {
  render(!!d.enabled);
  password.value = d.password;
});

toggle.addEventListener("change", () => {
  chrome.storage.local.set({ enabled: toggle.checked });
  render(toggle.checked);
});

// 登录密码存本机插件存储（chrome.storage.local），改完即时生效；
// background.js 上报时读取，不再硬编码进源码
password.addEventListener("change", () => {
  chrome.storage.local.set({ password: password.value.trim() });
});
