const toggle = document.getElementById("toggle");
const state = document.getElementById("state");
const password = document.getElementById("password");
const testBtn = document.getElementById("test");
const result = document.getElementById("result");

// 与 background.js 的 ENDPOINT 保持一致（config.yaml 的 output.serve_port）
const ENDPOINT = "http://127.0.0.1:8765/api/impression";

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

/* 测试连接：以前只能等上报静默失败，才知道"密码不对"或"服务器没开"。
   用空 ids 调一次 /api/impression —— 服务端会校验密码但不会写任何数据，
   正好能区分三种失败：没填密码 / 密码不对（403）/ 连不上（网络错误）。 */
function setResult(text, kind) {
  result.textContent = text;
  result.className = "result " + (kind || "");
}

testBtn.addEventListener("click", async () => {
  const pw = password.value.trim();
  if (!pw) {
    setResult("请先填写登录密码", "bad");
    return;
  }
  testBtn.disabled = true;
  setResult("正在连接…", "wait");
  try {
    const r = await fetch(ENDPOINT, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ ids: [], password: pw }),
    });
    if (r.status === 403) {
      setResult("密码不对——用启动横幅打印的那个密码", "bad");
    } else if (r.ok) {
      setResult("已连通 ✓ 服务器在运行，密码正确", "ok");
    } else {
      setResult("服务器返回 HTTP " + r.status, "bad");
    }
  } catch (e) {
    setResult("连不上 127.0.0.1:8765——先运行 python server.py", "bad");
  } finally {
    testBtn.disabled = false;
  }
});
