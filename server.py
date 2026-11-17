"""本地反馈服务器：把报告变成可交互的打分页面，并接收浏览器插件的曝光上报。

  GET  /                  → 返回 data/report.html（电脑版打分页面；未登录先给登录页）
  GET  /m                 → 返回 data/report.mobile.html（手机版布局；同一份报告
                            数据的触屏重排，启动横幅的二维码指向这里）
  GET  /login?next=...    → 登录页（密码表单）
  POST /api/login         → 校验密码，成功后下发会话 Cookie 并跳回 next
  POST /api/feedback      → {"novel_id": 123, "verdict": "..."}
                            verdict: like|mid|dislike|not_interested
                            👍 正样本 / 😐 弱正样本 / 👎 强负样本 / 🚫 弱负样本
                            返回 {"undo": "<token>"}，6 秒内可 POST /api/undo 撤销
  POST /api/feedback_batch→ {"ids": [123...], "verdict": "..."} 批量打分
  POST /api/undo          → {"token": "..."} 撤销一次打分（把 label/label_source 还原）
  POST /api/impression    → {"ids": [123...], "password": "..."} 浏览器插件上报"看到过"的作品
  POST /api/read_later    → {"novel_id": 123} 🔖 稍后再看：加入 pixiv 标记(marker)
  POST /api/tag_block     → {"add": ["标签"], "remove": ["标签"]} 增删标签屏蔽名单
                            （写 data/blocked_tags.yaml，与 config 的 blocked_tags 合并生效）
  POST /api/sleep         → {"delay": 2} 让**跑服务器的这台电脑**进入睡眠（报告页
                            「🌙 睡眠」按钮用：躺床上打完分顺手关电脑）；delay 0–60 秒
  GET  /api/sync/ping     → 存活/版本检查（**无需登录**，只回版本与快照时间，
                            供安卓客户端在局域网里探测"电脑上线了没有"）
  GET  /api/sync/snapshot → 离线客户端的报告快照（data/report.json），已过滤掉
                            已经标注过的作品；鉴权同接口（Cookie / X-PNR-Password 头）
  POST /api/sync/push     → {"ops": [{id, kind, ts, ...}]} 安卓客户端断网期间排队的
                            打分/点击/🔖/屏蔽标签，联网后整批回传；op_id 幂等
  GET  /health            → 存活检查（无需登录）

访问控制：页面和接口都要登录。密码取自 config.yaml 的 output.password；留空则首次
启动自动生成一次并存入 data/password（固定不变）。浏览器登录后靠会话 Cookie 鉴权，
所以网址是固定的 http://<电脑IP>:<端口>/（不再把随机 token 拼进地址）；插件这类走不了
登录流程的客户端，直接在请求体里带 "password"。

output.listen 配置为 "lan" 时监听 0.0.0.0，手机/局域网设备可打开
http://<电脑IP>:<端口>/m 远程打分（启动输出附终端扫码二维码，可选依赖 qrcode）；
"localhost" 则仅本机可访问。
访问地址与登录密码只在启动横幅里打印一次。

页面注入：报告 HTML 是**静态文件**，刷新时浏览器只是重读那份文件。所以每次 GET 都会
往页面里注入三样东西——window.BLOCKED_TAGS（当前屏蔽名单）、window.MARKS
（{novel_id: verdict}，库里用户点过四档的作品）、window.LATER（已加入 pixiv 标记的
作品 id）。不注入的话刷新一次所有"已标记"都会丢：打分卡片会复活成未标记（同一部作品
被重复打分，严重度只升不降，等于往训练集里塞脏样本），🔖 也会变回未按下（而 pixiv
上其实早就标好了）。

用法：python server.py 常驻；或由 recommend.py 在生成报告后自动启动。
"""
import collections
import html
import io
import json
import os
import secrets
import sys
import threading
import time
from http.cookies import CookieError, SimpleCookie
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse, parse_qs

from core import blocklist, db, pixiv_client, report_json, settings, sleep, sync, web_client


# 「稍后再看」走网页版 rpc_marker.php（官方唯一存活的小说标记写接口；
# App API 的 marker 路由已废弃，恒回 Invalid request）。需要网页版登录 Cookie。
_marker_lock = threading.Lock()
_marker_uid = None


def _get_marker_uid():
    """refresh_token 可用时取其 user_id，作为网页 userId 取不到时的兜底。

    marker_add 以网页登录态的 userId 为准（必须与 PHPSESSID 同账号，否则 pixiv
    回 400「不正确的请求。」），所以 refresh_token 缺失/失效不该阻塞「稍后再看」——
    这里失败只返回 None，由页面 userId 接管。
    """
    global _marker_uid
    with _marker_lock:
        if _marker_uid is None:
            try:
                res = pixiv_client.PixivClient(settings.load_config()).login()
                _marker_uid = int(res.user.id)
            except (Exception, SystemExit):
                _marker_uid = 0    # 记下"已尝试过"，避免每次点击都重登
        return _marker_uid or None


def _marker_novel(novel_id):
    """给小说加 marker。SystemExit（缺配置的友好提示）原样抛给调用方展示。"""
    cfg = settings.load_config()
    phpsessid = (cfg.get("web") or {}).get("phpsessid", "").strip()
    if not phpsessid:
        raise SystemExit(
            "稍后再看需要在 config.yaml 的 web.phpsessid 填入网页版 Cookie"
            "（浏览器登录 pixiv 后 F12 → Application → Cookies 复制，"
            "见 README「反馈闭环」章节），填好后重启服务器")
    uid = _get_marker_uid()
    res = web_client.marker_add(phpsessid, novel_id, user_id=uid,
                                proxy=(cfg.get("proxy") or "").strip())
    if res is None:
        raise RuntimeError("pixiv 标记失败（phpsessid 可能失效，详见服务器日志）")
    return res


# 请求体上限：接口的合法负载（批量打分/曝光的 id 列表）远小于此；
# 不设上限时，局域网内任意设备发一个超大 Content-Length 就能把进程内存吃满
MAX_BODY = 1_048_576

# APK 分块下发的块大小（256 KB）：APK 十几 MB，整块读进内存没必要
_APK_CHUNK = 262_144


def _app_meta(app_dir=None):
    """读 data/app/latest.json（`./gradlew exportApk` 写出），返回 (meta, apk_path)。

    找不到 / 读不动 / 文件丢了都返回 (None, None)，由调用方回 404。
    `file` 只取 basename：latest.json 是本地产物，但不该有任何机会
    把 `../../data/pixiv.db` 之类的路径当 APK 下发出去。
    """
    app_dir = Path(app_dir or (settings.DATA_DIR / "app"))
    try:
        meta = json.loads((app_dir / "latest.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None, None
    name = os.path.basename(str(meta.get("file") or ""))
    if not name:
        return None, None
    apk = app_dir / name
    return (meta, apk) if apk.is_file() else (None, None)


# 撤销栈：打分前先快照 label/label_source，撤销时原样写回。
# 只存内存（单用户、6 秒窗口），重启即失效——撤销是"手滑兜底"，不是编辑历史。
_UNDO_MAX = 100
_undo_lock = threading.Lock()
_undo_stack = collections.OrderedDict()      # token -> [(novel_id, label, source)]
_UNDO_TTL_SECONDS = 300                      # 远超前端 6 秒窗口，只为防内存堆积


def _push_undo(snapshots):
    """登记一次可撤销的打分，返回 token。超量/过期条目顺手清掉。"""
    token = secrets.token_urlsafe(9)
    now = time.time()
    with _undo_lock:
        _undo_stack[token] = (now, snapshots)
        while len(_undo_stack) > _UNDO_MAX:
            _undo_stack.popitem(last=False)
        for t, (ts, _) in list(_undo_stack.items()):
            if now - ts > _UNDO_TTL_SECONDS:
                _undo_stack.pop(t, None)
    return token


def _pop_undo(token):
    """取出并删除 token 对应的快照；无效/过期返回 None。"""
    if not token:
        return None
    with _undo_lock:
        item = _undo_stack.pop(token, None)
    if item is None:
        return None
    ts, snapshots = item
    if time.time() - ts > _UNDO_TTL_SECONDS:
        return None
    return snapshots


# 睡眠请求：SetSuspendState 会阻塞到机器被唤醒，所以只能扔进后台线程；
# 前端给的 delay 用来让这条 HTTP 响应先写回浏览器（不然手机只会看到"网络错误"）。
_SLEEP_MAX_DELAY = 60.0


def _sleep_after(delay):
    """延迟 delay 秒后让本机睡眠（后台线程里跑）。"""
    if delay > 0:
        time.sleep(delay)
    ok, detail = sleep.sleep_now()
    if ok:
        print("[反馈服务器] 电脑已进入睡眠（唤醒后按任意键/电源键继续）")
    else:
        print(f"[反馈服务器] 睡眠失败：{detail}")


def _load_password():
    """返回登录密码：优先 config.yaml 的 output.password；留空则读取/生成 data/password。

    自动生成的密码只写一次、此后固定不变，保证"网址 + 密码"都是稳定的。
    """
    cfg = settings.load_config()
    pw = str((cfg.get("output") or {}).get("password") or "").strip()
    if pw:
        return pw
    p = settings.DATA_DIR / "password"
    if p.exists():
        t = p.read_text(encoding="utf-8").strip()
        if t:
            return t
    t = secrets.token_urlsafe(6)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(t, encoding="utf-8")
    return t


# 登录会话：登录成功后下发随机会话 id（只存内存，重启服务器即失效，需重新登录）
_sessions = set()
_sessions_lock = threading.Lock()


def _new_session():
    sid = secrets.token_urlsafe(24)
    with _sessions_lock:
        _sessions.add(sid)
    return sid


def _session_ok(sid):
    if not sid:
        return False
    with _sessions_lock:
        return sid in _sessions


def _safe_next(nxt):
    """只接受站内绝对路径，防把登录后跳转开放成任意站点。"""
    nxt = (nxt or "/").strip()
    return nxt if nxt.startswith("/") and not nxt.startswith("//") else "/"


_LOGIN_HTML = """<!doctype html>
<html lang="zh">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Pixiv 小说推荐 · 登录</title>
<style>
  body{font-family:"Segoe UI",system-ui,"Microsoft YaHei",sans-serif;margin:0;
       background:#f0f2f5;color:#222;display:flex;min-height:100vh;
       align-items:center;justify-content:center}
  form{background:#fff;border-radius:12px;padding:26px 22px;width:min(340px,86vw);
       box-shadow:0 2px 12px rgba(0,0,0,.1)}
  h1{font-size:18px;margin:0 0 16px}
  input[type=password]{width:100%;box-sizing:border-box;font-size:16px;padding:11px 12px;
       border:1px solid #d8dde5;border-radius:8px;margin-bottom:12px}
  button{width:100%;font-size:16px;padding:11px;border:0;border-radius:8px;
       background:#1a73e8;color:#fff;cursor:pointer}
  button:active{background:#1667cf}
  .err{color:#c0392b;font-size:13px;margin:0 0 10px}
  .hint{color:#888;font-size:12px;margin:12px 0 0;line-height:1.6}
</style>
</head>
<body>
<form method="post" action="/api/login">
  <h1>📚 Pixiv 小说推荐 · 登录</h1>
  __ERROR__
  <input type="password" name="password" placeholder="登录密码" autofocus
         autocomplete="current-password">
  <input type="hidden" name="next" value="__NEXT__">
  <button type="submit">登录</button>
  <p class="hint">密码见启动横幅，或 config.yaml 的 output.password。</p>
</form>
</body>
</html>
"""


def _login_page(next_path="/", error=""):
    err = f'<p class="err">{html.escape(error)}</p>' if error else ""
    return (_LOGIN_HTML.replace("__ERROR__", err)
                       .replace("__NEXT__", html.escape(_safe_next(next_path), quote=True)))


def lan_ip():
    """尽力获取局域网 IP（无网络/失败时回退主机名或 127.0.0.1）。"""
    import socket
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("8.8.8.8", 80))
        return s.getsockname()[0]
    except OSError:
        try:
            return socket.gethostbyname(socket.gethostname())
        except OSError:
            return "127.0.0.1"
    finally:
        s.close()


def access_urls(port=None, mobile=False):
    """打印/打开用的访问地址列表（不含 token，登录靠密码）；listen=lan 时第 2 个是局域网地址。

    mobile=True 生成手机版页面（/m）的地址，启动横幅的二维码指向它。
    """
    cfg = settings.load_config()
    port = int(cfg["output"].get("serve_port", 8765)) if port is None else int(port)
    prefix = "/m" if mobile else "/"
    urls = [f"http://127.0.0.1:{port}{prefix}"]
    if (cfg["output"].get("listen") or "localhost").lower() == "lan":
        urls.append(f"http://{lan_ip()}:{port}{prefix}")
    return urls


def qr_text(url):
    """地址的终端二维码（半块字符）；未安装可选依赖 qrcode 时返回 None。"""
    try:
        import qrcode
    except ImportError:
        return None
    qr = qrcode.QRCode(border=2)
    qr.add_data(url)
    qr.make()
    buf = io.StringIO()
    # invert=True：浅色模块用前景色渲染——深色背景的终端（默认主题）里才是黑模块配白底
    qr.print_ascii(out=buf, invert=True)
    return buf.getvalue().replace("\xa0", " ")


def _explicit_marks(db_path):
    """库里"用户点过按钮"的作品 → {novel_id: verdict}，注入报告页恢复折叠状态。

    报告 HTML 是静态文件：刷新时浏览器只是重读那份文件，已标记的卡片以前只靠 DOM
    记住，F5 之后全部复活成"未标记"，再点一次就是重复打分（严重度只升不降）。
    库被占用（train.py 正在写）或还没建表时返回空字典——恢复状态是锦上添花，
    不能因为一次锁冲突让页面打不开。
    """
    try:
        conn = db.connect(db_path)
    except Exception:
        return {}
    try:
        return db.explicit_marks(conn)
    except Exception:
        return {}
    finally:
        conn.close()


def _later_ids(db_path):
    """🔖 已加入 pixiv 标记的作品 id，注入报告页恢复按钮的按下态。

    与 _explicit_marks 同理：页面是静态文件，按钮状态只活在 DOM 里，
    刷新一次就没了——而 pixiv 上其实早就标好了。失败一律降级成空列表。
    """
    try:
        conn = db.connect(db_path)
    except Exception:
        return []
    try:
        return db.marker_ids(conn)
    except Exception:
        return []
    finally:
        conn.close()


def _labeled_ids(db_path, novel_ids):
    """这批作品里**已经有标签**的 id 集合（收藏/打分/老化转负都算）。

    快照文件是 recommend.py 那一次运行的静态产物，之后在电脑网页上打过分、
    收藏了、或者过窗转负的作品仍然留在文件里。原样发给手机，它们会再出现一遍
    ——手机端于是"重复打分"。这里按库里的当前状态过一遍，快照只当内容源，
    是否还算"待处理"以数据库为准。

    库被占用（train.py 正在写）或还没建表时返回空集：宁可多发几部，
    也不要因为一次锁冲突让客户端拿不到任何数据。
    """
    ids = [int(i) for i in novel_ids if i]
    if not ids:
        return set()
    out = set()
    try:
        conn = db.connect(db_path)
    except Exception:
        return out
    try:
        for i in range(0, len(ids), 800):        # SQLite 变量数有上限，分批查
            chunk = ids[i:i + 800]
            q = ("SELECT novel_id FROM novels WHERE label IS NOT NULL "
                 "AND novel_id IN (%s)" % ",".join("?" * len(chunk)))
            out.update(r["novel_id"] for r in conn.execute(q, chunk))
    except Exception:
        return out
    finally:
        conn.close()
    return out


class _FeedbackServer(ThreadingHTTPServer):
    """反馈服务器：把"客户端已经走了"当作正常情况，不打印 traceback。

    手机锁屏、切 Wi-Fi、翻页或关掉页面时，浏览器是直接发 RST 断开而不是优雅关闭；
    服务器线程此时正阻塞在 keep-alive 的 readline 上，就会抛 ConnectionResetError
    （Windows 10054）。http.server 的 handle_one_request 只吞 TimeoutError，异常会一路
    冒到 socketserver.handle_error，打印整段 traceback，看着像服务器崩了，其实只是一次
    正常断连——尤其手机端反复开合页面时刷屏。
    """

    # 都表示"对端已经不在了"：响应写不出去、重试也没有意义，静默收尾即可
    _CLIENT_GONE = (ConnectionResetError, ConnectionAbortedError,
                    BrokenPipeError, TimeoutError)

    def handle_error(self, request, client_address):
        if isinstance(sys.exc_info()[1], self._CLIENT_GONE):
            return
        # 其余异常照旧打印 traceback：真实 bug 不能被一起吞掉
        super().handle_error(request, client_address)


def make_server(port=None, db_path=None, report_path=None, app_dir=None):
    cfg = settings.load_config()
    ocfg = cfg["output"]
    # 注意 port=0 是"让系统分配随机空闲端口"（冒烟测试用），不能被 `or` 当成未提供
    port = int(ocfg.get("serve_port", 8765)) if port is None else int(port)
    listen = (ocfg.get("listen") or "localhost").lower()
    host = "0.0.0.0" if listen == "lan" else "127.0.0.1"
    password = _load_password()
    report_path = Path(report_path) if report_path else (settings.DATA_DIR / "report.html")
    mobile_path = settings.mobile_report_path(report_path)
    # 安卓离线客户端的数据源：与 report.html 同目录的 report.json（recommend.py 写出）
    snapshot_path = report_json.path_for(report_path)
    # 应用内更新：`./gradlew exportApk` 把 APK 和 latest.json 一起写到 data/app/
    # （app_dir 可覆盖：冒烟测试用它指向临时目录，免得读到真实的构建产物）
    app_dir = Path(app_dir) if app_dir else (settings.DATA_DIR / "app")

    class Handler(BaseHTTPRequestHandler):
        # HTTP/1.1 + 每条响应带 Content-Length：浏览器可复用 TCP 连接，响应体长度也
        # 明确（HTTP/1.0 每次请求都要重开连接、且靠读到 EOF 判定结束）
        protocol_version = "HTTP/1.1"

        def _headers(self, code=200, ctype="application/json; charset=utf-8",
                     length=None):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            if length is not None:
                self.send_header("Content-Length", str(length))
            # 仅允许 pixiv 页面上的插件脚本跨域上报（报告页是同源请求，无需 CORS）；
            # 不用 * ，避免任意网页都能带着泄露的密码调用接口
            self.send_header("Access-Control-Allow-Origin", "https://www.pixiv.net")
            self.send_header("Vary", "Origin")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")
            self.end_headers()

        def _json(self, obj, code=200):
            body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self._headers(code, length=len(body))
            self.wfile.write(body)

        def _cookie_session(self):
            """从 Cookie 取会话 id（浏览器登录后自动带上）。"""
            c = SimpleCookie()
            try:
                c.load(self.headers.get("Cookie") or "")
            except CookieError:
                return None
            morsel = c.get("pnr_session")
            return morsel.value if morsel else None

        def _authorized(self, body=None):
            """浏览器走会话 Cookie；插件/安卓客户端在请求体或请求头里带密码。

            安卓客户端没有 Cookie 会话（每次同步都可能是冷启动），
            统一走 `X-PNR-Password` 头；插件沿用请求体带 password 的老办法。
            """
            if _session_ok(self._cookie_session()):
                return True
            supplied = str((body or {}).get("password") or "")
            if not supplied:
                supplied = (self.headers.get("X-PNR-Password") or "").strip()
            # 编码成 bytes 比较，兼容非 ASCII 密码（compare_digest 对 str 仅限 ASCII）
            return secrets.compare_digest(supplied.encode("utf-8"),
                                          password.encode("utf-8"))

        def _login_page(self, next_path="/", error="", code=200):
            body = _login_page(next_path, error).encode("utf-8")
            self._headers(code, "text/html; charset=utf-8", length=len(body))
            self.wfile.write(body)

        def _sync_ping(self):
            """探测端点：只回版本/快照时间，不回任何作品内容，故不要求登录。

            安卓客户端在局域网里挨个试候选地址时用它判断"这台电脑上线了没有"；
            要求密码才能 ping 会让"地址填错"和"密码填错"变成同一个错误。
            """
            snap = report_json.load(snapshot_path) or {}
            self._json({
                "ok": True,
                "app": "pixiv-novel-recommender",
                "schema": report_json.SCHEMA_VERSION,
                "generated_at": snap.get("generated_at"),
                "revision": snap.get("revision"),
                "items": len(snap.get("items") or []),
                "auth": True,
            })

        def _sync_snapshot(self):
            """把报告快照发给客户端，并过滤掉库里已经标注过的作品。

            过滤口径是"库里有没有标签"，不是"快照里有没有"：快照是 recommend.py
            那一刻的静态产物，之后在网页上打过分的作品还留在文件里。
            """
            snap = report_json.load(snapshot_path)
            if snap is None:
                self._json({"error": "还没有报告快照，请先在电脑上运行 python recommend.py"},
                           404)
                return
            items = snap.get("items") or []
            done = _labeled_ids(db_path, [it.get("novel_id") for it in items])
            kept = [it for it in items if it.get("novel_id") not in done]
            out = dict(snap)
            out["items"] = kept
            out["count"] = len(kept)
            out["filtered"] = len(items) - len(kept)
            self._json(out)

        def _app_version(self):
            """应用内更新：告诉客户端"电脑上有哪个版本的 APK"。

            只回元数据（版本号 / 大小 / sha256），APK 本身走 /api/app/download。
            客户端拿 versionCode 和自己的 BuildConfig.VERSION_CODE 比，大于才提示。
            """
            meta, apk = _app_meta(app_dir)
            if meta is None:
                self._json({"error": "电脑上还没有导出 APK，请先运行 ./gradlew exportApk"},
                           404)
                return
            out = dict(meta)
            out.update({
                "ok": True,
                "app": "pixiv-novel-recommender",
                "size": apk.stat().st_size,
                "download": "/api/app/download",
            })
            self._json(out)

        def _app_download(self):
            """下发 APK 本体（application/vnd.android.package-archive）。"""
            meta, apk = _app_meta(app_dir)
            if meta is None:
                self._json({"error": "电脑上还没有导出 APK，请先运行 ./gradlew exportApk"},
                           404)
                return
            size = apk.stat().st_size
            self._headers(200, "application/vnd.android.package-archive", length=size)
            try:
                with apk.open("rb") as fh:
                    while True:
                        chunk = fh.read(_APK_CHUNK)
                        if not chunk:
                            break
                        self.wfile.write(chunk)
            except OSError:
                # 客户端中途断开（切网/锁屏）：这条连接已经废了，别继续复用
                self.close_connection = True

        def _read_body(self):
            """读请求体；超过 MAX_BODY 回 413 并断开（不读不排空超大 body）。

            返回 None 表示已应答 413，调用方直接 return。断开是必须的：
            keep-alive 下未读的残余字节会被当成下一个请求解析。
            """
            try:
                length = int(self.headers.get("Content-Length") or 0)
            except ValueError:
                return b""
            if length > MAX_BODY:
                self._json({"error": f"请求体过大（上限 {MAX_BODY} 字节）"}, 413)
                self.close_connection = True
                return None
            return self.rfile.read(length) if length > 0 else b""

        def _handle_login(self):
            """POST /api/login：接受表单或 JSON，密码正确就下发会话 Cookie 并跳回 next。"""
            raw = self._read_body()
            if raw is None:
                return
            ctype = (self.headers.get("Content-Type") or "").split(";")[0].strip()
            fields = {}
            if ctype == "application/x-www-form-urlencoded":
                fields = {k: v[0] for k, v in
                          parse_qs(raw.decode("utf-8", "replace")).items()}
            else:
                try:
                    fields = json.loads(raw or b"{}")
                except ValueError:
                    fields = {}
            nxt = _safe_next(fields.get("next"))
            supplied = str(fields.get("password") or "")
            if secrets.compare_digest(supplied.encode("utf-8"),
                                      password.encode("utf-8")):
                sid = _new_session()
                self.send_response(303)
                self.send_header("Location", nxt)
                self.send_header(
                    "Set-Cookie",
                    f"pnr_session={sid}; Path=/; HttpOnly; SameSite=Lax")
                self.send_header("Content-Length", "0")
                self.end_headers()
            else:
                self._login_page(nxt, "密码错误", code=403)

        def do_OPTIONS(self):
            self._headers(204)

        def do_GET(self):
            u = urlparse(self.path)
            query = parse_qs(u.query)
            if u.path == "/health":
                self._json({"ok": True})
                return
            if u.path == "/api/sync/ping":
                self._sync_ping()
                return
            if u.path == "/api/sync/snapshot":
                if not self._authorized():
                    self._json({"error": "未登录或密码错误"}, 403)
                    return
                self._sync_snapshot()
                return
            # 应用内更新：要密码——否则局域网里任何设备都能把 APK 拖走
            if u.path == "/api/app/version":
                if not self._authorized():
                    self._json({"error": "未登录或密码错误"}, 403)
                    return
                self._app_version()
                return
            if u.path == "/api/app/download":
                if not self._authorized():
                    self._json({"error": "未登录或密码错误"}, 403)
                    return
                self._app_download()
                return
            if u.path in ("/login", "/login/"):
                self._login_page(query.get("next", ["/"])[0])
                return
            # 电脑版与手机版是同一份报告数据的两套布局；/m 供手机扫码/局域网直达
            page = {"/": report_path, "/index.html": report_path,
                    "/report.html": report_path,
                    "/m": mobile_path, "/m/": mobile_path,
                    "/mobile": mobile_path}.get(u.path)
            if page is not None:
                if not self._authorized():
                    # 未登录直接给登录页（登录后跳回原页面），网址本身保持固定
                    nxt = "/m" if u.path in ("/m", "/m/", "/mobile") else "/"
                    self._login_page(nxt)
                    return
                try:
                    html_text = page.read_text(encoding="utf-8")
                except FileNotFoundError:
                    # 手机版缺失（旧版本生成的报告还没重新生成）时回退电脑版，
                    # 保证 /m 打开的始终是可打分的页面
                    if page is mobile_path and report_path.exists():
                        html_text = report_path.read_text(encoding="utf-8")
                    else:
                        self._json({"error": "report.html 不存在，请先运行 recommend.py"}, 404)
                        return
                # 注入当前屏蔽名单：报告页「🏷」弹窗据此标出已屏蔽的标签。
                # 标签名是外部数据，</ 需转义成 <\/（JSON 合法写法），防止标签里
                # 恰好出现 </script> 时提前闭合脚本上下文（页面级 XSS）
                blocked_json = json.dumps(blocklist.load(),
                                          ensure_ascii=False).replace("</", "<\\/")
                # 同时注入两类"按钮状态"：页面是静态文件，不注入的话刷新一次全丢。
                #   MARKS → {novel_id: verdict}：已打分的卡片折叠回去
                #   LATER → [novel_id]        ：已加入 pixiv 标记的 🔖 恢复按下态
                # 值是整数 id + 固定四档字符串，不含外部数据，无需转义；紧凑分隔符省几十 KB。
                marks_json = json.dumps(_explicit_marks(db_path), ensure_ascii=False,
                                        separators=(",", ":"))
                later_json = json.dumps(_later_ids(db_path), separators=(",", ":"))
                html_text = html_text.replace(
                    "</head>",
                    f"<script>window.BLOCKED_TAGS={blocked_json};"
                    f"window.MARKS={marks_json};window.LATER={later_json}</script></head>")
                body = html_text.encode("utf-8")
                self._headers(200, "text/html; charset=utf-8", length=len(body))
                self.wfile.write(body)
            else:
                self._json({"error": "not found"}, 404)

        def do_POST(self):
            u = urlparse(self.path)
            if u.path == "/api/login":
                self._handle_login()
                return
            raw = self._read_body()
            if raw is None:
                return
            try:
                body = json.loads(raw or b"{}")
            except ValueError:
                self._json({"error": "bad json"}, 400)
                return
            if not self._authorized(body):
                self._json({"error": "未登录或密码错误"}, 403)
                return

            # 标签屏蔽名单（报告页「🏷」弹窗）：不需要数据库，直接写 data/blocked_tags.yaml
            if u.path == "/api/tag_block":
                tags = blocklist.update(add=body.get("add"), remove=body.get("remove"))
                self._json({"ok": True, "blocked_tags": tags})
                return

            # 🌙 睡眠（报告页右上角按钮）：让跑服务器的这台电脑睡下去。
            # 同样不需要数据库——库被占用（train.py 正在写）时也得能关电脑。
            if u.path == "/api/sleep":
                if not sleep.available():
                    self._json({"error": sleep.unavailable_reason()}, 501)
                    return
                try:
                    delay = float(body.get("delay") or 0)
                except (TypeError, ValueError):
                    delay = 0.0
                # 夹到 0–60 秒：前端只用 2 秒（够响应写回），但别让一个离谱的值
                # 变成"两小时后电脑突然睡过去"
                delay = min(max(delay, 0.0), _SLEEP_MAX_DELAY)
                threading.Thread(target=_sleep_after, args=(delay,),
                                 daemon=True).start()
                self._json({"ok": True, "delay": delay})
                return

            conn = None
            try:
                conn = db.connect(db_path)
                if u.path == "/api/sync/push":
                    # 安卓客户端断网期间排队的行为（打分/点击/🔖/屏蔽标签）整批回传。
                    # 每条 op 带客户端生成的 id，重发不会重复生效（见 core/sync.py）。
                    ops = body.get("ops")
                    if not isinstance(ops, list):
                        self._json({"error": "ops 必须是数组"}, 400)
                        return
                    results = sync.apply_ops(conn, ops, read_later=_marker_novel)
                    ok = sum(1 for r in results if r.get("ok"))
                    if ops:
                        print(f"[同步] 收到 {len(ops)} 条离线操作，成功 {ok} 条")
                    self._json({"ok": True, "received": len(ops), "applied": ok,
                                "results": results})
                    return
                if u.path == "/api/feedback":
                    nid = int(body.get("novel_id") or 0)
                    verdict = body.get("verdict")
                    if not nid or verdict not in ("like", "dislike", "mid", "not_interested"):
                        self._json({"error": "需要 novel_id 和 "
                                             "verdict(like/mid/dislike/not_interested)"}, 400)
                        return
                    # 先快照再写：撤销要还原"打分之前"的状态，而不是反向打一档
                    snap = db.feedback_snapshot(conn, [nid])
                    res = db.record_feedback(conn, nid, verdict)
                    self._json({"ok": True, "undo": _push_undo(snap), **res})
                elif u.path == "/api/feedback_batch":
                    ids = body.get("ids") or []
                    verdict = body.get("verdict")
                    if not ids or verdict not in ("like", "dislike", "mid", "not_interested"):
                        self._json({"error": "需要 ids 和 verdict(like/mid/dislike/not_interested)"}, 400)
                        return
                    snap = db.feedback_snapshot(conn, ids)
                    n = db.record_feedback_batch(conn, ids, verdict)
                    self._json({"ok": True, "updated": n, "undo": _push_undo(snap)})
                elif u.path == "/api/undo":
                    snapshots = _pop_undo(str(body.get("token") or ""))
                    if snapshots is None:
                        self._json({"error": "撤销已过期"}, 410)
                        return
                    restored = db.restore_labels(conn, snapshots)
                    self._json({"ok": True, "restored": restored})
                elif u.path == "/api/impression":
                    ids = body.get("ids") or []
                    n = db.record_impressions(conn, ids)
                    self._json({"ok": True, "recorded": n})
                elif u.path == "/api/click":
                    # 报告页点开作品链接（去 pixiv 读）→ 已读信号，老化后转负样本
                    nid = int(body.get("novel_id") or 0)
                    if not nid:
                        self._json({"error": "需要 novel_id"}, 400)
                        return
                    db.record_click(conn, nid)
                    self._json({"ok": True})
                elif u.path == "/api/read_later":
                    nid = int(body.get("novel_id") or 0)
                    if not nid:
                        self._json({"error": "需要 novel_id"}, 400)
                        return
                    try:
                        res = _marker_novel(nid)
                    except SystemExit as e:
                        self._json({"error": str(e).strip() or "pixiv 未登录"}, 500)
                        return
                    except Exception as e:
                        self._json({"error": f"pixiv 标记失败：{e}"}, 500)
                        return
                    # pixiv 对 4xx 不抛异常而是返回 {"error": {...}}，需自行检查
                    err = (res or {}).get("error")
                    if err:
                        self._json({"error": "pixiv 返回错误："
                                             + str(err.get("message") or err)}, 502)
                        return
                    # 记一笔本地状态：pixiv 上标好了，但报告页刷新时拿不到这个事实，
                    # 🔖 按钮会变回未按下（下次 GET 页面注入 window.LATER 恢复）
                    db.record_marker(conn, nid)
                    self._json({"ok": True})
                else:
                    self._json({"error": "not found"}, 404)
            except Exception as e:
                # 异常裸奔会直接断开连接，客户端只看到"网络错误"，手机端会误报
                # "需要通过本地服务器打开"；转成 500 JSON 把真实原因带回页面
                self._json({"error": f"服务器内部错误：{e}"}, 500)
            finally:
                if conn is not None:
                    conn.close()

        def log_message(self, *args):  # 静默访问日志
            pass

    return _FeedbackServer((host, port), Handler)


def start_server(port=None, db_path=None, report_path=None):
    """创建服务器并打印启动横幅（访问地址/密码/二维码只在这里打印一次）。返回 httpd。"""
    httpd = make_server(port, db_path, report_path)
    print(f"[反馈服务器] 监听 {httpd.server_address[0]}:{httpd.server_address[1]}"
          f"（Ctrl+C 停止）")
    print(f"[反馈服务器]   登录密码：{_load_password()}"
          f"（可在 config.yaml 的 output.password 固定）")
    urls = access_urls(httpd.server_address[1])
    print(f"[反馈服务器]   本机打分（电脑版页面）：{urls[0]}")
    if len(urls) > 1:
        print(f"[反馈服务器]   电脑版页面（局域网）：{urls[1]}"
              f"（需同一 Wi-Fi；首次运行 Windows 防火墙可能弹窗，请允许）")
        # 二维码指向手机版页面：与电脑版分开、为手机重排的打分布局
        murl = access_urls(httpd.server_address[1], mobile=True)[1]
        print(f"[反馈服务器]   手机打分（手机版页面，扫码直达，打开后输入上面的密码登录）：{murl}")
        qr = qr_text(murl)
        if qr:
            print("[反馈服务器]   手机扫码即可打开上述手机版页面：")
            print(qr.rstrip("\n"))
        else:
            print("[反馈服务器]   提示：pip install qrcode 后，这里会显示手机扫码用的二维码")
    return httpd


def serve_blocking(port=None, db_path=None, report_path=None):
    httpd = start_server(port, db_path, report_path)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\n[反馈服务器] 已停止")
    finally:
        httpd.server_close()


if __name__ == "__main__":
    serve_blocking()
