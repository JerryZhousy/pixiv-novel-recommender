"""本地反馈服务器：把报告变成可交互的打分页面，并接收浏览器插件的曝光上报。

  GET  /?token=...        → 返回 data/report.html（打分按钮可用）
  POST /api/feedback      → {"novel_id": 123, "verdict": "...", "token": "..."}
                            verdict: like|mid|dislike|not_interested
                            👍 正样本 / 😐 弱正样本 / 👎 强负样本 / 🚫 弱负样本
  POST /api/feedback_batch→ {"ids": [123...], "verdict": "...", "token": "..."} 批量打分
  POST /api/impression    → {"ids": [123...], "token": "..."} 浏览器插件上报"看到过"的作品
  POST /api/read_later    → {"novel_id": 123, "token": "..."} 🔖 稍后再看：加入 pixiv 标记(marker)
  GET  /health            → 存活检查（无需 token）

访问控制：所有内容接口都要 token（首次启动自动生成，存于 data/remote_token）。
output.listen 配置为 "lan" 时监听 0.0.0.0，手机/局域网设备可通过
http://<电脑IP>:<端口>/?token=... 远程打分；"localhost" 则仅本机可访问。

用法：python server.py 常驻；或由 recommend.py 在生成报告后自动启动。
"""
import json
import secrets
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse, parse_qs

from core import db, pixiv_client, settings


# 「稍后再看」的 pixiv 客户端：报告页里唯一需要联网的端点，首次点击时才登录
_marker_lock = threading.Lock()
_marker_client = None


def _get_marker_client():
    """懒加载并缓存用于加 marker 的 PixivClient（服务器常驻时复用同一登录）。"""
    global _marker_client
    with _marker_lock:
        if _marker_client is None:
            c = pixiv_client.PixivClient(settings.load_config())
            c.login()
            _marker_client = c
        return _marker_client


def _marker_novel(novel_id):
    """给小说加 marker；网络/token 类错误时重建客户端重试一次。

    App API access_token 约 1 小时过期，重登即可续。SystemExit
    （refresh_token 缺失/失效的友好提示）原样抛给调用方展示。
    """
    global _marker_client
    try:
        return _get_marker_client().marker_add(novel_id)
    except SystemExit:
        raise
    except Exception:
        with _marker_lock:
            _marker_client = None
        return _get_marker_client().marker_add(novel_id)


def _load_token():
    """读取或生成访问令牌（局域网远程打分的简易鉴权）。"""
    p = settings.DATA_DIR / "remote_token"
    if p.exists():
        t = p.read_text(encoding="utf-8").strip()
        if t:
            return t
    t = secrets.token_hex(8)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(t, encoding="utf-8")
    return t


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


def access_urls(port=None):
    """打印用的访问地址列表（含 token）。"""
    cfg = settings.load_config()
    port = int(port or cfg["output"].get("serve_port", 8765))
    token = _load_token()
    urls = [f"http://127.0.0.1:{port}/?token={token}"]
    if (cfg["output"].get("listen") or "localhost").lower() == "lan":
        urls.append(f"http://{lan_ip()}:{port}/?token={token}  ← 手机/局域网设备用这个")
    return urls


def make_server(port=None, db_path=None, report_path=None):
    cfg = settings.load_config()
    ocfg = cfg["output"]
    port = int(port or ocfg.get("serve_port", 8765))
    listen = (ocfg.get("listen") or "localhost").lower()
    host = "0.0.0.0" if listen == "lan" else "127.0.0.1"
    token = _load_token()
    report_path = Path(report_path) if report_path else (settings.DATA_DIR / "report.html")

    class Handler(BaseHTTPRequestHandler):
        def _headers(self, code=200, ctype="application/json; charset=utf-8"):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            # 仅允许 pixiv 页面上的插件脚本跨域上报（报告页是同源请求，无需 CORS）；
            # 不用 * ，避免任意网页都能带着泄露的 token 调用接口
            self.send_header("Access-Control-Allow-Origin", "https://www.pixiv.net")
            self.send_header("Vary", "Origin")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")
            self.end_headers()

        def _json(self, obj, code=200):
            self._headers(code)
            self.wfile.write(json.dumps(obj, ensure_ascii=False).encode("utf-8"))

        def _authorized(self, query, body=None):
            supplied = (query.get("token") or [""])[0] or (body or {}).get("token") or ""
            return secrets.compare_digest(str(supplied), token)

        def do_OPTIONS(self):
            self._headers(204)

        def do_GET(self):
            u = urlparse(self.path)
            query = parse_qs(u.query)
            if u.path == "/health":
                self._json({"ok": True})
                return
            if u.path in ("/", "/index.html", "/report.html"):
                if not self._authorized(query):
                    self._json({"error": "token 无效（地址应形如 /?token=...，"
                                         "完整地址见服务器启动输出）"}, 403)
                    return
                try:
                    html = report_path.read_text(encoding="utf-8")
                except FileNotFoundError:
                    self._json({"error": "report.html 不存在，请先运行 recommend.py"}, 404)
                    return
                # 注入 token，页面上的打分按钮才能通过鉴权
                html = html.replace("</head>",
                                    f'<script>window.FB_TOKEN={json.dumps(token)}</script></head>')
                self._headers(200, "text/html; charset=utf-8")
                self.wfile.write(html.encode("utf-8"))
            else:
                self._json({"error": "not found"}, 404)

        def do_POST(self):
            u = urlparse(self.path)
            query = parse_qs(u.query)
            try:
                length = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(length) or b"{}")
            except (ValueError, json.JSONDecodeError):
                self._json({"error": "bad json"}, 400)
                return
            if not self._authorized(query, body):
                self._json({"error": "token 无效"}, 403)
                return

            conn = db.connect(db_path)
            try:
                if u.path == "/api/feedback":
                    nid = int(body.get("novel_id") or 0)
                    verdict = body.get("verdict")
                    if not nid or verdict not in ("like", "dislike", "mid", "not_interested"):
                        self._json({"error": "需要 novel_id 和 "
                                             "verdict(like/mid/dislike/not_interested)"}, 400)
                        return
                    res = db.record_feedback(conn, nid, verdict)
                    self._json({"ok": True, **res})
                elif u.path == "/api/feedback_batch":
                    ids = body.get("ids") or []
                    verdict = body.get("verdict")
                    if not ids or verdict not in ("like", "dislike", "mid", "not_interested"):
                        self._json({"error": "需要 ids 和 verdict(like/mid/dislike/not_interested)"}, 400)
                        return
                    n = db.record_feedback_batch(conn, ids, verdict)
                    self._json({"ok": True, "updated": n})
                elif u.path == "/api/impression":
                    ids = body.get("ids") or []
                    n = db.record_impressions(conn, ids)
                    self._json({"ok": True, "recorded": n})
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
                    self._json({"ok": True})
                else:
                    self._json({"error": "not found"}, 404)
            finally:
                conn.close()

        def log_message(self, *args):  # 静默访问日志
            pass

    return ThreadingHTTPServer((host, port), Handler)


def serve_blocking(port=None, db_path=None, report_path=None):
    httpd = make_server(port, db_path, report_path)
    print(f"[反馈服务器] 监听 {httpd.server_address[0]}:{httpd.server_address[1]}（Ctrl+C 停止）")
    for u in access_urls(httpd.server_address[1]):
        print(f"[反馈服务器]   {u}")
    print("[反馈服务器] 手机打分需同一局域网；首次运行 Windows 防火墙可能弹窗，请允许")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\n[反馈服务器] 已停止")
    finally:
        httpd.server_close()


if __name__ == "__main__":
    serve_blocking()
