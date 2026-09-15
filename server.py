"""本地反馈服务器：把报告变成可交互的打分页面，并接收浏览器插件的曝光上报。

  GET  /?token=...        → 返回 data/report.html（电脑版打分页面）
  GET  /m?token=...       → 返回 data/report.mobile.html（手机版布局；同一份报告
                            数据的触屏重排，启动横幅的二维码指向这里）
  POST /api/feedback      → {"novel_id": 123, "verdict": "...", "token": "..."}
                            verdict: like|mid|dislike|not_interested
                            👍 正样本 / 😐 弱正样本 / 👎 强负样本 / 🚫 弱负样本
  POST /api/feedback_batch→ {"ids": [123...], "verdict": "...", "token": "..."} 批量打分
  POST /api/impression    → {"ids": [123...], "token": "..."} 浏览器插件上报"看到过"的作品
  POST /api/read_later    → {"novel_id": 123, "token": "..."} 🔖 稍后再看：加入 pixiv 标记(marker)
  GET  /health            → 存活检查（无需 token）

访问控制：所有内容接口都要 token（首次启动自动生成，存于 data/remote_token）。
output.listen 配置为 "lan" 时监听 0.0.0.0，手机/局域网设备可通过
http://<电脑IP>:<端口>/?token=... 远程打分（启动输出附扫码二维码，并生成
data/report_qr.png 用系统图片查看器打开；可选依赖 qrcode/pillow，扫的是
/m 手机版页面）；"localhost" 则仅本机可访问。访问地址只在启动横幅里打印一次。

用法：python server.py 常驻；或由 recommend.py 在生成报告后自动启动。
"""
import io
import json
import os
import secrets
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse, parse_qs

from core import db, pixiv_client, settings, web_client


# 「稍后再看」走网页版 rpc_marker.php（官方唯一存活的小说标记写接口；
# App API 的 marker 路由已废弃，恒回 Invalid request）。需要网页版登录 Cookie。
_marker_lock = threading.Lock()
_marker_uid = None


def _get_marker_uid():
    """首次点击时用 refresh_token 登录一次 App API，取当前账号 user_id 并缓存。"""
    global _marker_uid
    with _marker_lock:
        if _marker_uid is None:
            res = pixiv_client.PixivClient(settings.load_config()).login()
            try:
                _marker_uid = int(res.user.id)
            except Exception:
                raise SystemExit(
                    "[终止] 无法从 token 自动获取 user_id，请在 config.yaml 手动填写")
        return _marker_uid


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


def access_urls(port=None, mobile=False):
    """打印/打开用的访问地址列表（含 token）；listen=lan 时第 2 个是局域网地址。

    mobile=True 生成手机版页面（/m）的地址，启动横幅的二维码指向它。
    """
    cfg = settings.load_config()
    port = int(cfg["output"].get("serve_port", 8765)) if port is None else int(port)
    token = _load_token()
    prefix = "/m" if mobile else "/"
    urls = [f"http://127.0.0.1:{port}{prefix}?token={token}"]
    if (cfg["output"].get("listen") or "localhost").lower() == "lan":
        urls.append(f"http://{lan_ip()}:{port}{prefix}?token={token}")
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


def qr_image(url):
    """生成 PNG 二维码（黑码白底，存 data/report_qr.png，每次启动覆盖）。

    返回路径；依赖缺失（qrcode/pillow）或写文件失败时返回 None——横幅只是辅助，
    任何失败都不能影响服务器启动。
    """
    try:
        import qrcode
        path = settings.DATA_DIR / "report_qr.png"
        qr = qrcode.QRCode(border=2, box_size=8)
        qr.add_data(url)
        qr.make()
        qr.make_image(fill_color="black", back_color="white").save(str(path))
        return path
    except Exception:
        return None


def _open_file(path):
    """用系统默认程序打开文件（Windows 下即关联的图片查看器）。成功返回 True。"""
    try:
        if hasattr(os, "startfile"):  # Windows
            os.startfile(str(path))
            return True
        import subprocess
        opener = "open" if sys.platform == "darwin" else "xdg-open"
        return subprocess.Popen([opener, str(path)]).wait() == 0
    except Exception:
        return False


def make_server(port=None, db_path=None, report_path=None):
    cfg = settings.load_config()
    ocfg = cfg["output"]
    # 注意 port=0 是"让系统分配随机空闲端口"（冒烟测试用），不能被 `or` 当成未提供
    port = int(ocfg.get("serve_port", 8765)) if port is None else int(port)
    listen = (ocfg.get("listen") or "localhost").lower()
    host = "0.0.0.0" if listen == "lan" else "127.0.0.1"
    token = _load_token()
    report_path = Path(report_path) if report_path else (settings.DATA_DIR / "report.html")
    mobile_path = settings.mobile_report_path(report_path)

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
            # 不用 * ，避免任意网页都能带着泄露的 token 调用接口
            self.send_header("Access-Control-Allow-Origin", "https://www.pixiv.net")
            self.send_header("Vary", "Origin")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")
            self.end_headers()

        def _json(self, obj, code=200):
            body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self._headers(code, length=len(body))
            self.wfile.write(body)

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
            # 电脑版与手机版是同一份报告数据的两套布局；/m 供手机扫码/局域网直达
            page = {"/": report_path, "/index.html": report_path,
                    "/report.html": report_path,
                    "/m": mobile_path, "/m/": mobile_path,
                    "/mobile": mobile_path}.get(u.path)
            if page is not None:
                if not self._authorized(query):
                    self._json({"error": "token 无效（地址应形如 /?token=...，"
                                         "完整地址见服务器启动输出）"}, 403)
                    return
                try:
                    html = page.read_text(encoding="utf-8")
                except FileNotFoundError:
                    # 手机版缺失（旧版本生成的报告还没重新生成）时回退电脑版，
                    # 保证 /m 打开的始终是可打分的页面
                    if page is mobile_path and report_path.exists():
                        html = report_path.read_text(encoding="utf-8")
                    else:
                        self._json({"error": "report.html 不存在，请先运行 recommend.py"}, 404)
                        return
                # 注入 token，页面上的打分按钮才能通过鉴权
                html = html.replace("</head>",
                                    f'<script>window.FB_TOKEN={json.dumps(token)}</script></head>')
                body = html.encode("utf-8")
                self._headers(200, "text/html; charset=utf-8", length=len(body))
                self.wfile.write(body)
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

            conn = None
            try:
                conn = db.connect(db_path)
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
            except Exception as e:
                # 异常裸奔会直接断开连接，客户端只看到"网络错误"，手机端会误报
                # "需要通过本地服务器打开"；转成 500 JSON 把真实原因带回页面
                self._json({"error": f"服务器内部错误：{e}"}, 500)
            finally:
                if conn is not None:
                    conn.close()

        def log_message(self, *args):  # 静默访问日志
            pass

    return ThreadingHTTPServer((host, port), Handler)


def start_server(port=None, db_path=None, report_path=None):
    """创建服务器并打印启动横幅（访问地址/二维码只在这里打印一次）。返回 httpd。"""
    httpd = make_server(port, db_path, report_path)
    print(f"[反馈服务器] 监听 {httpd.server_address[0]}:{httpd.server_address[1]}"
          f"（Ctrl+C 停止）")
    urls = access_urls(httpd.server_address[1])
    print(f"[反馈服务器]   本机打分（电脑版页面）：{urls[0]}")
    if len(urls) > 1:
        print(f"[反馈服务器]   电脑版页面（局域网）：{urls[1]}"
              f"（需同一 Wi-Fi；首次运行 Windows 防火墙可能弹窗，请允许）")
        # 二维码指向手机版页面：与电脑版分开、为手机重排的打分布局
        murl = access_urls(httpd.server_address[1], mobile=True)[1]
        print(f"[反馈服务器]   手机打分（手机版页面，扫码直达）：{murl}")
        qr = qr_text(murl)
        if qr:
            print("[反馈服务器]   手机扫码即可打开上述手机版页面：")
            print(qr.rstrip("\n"))
        else:
            print("[反馈服务器]   提示：pip install qrcode 后，这里会显示手机扫码用的二维码")
        img = qr_image(murl)
        if img:
            if _open_file(img):
                print(f"[反馈服务器]   二维码图片：{img}（已用系统图片查看器打开）")
            else:
                print(f"[反馈服务器]   二维码图片：{img}（自动打开失败，请手动查看）")
        elif qr:  # qrcode 可用但图片生成失败，多半缺 pillow
            print("[反馈服务器]   提示：pip install pillow 后，启动时还会生成并打开图片二维码")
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
