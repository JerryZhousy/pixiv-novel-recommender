"""获取 Pixiv refresh_token 的辅助脚本（手动 OAuth 流程，不依赖浏览器自动化）。

用法（确保系统代理已开启，浏览器能访问 pixiv.net）：
  1) python get_token.py
     生成登录链接并在浏览器打开，在页面中登录 Pixiv
  2) 登录后浏览器通常会停在 accounts.pixiv.net/post-redirect?return_to=... 中转页——
     把整个地址栏 URL 粘贴给脚本，它会解码出下一步要打开的地址：
       python get_token.py --redirect "https://accounts.pixiv.net/post-redirect?return_to=..."
     在同一个浏览器打开解码出的地址，会尝试跳转 pixiv://account/login?code=...，
     从（打不开的）地址栏或 DevTools 的 Location 响应头里复制 code
  3) python get_token.py --code 复制的code
     输出 refresh_token，填入 config.yaml 即可

注意：code 是一次性的且时效很短，第 2→3 步之间不要磨蹭；
若提示过期，重新走一遍（verifier 会自动重新生成，但之前的中转页地址要重新登录获取）。
"""
import argparse
import base64
import hashlib
import secrets
import webbrowser
from pathlib import Path
from urllib.parse import parse_qs, urlparse

VERIFIER_FILE = Path(__file__).parent / "data" / "code_verifier.txt"

LOGIN_URL = (
    "https://app-api.pixiv.net/web/v1/login"
    "?code_challenge={challenge}&code_challenge_method=S256&client=pixiv-android"
)


def gen_pair():
    verifier = base64.urlsafe_b64encode(secrets.token_bytes(32)).decode().rstrip("=")
    challenge = base64.urlsafe_b64encode(
        hashlib.sha256(verifier.encode()).digest()
    ).decode().rstrip("=")
    return verifier, challenge


def extract_start_url(redirect_url):
    """从 post-redirect 页地址中解出 return_to（下一步要打开的 start 地址）。

    也兼容用户直接粘贴了 start 地址本身的情况。
    """
    redirect_url = redirect_url.strip().strip('"')
    if "return_to=" in redirect_url:
        qs = parse_qs(urlparse(redirect_url).query)
        if qs.get("return_to"):
            return qs["return_to"][0]
    if "app-api.pixiv.net" in redirect_url or "pixiv://" in redirect_url:
        return redirect_url
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--code", help="登录后跳转地址中的 code 参数")
    ap.add_argument("--verifier", help="手动指定 code_verifier（一般不用）")
    ap.add_argument("--redirect",
                    help="登录后停留在 post-redirect 中转页时，粘贴完整地址栏 URL")
    a = ap.parse_args()

    if a.redirect and not a.code:
        start_url = extract_start_url(a.redirect)
        if not start_url:
            raise SystemExit(
                "[终止] 没能从地址里解出 return_to。\n"
                "请复制地址栏里 accounts.pixiv.net/post-redirect?return_to=... 的完整 URL"
            )
        print("在同一个浏览器（保持登录态、代理开启）打开这个地址：\n")
        print(start_url + "\n")
        print("页面会尝试跳转 pixiv://account/login?code=...（打不开是正常的）。")
        print("复制 code= 后面的参数：地址栏没显示就 F12 → Network → 刷新 →")
        print("点 start 请求 → Response Headers 里的 Location。然后马上运行：")
        print("  python get_token.py --code <那个code>")
        return

    if not a.code:
        verifier, challenge = gen_pair()
        VERIFIER_FILE.parent.mkdir(parents=True, exist_ok=True)
        VERIFIER_FILE.write_text(verifier, encoding="utf-8")
        url = LOGIN_URL.format(challenge=challenge)
        print("已生成 code_verifier（保存在 data/code_verifier.txt）\n")
        print("正在打开浏览器，请在打开的页面中登录 Pixiv（确保代理已开启）：")
        print(url + "\n")
        try:
            webbrowser.open(url)
        except Exception:
            pass
        print("登录成功后有两种情况：")
        print("  A) 浏览器跳到一个打不开的 pixiv://account/login?code=... 地址 →")
        print("     复制地址栏中 code= 后面的参数，运行：python get_token.py --code <code>")
        print("  B) 停在 accounts.pixiv.net/post-redirect?return_to=... 中转页（更常见）→")
        print("     复制整个地址栏 URL，运行：python get_token.py --redirect \"<整个URL>\"")
        return

    verifier = a.verifier or (
        VERIFIER_FILE.read_text(encoding="utf-8").strip()
        if VERIFIER_FILE.exists() else ""
    )
    if not verifier:
        raise SystemExit("[终止] 找不到 code_verifier，请重新运行 python get_token.py 生成")

    from pixivpy3 import AppPixivAPI

    try:
        res = AppPixivAPI().auth(code=a.code, code_verifier=verifier)
    except Exception as e:
        raise SystemExit(
            f"[终止] 用 code 换取 token 失败：{e}\n"
            "常见原因：code 已被使用或已过期 → 重新运行 python get_token.py 走一遍"
        )

    rt = getattr(res, "refresh_token", None) or getattr(
        getattr(res, "response", None), "refresh_token", None
    )
    if not rt:
        raise SystemExit(f"[终止] 响应中没有 refresh_token，原始响应：{res}")

    print("\n===== 成功！把下面两行填入 config.yaml =====")
    print(f"refresh_token: {rt}")
    try:
        print(f"user_id:       {int(res.user.id)}")
    except Exception:
        print("user_id:       （自动获取失败，请到网页版个人主页 URL /users/ 后查看）")

    # code 已用掉、verifier 使命完成；文件留在 data/ 里只会让人误以为还有用
    try:
        VERIFIER_FILE.unlink()
    except OSError:
        pass


if __name__ == "__main__":
    main()
