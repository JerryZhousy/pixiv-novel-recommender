"""网页版 ajax 客户端（凭 PHPSESSID Cookie）：拉取小说阅读历史、加入「标记」。

「已读未收藏」是最强的负样本信号之一：你点开读过、却没有收藏。
阅读历史是 Pixiv Premium 功能（网页 https://www.pixiv.net/history.php?type=novel），
官方无公开 API；ajax 端点未在公开文档中，默认用最可能的路径，并把 URL 做成
可配置项——若默认路径失效，按 README「反馈闭环」一节的抓包步骤获取真实地址填入
config 的 web.history_url 即可。

历史记录格式未公开，解析尽量宽容（兼容 body 为列表或含 items/novels 的字典，
标签/作者字段名两种命名风格都试）。

「标记」（marker，官方的稍后再读）写接口也走网页版：官方前端调用
POST /novel/rpc_marker.php，带 x-csrf-token（与登录态 tt cookie 同值）。
App API 的 /v1/novel/marker/add 是残留路由（恒回 Invalid request），不可用。
"""
import random
import re
import time

import requests

BASE_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                  "(KHTML, like Gecko) Chrome/125.0.0.0 Safari/537.36",
    "Referer": "https://www.pixiv.net/history.php?type=novel",
    "Accept": "application/json",
}

DEFAULT_HISTORY_URL = "https://www.pixiv.net/ajax/novel/history?limit=100&last_id={last_id}"

MARKER_URL = "https://www.pixiv.net/novel/rpc_marker.php"


def _norm_novel(item):
    """网页 ajax 的小说对象 → parse_novel 兼容的 App-API 风格 dict。"""
    if not isinstance(item, dict) or not item.get("id"):
        return None
    raw_tags = item.get("tags") or item.get("tagList") or []
    tags = []
    for t in raw_tags:
        if isinstance(t, dict):
            name = t.get("name") or t.get("tag")
            if name:
                tags.append({"name": name})
        elif t:
            tags.append({"name": str(t)})
    # 系列信息：网页 ajax 不一定给，给了就带上——字数过滤对系列作品豁免
    # （见 langfilter.keep_novel），没有 series 字段时只能当单篇处理
    series = None
    sid = item.get("seriesId") or item.get("series_id")
    stitle = item.get("seriesTitle") or item.get("series_title") or ""
    if sid or stitle:
        series = {"id": sid, "title": stitle}
    return {
        "id": int(item["id"]),
        "title": item.get("title") or item.get("name") or "",
        "caption": item.get("description") or item.get("caption") or "",
        "user": {"id": item.get("userId") or (item.get("user") or {}).get("id"),
                 "name": item.get("userName") or (item.get("user") or {}).get("name") or ""},
        "tags": tags,
        "text_length": item.get("text_length") or item.get("textLength") or 0,
        "total_bookmarks": item.get("total_bookmarks") or 0,
        "total_view": item.get("total_view") or 0,
        "series": series,
        "create_date": item.get("create_date") or item.get("createDate") or "",
        "is_bookmarked": bool(item.get("is_bookmarked") or item.get("isBookmarked")),
    }


def _extract_items(body):
    if isinstance(body, list):
        return body
    if isinstance(body, dict):
        for key in ("items", "novels", "histories", "list"):
            if isinstance(body.get(key), list):
                return body[key]
    return []


def fetch_read_history(phpsessid, proxy="", url_template=None, max_pages=5,
                       verbose=True, delay=(1.0, 2.0)):
    """迭代阅读历史中的小说（归一化为 App-API 风格）。页间限速；失败时打印原因并返回。"""
    session = requests.Session()
    session.cookies.set("PHPSESSID", phpsessid, domain=".pixiv.net")
    if proxy:
        session.proxies = {"http": proxy, "https": proxy}
    template = (url_template or "").strip() or DEFAULT_HISTORY_URL

    last_id, seen, stale = 0, set(), 0
    for _ in range(max_pages):
        try:
            resp = session.get(template.format(last_id=last_id), headers=BASE_HEADERS,
                               timeout=30)
        except Exception as e:
            if verbose:
                print(f"[阅读历史] 请求失败：{e}（检查 proxy 与 phpsessid）")
            return
        if resp.status_code != 200:
            if verbose:
                print(f"[阅读历史] HTTP {resp.status_code}——默认端点可能已变更"
                      f"（Premium 专有功能），按 README 抓包获取真实地址填入 web.history_url")
            return
        try:
            data = resp.json()
        except ValueError:
            if verbose:
                print("[阅读历史] 响应不是 JSON（可能被重定向到登录页），phpsessid 可能失效")
            return
        if data.get("error"):
            if verbose:
                print(f"[阅读历史] 接口报错：{data.get('message')}")
            return

        fresh = 0
        for item in _extract_items(data.get("body")):
            n = _norm_novel(item)
            if not n or n["id"] in seen:
                continue
            seen.add(n["id"])
            fresh += 1
            last_id = min(last_id or n["id"], n["id"]) or n["id"]
            yield n
        time.sleep(random.uniform(*delay))  # 页间限速，与其他通道一致
        if fresh == 0:
            stale += 1
            if stale >= 2:
                return
        else:
            stale = 0


def _fetch_csrf_token(session, headers):
    """登录态访问首页，取 csrf token 与登录用户 id（token 在页面内联 JSON 里）。

    取法由实测确定：新版 pixiv 不再下发 tt cookie、页面也没有 csrfToken 字样，
    token 位于 Next.js 内联状态的转义 JSON 中：
      \"api\":{\"token\":\"<32位hex>\",...}
    u_id 必须与 PHPSESSID 是同一账号（传错会得到 400「不正确的请求。」），
    因此同样从该页面取，而不是依赖 App API 的 refresh_token 账号。
    返回 (token, user_id, response)；未登录/结构变化时相应字段为空。
    """
    home = session.get("https://www.pixiv.net/", headers=headers, timeout=30)
    token = ""
    for pat in (r'\\"api\\":\s*\{\\"token\\":\\"([0-9a-zA-Z:_-]{10,})',    # 内联转义
                r'"api"\s*:\s*\{\s*"token"\s*:\s*"([0-9a-zA-Z:_-]{10,})',   # 未转义兜底
                r'csrfToken["\']?\s*[:=]\s*["\']([0-9a-zA-Z:_-]{10,})'):    # 旧版兜底
        m = re.search(pat, home.text)
        if m:
            token = m.group(1)
            break
    if not token:
        token = session.cookies.get("tt") or ""   # 更早期版本的 tt cookie
    uid = 0
    m = re.search(r'"userId"\s*:\s*"(\d+)"', home.text)
    if m:
        uid = int(m.group(1))
    return token, uid, home


def marker_add(phpsessid, novel_id, user_id=None, proxy="", page=1, verbose=True):
    """把小说加入 pixiv「标记」（官方稍后再读）。成功返回响应 dict，失败返回 None。

    完整复刻官方前端的调用：POST /novel/rpc_marker.php，
    表单 mode=save&i_id=<小说id>&u_id=<用户id>&page=<页码>（i_id 是官方的历史遗留
    拼写，小说也用 i_id），头带 x-csrf-token 与 x-user-id。
    page 语义按官方约定：0 = 删除书签，>=1 = 添加书签，故本函数默认 1；
    要撤销标记传 page=0。

    必须用表单体（JSON 体会被服务端静默忽略并返回空的 200，是假成功）；
    u_id 以网页登录态页面上的 userId 为准（与 PHPSESSID 同账号），
    user_id 入参只在页面取不到时兜底——传错账号会得到 400「不正确的请求。」。
    """
    s = requests.Session()
    s.cookies.set("PHPSESSID", phpsessid, domain=".pixiv.net")
    if proxy:
        s.proxies = {"http": proxy, "https": proxy}
    headers = dict(BASE_HEADERS)
    headers["Referer"] = "https://www.pixiv.net/novel/show.php?id=%d" % int(novel_id)
    try:
        token, page_uid, home = _fetch_csrf_token(s, headers)
    except Exception as e:
        if verbose:
            print(f"[稍后再看] 请求失败：{e}（检查 proxy 与 phpsessid）")
        return None
    if home.status_code != 200 or not token:
        if verbose:
            print("[稍后再看] 无法获取 csrf token（phpsessid 可能失效，"
                  "按 README 重新抓取 web.phpsessid）")
        return None
    uid = page_uid or int(user_id or 0)
    if not uid:
        if verbose:
            print("[稍后再看] 未能确定 user_id（网页登录态页面无 userId，"
                  "且未传 user_id）")
        return None
    body = {"mode": "save", "i_id": int(novel_id), "u_id": int(uid),
            "page": int(page)}
    headers["x-csrf-token"] = token
    headers["x-user-id"] = str(int(uid))
    try:
        resp = s.post(MARKER_URL, data=body, headers=headers, timeout=30)
    except Exception as e:
        if verbose:
            print(f"[稍后再看] 请求失败：{e}")
        return None
    if resp.status_code != 200:
        if verbose:
            print(f"[稍后再看] HTTP {resp.status_code}（登录态可能失效，"
                  "按 README 重新抓取 web.phpsessid）")
        return None
    try:
        data = resp.json()
    except ValueError:
        if verbose:
            print("[稍后再看] 响应不是 JSON（登录态可能失效，"
                  "按 README 重新抓取 web.phpsessid）")
        return None
    if data.get("error"):
        if verbose:
            print(f"[稍后再看] pixiv 报错：{data.get('message')}")
        return None
    if "page" not in data:
        if verbose:
            print(f"[稍后再看] 响应缺少 page 字段（未生效）：{data}")
        return None
    time.sleep(random.uniform(1.0, 2.0))  # 限速底线，与采集通道一致
    return data
