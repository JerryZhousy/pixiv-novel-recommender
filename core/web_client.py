"""网页版 ajax 客户端（凭 PHPSESSID Cookie）：拉取小说阅读历史。

「已读未收藏」是最强的负样本信号之一：你点开读过、却没有收藏。
阅读历史是 Pixiv Premium 功能（网页 https://www.pixiv.net/history.php?type=novel），
官方无公开 API；ajax 端点未在公开文档中，默认用最可能的路径，并把 URL 做成
可配置项——若默认路径失效，按 README「反馈闭环」一节的抓包步骤获取真实地址填入
config 的 web.history_url 即可。

历史记录格式未公开，解析尽量宽容（兼容 body 为列表或含 items/novels 的字典，
标签/作者字段名两种命名风格都试）。
"""
import random
import time

import requests

BASE_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                  "(KHTML, like Gecko) Chrome/125.0.0.0 Safari/537.36",
    "Referer": "https://www.pixiv.net/history.php?type=novel",
    "Accept": "application/json",
}

DEFAULT_HISTORY_URL = "https://www.pixiv.net/ajax/novel/history?limit=100&last_id={last_id}"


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
        "series": None,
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
