"""Pixiv App API 客户端封装：登录、限速、书签/推荐流迭代器。

抓取通道（推荐流/关注流/全站新作/搜索）默认只保留中文作品（collect.only_chinese）
且不低于最低字数（collect.min_text_length），判定规则见 langfilter.py；
收藏通道（bookmarks）不过滤。
"""
import random
import time

from .langfilter import SKIP_FILENAME, is_chinese, keep_novel, record_skipped
from pixivpy3 import AppPixivAPI


def _min_id_cursor(batch):
    """游标分页：用本页最小 novel_id 作为下一页的 max_novel_id（novel_new 用）。"""
    ids = []
    for n in batch:
        try:
            ids.append(int(n["id"]))
        except (KeyError, TypeError, ValueError):
            continue
    if not ids:
        return None
    return {"max_novel_id": min(ids)}


class PixivClient:
    def __init__(self, cfg, run_id=""):
        self.api = AppPixivAPI()
        self.run_id = run_id  # 随语言过滤跳过明细落盘，便于与 novels.run_id 对应批次
        proxy = (cfg.get("proxy") or "").strip()
        if proxy:
            # 代理只作用于 pixivpy 内部的 requests 会话，不改进程级环境变量
            # （避免污染同进程其它 HTTP 客户端，也绕开大小写环境变量行为不一致）
            self.api.requests.proxies = {"http": proxy, "https": proxy}
        self.delay = (float(cfg.get("request_delay_min", 1.0)),
                      float(cfg.get("request_delay_max", 2.0)))
        self.refresh_token = (cfg.get("refresh_token") or "").strip()
        self.user_id = int(cfg.get("user_id") or 0)
        # 中文过滤开关（collect.only_chinese，默认开）：抓取通道只保留中文，
        # 收藏（bookmarks）不过滤——收藏是用户自己的显式正样本，语言无关
        self.only_chinese = bool((cfg.get("collect") or {}).get("only_chinese", True))
        # 最低字数（collect.min_text_length）：抓取通道丢弃低于阈值的短篇，
        # 收藏不过滤；与 only_chinese 相互独立，0 = 关闭
        self.min_text_length = int((cfg.get("collect") or {}).get("min_text_length") or 0)

    def login(self):
        if not self.refresh_token:
            raise SystemExit(
                "[终止] config.yaml 尚未填写 refresh_token。\n"
                "获取方法见 README「获取 refresh_token」章节，或直接运行: python get_token.py"
            )
        try:
            res = self.api.auth(refresh_token=self.refresh_token)
        except Exception as e:
            raise SystemExit(
                f"[终止] Pixiv 登录失败：{e}\n"
                "请检查：1) config.yaml 中 proxy 是否可用  2) refresh_token 是否有效"
                "（失效则按 README 重新获取）"
            )
        if self.user_id == 0:
            try:
                self.user_id = int(res.user.id)
            except Exception:
                raise SystemExit(
                    "[终止] 无法从 token 自动获取 user_id，"
                    "请在 config.yaml 手动填写（网页版个人主页 URL /users/ 后的数字）"
                )
        return res

    def _wait(self):
        time.sleep(random.uniform(*self.delay))

    def bookmarks(self, user_id, restrict="public", max_pages=2000):
        """迭代指定公开/私密收藏的小说（带去重、页数上限与停滞保护）。

        翻页参数（parse_qs 的结果）里自带 user_id/restrict，通过 fixed 合并
        而不是重复传参，否则报 multiple values 错误。
        """
        yield from self._iter_novel_pages(
            lambda **kw: self.api.user_bookmarks_novel(**kw),
            max_pages, fixed={"user_id": user_id, "restrict": restrict})

    def _iter_novel_pages(self, call, max_pages, fixed=None, cursor=None,
                          lang_filter=False, channel="", min_length=0):
        """通用分页迭代：去重、限速，三种翻页方式按优先级兜底。

        1. 响应里的 next_url（多数接口）；
        2. 无 next_url 时用 cursor(batch) 从本页作品生成下一页参数
           （如 novel_new 用 max_novel_id 游标）；
        3. 两者都没有时靠连续空页兜底。

        fixed 中的参数优先于翻页参数（用于固定 word/sort 等检索条件）。
        cursor: callable(list[novel]) -> dict | None
        lang_filter: 丢弃非中文作品（only_chinese）。与字数过滤（min_length）
        相互独立，任一开启即逐条判定（已收藏作品无条件保留）。过滤放在 fresh
        计数之后——整页不合格也算"有新内容"，不会被误判为停滞而提前终止翻页、
        漏掉更深处的合格作品。
        min_length: 丢弃字数低于该值的短篇（collect.min_text_length）。
        channel: 仅用于跳过明细（skipped_lang.json）标注来源通道。
        """
        fixed = dict(fixed or {})
        seen, stale, next_qs = set(), 0, None
        skipped_lang = 0
        skipped_len = 0
        for _ in range(max_pages):
            kwargs = {**(next_qs or {}), **fixed}
            try:
                res = call(**kwargs)
            except Exception as e:
                # 瞬时网络故障（DNS/超时/连接重置）重试一次：请求参数是确定性的，
                # 重发无害；直接放弃会把整条采集通道截断在半路
                self._wait()
                try:
                    res = call(**kwargs)
                except Exception as e2:
                    print(f"[警告] 接口调用失败（重试后仍失败，本通道提前结束）：{e} / {e2}")
                    break
            batch, fresh = [], 0
            for n in (getattr(res, "novels", None) or []):
                try:
                    nid = int(n["id"])
                except (KeyError, TypeError, ValueError):
                    continue
                batch.append(n)
                if nid in seen:
                    continue
                seen.add(nid)
                fresh += 1
                if (lang_filter or min_length) and not keep_novel(
                        n, only_chinese=lang_filter, min_text_length=min_length):
                    if lang_filter and not is_chinese(n):
                        skipped_lang += 1
                    else:
                        skipped_len += 1
                    record_skipped(n, channel=channel, run_id=self.run_id,
                                   only_chinese=lang_filter, min_text_length=min_length)
                    continue
                yield n
            self._wait()
            stale = stale + 1 if fresh == 0 else 0
            if stale >= 2:
                break
            next_url = getattr(res, "next_url", None)
            if next_url:
                try:
                    next_qs = self.api.parse_qs(next_url)
                except Exception:
                    break
            elif cursor and batch:
                next_qs = cursor(batch)
                if not next_qs:
                    break
            else:
                next_qs = None
        if skipped_lang:
            print(f"[语言过滤] 本次跳过 {skipped_lang} 部非中文作品（collect.only_chinese），"
                  f"明细见 data/{SKIP_FILENAME}")
        if skipped_len:
            print(f"[字数过滤] 本次跳过 {skipped_len} 部不足 {min_length} 字的作品"
                  f"（collect.min_text_length），明细见 data/{SKIP_FILENAME}")

    def recommended(self, max_pages=100):
        """迭代个性化推荐流小说（中文+字数过滤，已收藏的保留）。"""
        yield from self._iter_novel_pages(self.api.novel_recommended, max_pages,
                                          lang_filter=self.only_chinese,
                                          channel="recommended",
                                          min_length=self.min_text_length)

    def following_novels(self, max_pages=20):
        """迭代关注作者的新小说（novel_follow）。"""
        yield from self._iter_novel_pages(self.api.novel_follow, max_pages,
                                          lang_filter=self.only_chinese,
                                          channel="follow",
                                          min_length=self.min_text_length)

    def new_novels(self, max_pages=10):
        """迭代全站最新小说（novel_new）——新作候选来源（偏新，注意时间混淆）。

        novel_new 不带 next_url，靠 max_novel_id 游标翻页，故传入 cursor。
        """
        yield from self._iter_novel_pages(
            self.api.novel_new, max_pages, cursor=_min_id_cursor,
            lang_filter=self.only_chinese, channel="new",
            min_length=self.min_text_length)

    def search_novels(self, word, max_pages=3, sort="date_asc", search_target=None,
                      start_date=None, end_date=None):
        """按词搜索小说。

        sort=date_asc 可取到老作品（新作候选的跨时间采样）；
        search_target="exact_match_for_tags" + 日期窗用于订阅标签的增量抓取。
        注意：word/sort/日期等只通过 fixed 传入，不能在 call 里再绑定一次，
        否则会与 _iter_novel_pages 展开的 fixed 参数重复而抛 TypeError。
        """
        fixed = {"word": word, "sort": sort}
        if search_target:
            fixed["search_target"] = search_target
        if start_date:
            fixed["start_date"] = start_date
        if end_date:
            fixed["end_date"] = end_date
        yield from self._iter_novel_pages(
            self.api.search_novel, max_pages, fixed=fixed,
            lang_filter=self.only_chinese, channel="search",
            min_length=self.min_text_length)
