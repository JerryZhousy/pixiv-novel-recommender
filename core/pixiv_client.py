"""Pixiv App API 客户端封装：登录、限速、书签/推荐流迭代器。

抓取通道（推荐流/关注流/全站新作/搜索）默认只保留中文作品（collect.only_chinese）
且不低于最低字数（collect.min_text_length，**只过滤单篇**：系列作品不看字数——
系列的一章常常只有几百字，按单章砍掉会断掉追更），判定规则见 langfilter.py；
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


def _offset_cursor():
    """offset 分页游标（user_following / user_novels 用）：累计已产出的条目数。

    这两个接口正常会返回 next_url；万一某天不返回，用"已产出多少条"作为下一页
    offset 兜底，避免整条通道在第一页就断掉。
    """
    total = 0

    def cursor(batch):
        nonlocal total
        total += len(batch or [])
        return {"offset": total} if batch else None

    return cursor


def _error_of(res):
    """取出 pixivpy 响应里的 error 字段（没有则 None）。

    pixivpy 不抛异常，把限流/404 当成正常返回值：
        JsonDict({'error': {'message': 'Rate Limit', 'reason': '', ...}})
    所以调用方必须自己看这个字段，否则限流会被误判成"这部作品没有系列"。
    """
    if not isinstance(res, dict):
        return None
    err = res.get("error")
    return err if isinstance(err, dict) else None


def _is_rate_limited(res):
    err = _error_of(res)
    if not err:
        return False
    msg = f"{err.get('message') or ''} {err.get('reason') or ''}".lower()
    return "rate" in msg and "limit" in msg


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
        # 限流退避的起始秒数（每次失败翻倍，见 _call）。测试里设 0 免得白等
        self.retry_base_delay = float(cfg.get("retry_base_delay") or 8.0)
        self.refresh_token = (cfg.get("refresh_token") or "").strip()
        self.user_id = int(cfg.get("user_id") or 0)
        # 中文过滤开关（collect.only_chinese，默认开）：抓取通道只保留中文，
        # 收藏（bookmarks）不过滤——收藏是用户自己的显式正样本，语言无关
        self.only_chinese = bool((cfg.get("collect") or {}).get("only_chinese", True))
        # 最低字数（collect.min_text_length）：抓取通道丢弃低于阈值的短篇，
        # 收藏不过滤；与 only_chinese 相互独立，0 = 关闭
        self.min_text_length = int((cfg.get("collect") or {}).get("min_text_length") or 0)
        # 系列作品的可选下限（collect.min_text_length_series，默认 0 = 系列完全不筛）
        self.min_text_length_series = int(
            (cfg.get("collect") or {}).get("min_text_length_series") or 0)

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

    def _call(self, fn, *args, attempts=3, base_delay=None, **kwargs):
        """调一次接口，把「限流」当成可重试的错误，其它错误直接返回 None。

        为什么需要这层：pixivpy 遇到 Rate Limit / 404 不抛异常，而是返回
        `{'error': {...}}`。出报告时解析系列第一章会连续调上百次接口，中途一旦
        被限流，后面每一次都"成功返回一个没有数据的响应"——如果调用方只看字段
        缺失，就会把限流误判成"这部作品没有系列"，然后静默丢掉整批解析结果
        （实测 152 部系列里有 21 部这样被漏掉）。

        退避策略：8s → 16s → 32s（`retry_base_delay` 可调），最多 3 次；仍然限流就返回
        None 并打一行警告（宁可这次少解析几个系列，也不要整份报告卡死）。非限流的
        error（作品已删除、无权限等）重试没用，直接返回 None。
        """
        delay = self.retry_base_delay if base_delay is None else base_delay
        for i in range(attempts):
            last = i == attempts - 1
            try:
                res = fn(*args, **kwargs)
            except Exception as e:
                if last:
                    print(f"[警告] 接口调用失败（{fn.__name__} {args}）：{e}")
                    return None
                time.sleep(delay)
                delay *= 2
                continue
            if _is_rate_limited(res):
                if last:
                    print(f"[警告] 接口持续限流（{fn.__name__} {args}），"
                          f"本次跳过；下次运行会继续解析")
                    return None
                time.sleep(delay)
                delay *= 2
                continue
            if _error_of(res):
                return None
            return res
        return None

    def bookmarks(self, user_id, restrict="public", max_pages=2000):
        """迭代指定公开/私密收藏的小说（带去重、页数上限与停滞保护）。

        翻页参数（parse_qs 的结果）里自带 user_id/restrict，通过 fixed 合并
        而不是重复传参，否则报 multiple values 错误。
        """
        yield from self._iter_novel_pages(
            lambda **kw: self.api.user_bookmarks_novel(**kw),
            max_pages, fixed={"user_id": user_id, "restrict": restrict})

    def _iter_novel_pages(self, call, max_pages, fixed=None, cursor=None,
                          lang_filter=False, channel="", min_length=0,
                          min_length_series=0):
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
                if (lang_filter or min_length or min_length_series) and not keep_novel(
                        n, only_chinese=lang_filter, min_text_length=min_length,
                        min_text_length_series=min_length_series):
                    if lang_filter and not is_chinese(n):
                        skipped_lang += 1
                    else:
                        skipped_len += 1
                    record_skipped(n, channel=channel, run_id=self.run_id,
                                   only_chinese=lang_filter, min_text_length=min_length,
                                   min_text_length_series=min_length_series)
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
                # 既没有 next_url、也没有游标：再发一次**完全相同**的请求只会拿回
                # 同一页（fresh=0），除了多花 1~2 秒限速和一次接口往返没有任何
                # 信息量。以前靠"连续空页兜底"重发两次，订阅通道 24 个标签
                # （每个都只够一页）就这样白烧了近半分钟。真正的"空页但有
                # next_url"抖动由上面的 next_url 分支处理，不受影响。
                break
        if skipped_lang:
            print(f"[语言过滤] 本次跳过 {skipped_lang} 部非中文作品（collect.only_chinese），"
                  f"明细见 data/{SKIP_FILENAME}")
        if skipped_len:
            print(f"[字数过滤] 本次跳过 {skipped_len} 部不足 {min_length} 字的单篇作品"
                  f"（collect.min_text_length；系列作品不受限），"
                  f"明细见 data/{SKIP_FILENAME}")

    def recommended(self, max_pages=100):
        """迭代个性化推荐流小说（中文+字数过滤，已收藏的保留）。"""
        yield from self._iter_novel_pages(self.api.novel_recommended, max_pages,
                                          lang_filter=self.only_chinese,
                                          channel="recommended",
                                          min_length=self.min_text_length,
            min_length_series=self.min_text_length_series)

    def following_novels(self, max_pages=20):
        """迭代关注作者的新小说（novel_follow）。"""
        yield from self._iter_novel_pages(self.api.novel_follow, max_pages,
                                          lang_filter=self.only_chinese,
                                          channel="follow",
                                          min_length=self.min_text_length,
            min_length_series=self.min_text_length_series)

    def following_users(self, max_users=0, max_pages=100):
        """迭代自己关注的作者（user_following），公开关注 + 私密关注合并去重。

        novel_follow 只回"关注作者的新作"，看不到作者的历史旧作；回溯负样本必须
        先拿到关注列表，再逐个作者翻 user_novels。max_users=0 表示不限（仍受
        max_pages 保护，防接口异常时无限翻页）。
        """
        yield from self._follow_pages(set(), 0, max_users, max_pages)

    def _follow_pages(self, seen, got, max_users, max_pages):
        """following_users 的翻页实现（公开/私密两个 restrict 串行、跨页去重）。

        注意：接口偶尔会返回**空页但仍带 next_url**（瞬时抖动）。此时不能直接
        结束——继续按 next_url 翻页，连续 2 页都空才认定真的到底，否则会像
        初版那样在几百位作者处静默截断整条通道。
        """
        for restrict in ("public", "private"):
            offset = None
            stale = 0
            for page in range(1, max_pages + 1):
                kwargs = {"user_id": self.user_id, "restrict": restrict}
                if offset:
                    kwargs["offset"] = offset
                res = None
                try:
                    res = self.api.user_following(**kwargs)
                except Exception as e:
                    # 与 _iter_novel_pages 一致：瞬时故障重试一次，仍失败则本通道结束
                    self._wait()
                    try:
                        res = self.api.user_following(**kwargs)
                    except Exception as e2:
                        print(f"[警告] 拉取关注列表失败（{restrict} 第 {page} 页，本通道提前结束）："
                              f"{e} / {e2}")
                        res = None
                if res is None:
                    break
                previews = getattr(res, "user_previews", None) or []
                fresh = 0
                for p in previews:
                    u = (p or {}).get("user") or {}
                    uid = u.get("id")
                    if not uid or uid in seen:
                        continue
                    seen.add(uid)
                    got += 1
                    fresh += 1
                    yield u
                    if max_users and got >= max_users:
                        return
                self._wait()
                if fresh == 0:
                    stale += 1
                    if previews:
                        print(f"[提示] 关注列表 {restrict} 第 {page} 页全是已见过的作者"
                              f"（{len(previews)} 条），继续翻页")
                else:
                    stale = 0
                next_url = getattr(res, "next_url", None)
                if next_url:
                    try:
                        qs = self.api.parse_qs(next_url) or {}
                    except Exception:
                        break
                    offset = qs.get("offset")
                    if not offset:
                        print(f"[提示] 关注列表 {restrict} 第 {page} 页的 next_url 没有 offset，"
                              "无法继续翻页")
                        break
                    if not previews:
                        print(f"[提示] 关注列表 {restrict} 第 {page} 页返回空页但仍有 next_url，"
                              "按游标继续（接口瞬时抖动）")
                elif previews:
                    offset = int(offset or 0) + len(previews)
                else:
                    break  # 空页且没有 next_url：确实到底了
                if stale >= 2:
                    print(f"[提示] 关注列表 {restrict} 连续 2 页没有新作者，停止翻页")
                    break

    def series_first(self, series_id):
        """取系列的第一章（novel_series 接口），失败返回 None。

        App API 的 /v2/novel/series 直接回 novel_series_first_novel 与
        novel_series_detail.content_count，不必自己翻页找第一章。
        返回 {"first_novel_id", "first_title", "chapter_count"}。
        """
        res = self._call(self.api.novel_series, series_id)
        if res is None:
            return None
        first = getattr(res, "novel_series_first_novel", None) or {}
        detail = getattr(res, "novel_series_detail", None) or {}
        try:
            fid = int(first.get("id"))
        except (TypeError, ValueError):
            return None
        try:
            count = int(detail.get("content_count") or 0)
        except (TypeError, ValueError):
            count = 0
        return {"first_novel_id": fid,
                "first_title": first.get("title") or "",
                "chapter_count": count}

    def novel_series_id(self, novel_id):
        """查某部作品所属的 series_id（novel_detail），失败或无系列返回 None。

        老库的 novels.series_id 是后加的列，历史行为 NULL；出报告时按需补一次。
        """
        res = self._call(self.api.novel_detail, novel_id)
        if res is None:
            return None
        series = (getattr(res, "novel", None) or {}).get("series") or {}
        try:
            return int(series["id"]) if series.get("id") else None
        except (TypeError, ValueError):
            return None

    def user_novels(self, user_id, max_pages=3, channel="follow_backfill"):
        """迭代某个作者的全部小说（user_novels），最新在前。

        novel_follow 只给"新作"，这里补上作者的历史旧作；语言/字数过滤与其它
        抓取通道一致（收藏作品不受影响，由调用方按 is_bookmarked 判正样本）。
        channel 只用于跳过明细的来源标注（回溯=follow_backfill / 同作者=author）。
        """
        yield from self._iter_novel_pages(
            self.api.user_novels, max_pages, fixed={"user_id": user_id},
            cursor=_offset_cursor(), lang_filter=self.only_chinese,
            channel=channel, min_length=self.min_text_length,
            min_length_series=self.min_text_length_series)

    def author_novels(self, user_id, max_pages=2):
        """同作者候选通道：翻某位作者最近的作品（候选⑦）。

        与 user_novels 的差别只在跳过明细的来源标注（author），
        便于事后核对"这条候选是哪个通道捞的"。
        """
        yield from self.user_novels(user_id, max_pages=max_pages, channel="author")

    def peer_users(self, max_users=20, max_pages=3):
        """迭代「口味相近的用户」（user_recommended 的 user_previews）。

        这是同好收藏通道（候选⑧）的第一步：Pixiv 按你的收藏/浏览行为推荐的用户。
        下一步用 peer_bookmarks 拉他们的公开小说收藏。

        与推荐流（novel_recommended）的区别是证据来源完全不同：推荐流是
        "算法猜你喜欢"，而同好收藏是"另一个跟你口味相近的人亲手收藏过"——
        实测后者捞到的作品收藏数中位 1366（推荐流 517），且 81% 库里没见过。

        max_users=0 表示不限（仍受 max_pages 保护）。
        """
        seen, offset = set(), None
        for _ in range(max_pages):
            kwargs = {}
            if offset:
                kwargs["offset"] = offset
            try:
                res = self.api.user_recommended(**kwargs)
            except Exception as e:
                # 与其它通道一致：瞬时故障重试一次，仍失败则本通道结束
                self._wait()
                try:
                    res = self.api.user_recommended(**kwargs)
                except Exception as e2:
                    print(f"[警告] 拉取同好用户失败（本通道提前结束）：{e} / {e2}")
                    break
            previews = getattr(res, "user_previews", None) or []
            fresh = 0
            for p in previews:
                u = (p or {}).get("user") or {}
                uid = u.get("id")
                if not uid or uid in seen:
                    continue
                seen.add(uid)
                fresh += 1
                yield u
                if max_users and len(seen) >= max_users:
                    return
            self._wait()
            next_url = getattr(res, "next_url", None)
            if not next_url:
                break
            try:
                offset = (self.api.parse_qs(next_url) or {}).get("offset")
            except Exception:
                break
            if not offset or fresh == 0:
                break

    def peer_bookmarks(self, user_id, max_pages=1):
        """迭代某位同好用户的**公开**小说收藏（同好收藏通道，候选⑧）。

        只能用 restrict="public"：私密收藏对他人不可见。
        `tag` 参数对**他人**无效（实测恒返回 0 部），所以语言过滤只能拉到
        全量后自己按 only_chinese 判（由 _iter_novel_pages 统一处理）。
        翻页游标是 max_bookmark_id（在 next_url 里），_iter_novel_pages 会自动跟随。
        """
        yield from self._iter_novel_pages(
            self.api.user_bookmarks_novel, max_pages,
            fixed={"user_id": user_id, "restrict": "public"},
            lang_filter=self.only_chinese, channel="peer",
            min_length=self.min_text_length,
            min_length_series=self.min_text_length_series)

    def series_novels(self, series_id, max_pages=5):
        """迭代某个系列的全部章节（系列续章通道，候选⑨）。

        novel_series 的翻页游标是 last_order（在 next_url 里），
        由 _iter_novel_pages 自动跟随；返回体里没有 order 字段，
        所以不能靠 cursor 兜底，只能依赖 next_url。
        """
        yield from self._iter_novel_pages(
            self.api.novel_series, max_pages,
            fixed={"series_id": series_id},
            lang_filter=self.only_chinese, channel="series",
            min_length=self.min_text_length,
            min_length_series=self.min_text_length_series)

    def new_novels(self, max_pages=10):
        """迭代全站最新小说（novel_new）——新作候选来源（偏新，注意时间混淆）。

        novel_new 不带 next_url，靠 max_novel_id 游标翻页，故传入 cursor。
        """
        yield from self._iter_novel_pages(
            self.api.novel_new, max_pages, cursor=_min_id_cursor,
            lang_filter=self.only_chinese, channel="new",
            min_length=self.min_text_length,
            min_length_series=self.min_text_length_series)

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
            min_length=self.min_text_length,
            min_length_series=self.min_text_length_series)
