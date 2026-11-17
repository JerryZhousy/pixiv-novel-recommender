"""抓取准入过滤：中文语言 + 最低字数，抓取阶段只保留合格作品，其余不入库。

语言判定（collect.only_chinese）：Pixiv 是日本平台，推荐流、全站新作与标签搜索
会混入大量日文作品；本工具的用户只读中文，故在入库前按标题与简介判定语言。
判定的核心依据是**平假名**：日文句子离不开助词与送假名（は・が・の・です・した…），
正文平假名占「平假名+片假名+汉字」的比例通常远高于 0.3；而中文最多在引用日文原名时
带出少量假名（「鬼滅の刃」「ヒロアカ」），占比远低于该值。

字数判定（collect.min_text_length，默认 1000）：接口返回的 text_length（即 Pixiv
页面显示的「字数」）低于阈值的**单篇**作品不入库；**系列作品不看字数**——系列里
的一章可能只有几百字，按单章砍掉会直接断掉追更。字数为 0 或缺失（个别网页接口
没有该字段）视为未知——宁可放过也不误杀。两项过滤相互独立（关掉中文过滤后字数
过滤仍然生效）。

  - 标题+简介里没有任何汉字和假名 → 英文/韩文等其它语言，丢弃
    （标题简介全空、无法判定的保留——正常作品必有标题，这条只为防御异常数据）；
  - 标题里平假名 ≥ 2 个 → 日文，丢弃；标题里平假名与片假名同时出现 → 日文，丢弃；
  - 平假名占比 ≥ 0.25 → 日文，丢弃；
  - 片假名为主（假名合计占比 ≥ 0.5，如纯片假名标题）→ 非中文，丢弃；
  - 标签里有明确的中文标记（中文 / 中国語 / Chinese…）→ 直接判为中文，
    压过上面所有假名规则；
  - 字数已知且低于 min_text_length，且**不属于任何系列** → 短篇，丢弃；
  - 其余 → 保留。

**标题假名规则**（`_title_looks_japanese`）：比例规则要求分母够大，而新作采样里
大量作品的简介是空的（实测 new_recent 通道 22% 没有简介），只剩一个短标题——
日文标题常是「漢語」堆叠（「人間牧場・慧音の一日」「あるTS兵の誕生」），
按比例算平假名占比只有 0.1~0.2，会被当成中文放进来。中文标题几乎不含平假名
（已收藏的 5605 部里 93.9% 一个平假名都没有），所以只要标题里出现 ≥2 个平假名，
或平假名与片假名同时出现，就可以判为日文，与简介长度无关。

判定不用标签——中文同人也常挂日文系列标签，标签语言不代表作品语言。**唯一例外**
是中文社区自己打的语种标记（`中文` / `中国語` / `Chinese` 等，见 `_CN_TAG_MARKERS`）：
它只在"判为日文"之后用来**翻案**，不会把中文判成日文——中文作者爱用日文原题
（「甘い甘いキス100％」），但会挂 `中文` 标签，这类作品不能被假名规则误杀。
已收藏的作品无条件保留（keep_novel）：收藏是用户自己的显式正样本，语言与字数无关；
各采集通道里已收藏的作品同样保留，避免破坏「收藏=正样本」的标签语义。

被过滤的作品明细（标题/作者/判定依据）写入 data/skipped_lang.json 供人工复核
误判；明细记录是纯辅助功能，失败只警告，绝不影响采集主流程。
"""
import json
import re
from datetime import datetime

from . import features, settings
from .files import atomic_write_text

SKIP_FILENAME = "skipped_lang.json"

_HIRAGANA_RE = re.compile("[\u3041-\u309f]")
_KATAKANA_RE = re.compile("[\u30a0-\u30ff\u31f0-\u31ff\uff66-\uff9f]")
_HAN_RE = re.compile(
    "[\u2e80-\u2eff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\U00020000-\U0002fa1f]")
# 平假名占比达到该值判为日文（日文正文通常 ≥0.35，中文引用日文原名远低于此）
_HIRAGANA_RATIO_JP = 0.25
# 假名（平+片）合计占比达到该值判为非中文（纯片假名标题/外来语标题等）
_KANA_RATIO_FOREIGN = 0.5
# 标题里平假名达到该个数即判日文。中文标题基本不含平假名，取 2 是给
# 「鬼滅の刃」「東京の……」这类**引用日文原名**留出 1 个的余量
_TITLE_HIRAGANA_JP = 2
# 中文社区自己打的语种标记：命中即翻案（只在"已判日文"之后使用，见 is_chinese）
_CN_TAG_MARKERS = frozenset({
    "中文", "中国语", "中國語", "中国語", "Chinese", "chinese",
    "中文小说", "中文小說", "中文同人", "中文原創", "中文原创",
})


def _text_length(n):
    """作品字数（App-API 的 text_length 字段）；缺失或非法返回 0（= 未知）。"""
    try:
        return int(n.get("text_length") or 0)
    except (TypeError, ValueError):
        return 0


def _has_cn_tag(n):
    """作品标签里是否有中文社区的语种标记（`中文` / `中国語` / `Chinese`…）。

    兼容两种形态：App-API 的 `[{"name": ...}, ...]` 与库内已拆好的字符串列表。
    """
    for t in (n.get("tags") or ()):
        name = t.get("name") if isinstance(t, dict) else t
        if name and str(name).strip() in _CN_TAG_MARKERS:
            return True
    return False


def _title_looks_japanese(title):
    """标题假名规则：中文标题几乎不含平假名，日文标题即使全是漢語也会带送假名/助词。

    返回 True 表示**标题本身已足以判为日文**（不看简介、不看比例）。
    只判"是日文"，判不了"是中文"——没过这条的仍交给比例规则。
    """
    hira = len(_HIRAGANA_RE.findall(title))
    if hira >= _TITLE_HIRAGANA_JP:
        return True
    # 平假名与片假名同时出现：中文标题里几乎不会两种假名并存
    return hira >= 1 and bool(_KATAKANA_RE.search(title))


def is_chinese(n):
    """按标题+简介（+ 中文语种标签）判定是否中文作品。

    n 为 App-API 风格 dict（含 title/caption/tags），也接受库里读出来的行。
    顺序：中文语种标签翻案 → 标题假名规则 → 比例规则（标题+简介）。
    """
    title = str(n.get("title") or "")
    caption = str(n.get("caption") or "")
    text = f"{title}\n{caption}"
    hira = len(_HIRAGANA_RE.findall(text))
    kata = len(_KATAKANA_RE.findall(text))
    han = len(_HAN_RE.findall(text))
    cjk = hira + kata + han
    if cjk == 0:
        # 无汉字假名：有实际内容视为英文/韩文等外文；全空则无法判定，保留
        return not (title.strip() or caption.strip())
    jp = (hira / cjk >= _HIRAGANA_RATIO_JP          # 平假名密布：日文正文
          or (hira + kata) / cjk >= _KANA_RATIO_FOREIGN  # 片假名为主：日文/外来语
          or _title_looks_japanese(title))          # 短标题、简介为空时的兜底
    if not jp:
        return True
    # 已判日文，但作品自己挂了中文语种标签：作者用日文原题、正文是中文，翻案
    return _has_cn_tag(n)


def _lang_reason(n):
    """语言丢弃分支的说明（与 is_chinese 的各条丢弃分支一一对应）。"""
    title = str(n.get("title") or "")
    caption = str(n.get("caption") or "")
    text = f"{title}\n{caption}"
    hira = len(_HIRAGANA_RE.findall(text))
    kata = len(_KATAKANA_RE.findall(text))
    han = len(_HAN_RE.findall(text))
    cjk = hira + kata + han
    if cjk == 0:
        return "无汉字假名（英文/韩文等）"
    if hira / cjk >= _HIRAGANA_RATIO_JP:
        return f"平假名占比 {hira / cjk:.2f} ≥ {_HIRAGANA_RATIO_JP}"
    if (hira + kata) / cjk >= _KANA_RATIO_FOREIGN:
        return f"假名合计占比 {(hira + kata) / cjk:.2f} ≥ {_KANA_RATIO_FOREIGN}"
    th = len(_HIRAGANA_RE.findall(title))
    if th >= _TITLE_HIRAGANA_JP:
        return f"标题含 {th} 个平假名（≥{_TITLE_HIRAGANA_JP}）"
    return "标题平假名与片假名混用"


def keep_novel(n, only_chinese=True, min_text_length=0, min_text_length_series=0):
    """入库/展示判定：已收藏的无条件保留；其余必须是中文（only_chinese）且字数
    达标（min_text_length>0 时启用）。两项过滤相互独立，字数未知不误杀。

    **系列作品默认不受字数过滤**：系列里的一章可能只有几百字，但整部作品很长，按单章
    字数砍掉会直接断掉追更（推荐里命中的常是系列中间某章）。语言过滤对系列照常生效
    ——它判的是"这门语言你读不读"，与篇幅无关。

    min_text_length_series 是给系列的**可选**下限（默认 0 = 完全不筛）：
    系列里也有「作者的话」「新书公告」这种几十字的占位章，想看干净一点可以设 300。
    """
    if bool(n.get("is_bookmarked")):
        return True
    if only_chinese and not is_chinese(n):
        return False
    tl = _text_length(n) if (min_text_length or min_text_length_series) else 0
    if tl:
        if features.is_series_novel(n):
            if min_text_length_series and tl < int(min_text_length_series):
                return False
        elif min_text_length and tl < min_text_length:
            return False
    return True


def skip_reason(n, only_chinese=True, min_text_length=0, min_text_length_series=0):
    """复算丢弃依据，返回简短中文说明（与 keep_novel 的丢弃分支一一对应）。"""
    if only_chinese and not is_chinese(n):
        return _lang_reason(n)
    tl = _text_length(n)
    if tl and features.is_series_novel(n):
        if min_text_length_series and tl < int(min_text_length_series):
            return f"字数 {tl} < {min_text_length_series}（系列占位章）"
    elif tl and min_text_length and tl < min_text_length:
        return f"字数 {tl} < {min_text_length}（单篇）"
    return "未知依据（过滤判定与说明复算不一致，请反馈）"


def record_skipped(n, channel="", run_id="", only_chinese=True, min_text_length=0,
                   min_text_length_series=0):
    """把被过滤（语言/字数）的作品记入 data/skipped_lang.json，供人工复核误判。

    同一作品跨通道/批次去重合并（times 累加、channels/runs 并集），避免清单里
    反复出现同一条；读写失败只打警告——明细是锦上添花，不能拖垮采集。
    """
    try:
        try:
            novel_id = int(n["id"])
        except (KeyError, TypeError, ValueError):
            return  # 无 id 无法生成链接，跳过记录
        now = datetime.now().isoformat(timespec="seconds")
        path = settings.DATA_DIR / SKIP_FILENAME
        works = []
        if path.exists():
            try:
                loaded = json.loads(path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict) and isinstance(loaded.get("works"), list):
                    works = loaded["works"]
            except (OSError, ValueError):
                print(f"[警告] {path} 读取失败，将重建该文件")
        title = str(n.get("title") or "")
        caption = str(n.get("caption") or "")
        user = n.get("user") or {}
        entry = next((w for w in works if w.get("novel_id") == novel_id), None)
        if entry is None:
            entry = {
                "novel_id": novel_id,
                "title": title,
                "user_id": user.get("id"),
                "user_name": user.get("name"),
                "url": f"https://www.pixiv.net/novel/show.php?id={novel_id}",
                "caption_excerpt": caption[:120],
                "reason": skip_reason(n, only_chinese=only_chinese,
                                      min_text_length=min_text_length,
                                      min_text_length_series=min_text_length_series),
                "channels": [],
                "runs": [],
                "times": 0,
                "first_skipped_at": now,
            }
            works.append(entry)
        entry["title"] = title
        entry["caption_excerpt"] = caption[:120]
        entry["user_id"] = user.get("id")
        entry["user_name"] = user.get("name")
        entry["reason"] = skip_reason(n, only_chinese=only_chinese,
                                      min_text_length=min_text_length,
                                      min_text_length_series=min_text_length_series)
        chans = set(entry.get("channels") or [])
        if channel:
            chans.add(channel)
        entry["channels"] = sorted(chans)
        runs = entry.get("runs") or []
        if run_id and run_id not in runs:
            runs.append(run_id)
        entry["runs"] = runs
        entry["times"] = int(entry.get("times") or 0) + 1
        entry["last_skipped_at"] = now
        works.sort(key=lambda w: str(w.get("last_skipped_at") or ""), reverse=True)
        atomic_write_text(
            path,
            json.dumps({"updated_at": now, "works": works},
                       ensure_ascii=False, indent=2))
    except Exception as e:
        print(f"[警告] 记录语言过滤跳过明细失败：{e}")


def filter_feed(items, channel="history", run_id="", only_chinese=True,
                min_text_length=0, min_text_length_series=0):
    """生成器包装：按抓取准入规则（中文 + 最低字数）跳过不合格作品并逐条记明细，
    耗尽时分类打印跳过数量（调用方需完整消费）。"""
    skipped_lang = 0
    skipped_len = 0
    for n in items:
        if keep_novel(n, only_chinese=only_chinese, min_text_length=min_text_length,
                      min_text_length_series=min_text_length_series):
            yield n
        else:
            if only_chinese and not is_chinese(n):
                skipped_lang += 1
            else:
                skipped_len += 1
            record_skipped(n, channel=channel, run_id=run_id,
                           only_chinese=only_chinese,
                           min_text_length=min_text_length,
                           min_text_length_series=min_text_length_series)
    if skipped_lang:
        print(f"[语言过滤] 跳过 {skipped_lang} 部非中文作品（collect.only_chinese），"
              f"明细见 data/{SKIP_FILENAME}")
    if skipped_len:
        print(f"[字数过滤] 跳过 {skipped_len} 部不足 {min_text_length} 字的单篇作品"
              f"（collect.min_text_length；系列作品不受限），"
              f"明细见 data/{SKIP_FILENAME}")
