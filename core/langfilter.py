"""中文语言过滤：抓取阶段只保留中文作品，日文等非中文不入库。

Pixiv 是日本平台，推荐流、全站新作与标签搜索会混入大量日文作品；本工具的用户
只读中文，故在入库前按标题与简介判定语言。判定的核心依据是**平假名**：
日文句子离不开助词与送假名（は・が・の・です・した…），正文平假名占
「平假名+片假名+汉字」的比例通常远高于 0.3；而中文最多在引用日文原名时
带出少量假名（「鬼滅の刃」「ヒロアカ」），占比远低于该值。

  - 标题+简介里没有任何汉字和假名 → 英文/韩文等其它语言，丢弃
    （标题简介全空、无法判定的保留——正常作品必有标题，这条只为防御异常数据）；
  - 平假名占比 ≥ 0.25 → 日文，丢弃；
  - 片假名为主（假名合计占比 ≥ 0.5，如纯片假名标题）→ 非中文，丢弃；
  - 其余 → 视为中文，保留。

判定不用标签——中文同人也常挂日文系列标签，标签语言不代表作品语言。
已收藏的作品无条件保留（keep_novel）：收藏是用户自己的显式正样本，语言无关；
各采集通道里已收藏的作品同样保留，避免破坏「收藏=正样本」的标签语义。

被过滤的作品明细（标题/作者/判定依据）写入 data/skipped_lang.json 供人工复核
误判；明细记录是纯辅助功能，失败只警告，绝不影响采集主流程。
"""
import json
import re
from datetime import datetime

from . import settings

SKIP_FILENAME = "skipped_lang.json"

_HIRAGANA_RE = re.compile("[\u3041-\u309f]")
_KATAKANA_RE = re.compile("[\u30a0-\u30ff\u31f0-\u31ff\uff66-\uff9f]")
_HAN_RE = re.compile(
    "[\u2e80-\u2eff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\U00020000-\U0002fa1f]")
# 平假名占比达到该值判为日文（日文正文通常 ≥0.35，中文引用日文原名远低于此）
_HIRAGANA_RATIO_JP = 0.25
# 假名（平+片）合计占比达到该值判为非中文（纯片假名标题/外来语标题等）
_KANA_RATIO_FOREIGN = 0.5


def is_chinese(n):
    """按标题+简介判定是否中文作品。n 为 App-API 风格 dict（含 title/caption）。"""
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
    if hira / cjk >= _HIRAGANA_RATIO_JP:
        return False  # 平假名密布：日文正文
    if (hira + kata) / cjk >= _KANA_RATIO_FOREIGN:
        return False  # 片假名为主：日文标题/外来语标题等
    return True


def keep_novel(n):
    """入库/展示判定：已收藏的无条件保留，其余必须是中文。"""
    return bool(n.get("is_bookmarked")) or is_chinese(n)


def skip_reason(n):
    """复算丢弃依据，返回简短中文说明（与 is_chinese 的三条丢弃分支一一对应）。"""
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
    return f"假名合计占比 {(hira + kata) / cjk:.2f} ≥ {_KANA_RATIO_FOREIGN}"


def record_skipped(n, channel="", run_id=""):
    """把被语言过滤跳过的作品记入 data/skipped_lang.json，供人工复核误判。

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
                "reason": skip_reason(n),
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
        entry["reason"] = skip_reason(n)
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
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps({"updated_at": now, "works": works},
                       ensure_ascii=False, indent=2),
            encoding="utf-8")
    except Exception as e:
        print(f"[警告] 记录语言过滤跳过明细失败：{e}")


def chinese_only(items, channel="history", run_id=""):
    """生成器包装：跳过非中文作品并逐条记明细，耗尽时打印跳过数量（调用方需完整消费）。"""
    skipped = 0
    for n in items:
        if keep_novel(n):
            yield n
        else:
            skipped += 1
            record_skipped(n, channel=channel, run_id=run_id)
    if skipped:
        print(f"[语言过滤] 跳过 {skipped} 部非中文作品（collect.only_chinese），"
              f"明细见 data/{SKIP_FILENAME}")
