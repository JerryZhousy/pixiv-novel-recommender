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
"""
import re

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


def chinese_only(items):
    """生成器包装：跳过非中文作品，耗尽时打印跳过数量（调用方需完整消费）。"""
    skipped = 0
    for n in items:
        if keep_novel(n):
            yield n
        else:
            skipped += 1
    if skipped:
        print(f"[语言过滤] 跳过 {skipped} 部非中文作品（collect.only_chinese）")
