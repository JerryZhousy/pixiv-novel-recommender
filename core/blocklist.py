"""打分页可写的标签屏蔽名单（data/blocked_tags.yaml）。

config.yaml 的 `recommend.blocked_tags` 是用户手写的名单（只读）；本模块管理的是
报告页「🏷」按钮点选的补充名单，两者在 `recommend.resolve_blocked_tags` 里合并生效。
文件就是一个 YAML 字符串列表，便于用户直接编辑或删除。
"""
from pathlib import Path

from . import settings

FILENAME = "blocked_tags.yaml"


def path(p=None):
    return Path(p) if p else settings.DATA_DIR / FILENAME


def load(p=None):
    """读取补充屏蔽名单；文件不存在或损坏时返回 []。"""
    import yaml

    f = path(p)
    if not f.exists():
        return []
    try:
        data = yaml.safe_load(f.read_text(encoding="utf-8"))
    except Exception:
        return []
    if not isinstance(data, list):
        return []
    out = []
    for t in data:
        t = str(t).strip()
        if t and t not in out:
            out.append(t)
    return out


def _save(tags, p=None):
    import yaml

    f = path(p)
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(yaml.safe_dump(list(tags), allow_unicode=True, sort_keys=False),
                 encoding="utf-8")


def update(add=None, remove=None, p=None):
    """增删屏蔽标签（去重保序），返回更新后的完整名单。"""
    tags = load(p)
    for t in add or []:
        t = str(t).strip()
        if t and t not in tags:
            tags.append(t)
    drop = {str(t).strip() for t in (remove or [])}
    tags = [t for t in tags if t not in drop]
    _save(tags, p)
    return tags
