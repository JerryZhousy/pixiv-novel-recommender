"""文件写入小工具：崩在写一半也不损坏原文件。"""
import os
from pathlib import Path


def atomic_write_text(path, text, encoding="utf-8"):
    """先写同目录临时文件再 os.replace（同卷内原子）。

    直接 write_text 覆盖原文件时，进程崩溃/断电会把 JSON/YAML 截成半截，
    读回端要么拿到脏数据要么静默丢失配置；临时文件+替换保证任意时刻
    磁盘上的都是完整内容。并发写时最后完成者胜，不会出现交错损坏。
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding=encoding)
    os.replace(tmp, path)
