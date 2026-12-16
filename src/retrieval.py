# -*- coding: utf-8 -*-
"""检索增强模块：把问题映射到训练集的"问题模板"，取回模板下的历史有效推理链作为对比证据。

作用
----
1. 处理语义上高度样板化的问题（"same/share/co-" 类结构），抑制路径假设的空间爆炸；
2. 为候选链提供"检索支持度"，与特征校准分数融合，降低幻觉型路径（答案看似合理但路径错）的概率；
3. 检索不到模板时自动退化为纯特征校准，保证鲁棒性。
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Dict, Tuple

ROOT = Path(__file__).resolve().parents[1]
INDEX_PATH = ROOT / "checkpoints" / "template_index.json"


def normalize(question: str) -> str:
    t = re.sub(r"\[[^\]]*\]", " <e> ", question.lower())
    t = re.sub(r"[^a-z0-9<>\s]", " ", t)
    return re.sub(r"\s+", " ", t).strip()


class TemplateIndex:
    def __init__(self, table: dict):
        self.table = table

    @classmethod
    def load(cls, path: Path = INDEX_PATH) -> "TemplateIndex":
        if not path.exists():
            return cls({})
        return cls(json.loads(path.read_text(encoding="utf-8")))

    def lookup(self, question: str, hop: str | None = None) -> Tuple[Dict[Tuple[str, ...], float], int]:
        """返回 ({链: 支持度}, 该模板的训练样本数)。hop 为空时跨跳数查找。"""
        tpl = normalize(question)
        hops = [hop] if hop else list(self.table.keys())
        for h in hops:
            bucket = self.table.get(h, {}).get(tpl)
            if bucket:
                n = max(bucket.get("__n__", 1), 1)
                dist = {tuple(k.split("|")): v / n for k, v in bucket.items() if k != "__n__"}
                return dist, n
        return {}, 0

    def dominant(self, question: str, hop: str | None = None):
        dist, n = self.lookup(question, hop)
        if not dist:
            return None, 0.0
        chain, sup = max(dist.items(), key=lambda kv: kv[1])
        return chain, sup
