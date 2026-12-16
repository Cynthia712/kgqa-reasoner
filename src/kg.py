# -*- coding: utf-8 -*-
"""知识图谱加载与索引。

MetaQA 电影知识图谱：43 234 个实体、9 种关系、134 741 个三元组。
为支持反向遍历，构建正向与反向（以 ~ 前缀标记）两套邻接表。
"""
from __future__ import annotations

import pickle
from collections import defaultdict
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "data"

RELATIONS = [
    "starred_actors",
    "has_tags",
    "written_by",
    "release_year",
    "directed_by",
    "has_genre",
    "in_language",
    "has_imdb_rating",
    "has_imdb_votes",
]

# 关系值域类型（定义域统一为 movie），用于约束路径的合法性
RANGE_TYPE = {
    "starred_actors": "person",
    "written_by": "person",
    "directed_by": "person",
    "release_year": "year",
    "has_genre": "genre",
    "has_tags": "tag",
    "in_language": "language",
    "has_imdb_rating": "rating",
    "has_imdb_votes": "votes",
}


def rev(r: str) -> str:
    return r if r.startswith("~") else "~" + r


class KnowledgeGraph:
    """稀疏邻接表存储，支持 O(1) 取某实体的所有出边。"""

    def __init__(self, triples):
        self.out = defaultdict(list)   # 实体 -> [(关系, 尾实体)]
        self.inn = defaultdict(list)   # 实体 -> [(关系, 头实体)]
        self.deg = defaultdict(int)    # 无向度，用于启发式分母
        for h, r, t in triples:
            self.out[h].append((r, t, False))
            self.inn[t].append((r, h, True))
            self.deg[h] += 1
            self.deg[t] += 1
        self.entities = set(self.out) | set(self.inn)
        # 实体类型：出现在关系值域一侧的实体（一部电影也可能同时是"实体"）
        self.type = {}
        for h, r, t in triples:
            self.type.setdefault(t, RANGE_TYPE[r])
        self.max_deg = max(self.deg.values()) if self.deg else 1

    def entity_type(self, entity: str) -> str:
        return self.type.get(entity, "movie")

    def neighbors(self, entity, relation):
        """按有向关系取邻居；~rel 表示反向。"""
        if relation.startswith("~"):
            base = relation[1:]
            return [h for (r, h, flag) in self.inn.get(entity, []) if r == base and flag]
        return [t for (r, t, flag) in self.out.get(entity, []) if r == relation and not flag]


def load_kg(path: Path = DATA / "kb.txt", cache: bool = True) -> KnowledgeGraph:
    cache_path = DATA / "kg_triples.pkl"
    triples = None
    if cache and cache_path.exists():
        with open(cache_path, "rb") as f:
            triples = pickle.load(f)
    if triples is None:
        triples = []
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.rstrip("\n")
                if not line:
                    continue
                h, r, t = line.split("|")
                triples.append((h, r, t))
        if cache:
            with open(cache_path, "wb") as f:
                pickle.dump(triples, f, protocol=4)
    return KnowledgeGraph(triples)


def load_qa(hop: str, split: str = "test", data_dir: Path = DATA):
    """读取问答对，返回 [(问题, 主体实体或None, 答案集合)]。"""
    import re
    path = data_dir / hop / f"qa_{split}.txt"
    items = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line:
                continue
            q, ans = line.split("\t")
            m = re.findall(r"\[(.*?)\]", q)
            head = m[0] if m else None
            items.append((q, head, set(a for a in ans.split("|") if a)))
    return items


if __name__ == "__main__":
    kg = load_kg()
    print(f"实体 {len(kg.entities)}，关系 {len(RELATIONS)}，"
          f"平均出度 {sum(kg.deg.values())/len(kg.deg):.2f}")
    qa = load_qa("3-hop", "test")
    print("3-hop 测试样本", len(qa), "示例：", qa[0][0], "|", qa[0][1], "|", list(qa[0][2])[:3])
