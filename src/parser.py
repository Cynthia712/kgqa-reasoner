# -*- coding: utf-8 -*-
"""问题解析：实体链接、关系线索打分、类型约束下的路径假设生成。

设计要点
--------
1. 实体链接：优先使用 MetaQA 的括号标注，其次退化为实体词典上的最长 n-gram 匹配；
2. 关系线索：为 9 种关系维护线索词表，以 IDF 加权匹配，得到每个关系的原始相关度；
3. 结构先验：same / share / also / co- 等回指标记提示"去—回"型结构；
4. 类型约束：路径必须满足 电影→(值域类型)→电影→… 的类型签名，从而把 18^3 的
   关系序列空间压缩到数十条合法链，既降复杂度也避免语义上无意义的路径。
"""
from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Dict, List, Sequence, Tuple

from src.kg import RANGE_TYPE, RELATIONS, KnowledgeGraph, rev

TOKEN_RE = re.compile(r"[A-Za-z]+")

STOPWORDS = set("""a an the of in on at is are was were be been being did does do for to that this these those
with by and or but if then than as from who whom whose what which when where why how all any some
movie movies film films show shows name names people person list tell me give find there their them they
it its his her he she i you we us our s t also same share shared co both other another
""".split())

CUES: Dict[str, List[str]] = {
    "starred_actors": ["act", "acted", "acting", "actor", "actors", "actress", "actresses", "star", "starred",
                       "stars", "starring", "appear", "appears", "appeared", "appearing", "cast", "role",
                       "roles", "play", "played", "perform", "performed"],
    "directed_by": ["direct", "directed", "director", "directors", "directs", "directing", "helm", "helmed",
                    "filmmaker"],
    "written_by": ["write", "writer", "writers", "written", "wrote", "writing", "screenplay", "script",
                   "scripts", "author", "authored", "pen"],
    "release_year": ["year", "years", "release", "released", "releases", "date", "dates", "when", "premiere",
                     "premiered"],
    "has_genre": ["genre", "genres", "type", "types", "kind", "kinds", "category", "categories"],
    "has_tags": ["tag", "tags", "about", "topic", "topics", "keyword", "keywords", "plot", "plots",
                 "theme", "themes", "subject"],
    "in_language": ["language", "languages", "tongue", "spoken"],
    "has_imdb_rating": ["rating", "ratings", "score", "scores", "rated", "imdb", "rank"],
    "has_imdb_votes": ["vote", "votes", "voted", "voters", "popularity", "popular"],
}

RETURN_MARKERS = {"same", "share", "shared", "also", "co", "both", "other", "another"}


@dataclass
class Query:
    text: str
    tokens: List[str]
    head: str | None
    head_type: str
    rel_scores: Dict[str, float]          # 归一化到 [0,1]
    rel_raw: Dict[str, float]             # 原始 IDF 加权分
    cue_mass: float                       # 线索总质量，供启发函数使用
    return_hint: bool
    cue_pos: Dict[str, int] = field(default_factory=dict)   # 各关系线索在问句中的位置
    chains: List[Tuple[str, ...]] = field(default_factory=list)
    chain_scores: Dict[Tuple[str, ...], float] = field(default_factory=dict)


class Parser:
    def __init__(self, kg: KnowledgeGraph):
        self.kg = kg
        self.entities = kg.entities
        df = Counter()
        for words in CUES.values():
            for w in set(words):
                df[w] += 1
        self.idf = {w: math.log(len(CUES) / (1 + df[w])) + 1.0 for w in df}
        self._entity_lower = {e.lower(): e for e in self.entities}

    # ---------- 实体链接 ----------
    def link_entity(self, question: str) -> tuple[str | None, str | None]:
        m = re.search(r"\[(.*?)\]", question)
        if m:
            span = m.group(1)
            if span in self.entities:
                return span, m.group(0)
            cand = self._longest_entity_match(span)
            return cand or span, m.group(0)
        return self._longest_entity_match(question), None

    def _longest_entity_match(self, text: str):
        words = TOKEN_RE.findall(text)
        for n in range(min(6, len(words)), 0, -1):
            for i in range(len(words) - n + 1):
                span = " ".join(words[i:i + n]).lower()
                if span in self._entity_lower:
                    return self._entity_lower[span]
        return None

    # ---------- 关系线索 ----------
    def score_relations(self, tokens: List[str]) -> Dict[str, float]:
        raw = {}
        for rel, words in CUES.items():
            raw[rel] = sum(self.idf.get(w, 1.0) for w in set(tokens) if w in words)
        top = max(raw.values()) if raw else 0.0
        if top <= 0:
            return {r: 0.0 for r in RELATIONS}
        return {r: v / top for r, v in raw.items()}

    def parse(self, question: str, max_depth: int = 3, weights: Dict[str, float] | None = None) -> Query:
        head, span = self.link_entity(question)
        body = question.replace(span, " ") if span else question
        tokens = [w.lower() for w in TOKEN_RE.findall(body)]
        rel_scores = self.score_relations(tokens)
        if weights:
            rel_scores = {r: min(1.5, v * weights.get(r, 1.0)) for r, v in rel_scores.items()}
        rel_raw = {r: max(v, 0.0) for r, v in rel_scores.items()}
        cue_pos = {}
        for rel, words in CUES.items():
            idx = [i for i, t in enumerate(tokens) if t in words]
            cue_pos[rel] = min(idx) if idx else 999
        q = Query(text=question, tokens=tokens, head=head,
                  head_type=self.kg.entity_type(head) if head else "movie",
                  rel_scores=rel_scores, rel_raw=rel_raw, cue_mass=sum(rel_raw.values()) or 1.0,
                  return_hint=bool(set(tokens) & RETURN_MARKERS), cue_pos=cue_pos)
        q.chains = self.gen_chains(q, max_depth)
        q.chain_scores = {c: self.chain_score(q, c) for c in q.chains}
        return q

    # ---------- 类型合法的路径假设 ----------
    def valid_actions(self, entity: str) -> List[Tuple[str, str, List[str]]]:
        """返回 (动作, 下一实体类型, 邻居列表)。动作以关系名表示，反向关系加 ~ 前缀。"""
        et = self.kg.entity_type(entity)
        actions = []
        if et == "movie":
            for rel in RELATIONS:
                nb = self.kg.neighbors(entity, rel)
                if nb:
                    actions.append((rel, RANGE_TYPE[rel], nb))
        else:
            for rel, rng in RANGE_TYPE.items():
                if rng != et:
                    continue
                nb = self.kg.neighbors(entity, rev(rel))
                if nb:
                    actions.append((rev(rel), "movie", nb))
        return actions

    def gen_chains(self, q: Query, max_depth: int = 3, keep: int = 20) -> List[Tuple[str, ...]]:
        """在类型约束的关系序列空间中枚举候选链，按"线索覆盖 + 路径可信度"排序。"""
        if not q.head:
            return []
        candidates: List[Tuple[str, ...]] = []

        def dfs(etype: str, prefix: Tuple[str, ...]):
            if prefix:
                candidates.append(prefix)
            if len(prefix) >= max_depth:
                return
            rels = RELATIONS if etype == "movie" else [rev(r) for r, t in RANGE_TYPE.items() if t == etype]
            for r in rels:
                base = r.strip("~")
                if q.rel_scores[base] <= 0:
                    continue
                if prefix and prefix[-1] == r:
                    continue
                nxt = RANGE_TYPE[base] if not r.startswith("~") else "movie"
                dfs(nxt, prefix + (r,))

        dfs(q.head_type, ())
        candidates.sort(key=lambda c: -self.chain_score(q, c))
        return candidates[:keep]

    def chain_score(self, q: Query, chain: Sequence[str]) -> float:
        """覆盖率 × 单步可信度（几何平均）× 线索顺序一致性 × 结构先验。"""
        covered = sum(q.rel_raw.get(r, 0.0) for r in {x.strip("~") for x in chain})
        coverage = min(1.0, covered / q.cue_mass)
        if chain:
            log_sum = sum(math.log(0.2 + q.rel_scores.get(r.strip("~"), 0.0)) for r in chain)
            plaus = math.exp(log_sum / len(chain))
        else:
            plaus = 0.0
        # 顺序一致性：链中关系在问句里出现的先后应与路径顺序基本一致
        pos = [q.cue_pos.get(r.strip("~"), 999) for r in chain]
        order = 1.0
        pairs = max(len(pos) - 1, 0)
        if pairs:
            good = sum(1 for i in range(len(pos) - 1) if pos[i] <= pos[i + 1] + 1)
            order = 0.55 + 0.45 * good / pairs
        n_rev = sum(1 for r in chain if r.startswith("~"))
        if n_rev >= 2:
            coverage *= 0.85
        has_return = any(chain[i].startswith("~") and chain[i].strip("~") == chain[i - 1].strip("~")
                         for i in range(1, len(chain)))
        if has_return:
            plaus *= 1.35 if q.return_hint else 0.65
        return coverage * plaus * order * (1.0 / (1.0 + 0.15 * (len(chain) - 1)))


if __name__ == "__main__":
    from src.kg import load_kg, load_qa
    kg = load_kg()
    p = Parser(kg)
    for hop in ["1-hop", "2-hop", "3-hop"]:
        qa = load_qa(hop, "dev")[:3]
        print(f"===== {hop}")
        for question, head, ans in qa:
            q = p.parse(question)
            top = sorted(q.chain_scores.items(), key=lambda x: -x[1])[:3]
            print("Q:", question)
            print("   head:", q.head, "| type:", q.head_type, "| cues:",
                  {k: round(v, 2) for k, v in q.rel_scores.items() if v > 0})
            print("   chains:", [(c, round(s, 3)) for c, s in top])
