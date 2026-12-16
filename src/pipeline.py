# -*- coding: utf-8 -*-
"""完整推理流水线：候选路径生成 → 特征校准 → 检索增强重排 → 证据门控 → 答案/拒答。

mode 取值
---------
- greedy / beam / astar / mcts : 经典启发式搜索（基线，只用问题线索）
- calib  : 启发式候选池 + 小样本特征校准重排（消融：无检索增强）
- harp   : 本文方法 = 特征校准 + 模板检索增强重排 + 证据覆盖率门控 + 低置信拒答
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Dict, List, Sequence, Tuple

from src.calibrate import Calibrator, chain_features, execute_chain
from src.kg import KnowledgeGraph
from src.parser import Parser, Query
from src.reasoner import Reasoner
from src.retrieval import TemplateIndex


@dataclass
class Answer:
    answers: List[str]
    chain: Tuple[str, ...]
    confidence: float
    abstained: bool
    nodes: int
    latency_ms: float
    trace: Dict = field(default_factory=dict)


DEFAULT_GATE = {"conf_thr": 0.45, "min_coverage": 0.55, "max_answers": 4000,
                "lambda_retr": 0.45, "use_calib": 1.0, "use_retr": 1.0}


class Pipeline:
    def __init__(self, kg: KnowledgeGraph, parser: Parser | None = None,
                 calibrator: Calibrator | None = None, index: TemplateIndex | None = None):
        self.kg = kg
        self.parser = parser or Parser(kg)
        self.reasoner = Reasoner(kg, self.parser)
        self.calibrator = calibrator
        self.index = index or TemplateIndex.load()

    def candidates(self, q: Query, question: str, gate: Dict) -> List[Tuple[Tuple[str, ...], float, float, List[str]]]:
        """候选链打分：[(chain, 融合分, 校准概率, 答案)]，按融合分降序。"""
        if not q.chains:
            return []
        head_deg = len(self.kg.out.get(q.head, [])) + len(self.kg.inn.get(q.head, []))
        dist, n_seen = self.index.lookup(question)
        use_calib = bool(gate.get("use_calib", 1.0))
        use_retr = bool(gate.get("use_retr", 1.0)) and bool(n_seen)
        rows = []
        for chain in q.chains:
            ans = execute_chain(self.kg, q.head, chain)
            if not ans or (len(ans) == 1 and q.head in ans):
                continue
            feat = chain_features(q, chain, len(ans), head_deg).reshape(1, -1)
            prob = float(self.calibrator.predict_proba(feat)[0]) if (self.calibrator and use_calib) \
                else q.chain_scores.get(chain, 0.0)
            retr = dist.get(chain, 0.0)
            rows.append([chain, prob, retr, ans])
        if not rows:
            return []
        if use_retr and use_calib:
            lam = float(gate.get("lambda_retr", 0.45))
            for r in rows:
                r[1] = (1 - lam) * r[1] + lam * r[2]
        elif use_retr:
            for r in rows:
                r[1] = 0.9 * r[2] + 0.1 * r[1]
        rows.sort(key=lambda x: -x[1])
        return [(r[0], r[1], r[1], r[3]) for r in rows]

    def answer(self, question: str, mode: str = "harp", params: Dict | None = None) -> Answer:
        t0 = time.perf_counter()
        gate = dict(DEFAULT_GATE)
        if params:
            gate.update({k: v for k, v in params.items() if k in gate})
        weights = (params or {}).get("weights")
        q = self.parser.parse(question, weights=weights)

        if mode in ("greedy", "beam", "astar", "mcts"):
            res = self.reasoner.run(q, mode, params or {})
            return Answer(answers=res.answers, chain=res.chain, confidence=float("nan"),
                          abstained=not res.answers, nodes=res.nodes,
                          latency_ms=res.latency_ms, trace={"strategy": mode})

        if mode == "calib":
            gate = dict(gate, use_retr=0.0)
        elif mode == "retr":
            gate = dict(gate, use_calib=0.0)

        rows = self.candidates(q, question, gate)
        if not rows:
            return Answer([], (), 0.0, True, 0, (time.perf_counter() - t0) * 1000,
                          trace={"strategy": mode, "reason": "no_candidate"})

        chain, score, prob, ans = rows[0]
        covered = min(1.0, sum(q.rel_raw.get(r.strip("~"), 0.0)
                               for r in {x.strip("~") for x in chain}) / q.cue_mass)
        abstained, reason = False, ""
        use_gate = bool(gate.get("use_gate", 1.0)) and mode in ("harp", "retr_gate")
        if use_gate:
            if covered < gate["min_coverage"]:
                abstained, reason = True, "low_coverage"
            elif score < gate["conf_thr"]:
                abstained, reason = True, "low_confidence"
            elif len(ans) > gate["max_answers"]:
                abstained, reason = True, "answer_too_broad"

        return Answer(answers=[] if abstained else sorted(ans), chain=chain, confidence=score,
                      abstained=abstained, nodes=len(rows),
                      latency_ms=(time.perf_counter() - t0) * 1000,
                      trace={"strategy": mode, "coverage": round(covered, 3), "prob": round(prob, 3),
                             "n_candidates": len(rows), "reason": reason,
                             "alternatives": [(list(c), round(p, 3), len(a)) for c, p, _, a in rows[1:4]]})
