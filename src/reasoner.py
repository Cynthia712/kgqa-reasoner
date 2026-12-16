# -*- coding: utf-8 -*-
"""在知识图谱上执行路径搜索：贪心链执行、集束搜索、A* 与蒙特卡洛树搜索。

搜索状态 = (当前实体, 已走关系序列, 已覆盖的关系线索, 深度)。
- 动作空间：受类型签名约束的合法出边（电影↔值域实体），且该关系在问题中有线索支撑；
- 路径得分：线索覆盖率 × 单步可信度 × 结构先验（去—回结构、深度折扣）；
- 目标：覆盖问题中全部显著线索；达不到时取覆盖率最高的部分解。
"""
from __future__ import annotations

import heapq
import math
import time
from dataclasses import dataclass, field
from typing import Dict, List, Sequence, Tuple

from src.kg import KnowledgeGraph
from src.parser import Parser, Query

SIG_LINE_CUE = 0.15  # 线索显著度阈值，低于该值的关系不参与扩展


@dataclass
class State:
    entity: str
    chain: Tuple[str, ...] = ()
    covered: frozenset = frozenset()
    depth: int = 0
    path: Tuple[Tuple[str, str, str], ...] = ()

    def key(self):
        return (self.entity, self.chain)


@dataclass
class Result:
    answers: List[str] = field(default_factory=list)
    chain: Tuple[str, ...] = ()
    score: float = 0.0
    nodes: int = 0
    latency_ms: float = 0.0
    abstain: bool = False
    confidence: float = 0.0
    evidence: List[Tuple[str, str, str]] = field(default_factory=list)


class Reasoner:
    """统一搜索器；三种策略共享打分与扩展逻辑，仅在"扩展到哪"上不同。"""

    def __init__(self, kg: KnowledgeGraph, parser: Parser):
        self.kg = kg
        self.parser = parser

    # ---------------- 得分 ----------------
    def chain_score(self, q: Query, chain: Sequence[str], params: Dict[str, float]) -> float:
        if not chain:
            return 0.0
        covered = sum(q.rel_raw.get(r, 0.0) for r in {x.strip("~") for x in chain})
        coverage = min(1.0, covered / q.cue_mass)
        log_sum = sum(math.log(0.2 + q.rel_scores.get(r.strip("~"), 0.0)) for r in chain)
        plaus = math.exp(log_sum / len(chain))
        len_prior = 1.0 / (1.0 + params.get("len_decay", 0.15) * (len(chain) - 1))
        pos = [q.cue_pos.get(r.strip("~"), 999) for r in chain]
        order = 1.0
        pairs = max(len(pos) - 1, 0)
        if pairs:
            good = sum(1 for i in range(len(pos) - 1) if pos[i] <= pos[i + 1] + 1)
            order = 0.55 + 0.45 * good / pairs
        has_return = any(chain[i].startswith("~") and chain[i].strip("~") == chain[i - 1].strip("~")
                         for i in range(1, len(chain)))
        struct = (params.get("return_bonus", 1.35) if q.return_hint else 0.65) if has_return else 1.0
        return ((coverage ** params.get("alpha", 1.6)) * (plaus ** params.get("beta", 1.0))
                * (order ** params.get("gamma", 1.0)) * len_prior * struct)

    def _actions(self, q: Query, state: State, max_depth: int):
        if state.depth >= max_depth:
            return []
        out = []
        for action, nxt_type, neighbors in self.parser.valid_actions(state.entity):
            base = action.strip("~")
            if q.rel_scores.get(base, 0.0) < SIG_LINE_CUE:
                continue
            if state.chain and state.chain[-1] == action:
                continue
            out.append((action, base, neighbors))
        return out

    def _succ(self, q: Query, state: State, action: str, base: str, neighbor: str,
              params: Dict[str, float]) -> State:
        chain = state.chain + (action,)
        covered = set(state.covered) | {base}
        step = (state.entity, action, neighbor)
        return State(entity=neighbor, chain=chain, covered=frozenset(covered),
                     depth=state.depth + 1, path=state.path + (step,))

    def _goal(self, q: Query, state: State) -> bool:
        need = {r for r, s in q.rel_scores.items() if s >= SIG_LINE_CUE}
        return need.issubset(set(state.covered))

    # ---------------- 结果汇总 ----------------
    def _finalize(self, q: Query, states: List[State], params: Dict[str, float],
                  nodes: int, t0: float) -> Result:
        res = Result(nodes=nodes, latency_ms=(time.time() - t0) * 1000)
        if not states:
            return res
        scored = [(self.chain_score(q, s.chain, params), s) for s in states]
        scored.sort(key=lambda x: -x[0])
        best_score, best = scored[0]
        chain = best.chain
        answers = sorted({s.entity for sc, s in scored if s.chain == chain and abs(sc - best_score) < 1e-9})
        bodies = [s for sc, s in scored if s.chain == chain]
        answers = sorted({s.entity for s in bodies})
        res.answers = answers
        res.chain = chain
        res.score = best_score
        res.evidence = list(best.path)
        return res

    # ---------------- 基线：贪心链执行 ----------------
    def greedy_chain(self, q: Query, params: Dict[str, float] | None = None):
        params = params or {}
        t0 = time.time()
        res = Result()
        if not q.head or not q.chains:
            return res
        best_chain = max(q.chains, key=lambda c: self.chain_score(q, c, params))
        frontier = [State(entity=q.head)]
        for action in best_chain:
            nxt = []
            base = action.strip("~")
            for s in frontier:
                for nb in self.kg.neighbors(s.entity, action):
                    nxt.append(State(entity=nb, chain=s.chain + (action,),
                                     covered=frozenset(set(s.covered) | {base}),
                                     depth=s.depth + 1, path=s.path + ((s.entity, action, nb),)))
            frontier = nxt
            if not frontier:
                break
        res.answers = sorted({s.entity for s in frontier})
        res.chain = best_chain
        res.score = self.chain_score(q, best_chain, params)
        res.nodes = len(frontier)
        res.latency_ms = (time.time() - t0) * 1000
        if frontier:
            res.evidence = list(frontier[0].path)
        return res

    # ---------------- 集束搜索 ----------------
    def beam(self, q: Query, params: Dict[str, float] | None = None):
        params = params or {}
        width = int(params.get("beam_width", 8))
        max_depth = int(params.get("max_depth", 3))
        t0 = time.time()
        if not q.head:
            return Result()
        beam = [State(entity=q.head)]
        goals: List[State] = []
        nodes = 1
        for depth in range(max_depth):
            cand = []
            for s in beam:
                for action, base, neighbors in self._actions(q, s, max_depth):
                    for nb in neighbors:
                        cand.append(self._succ(q, s, action, base, nb, params))
            nodes += len(cand)
            if not cand:
                break
            goals.extend([c for c in cand if self._goal(q, c)])
            cand.sort(key=lambda c: -self.chain_score(q, c.chain, params))
            beam = cand[:width]
        return self._finalize(q, goals or beam, params, nodes, t0)

    # ---------------- A* ----------------
    def astar(self, q: Query, params: Dict[str, float] | None = None):
        params = params or {}
        max_depth = int(params.get("max_depth", 3))
        budget = int(params.get("node_budget", 4000))
        t0 = time.time()
        if not q.head:
            return Result()
        start = State(entity=q.head)
        # f = -(已获分) - h(未覆盖线索带来的潜在收益)
        start_f = -self._h(q, start, params)
        heap = [(start_f, 0, start)]
        goals: List[State] = []
        nodes, counter = 1, 0
        best_goal_score = -math.inf
        while heap and nodes < budget:
            f, _, s = heapq.heappop(heap)
            if goals and (-f) < best_goal_score - params.get("astar_slack", 0.02):
                break
            for action, base, neighbors in self._actions(q, s, max_depth):
                for nb in neighbors:
                    nxt = self._succ(q, s, action, base, nb, params)
                    nodes += 1
                    score = self.chain_score(q, nxt.chain, params)
                    if self._goal(q, nxt):
                        goals.append(nxt)
                        best_goal_score = max(best_goal_score, score)
                    else:
                        counter += 1
                        heapq.heappush(heap, (-score - self._h(q, nxt, params), counter, nxt))
        return self._finalize(q, goals, params, nodes, t0)

    def _h(self, q: Query, state: State, params: Dict[str, float]) -> float:
        """启发函数：尚未覆盖的线索质量，按剩余步数折扣。"""
        remaining = {r for r, s in q.rel_scores.items() if s >= SIG_LINE_CUE} - set(state.covered)
        mass = sum(q.rel_raw.get(r, 0.0) for r in remaining) / q.cue_mass
        return params.get("h_weight", 0.6) * mass

    # ---------------- 蒙特卡洛树搜索 ----------------
    def mcts(self, q: Query, params: Dict[str, float] | None = None):
        params = params or {}
        budget = int(params.get("simulations", 120))
        max_depth = int(params.get("max_depth", 3))
        c_puct = params.get("c_puct", 1.2)
        t0 = time.time()
        if not q.head:
            return Result()

        children: Dict[tuple, List[tuple]] = {}
        stats: Dict[tuple, list] = {}   # key -> [N, W, prior]
        goals: List[State] = []
        root = State(entity=q.head)
        nodes = 1

        def node_stats(state):
            k = (state.entity, state.chain)
            if k not in stats:
                stats[k] = [0, 0.0, 0.0]
            return stats[k]

        def candidates(state):
            """把 (动作, 邻居) 展开成候选边，先验按动作相关度与分支数分摊。"""
            acts = self._actions(q, state, max_depth)
            total = sum(max(q.rel_scores.get(b, 0.0), 1e-3) for _, b, _ in acts) or 1.0
            out = []
            for a, b, nbs in acts:
                prior = max(q.rel_scores.get(b, 0.0), 1e-3) / total / max(len(nbs), 1)
                for nb in nbs:
                    out.append((a, b, nb, prior))
            return out

        for _ in range(budget):
            state = root
            visited = [(root.entity, root.chain)]
            # 选择 + 扩展
            while state.depth < max_depth:
                k = (state.entity, state.chain)
                cands = children.get(k)
                if cands is None:
                    cands = candidates(state)
                    children[k] = cands
                    for a, b, nb, prior in cands:
                        node_stats(State(entity=nb, chain=state.chain + (a,)))[2] = prior
                if not cands:
                    break
                parent_n = max(node_stats(state)[0], 1)
                best, best_u = None, -1e9
                for a, b, nb, _ in cands:
                    n, w, p = node_stats(State(entity=nb, chain=state.chain + (a,)))
                    q_val = w / n if n else 0.0
                    u = q_val + c_puct * p * math.sqrt(parent_n) / (1 + n)
                    if u > best_u:
                        best_u, best = u, (a, b, nb)
                a, b, nb = best
                state = self._succ(q, state, a, b, nb, params)
                nodes += 1
                visited.append((state.entity, state.chain))
                if self._goal(q, state):
                    break
            # 模拟（贪心 rollout）
            rollout = state
            while rollout.depth < max_depth and not self._goal(q, rollout):
                cands = candidates(rollout)
                if not cands:
                    break
                a, b, nb, _ = max(cands, key=lambda x: x[3])
                rollout = self._succ(q, rollout, a, b, nb, params)
                nodes += 1
            reward = self.chain_score(q, rollout.chain, params) if rollout.chain else 0.0
            if self._goal(q, rollout):
                goals.append(rollout)
            # 回传：路径上所有节点累加收益与访问次数
            for key in visited:
                st = node_stats(State(entity=key[0], chain=key[1]))
                st[0] += 1
                st[1] += reward
        return self._finalize(q, goals, params, nodes, t0)

    # ---------------- 统一入口 ----------------
    def run(self, q: Query, method: str = "beam", params: Dict[str, float] | None = None) -> Result:
        if method == "greedy":
            return self.greedy_chain(q, params)
        if method == "beam":
            return self.beam(q, params)
        if method == "astar":
            return self.astar(q, params)
        if method == "mcts":
            return self.mcts(q, params)
        raise ValueError(method)


if __name__ == "__main__":
    from src.kg import load_kg, load_qa
    kg = load_kg()
    parser = Parser(kg)
    r = Reasoner(kg, parser)
    for hop in ["1-hop", "2-hop", "3-hop"]:
        qa = load_qa(hop, "dev")[:5]
        print("=====", hop)
        for question, head, gold in qa:
            q = parser.parse(question)
            for m in ["greedy", "beam", "astar", "mcts"]:
                res = r.run(q, m, {"beam_width": 8, "simulations": 100})
                hit = set(res.answers) == gold
                print(f"  {m:7s} chain={res.chain} nodes={res.nodes:4d} ans={res.answers[:3]} gold={sorted(gold)[:3]} {hit}")
            print("  Q:", question)
