# -*- coding: utf-8 -*-
"""遗传算法调参：在验证集上搜索关系线索权重与决策门控参数。

基因组（12 维）
-------------
[0:9]  9 种关系线索的权重乘子，取值 [0.5, 1.8]
[9]    检索增强融合系数 λ ∈ [0, 1]
[10]   拒答置信阈值 τ ∈ [0.20, 0.75]
[11]   最低线索覆盖率 θ ∈ [0.30, 0.90]

适应度：三个跳数上 hit95（F1≥0.95 记对）的均值，减去拒答惩罚的轻微项，
用于抑制"全拒答"这类退化个体。

python scripts/ga_tune.py --gens 15 --pop 12
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.calibrate import Calibrator, f1_score
from src.kg import RELATIONS, load_kg, load_qa
from src.parser import Parser
from src.pipeline import Pipeline
from src.retrieval import TemplateIndex

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "checkpoints" / "ga_best.json"
CURVE = ROOT / "results" / "ga_curve.json"

BOUNDS = [(0.5, 1.8)] * 9 + [(0.0, 1.0), (0.20, 0.75), (0.30, 0.90)]


def decode(g):
    weights = {r: g[i] for i, r in enumerate(RELATIONS)}
    return {
        "weights": weights,
        "lambda_retr": g[9],
        "conf_thr": g[10],
        "min_coverage": g[11],
    }


def clamp(g):
    return [min(max(v, lo), hi) for v, (lo, hi) in zip(g, BOUNDS)]


def make_eval(pipe, dev_sets):
    def fitness(g):
        cfg = decode(g)
        params = {"weights": cfg["weights"], "lambda_retr": cfg["lambda_retr"],
                  "conf_thr": cfg["conf_thr"], "min_coverage": cfg["min_coverage"]}
        hits, covers = 0, 0
        for qa in dev_sets:
            for question, head, gold in qa:
                r = pipe.answer(question, "harp", params)
                pred = set(r.answers)
                hits += int(f1_score(pred, gold) >= 0.95) if pred else 0
                covers += int(not r.abstained)
        n = sum(len(q) for q in dev_sets)
        return hits / n - 0.05 * (1 - covers / n)   # 轻微惩罚过度拒答
    return fitness


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gens", type=int, default=15)
    ap.add_argument("--pop", type=int, default=12)
    ap.add_argument("--dev-per-hop", type=int, default=120)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    rng = random.Random(args.seed)

    kg = load_kg()
    pipe = Pipeline(kg, Parser(kg), Calibrator.load(), TemplateIndex.load())
    dev_sets = []
    for hop in ["1-hop", "2-hop", "3-hop"]:
        dev = load_qa(hop, "dev")
        dev_sets.append(rng.sample(dev, min(args.dev_per_hop, len(dev))))
    fitness = make_eval(pipe, dev_sets)

    pop = [clamp([rng.uniform(lo, hi) for lo, hi in BOUNDS]) for _ in range(args.pop)]
    curve = []
    best_g, best_f = None, -1e9
    t0 = time.time()
    for gen in range(args.gens):
        scored = [(fitness(g), g) for g in pop]
        scored.sort(key=lambda x: -x[0])
        if scored[0][0] > best_f:
            best_f, best_g = scored[0][0], scored[0][1]
        curve.append({"gen": gen + 1, "best": round(scored[0][0], 4),
                      "mean": round(sum(s for s, _ in scored) / len(scored), 4),
                      "worst": round(scored[-1][0], 4)})
        print(f"gen {gen+1:02d}  best={scored[0][0]:.4f}  mean={curve[-1]['mean']:.4f}  "
              f"({time.time()-t0:.0f}s)")

        # 精英保留 + 锦标赛选择 + 均匀交叉 + 高斯变异
        elite = [g for _, g in scored[:2]]
        nxt = list(elite)
        while len(nxt) < args.pop:
            def tournament():
                a, b = rng.sample(scored, 2)
                return a[1] if a[0] >= b[0] else b[1]
            p1, p2 = tournament(), tournament()
            child = [p1[i] if rng.random() < 0.5 else p2[i] for i in range(len(BOUNDS))]
            for i in range(len(BOUNDS)):
                if rng.random() < 0.25:
                    span = BOUNDS[i][1] - BOUNDS[i][0]
                    child[i] += rng.gauss(0, 0.12 * span)
            nxt.append(clamp(child))
        pop = nxt

    cfg = decode(best_g)
    OUT.write_text(json.dumps({"fitness": round(best_f, 4), **cfg,
                               "gens": args.gens, "pop": args.pop,
                               "dev_per_hop": args.dev_per_hop}, ensure_ascii=False, indent=1),
                   encoding="utf-8")
    CURVE.write_text(json.dumps(curve, ensure_ascii=False, indent=1), encoding="utf-8")
    print("最优适应度", round(best_f, 4))
    print("最优权重", {k: round(v, 3) for k, v in cfg["weights"].items()})
    print("λ=%.3f τ=%.3f θ=%.3f" % (cfg["lambda_retr"], cfg["conf_thr"], cfg["min_coverage"]))
    print("已保存", OUT)


if __name__ == "__main__":
    main()
