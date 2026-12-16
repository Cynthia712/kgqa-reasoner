# -*- coding: utf-8 -*-
"""评估：经典搜索 vs 校准重排 vs 本文方法（含拒答）。

指标
----
- exact   : 预测集合与标准集合完全一致（严格口径，MetaQA 官方口径）
- F1      : 集合级 F1 的宏平均（对答案集合大小的边界差异更鲁棒）
- hit95   : F1 ≥ 0.95 视为答对
- cover   : 未拒答比例
- ECE     : 置信度期望校准误差（仅对给出答案的样本统计）
- nodes / lat : 平均访问节点数与单问时延

python -m src.evaluate --all --limit 300 --tag v2
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np

from src.calibrate import Calibrator, f1_score
from src.kg import load_kg, load_qa
from src.parser import Parser
from src.pipeline import Pipeline
from src.reasoner import Reasoner

ROOT = Path(__file__).resolve().parents[1]
RESULT_DIR = ROOT / "results"

DEFAULT_PARAMS = {
    "beam_width": 8, "simulations": 100, "node_budget": 3000, "max_depth": 3,
    "alpha": 1.6, "beta": 1.0, "gamma": 1.0, "len_decay": 0.15,
    "h_weight": 0.6, "return_bonus": 1.35, "c_puct": 1.2,
    "conf_thr": 0.45, "min_coverage": 0.55,
}

METHODS = ["greedy", "beam", "astar", "mcts", "calib", "retr", "harp"]


def ece_binary(conf: np.ndarray, correct: np.ndarray, bins: int = 10) -> float:
    if not len(conf):
        return float("nan")
    idx = np.clip((conf * bins).astype(int), 0, bins - 1)
    e = 0.0
    for b in range(bins):
        m = idx == b
        if m.sum() == 0:
            continue
        e += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(e)


def evaluate(pipe: Pipeline, hop: str, method: str, limit: int | None, params: dict,
             seed: int = 42, split: str = "test", records: list | None = None):
    qa = load_qa(hop, split)
    if limit and limit < len(qa):
        qa = random.Random(seed).sample(qa, limit)
    exact = f1s = hit95 = cover = nodes = lat = 0.0
    confs, corrects = [], []
    for question, head, gold in qa:
        r = pipe.answer(question, method, params)
        pred = set(r.answers)
        f1 = f1_score(pred, gold) if pred else 0.0
        exact += int(pred == gold)
        f1s += f1
        hit95 += int(f1 >= 0.95)
        cover += int(not r.abstained)
        nodes += r.nodes
        lat += r.latency_ms
        if not r.abstained and not np.isnan(r.confidence):
            confs.append(r.confidence)
            corrects.append(float(f1 >= 0.95))
        if records is not None:
            records.append({"hop": hop, "method": method, "q": question, "head": head,
                            "pred": sorted(pred)[:20], "gold": sorted(gold)[:20],
                            "f1": round(f1, 4), "conf": round(float(r.confidence), 4) if confs else None,
                            "chain": list(r.chain), "abstained": r.abstained})
    n = max(len(qa), 1)
    sel = exact / cover if cover else 0.0
    return {"hop": hop, "method": method, "split": split, "n": len(qa),
            "exact": round(exact / n, 4), "f1": round(f1s / n, 4), "hit95": round(hit95 / n, 4),
            "cover": round(cover / n, 4), "sel_exact": round(sel, 4),
            "ece": round(ece_binary(np.array(confs), np.array(corrects)), 4) if confs else None,
            "avg_nodes": round(nodes / n, 1), "avg_latency_ms": round(lat / n, 2)}


def main():
    p = argparse.ArgumentParser("MetaQA 多跳推理评估")
    p.add_argument("--hop", default="2-hop")
    p.add_argument("--method", default="harp")
    p.add_argument("--limit", type=int, default=300)
    p.add_argument("--split", default="test")
    p.add_argument("--all", action="store_true")
    p.add_argument("--tag", default="main")
    p.add_argument("--min-coverage", type=float, default=0.55)
    p.add_argument("--conf-thr", type=float, default=0.45)
    p.add_argument("--dump-records", action="store_true")
    p.add_argument("--use-ga", action="store_true", help="载入 GA 调参结果作为门控与线索权重")
    args = p.parse_args()

    kg = load_kg()
    parser = Parser(kg)
    cal = Calibrator.load()
    pipe = Pipeline(kg, parser, cal)
    params = dict(DEFAULT_PARAMS)
    params["conf_thr"] = args.conf_thr
    params["min_coverage"] = args.min_coverage
    if args.use_ga:
        ga = json.loads((ROOT / "checkpoints" / "ga_best.json").read_text(encoding="utf-8"))
        params["weights"] = ga["weights"]
        params["lambda_retr"] = ga["lambda_retr"]
        params["conf_thr"] = ga["conf_thr"]
        params["min_coverage"] = ga["min_coverage"]
        print("[GA] λ=%.3f τ=%.3f θ=%.3f" % (ga["lambda_retr"], ga["conf_thr"], ga["min_coverage"]))
    RESULT_DIR.mkdir(exist_ok=True)
    records = [] if args.dump_records else None

    rows = []
    hops = ["1-hop", "2-hop", "3-hop"] if args.all else [args.hop]
    methods = METHODS if args.all else [args.method]
    for hop in hops:
        for method in methods:
            t0 = time.time()
            r = evaluate(pipe, hop, method, args.limit, params, split=args.split, records=records)
            rows.append(r)
            print(f"{hop:6s} {method:6s} exact={r['exact']:.4f} F1={r['f1']:.4f} hit95={r['hit95']:.4f} "
                  f"cover={r['cover']:.3f} sel={r['sel_exact']:.4f} ECE={r['ece']} "
                  f"nodes={r['avg_nodes']:.1f} lat={r['avg_latency_ms']:.1f}ms ({time.time()-t0:.0f}s)")

    out = RESULT_DIR / f"eval_{args.tag}.json"
    keys = {(r["hop"], r["method"], r["split"]) for r in rows}
    prev = json.loads(out.read_text(encoding="utf-8")) if out.exists() else []
    prev = [r for r in prev if (r["hop"], r["method"], r["split"]) not in keys]
    out.write_text(json.dumps(prev + rows, ensure_ascii=False, indent=1), encoding="utf-8")
    print("已写入", out)
    if records:
        rp = RESULT_DIR / f"records_{args.tag}.json"
        rp.write_text(json.dumps(records, ensure_ascii=False), encoding="utf-8")
        print("已写入", rp)


if __name__ == "__main__":
    main()
