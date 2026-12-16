# -*- coding: utf-8 -*-
"""分析实验：拒答阈值扫描（覆盖率—准确率曲线）、幻觉率统计、错因归类。

python scripts/analyze.py --limit 300
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.calibrate import Calibrator, execute_chain, f1_score
from src.kg import load_kg, load_qa
from src.parser import Parser
from src.pipeline import Pipeline
from src.retrieval import TemplateIndex

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=300)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    kg = load_kg()
    parser = Parser(kg)
    cal = Calibrator.load()
    idx = TemplateIndex.load()
    pipe = Pipeline(kg, parser, cal, idx)
    ga = json.loads((ROOT / "checkpoints" / "ga_best.json").read_text(encoding="utf-8"))
    base = {"weights": ga["weights"], "lambda_retr": ga["lambda_retr"]}
    rng = random.Random(args.seed)

    # ---------- 1) 拒答阈值扫描 ----------
    sweep = {}
    for hop in ["1-hop", "2-hop", "3-hop"]:
        qa = rng.sample(load_qa(hop, "test"), args.limit)
        rows = []
        for thr in [0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]:
            params = dict(base, conf_thr=thr, min_coverage=0.5)
            cov = hit = f1sum = 0
            for question, head, gold in qa:
                r = pipe.answer(question, "harp", params)
                if r.abstained:
                    continue
                cov += 1
                pred = set(r.answers)
                f = f1_score(pred, gold) if pred else 0.0
                hit += int(pred == gold)
                f1sum += f
            rows.append({"thr": thr, "coverage": round(cov / len(qa), 4),
                         "sel_exact": round(hit / max(cov, 1), 4),
                         "sel_f1": round(f1sum / max(cov, 1), 4)})
        sweep[hop] = rows
        print(f"[扫描] {hop} " + " ".join(f"{r['thr']}:{r['coverage']:.2f}/{r['sel_exact']:.2f}" for r in rows))
    (RES / "sweep.json").write_text(json.dumps(sweep, ensure_ascii=False, indent=1), encoding="utf-8")

    # ---------- 2) 幻觉率 + 错因归类 ----------
    diag = {}
    for hop in ["1-hop", "2-hop", "3-hop"]:
        qa = rng.sample(load_qa(hop, "test"), args.limit)
        stat = Counter()
        causes = Counter()
        for question, head, gold in qa:
            q = parser.parse(question, weights=base["weights"])
            r = pipe.answer(question, "harp", dict(base, conf_thr=ga["conf_thr"],
                                                   min_coverage=ga["min_coverage"]))
            pred = set(r.answers)
            if r.abstained:
                stat["abstain"] += 1
                causes["拒答"] += 1
                continue
            f = f1_score(pred, gold)
            stat["answered"] += 1
            stat["correct"] += int(f >= 0.95)
            stat["severe_halluc"] += int(f < 0.5)      # 严重幻觉：答案与标准几乎不搭
            # 错因
            if f >= 0.95:
                continue
            best_f1 = max([f1_score(set(execute_chain(kg, head, c)), gold) for c in q.chains], default=0.0)
            if best_f1 >= 0.95:
                causes["路径排序错（候选中有正确链但未排到第一）"] += 1
            elif best_f1 >= 0.5:
                causes["答案集合不完整/超集（边界不一致）"] += 1
            elif f >= 0.5:
                causes["答案部分正确"] += 1
            else:
                causes["候选链空间缺失（未生成正确路径）"] += 1
        n = len(qa)
        diag[hop] = {"n": n, "coverage": round(stat["answered"] / n, 4),
                     "selective_exact": round(stat["correct"] / max(stat["answered"], 1), 4),
                     "severe_hallucination_rate": round(stat["severe_halluc"] / max(stat["answered"], 1), 4),
                     "causes": dict(causes)}
        print(f"[诊断] {hop} 覆盖 {diag[hop]['coverage']} 选择准确 {diag[hop]['selective_exact']} "
              f"严重幻觉率 {diag[hop]['severe_hallucination_rate']}")
        print("        错因:", dict(causes))
    (RES / "diagnosis.json").write_text(json.dumps(diag, ensure_ascii=False, indent=1), encoding="utf-8")
    print("已写入 results/sweep.json 与 results/diagnosis.json")


if __name__ == "__main__":
    main()
