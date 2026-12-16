# -*- coding: utf-8 -*-
"""训练小样本特征校准器：用 train/dev 划分构造弱监督样本，学习路径打分与置信度。

python scripts/train_calibrator.py --per-hop 2500
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.calibrate import Calibrator, build_dataset, chain_features, execute_chain
from src.kg import load_kg, load_qa
from src.parser import Parser

ROOT = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--per-hop", type=int, default=2500)
    p.add_argument("--dev-per-hop", type=int, default=600)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    kg = load_kg()
    parser = Parser(kg)
    rng = random.Random(args.seed)

    train_rows, train_y = [], []
    dev_rows, dev_y = [], []
    stats = {}
    for hop in ["1-hop", "2-hop", "3-hop"]:
        qa = load_qa(hop, "train")
        sample = rng.sample(qa, min(args.per_hop, len(qa)))
        X, y, meta = build_dataset(kg, parser, sample)
        train_rows.append(X)
        train_y.append(y)
        pos_rate = float(y.mean()) if len(y) else 0.0
        cover = float(np.mean([m["pos"] > 0 for m in meta])) if meta else 0.0
        stats[hop] = {"samples": int(len(y)), "pos_rate": round(pos_rate, 3), "cover_rate": round(cover, 3)}
        print(f"[train] {hop}: 样本 {len(y)}，正例率 {pos_rate:.3f}，答案可覆盖 {cover:.3f}")

        dev = load_qa(hop, "dev")
        dev_sample = rng.sample(dev, min(args.dev_per_hop, len(dev)))
        Xd, yd, _ = build_dataset(kg, parser, dev_sample)
        dev_rows.append(Xd)
        dev_y.append(yd)

    X = np.vstack(train_rows)
    y = np.concatenate(train_y)
    Xd = np.vstack(dev_rows)
    yd = np.concatenate(dev_y)

    cal = Calibrator().fit(X, y)
    temperature, nll = cal.fit_temperature(Xd, yd)
    print(f"[校准] 温度 T={temperature:.2f}，dev NLL={nll:.4f}")
    cal.save()

    (ROOT / "results" / "calibrator_stats.json").write_text(
        json.dumps({"per_hop": stats, "temperature": temperature, "dev_nll": round(nll, 4),
                    "train_samples": int(len(y)), "dev_samples": int(len(yd))},
                   ensure_ascii=False, indent=1), encoding="utf-8")

    # 在 dev 上评估"校准重排"的路径命中率
    for i, hop in enumerate(["1-hop", "2-hop", "3-hop"]):
        Xd_i = dev_rows[i]
        if not len(Xd_i):
            continue
        proba = cal.predict_proba(Xd_i)
        yd_i = dev_y[i]
        # 逐问题取其最优候选（按样本顺序每 ~16 条为一组，用长度切分不便，这里用整体 AUC 近似）
        from math import isnan
        pos, neg = proba[yd_i > 0.5], proba[yd_i <= 0.5]
        auc = 0.0
        if len(pos) and len(neg):
            auc = float((pos[:, None] > neg[None, :]).mean())
        print(f"[dev] {hop}: 链级 AUC={auc:.4f}（正例 {len(pos)}，负例 {len(neg)}）")


if __name__ == "__main__":
    main()
