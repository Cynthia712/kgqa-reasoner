# -*- coding: utf-8 -*-
"""build_index.py：从训练集构建"问题模板 → 有效推理链"的检索索引（检索增强）。

模板归一化：把 [实体] 替换为 <e>，小写，去标点，压缩空白。
对每条训练问题枚举类型合法的候选链，保留与标准答案 F1 ≥ 0.95 的链作为该模板的证据链。

python scripts/build_index.py --train-per-hop 5000
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.calibrate import execute_chain, f1_score
from src.kg import load_kg, load_qa
from src.parser import Parser

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "checkpoints" / "template_index.json"


def normalize(question: str) -> str:
    t = re.sub(r"\[[^\]]*\]", " <e> ", question.lower())
    t = re.sub(r"[^a-z0-9<>\s]", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-per-hop", type=int, default=5000, help="每个跳数采样多少训练问题建索引")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--eval-limit", type=int, default=300, help="统计测试集覆盖率的样本数，0 表示全量")
    args = ap.parse_args()
    rng = random.Random(args.seed)

    kg = load_kg()
    parser = Parser(kg)
    index: dict[str, dict[str, dict[str, int]]] = {}
    tpl_hit_total = tpl_hit_ok = 0

    for hop in ["1-hop", "2-hop", "3-hop"]:
        # 1) 训练集：采样、找有效链、写入模板索引
        train = load_qa(hop, "train")
        sample = rng.sample(train, min(args.train_per_hop, len(train)))
        bucket_index: dict[str, dict[str, int]] = {}
        cover = 0
        for question, head, gold in sample:
            if not head:
                continue
            q = parser.parse(question)
            good = [c for c in q.chains if f1_score(set(execute_chain(kg, head, c)), gold) >= 0.95]
            cover += int(bool(good))
            tpl = normalize(question)
            bucket = bucket_index.setdefault(tpl, {})
            bucket["__n__"] = bucket.get("__n__", 0) + 1
            for c in set(good):
                key = "|".join(c)
                bucket[key] = bucket.get(key, 0) + 1
        index[hop] = bucket_index
        print(f"[train] {hop}: 采样 {len(sample)}，有效链可覆盖 {cover/max(len(sample),1):.3f}，模板 {len(bucket_index)} 个")

        # 2) 测试集：模板命中率 + 命中模板上"主导链"是否正确
        test = load_qa(hop, "test")
        if args.eval_limit:
            test = rng.sample(test, min(args.eval_limit, len(test)))
        hit = ok = 0
        for question, head, gold in test:
            if not head:
                continue
            tpl = normalize(question)
            if tpl not in bucket_index:
                continue
            hit += 1
            cands = {k: v for k, v in bucket_index[tpl].items() if k != "__n__"}
            if not cands:
                continue
            best = max(cands.items(), key=lambda kv: kv[1])[0].split("|")
            if f1_score(set(execute_chain(kg, head, best)), gold) >= 0.95:
                ok += 1
        print(f"[test ] {hop}: 模板命中 {hit/max(len(test),1):.3f}，命中模板主导链正确 {ok/max(hit,1):.3f}")
        tpl_hit_total += len(test)
        tpl_hit_ok += ok

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(index, ensure_ascii=False), encoding="utf-8")
    n_tpl = sum(len(v) for v in index.values())
    print(f"索引已保存 -> {OUT}（{n_tpl} 个模板）")


if __name__ == "__main__":
    main()
