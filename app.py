# -*- coding: utf-8 -*-
"""Flask 演示系统：知识图谱多跳问答 + 推理路径可视化 + 置信度/拒答提示。

启动： python app.py        然后浏览器打开 http://127.0.0.1:5000

接口
----
GET  /              前端页面
POST /api/ask        {"question": "...", "mode": "harp"}  -> 答案、路径、置信度、候选对比
GET  /api/examples  示例问题（按跳数分组）
GET  /api/stats     知识图谱规模与系统配置
"""
from __future__ import annotations

import json
import time
from pathlib import Path

from flask import Flask, jsonify, render_template, request

from src.calibrate import Calibrator, execute_chain
from src.kg import RELATIONS, load_kg, load_qa
from src.parser import Parser
from src.pipeline import Pipeline
from src.retrieval import TemplateIndex

ROOT = Path(__file__).resolve().parent
app = Flask(__name__, template_folder="web/templates", static_folder="web/static")

print("[init] 加载知识图谱 ...")
KG = load_kg()
PARSER = Parser(KG)
CAL = Calibrator.load()
IDX = TemplateIndex.load()
PIPE = Pipeline(KG, PARSER, CAL, IDX)
GA = json.loads((ROOT / "checkpoints" / "ga_best.json").read_text(encoding="utf-8")) \
    if (ROOT / "checkpoints" / "ga_best.json").exists() else {}
PARAMS = {"weights": GA.get("weights"), "lambda_retr": GA.get("lambda_retr", 0.45),
          "conf_thr": GA.get("conf_thr", 0.45), "min_coverage": GA.get("min_coverage", 0.55)}
print("[init] 就绪：", sum(len(v) for v in KG.out.values()), "条三元组")


def _entity_card(name: str) -> dict:
    return {
        "name": name,
        "type": KG.entity_type(name),
        "degree": len(KG.out.get(name, [])) + len(KG.inn.get(name, [])),
    }


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/stats")
def stats():
    from collections import Counter
    rel_counter = Counter(r for lst in KG.out.values() for r, _, _ in lst)
    return jsonify({
        "triples": sum(rel_counter.values()),
        "entities": len(KG.entities),
        "relations": [{"name": r, "count": rel_counter[r], "range": RELATIONS} for r in RELATIONS],
        "relation_counts": {r: rel_counter[r] for r in RELATIONS},
        "calibrator": {"temperature": CAL.temperature, "features": 13},
        "ga": GA,
        "templates": sum(len(v) for v in IDX.table.values()),
        "modes": ["harp", "retr", "calib", "astar", "beam", "greedy", "mcts"],
    })


@app.route("/api/examples")
def examples():
    out = {}
    for hop in ["1-hop", "2-hop", "3-hop"]:
        qa = load_qa(hop, "test")[:4]
        out[hop] = [{"q": q, "gold": sorted(g)[:6]} for q, _, g in qa]
    return jsonify(out)


@app.route("/api/ask", methods=["POST"])
def ask():
    payload = request.get_json(force=True, silent=True) or {}
    question = (payload.get("question") or "").strip()
    mode = payload.get("mode") or "harp"
    if not question:
        return jsonify({"error": "问题为空"}), 400

    t0 = time.perf_counter()
    q = PARSER.parse(question, weights=PARAMS.get("weights"))
    res = PIPE.answer(question, mode, PARAMS)
    total_ms = (time.perf_counter() - t0) * 1000

    dist, n_seen = IDX.lookup(question)
    cand_rows = []
    gate = {"lambda_retr": PARAMS["lambda_retr"], "conf_thr": PARAMS["conf_thr"],
            "min_coverage": PARAMS["min_coverage"]}
    for chain, score, prob, ans in PIPE.candidates(q, question, gate)[:6]:
        cand_rows.append({
            "chain": list(chain), "score": round(score, 4), "answers": sorted(ans)[:8],
            "size": len(ans), "retr": round(dist.get(chain, 0.0), 3),
        })

    return jsonify({
        "question": question,
        "mode": mode,
        "head": _entity_card(q.head) if q.head else None,
        "cues": {r: round(s, 3) for r, s in sorted(q.rel_scores.items(), key=lambda x: -x[1]) if s > 0},
        "answer": {
            "entities": sorted(res.answers)[:50],
            "size": len(res.answers),
            "abstained": res.abstained,
            "reason": res.trace.get("reason", ""),
            "confidence": None if res.confidence != res.confidence else round(res.confidence, 4),
            "coverage": res.trace.get("coverage"),
            "chain": list(res.chain),
            "path": [{"entity": q.head, "relation": None}] +
                    [{"relation": c} for c in res.chain],
        },
        "candidates": cand_rows,
        "retrieval": {"templates_seen": n_seen, "matched": bool(n_seen)},
        "latency_ms": round(total_ms, 2),
    })


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
