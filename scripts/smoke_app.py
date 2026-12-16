# -*- coding: utf-8 -*-
"""接口冒烟测试：不启服务，直接用 Flask test_client 打一遍前端依赖的接口。

python scripts/smoke_app.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app import app

CASES = [
    ("1-hop", "what year was the film [Blood Feast] released"),
    ("1-hop", "who directed [The Education of Little Tree]"),
    ("2-hop", "who acted in the movies directed by [Christopher Nolan]"),
    ("2-hop", "the films that share directors with the film [Inception] were in which languages"),
    ("3-hop", "who acted in the films directed by the director of [Ivan's Childhood]"),
    ("3-hop", "who are the actors in the movies directed by the director of [Ivan's Childhood]"),
]


def main():
    c = app.test_client()
    print("GET /            ->", c.get("/").status_code)
    print("GET /api/stats   ->", c.get("/api/stats").status_code)
    print("GET /api/examples->", c.get("/api/examples").status_code)
    for hop, q in CASES:
        d = c.post("/api/ask", json={"question": q, "mode": "harp"}).get_json()
        a = d["answer"]
        print(f"\n[{hop}] {q}")
        print(f"  头实体={d['head']['name'] if d['head'] else None} 链={' → '.join(a['chain']) or '—'}"
              f" 答案数={a['size']} 置信度={a['confidence']} 拒答={a['abstained']} 耗时={d['latency_ms']}ms")
        print("  答案示例:", "、".join(a["entities"][:6]) or "—")
        if d["candidates"]:
            print("  候选:", [( ' → '.join(x['chain']), x['score'], x['size']) for x in d['candidates'][:3]])


if __name__ == "__main__":
    main()
