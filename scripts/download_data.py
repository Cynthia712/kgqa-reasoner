# -*- coding: utf-8 -*-
"""下载 MetaQA 数据（知识图谱 + 1/2/3 跳问答对）并做完整性校验。

数据源为 HuggingFace 镜像（国内可直连），也可从 https://github.com/yuyuz/MetaQA 获取原始数据。

python scripts/download_data.py
"""
from __future__ import annotations

import ssl
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"

MIRROR = "https://hf-mirror.com/datasets/camazlucas/MetaQA/resolve/main"
FILES = {"data/kb.txt": f"{MIRROR}/kb/kb.txt"}
for _hop in ["1-hop", "2-hop", "3-hop"]:
    for _split in ["train", "dev", "test"]:
        FILES[f"data/{_hop}/qa_{_split}.txt"] = f"{MIRROR}/{_hop}/vanilla/qa_{_split}.txt"


def fetch(url: str, dst: Path):
    if dst.exists() and dst.stat().st_size > 1024:
        print(f"  跳过（已存在 {dst.stat().st_size/1024:.0f} KB）：{dst.relative_to(ROOT)}")
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    ctx = ssl.create_default_context()
    ctx.check_hostname = False
    ctx.verify_mode = ssl.CERT_NONE
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=120, context=ctx) as r, open(dst, "wb") as f:
        f.write(r.read())
    print(f"  完成 {dst.stat().st_size/1024:.0f} KB：{dst.relative_to(ROOT)}")


def main():
    print("开始下载 MetaQA 数据 ...")
    for rel, url in FILES.items():
        fetch(url, ROOT / rel)

    # 校验：三元组行数、问答行数、括号实体能否命中
    kb = ROOT / "data/kb.txt"
    lines = [ln for ln in kb.read_text(encoding="utf-8").splitlines() if ln.strip()]
    ents = set()
    for ln in lines:
        h, _, t = ln.split("|")
        ents.add(h)
        ents.add(t)
    print(f"\n校验：kb.txt 共 {len(lines)} 条三元组，{len(ents)} 个实体")
    for hop in ["1-hop", "2-hop", "3-hop"]:
        qa = ROOT / f"data/{hop}/qa_test.txt"
        rows = [ln for ln in qa.read_text(encoding="utf-8").splitlines() if ln.strip()]
        hit = 0
        for ln in rows[:1000]:
            q = ln.split("\t")[0]
            if "[" in q:
                span = q[q.index("[") + 1:q.rindex("]")]
                hit += int(span in ents)
        print(f"  {hop}: 测试集 {len(rows)} 条，前 1000 条实体链接命中率 {hit/10:.1f}%")
    print("\n如未命中率偏高，说明数据版本不一致，请重新下载。")


if __name__ == "__main__":
    main()
