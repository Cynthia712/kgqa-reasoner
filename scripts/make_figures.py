# -*- coding: utf-8 -*-
"""生成论文所需全部图表（中文标注，300 dpi）。

python scripts/make_figures.py
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.kg import load_kg, load_qa
from src.retrieval import normalize

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "figures"
RES = ROOT / "results"
FIG.mkdir(exist_ok=True)

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 150

REL_CN = {"starred_actors": "参演", "has_tags": "标签", "written_by": "编剧", "release_year": "年份",
          "directed_by": "导演", "has_genre": "类型", "in_language": "语言",
          "has_imdb_rating": "评分", "has_imdb_votes": "票数"}
M_COLOR = {"greedy": "#9aa7bd", "beam": "#7d8ba6", "astar": "#5b8cff", "mcts": "#8899cc",
           "calib": "#f0a04b", "retr": "#35c48a", "harp": "#e2606b"}
M_LABEL = {"greedy": "贪心链", "beam": "Beam", "astar": "A*", "mcts": "MCTS",
           "calib": "特征校准", "retr": "检索增强", "harp": "HARP（本文）"}


def fig_data():
    kg = load_kg()
    rel_counter = Counter(r for lst in kg.out.values() for r, _, _ in lst)
    rels = sorted(rel_counter, key=lambda r: -rel_counter[r])

    sizes, tpls = [], []
    for hop in ["1-hop", "2-hop", "3-hop"]:
        qa = load_qa(hop, "train")
        sizes.append(len(qa))
        tpls.append(len({normalize(q) for q, _, _ in qa}))

    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
    ax = axes[0]
    ax.bar([REL_CN[r] for r in rels], [rel_counter[r] for r in rels], color="#5b8cff")
    ax.set_ylabel("三元组数量")
    ax.set_title("(a) 知识图谱关系分布（134 741 条三元组）")
    ax.tick_params(axis="x", rotation=32, labelsize=8)
    for x, r in zip(ax.patches, rels):
        ax.text(x.get_x() + x.get_width() / 2, x.get_height() + 600, f"{rel_counter[r]}",
                ha="center", fontsize=8)
    ax.set_ylim(0, max(rel_counter.values()) * 1.15)

    ax = axes[1]
    idx = range(3)
    ax.bar([i - 0.2 for i in idx], sizes, width=0.4, label="问题数", color="#35c48a")
    ax.bar([i + 0.2 for i in idx], tpls, width=0.4, label="问题模板数", color="#f0a04b")
    ax.set_xticks(list(idx))
    ax.set_xticklabels(["1 跳", "2 跳", "3 跳"])
    ax.set_ylabel("数量")
    ax.set_title("(b) 训练集问题规模与模板多样性")
    ax.legend(fontsize=8)
    for i, (s, t) in enumerate(zip(sizes, tpls)):
        ax.text(i - 0.2, s + 3000, f"{s}", ha="center", fontsize=7.5)
        ax.text(i + 0.2, t + 3000, f"{t}", ha="center", fontsize=7.5)
    fig.tight_layout()
    fig.savefig(FIG / "fig_data.png", bbox_inches="tight")
    plt.close(fig)


def fig_arch():
    fig, ax = plt.subplots(figsize=(11.2, 5.6))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 56)
    ax.axis("off")

    def box(x, y, w, h, text, color="#1e2633", edge="#5b8cff", fs=9.5):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.5,rounding_size=1.6",
                                    linewidth=1.4, edgecolor=edge, facecolor=color))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", color="#e8ecf3",
                fontsize=fs, linespacing=1.55)

    def arrow(x1, y1, x2, y2, color="#7f8ea8", dashed=False, label=""):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=12,
                                     linewidth=1.3, color=color,
                                     linestyle=(0, (4, 3)) if dashed else "solid"))
        if label:
            ax.text((x1 + x2) / 2 - 2.6, (y1 + y2) / 2 - 2.4, label, ha="center", fontsize=8.5,
                    color="#9fb6ff")

    # 第一行：预处理
    box(2, 44, 20, 7, "输入问题\n[same directors] …", edge="#35c48a")
    box(27, 44, 20, 7, "实体链接\n括号标注 + 最长匹配", edge="#35c48a")
    box(52, 44, 20, 7, "关系线索打分\n9 类线索词 IDF 加权", edge="#35c48a")
    box(77, 44, 21, 7, "类型约束路径枚举\n电影-人-值域签名", edge="#35c48a")

    # 第二行：方法主体
    box(2, 28, 28, 9, "混合路径搜索\n贪心链 / Beam / A* / MCTS\n启发式：覆盖·可信·顺序", edge="#5b8cff")
    box(34, 28, 28, 9, "小样本特征校准\n13 维路径特征 + Logistic\n温度缩放得到置信度", edge="#5b8cff")
    box(66, 28, 32, 9, "模板检索增强\n“问题模板→有效链”索引\n融合重排（权重 λ）", edge="#5b8cff")

    # 第三行：决策与输出
    box(2, 12, 28, 9, "证据门控\n线索覆盖率阈值 θ\n答案规模上限", edge="#f0a04b")
    box(34, 12, 28, 9, "置信度决策\n阈值 τ 触发拒答\n附证据路径", edge="#f0a04b")
    box(66, 12, 32, 9, "输出\n答案集合 + 推理路径 + 置信度\n或拒答说明", edge="#e2606b")

    # 第四行：遗传算法调参（离线）
    box(2, 1.5, 96, 5.5, "遗传算法调参（离线，在验证集上搜索）：9 种关系线索权重 + 融合系数 λ + 拒答阈值 τ + 覆盖率阈值 θ",
        edge="#e2606b", fs=8.8)

    for x in (12, 37, 62, 87.5):
        arrow(x, 44, x, 37.2)
    arrow(30, 32.5, 34, 32.5)
    arrow(62, 32.5, 66, 32.5, label="λ")
    arrow(16, 28, 16, 21.2)
    arrow(48, 28, 48, 21.2)
    arrow(82, 28, 82, 21.2)
    arrow(30, 16.5, 34, 16.5)
    arrow(62, 16.5, 66, 16.5)
    # GA 对线索权重与决策阈值的作用（走行间空隙，避免穿越方框）
    arrow(64, 7, 64, 43.4, color="#e2606b", dashed=True)
    arrow(31.5, 7, 31.5, 11.6, color="#e2606b", dashed=True)
    fig.tight_layout()
    fig.savefig(FIG / "fig_arch.png", bbox_inches="tight")
    plt.close(fig)


def fig_ga():
    curve = json.loads((RES / "ga_curve.json").read_text(encoding="utf-8"))
    gens = [c["gen"] for c in curve]
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    ax.plot(gens, [c["best"] for c in curve], "-o", ms=4, color="#e2606b", label="种群最优适应度")
    ax.plot(gens, [c["mean"] for c in curve], "-s", ms=3.6, color="#5b8cff", label="种群平均适应度")
    ax.set_xlabel("进化代数")
    ax.set_ylabel("验证集适应度（hit95）")
    ax.set_title("遗传算法调参的收敛过程")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8.5)
    fig.tight_layout()
    fig.savefig(FIG / "fig_ga.png", bbox_inches="tight")
    plt.close(fig)


def fig_main():
    rows = json.loads((RES / "eval_final.json").read_text(encoding="utf-8"))
    methods = ["greedy", "beam", "astar", "mcts", "calib", "retr", "harp"]
    hops = ["1-hop", "2-hop", "3-hop"]
    table = {(r["hop"], r["method"]): r for r in rows}

    fig, axes = plt.subplots(1, 2, figsize=(11.6, 3.8))
    for ax, metric, title in [(axes[0], "exact", "(a) 严格集合匹配准确率（exact）"),
                              (axes[1], "f1", "(b) 集合级 F1")]:
        width = 0.11
        for i, m in enumerate(methods):
            vals = [table[(h, m)][metric] for h in hops]
            xs = [j + (i - 3) * width for j in range(3)]
            ax.bar(xs, vals, width=width, color=M_COLOR[m], label=M_LABEL[m])
        ax.set_xticks(range(3))
        ax.set_xticklabels(["1 跳", "2 跳", "3 跳"])
        ax.set_ylabel(metric.upper() if metric == "f1" else "exact")
        ax.set_title(title)
        ax.set_ylim(0, 1.0)
        ax.grid(axis="y", alpha=0.25)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=7, fontsize=8.5, frameon=False)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(FIG / "fig_main.png", bbox_inches="tight")
    plt.close(fig)


def fig_sweep():
    sweep = json.loads((RES / "sweep.json").read_text(encoding="utf-8"))
    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    for hop, color, marker in [("2-hop", "#5b8cff", "o"), ("3-hop", "#e2606b", "s")]:
        rows = sweep[hop]
        ax.plot([r["coverage"] for r in rows], [r["sel_exact"] for r in rows],
                "-" + marker, ms=4, color=color, label=f"{hop} 选择性准确率")
    ax.set_xlabel("回答覆盖率（1 − 拒答率）")
    ax.set_ylabel("已作答样本的 exact 准确率")
    ax.set_title("置信度阈值扫描：覆盖率—准确率权衡")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8.5)
    ax.set_xlim(0, 1.02)
    ax.set_ylim(0.4, 1.05)
    fig.tight_layout()
    fig.savefig(FIG / "fig_sweep.png", bbox_inches="tight")
    plt.close(fig)


def fig_error():
    diag = json.loads((RES / "diagnosis.json").read_text(encoding="utf-8"))
    causes = ["拒答", "候选链空间缺失（未生成正确路径）", "路径排序错（候选中有正确链但未排到第一）",
              "答案集合不完整/超集（边界不一致）", "答案部分正确"]
    colors = ["#9aa7bd", "#e2606b", "#f0a04b", "#5b8cff", "#35c48a"]
    hops = ["1-hop", "2-hop", "3-hop"]
    data = [[diag[h]["causes"].get(c, 0) for h in hops] for c in causes]
    fig, ax = plt.subplots(figsize=(6.6, 3.4))
    bottom = [0, 0, 0]
    for c, col, vals in zip(causes, colors, data):
        ax.bar(hops, vals, bottom=bottom, color=col, label=c)
        bottom = [b + v for b, v in zip(bottom, vals)]
    ax.set_ylabel("样本数")
    ax.set_title("错误类型分布（每跳 300 条测试问题）")
    ax.legend(fontsize=7.5, loc="upper left")
    fig.tight_layout()
    fig.savefig(FIG / "fig_error.png", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    fig_data()
    fig_arch()
    fig_ga()
    fig_main()
    fig_sweep()
    fig_error()
    print("图表已生成：", sorted(p.name for p in FIG.glob("*.png")))
