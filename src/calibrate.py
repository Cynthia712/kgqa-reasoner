# -*- coding: utf-8 -*-
"""小样本特征校准器：对候选路径打分做学习式重排（含对比式负采样与置信度校准）。

思路
----
1. 对训练集问题枚举类型合法的候选链，执行后与标准答案比对，得到弱监督标签；
2. 每条候选链抽取 12 维可解释特征（覆盖率、单步可信度、顺序一致性、深度、回指结构等）；
3. 用带 L2 的 Logistic 回归学习"该链能给出正确答案"的概率（对比式：正链与负链成对出现）；
4. 在验证集上用温度缩放校准概率，使置信度可作为拒答依据。
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np

from src.parser import Parser, Query
from src.reasoner import Reasoner

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "checkpoints" / "calibrator.npz"

FEATURE_NAMES = ["bias", "coverage", "plaus", "order", "len", "n_rev", "return_match",
                 "log_ans", "log_head_deg", "n_sig_rel", "coverage_x_plaus", "order_x_coverage",
                 "len_minus_sig"]


def chain_features(q: Query, chain: Sequence[str], ans_size: int, head_deg: int) -> np.ndarray:
    covered = sum(q.rel_raw.get(r, 0.0) for r in {x.strip("~") for x in chain})
    coverage = min(1.0, covered / q.cue_mass)
    log_sum = sum(math.log(0.2 + q.rel_scores.get(r.strip("~"), 0.0)) for r in chain)
    plaus = math.exp(log_sum / max(len(chain), 1))
    pos = [q.cue_pos.get(r.strip("~"), 999) for r in chain]
    pairs = max(len(pos) - 1, 0)
    order = 1.0 if pairs == 0 else 0.55 + 0.45 * sum(1 for i in range(len(pos) - 1) if pos[i] <= pos[i + 1] + 1) / pairs
    n_rev = sum(1 for r in chain if r.startswith("~"))
    has_return = any(chain[i].startswith("~") and chain[i].strip("~") == chain[i - 1].strip("~")
                     for i in range(1, len(chain)))
    return_match = 1.0 if (has_return and q.return_hint) else (0.0 if has_return else 1.0)
    n_sig = sum(1 for r, s in q.rel_scores.items() if s >= 0.15)
    return np.array([
        1.0, coverage, plaus, order, float(len(chain)), float(n_rev), return_match,
        math.log1p(ans_size), math.log1p(head_deg), float(n_sig),
        coverage * plaus, order * coverage, float(len(chain) - n_sig),
    ], dtype=np.float64)


class Calibrator:
    def __init__(self, w: np.ndarray | None = None, temperature: float = 1.0, mu=None, sigma=None):
        self.w = w
        self.temperature = temperature
        self.mu = mu
        self.sigma = sigma

    # ---------- 训练 ----------
    def fit(self, X: np.ndarray, y: np.ndarray, l2: float = 1e-2, epochs: int = 400, lr: float = 0.5,
            class_weight: float = 3.0):
        self.mu = X[:, 1:].mean(axis=0)
        self.sigma = X[:, 1:].std(axis=0) + 1e-8
        Xn = self._normalize(X)
        w = np.zeros(Xn.shape[1])
        sw = np.where(y > 0.5, class_weight, 1.0)
        for _ in range(epochs):
            p = 1.0 / (1.0 + np.exp(-Xn @ w))
            grad = Xn.T @ ((p - y) * sw) / sw.sum() + l2 * w
            w -= lr * grad
        self.w = w
        return self

    def _normalize(self, X: np.ndarray) -> np.ndarray:
        Xc = X.copy()
        if self.mu is not None:
            Xc[:, 1:] = (Xc[:, 1:] - self.mu) / self.sigma
        return Xc

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        z = self._normalize(X) @ self.w
        return 1.0 / (1.0 + np.exp(-z / max(self.temperature, 1e-3)))

    # ---------- 温度校准 ----------
    def fit_temperature(self, X: np.ndarray, y: np.ndarray, grid=None):
        z = self._normalize(X) @ self.w
        grid = grid if grid is not None else np.linspace(0.5, 4.0, 36)
        best_t, best_nll = 1.0, float("inf")
        for t in grid:
            p = 1.0 / (1.0 + np.exp(-z / t))
            p = np.clip(p, 1e-6, 1 - 1e-6)
            nll = -(y * np.log(p) + (1 - y) * np.log(1 - p)).mean()
            if nll < best_nll:
                best_nll, best_t = nll, float(t)
        self.temperature = best_t
        return best_t, best_nll

    # ---------- 持久化 ----------
    def save(self, path: Path = MODEL_PATH):
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, w=self.w, temperature=np.array([self.temperature]),
                 mu=self.mu, sigma=self.sigma, features=np.array(FEATURE_NAMES))
        print("已保存校准器 ->", path)

    @classmethod
    def load(cls, path: Path = MODEL_PATH) -> "Calibrator":
        d = np.load(path)
        return cls(w=d["w"], temperature=float(d["temperature"][0]), mu=d["mu"], sigma=d["sigma"])


def execute_chain(kg, head: str, chain: Sequence[str]) -> List[str]:
    """沿给定关系序列在图中游走，返回终点实体集合。"""
    frontier = {head}
    for action in chain:
        nxt = set()
        for e in frontier:
            nxt.update(kg.neighbors(e, action))
        frontier = nxt
        if not frontier:
            break
    return sorted(frontier)


def f1_score(pred: set, gold: set) -> float:
    if not pred or not gold:
        return 0.0
    tp = len(pred & gold)
    if tp == 0:
        return 0.0
    p, r = tp / len(pred), tp / len(gold)
    return 2 * p * r / (p + r)


def build_dataset(kg, parser: Parser, qa, max_chain: int = 16, label_thr: float = 0.95):
    """构造弱监督样本：候选链特征 + 该链答案与标准答案的 F1 是否达标。"""
    X, y, meta = [], [], []
    for question, head, gold in qa:
        if not head:
            continue
        q = parser.parse(question)
        head_deg = len(kg.out.get(head, [])) + len(kg.inn.get(head, []))
        pos = 0
        for chain in q.chains[:max_chain]:
            ans = execute_chain(kg, head, chain)
            if not ans:
                continue
            feat = chain_features(q, chain, len(ans), head_deg)
            lab = 1.0 if f1_score(set(ans), gold) >= label_thr else 0.0
            X.append(feat)
            y.append(lab)
            pos += int(lab)
        meta.append({"q": question, "head": head, "gold": sorted(gold), "pos": pos, "cand": len(q.chains[:max_chain])})
    return np.array(X), np.array(y), meta
