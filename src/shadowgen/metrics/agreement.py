"""Agreement between an automatic score and human ratings (pure Python, no SciPy).

Contract
--------
``spearman(x, y) -> float``: Pearson correlation of average ranks (ties averaged); nan if
either side is constant.
``auc(scores, positive) -> float``: P(score of a random positive > random negative), ties count
1/2 (Mann-Whitney U / (n_pos * n_neg)); nan if a class is empty.
``top_k_hits(scores, positive, k) -> int``: positives among the k highest scores (stable order).
"""
from __future__ import annotations

import math
from typing import Sequence


def average_ranks(x: Sequence[float]) -> list[float]:
    order = sorted(range(len(x)), key=lambda i: x[i])
    ranks = [0.0] * len(x)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and x[order[j + 1]] == x[order[i]]:
            j += 1
        for k in range(i, j + 1):
            ranks[order[k]] = (i + j) / 2 + 1
        i = j + 1
    return ranks


def pearson(x: Sequence[float], y: Sequence[float]) -> float:
    n = len(x)
    mx, my = sum(x) / n, sum(y) / n
    sxy = sum((a - mx) * (b - my) for a, b in zip(x, y))
    sxx = sum((a - mx) ** 2 for a in x)
    syy = sum((b - my) ** 2 for b in y)
    return sxy / math.sqrt(sxx * syy) if sxx > 0 and syy > 0 else math.nan


def spearman(x: Sequence[float], y: Sequence[float]) -> float:
    return pearson(average_ranks(x), average_ranks(y))


def auc(scores: Sequence[float], positive: Sequence[bool]) -> float:
    ranks = average_ranks(scores)
    n_pos = sum(positive)
    n_neg = len(scores) - n_pos
    if n_pos == 0 or n_neg == 0:
        return math.nan
    r_pos = sum(r for r, p in zip(ranks, positive) if p)
    return (r_pos - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)


def top_k_hits(scores: Sequence[float], positive: Sequence[bool], k: int) -> int:
    order = sorted(range(len(scores)), key=lambda i: -scores[i])
    return sum(positive[i] for i in order[:k])
