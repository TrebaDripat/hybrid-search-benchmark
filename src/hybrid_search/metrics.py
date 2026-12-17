from __future__ import annotations

import math
from typing import Sequence

import numpy as np
from scipy import stats


def dcg_at_k(relevances: Sequence[int], k: int) -> float:
    total = 0.0
    for idx, rel in enumerate(relevances[:k]):
        if rel > 0:
            total += ((2**rel) - 1) / math.log2(idx + 2)
    return total


def ndcg_at_k(ranked_skus: Sequence[str], qrel: dict[str, int], k: int = 10) -> float:
    if not qrel:
        return 0.0
    actual_rels = [qrel.get(sku, 0) for sku in ranked_skus[:k]]
    ideal_rels = sorted(qrel.values(), reverse=True)
    idcg = dcg_at_k(ideal_rels, k)
    if idcg == 0.0:
        return 0.0
    return dcg_at_k(actual_rels, k) / idcg


def mrr_at_k(ranked_skus: Sequence[str], qrel: dict[str, int], k: int = 10) -> float:
    for rank_1based, sku in enumerate(ranked_skus[:k], start=1):
        if qrel.get(sku, 0) > 0:
            return 1.0 / rank_1based
    return 0.0


def recall_at_k(ranked_skus: Sequence[str], qrel: dict[str, int], k: int = 10) -> float:
    relevant = {sku for sku, grade in qrel.items() if grade > 0}
    if not relevant:
        return 0.0
    found = sum(1 for sku in ranked_skus[:k] if sku in relevant)
    return found / len(relevant)


def precision_at_k(ranked_skus: Sequence[str], qrel: dict[str, int], k: int = 3) -> float:
    if k <= 0:
        return 0.0
    window = ranked_skus[:k]
    hits = sum(1 for sku in window if qrel.get(sku, 0) > 0)
    return hits / k


def percentile(values: Sequence[float], p: float) -> float:
    if not values:
        return 0.0
    return float(np.percentile(np.asarray(values, dtype=np.float64), p))


def paired_ttest(baseline_scores: Sequence[float], candidate_scores: Sequence[float]) -> dict[str, float]:
    """Two-sided paired t-test comparing per-query metric distributions."""
    base = np.asarray(baseline_scores, dtype=np.float64)
    cand = np.asarray(candidate_scores, dtype=np.float64)
    diff = cand - base
    mean_diff = float(np.mean(diff))
    if np.allclose(diff, 0.0):
        return {"mean_delta": 0.0, "t_statistic": 0.0, "p_value": 1.0}

    t_stat, p_val = stats.ttest_rel(cand, base)
    return {
        "mean_delta": round(mean_diff, 4),
        "t_statistic": round(float(t_stat), 4),
        "p_value": round(float(p_val), 6),
    }
