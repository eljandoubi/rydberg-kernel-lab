"""Graph-level bootstrap intervals for accuracy and for paired differences between methods."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_auc_score

Z_ALPHA = 1.96
Z_POWER = 0.84


def per_graph_accuracy(correct: np.ndarray) -> np.ndarray:
    """Share of the repeats in which each graph was classified correctly."""
    return correct.mean(axis=0)


def balanced_accuracy(per_graph: np.ndarray, y: np.ndarray) -> float:
    return float(np.mean([per_graph[y == label].mean() for label in np.unique(y)]))


def auc(score: np.ndarray, y: np.ndarray) -> float:
    """Area under the ROC curve of the decision values averaged over the repeats."""
    if len(np.unique(y)) < 2:
        raise ValueError("the AUC needs both classes")
    return float(roc_auc_score(y, score.mean(axis=0)))


def bootstrap_indices(n: int, n_boot: int, seed: int) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, n, size=(n_boot, n))


def interval(draws: np.ndarray, level: float) -> tuple[float, float]:
    tail = (1.0 - level) / 2.0 * 100.0
    low, high = np.percentile(draws, [tail, 100.0 - tail])
    return float(low), float(high)


def accuracy_interval(
    per_graph: np.ndarray, level: float = 0.95, n_boot: int = 2000, seed: int = 0
) -> tuple[float, float, float]:
    draws = per_graph[bootstrap_indices(len(per_graph), n_boot, seed)].mean(axis=1)
    low, high = interval(draws, level)
    return float(per_graph.mean()), low, high


def paired_difference(
    a: np.ndarray, b: np.ndarray, level: float = 0.95, n_boot: int = 2000, seed: int = 0
) -> dict[str, float]:
    """Mean of a minus b over graphs, its interval, and the smallest gap 80% power detects."""
    delta = a - b
    draws = delta[bootstrap_indices(len(delta), n_boot, seed)].mean(axis=1)
    low, high = interval(draws, level)
    se = float(draws.std(ddof=1))
    return {
        "diff": float(delta.mean()),
        "low": low,
        "high": high,
        "se": se,
        "min_detectable": (Z_ALPHA + Z_POWER) * se,
    }
