"""Jensen-Shannon kernels on histograms, exp(-mu * JS), as in the quantum evolution kernel."""

from __future__ import annotations

import numpy as np


def entropy(p: np.ndarray) -> np.ndarray:
    """Shannon entropy in nats along the last axis, with 0 log 0 = 0."""
    safe = np.where(p > 0, p, 1.0)
    return -(p * np.log(safe)).sum(axis=-1)


def js_divergence(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pairwise Jensen-Shannon divergence between the rows of a and the rows of b, in nats."""
    mixture = 0.5 * (a[:, None, :] + b[None, :, :])
    js = entropy(mixture) - 0.5 * (entropy(a)[:, None] + entropy(b)[None, :])
    return np.clip(js, 0.0, None)


def exp_gram(divergence: np.ndarray, mu: float) -> np.ndarray:
    return np.exp(-mu * divergence)


def library_histograms(hist: np.ndarray, sizes: np.ndarray) -> np.ndarray:
    """The histograms as qek.kernel.FastQEK sees them.

    The library empties the bin where every atom is excited and scipy's Jensen-Shannon
    distance rescales what is left to sum to one. hist has shape (graphs, times, bins) and
    sizes holds the number of atoms of each graph.
    """
    out = hist.copy()
    out[np.arange(len(out)), :, sizes] = 0.0
    left = out.sum(axis=-1, keepdims=True)
    if (left <= 0).any():
        raise ValueError("a histogram has all its shots in the bin where every atom is excited")
    return out / left


def pooled_gram(divergences: list[np.ndarray], mu: float) -> np.ndarray:
    """Average of the kernels of several stages: a sum of kernels is a kernel."""
    return np.mean([exp_gram(d, mu) for d in divergences], axis=0)
