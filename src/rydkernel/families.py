"""The methods of the study, each a family of Gram matrices over the same graphs."""

from __future__ import annotations

import numpy as np

from rydkernel.baselines import (
    degree_shares,
    hardcore_histogram,
    independent_set_counts,
    size_features,
    wl_grams,
)
from rydkernel.dataset import Dataset
from rydkernel.graphs import Graph
from rydkernel.kernels import exp_gram, js_divergence, library_histograms, pooled_gram
from rydkernel.protocol import Family

MU_GRID = (1.0, 3.0, 10.0, 30.0, 100.0, 300.0)
GAMMA_GRID = (0.01, 0.1, 1.0)
WL_DEPTHS = (0, 1, 2, 3, 4, 5)
FUGACITIES = (0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0)
LIBRARY_SETTING = (1, "global")


def standardize(x: np.ndarray) -> np.ndarray:
    """Zero mean and unit variance per column, computed on all graphs without using labels."""
    scale = x.std(axis=0)
    return (x - x.mean(axis=0)) / np.where(scale > 0, scale, 1.0)


def rbf_family(name: str, features: np.ndarray, gammas: tuple[float, ...] = GAMMA_GRID) -> Family:
    z = standardize(features)
    squared = ((z[:, None, :] - z[None, :, :]) ** 2).sum(axis=-1)
    return Family(name, {(g,): np.exp(-g * squared) for g in gammas})


def wl_family(
    name: str, graphs: list[Graph], labeled: bool, depths: tuple[int, ...] = WL_DEPTHS
) -> Family:
    grams = wl_grams(graphs, max(depths), labeled)
    return Family(name, {(float(d),): grams[d] for d in depths})


def qek_family(
    name: str, hist: np.ndarray, pooled: bool, mu_grid: tuple[float, ...] = MU_GRID
) -> Family:
    """hist has shape (graphs, times, bins): the kernel of the last time, or the mean over times."""
    if pooled:
        divergences = [js_divergence(hist[:, t], hist[:, t]) for t in range(hist.shape[1])]
        return Family(name, {(mu,): pooled_gram(divergences, mu) for mu in mu_grid})
    divergence = js_divergence(hist[:, -1], hist[:, -1])
    return Family(name, {(mu,): exp_gram(divergence, mu) for mu in mu_grid})


def hardcore_hist(counts: list[list[int]], fugacity: float) -> np.ndarray:
    """Hard-core histogram of every graph, zero-padded to the largest graph."""
    hist = np.zeros((len(counts), max(len(c) for c in counts)))
    for row, c in enumerate(counts):
        hist[row, : len(c)] = hardcore_histogram(c, fugacity)
    return hist


def hardcore_family(
    name: str,
    graphs: list[Graph],
    pooled: bool,
    mu_grid: tuple[float, ...] = MU_GRID,
    fugacities: tuple[float, ...] = FUGACITIES,
) -> Family:
    """Classical counterpart of the evolution kernel: one fugacity or the mean over all of them."""
    counts = [independent_set_counts(g) for g in graphs]
    divergence = {}
    for lam in fugacities:
        hist = hardcore_hist(counts, lam)
        divergence[lam] = js_divergence(hist, hist)
    if pooled:
        stages = [divergence[lam] for lam in fugacities]
        return Family(name, {(mu,): pooled_gram(stages, mu) for mu in mu_grid})
    return Family(
        name,
        {(lam, mu): exp_gram(divergence[lam], mu) for lam in fugacities for mu in mu_grid},
    )


def build_families(data: Dataset) -> dict[str, Family]:
    graphs = data.graphs
    sizes = np.array([g.n for g in graphs])
    families = [
        rbf_family("size", size_features(graphs)),
        rbf_family("degree", degree_shares(graphs)),
        wl_family("wl", graphs, labeled=False),
        wl_family("wl_labeled", graphs, labeled=True),
        hardcore_family("hardcore", graphs, pooled=False),
        hardcore_family("hardcore_pooled", graphs, pooled=True),
    ]
    for (duration, detuning), quantum in sorted(data.quantum.items()):
        base = f"qek_{duration}us_{detuning}"
        families.append(qek_family(base, quantum.hist, pooled=False))
        families.append(qek_family(f"{base}_pooled", quantum.hist, pooled=True))
        if (duration, detuning) == LIBRARY_SETTING:
            last = library_histograms(quantum.hist[:, -1:], sizes)
            families.append(qek_family(f"{base}_library", last, pooled=False))
    return {family.name: family for family in families}
