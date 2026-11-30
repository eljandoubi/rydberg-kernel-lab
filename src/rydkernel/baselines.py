"""Classical graph features: size, degree shares, Weisfeiler-Lehman counts and independent sets."""

from __future__ import annotations

from collections import Counter

import numpy as np

from rydkernel.graphs import Graph


def size_features(graphs: list[Graph]) -> np.ndarray:
    """Number of nodes and number of edges."""
    return np.array([[g.n, len(g.edges)] for g in graphs], dtype=float)


def degree_shares(graphs: list[Graph]) -> np.ndarray:
    """Share of the nodes of each graph with degree 0, 1, ... up to the largest degree seen."""
    degrees = [g.degrees() for g in graphs]
    width = max(max(d, default=0) for d in degrees) + 1
    shares = np.zeros((len(graphs), width))
    for row, found in enumerate(degrees):
        for degree, count in Counter(found).items():
            shares[row, degree] = count / len(found)
    return shares


def wl_counts(graphs: list[Graph], depth: int, labeled: bool) -> list[list[Counter]]:
    """Colour counts of every graph after 0..depth Weisfeiler-Lehman refinements.

    One colour dictionary is shared by all graphs, so equal colours mean equal subtrees.
    """
    colors = [list(g.node_labels) if labeled else [0] * g.n for g in graphs]
    neighbors = [g.neighbors() for g in graphs]
    stages = [[Counter(c) for c in colors]]
    for _ in range(depth):
        dictionary: dict[tuple, int] = {}
        refined = []
        for current, adjacent in zip(colors, neighbors, strict=True):
            keys = [
                (current[v], tuple(sorted(current[u] for u in adjacent[v])))
                for v in range(len(current))
            ]
            refined.append([dictionary.setdefault(key, len(dictionary)) for key in keys])
        colors = refined
        stages.append([Counter(c) for c in colors])
    return stages


def wl_grams(graphs: list[Graph], depth: int, labeled: bool) -> list[np.ndarray]:
    """Normalised Weisfeiler-Lehman subtree kernels for depth 0..depth (each adds one stage)."""
    total = np.zeros((len(graphs), len(graphs)))
    grams = []
    for counts in wl_counts(graphs, depth, labeled):
        vocabulary = sorted({color for c in counts for color in c})
        column = {color: i for i, color in enumerate(vocabulary)}
        features = np.zeros((len(graphs), len(vocabulary)))
        for row, c in enumerate(counts):
            for color, number in c.items():
                features[row, column[color]] = number
        total = total + features @ features.T
        scale = np.sqrt(np.diag(total))
        grams.append(total / np.outer(scale, scale))
    return grams


def independent_set_counts(graph: Graph) -> list[int]:
    """Number of independent sets of each size 0..n, branching on the vertex of highest degree."""
    adjacent = [frozenset(nodes) for nodes in graph.neighbors()]
    cache: dict[frozenset[int], tuple[int, ...]] = {}

    def components(nodes: frozenset[int]) -> list[frozenset[int]]:
        left, found = set(nodes), []
        while left:
            stack, part = [left.pop()], set()
            while stack:
                v = stack.pop()
                part.add(v)
                for u in adjacent[v] & left:
                    left.discard(u)
                    stack.append(u)
            found.append(frozenset(part))
        return found

    def multiply(a: tuple[int, ...], b: tuple[int, ...]) -> tuple[int, ...]:
        out = [0] * (len(a) + len(b) - 1)
        for i, x in enumerate(a):
            for j, y in enumerate(b):
                out[i + j] += x * y
        return tuple(out)

    def count(nodes: frozenset[int]) -> tuple[int, ...]:
        if nodes in cache:
            return cache[nodes]
        parts = components(nodes)
        if len(parts) != 1:
            result = (1,)
            for part in parts:
                result = multiply(result, count(part))
        else:
            v = max(nodes, key=lambda u: len(adjacent[u] & nodes))
            without = count(nodes - {v})
            with_v = (0, *count(nodes - adjacent[v] - {v}))
            size = max(len(without), len(with_v))
            result = tuple(
                (without[k] if k < len(without) else 0) + (with_v[k] if k < len(with_v) else 0)
                for k in range(size)
            )
        cache[nodes] = result
        return result

    counts = list(count(frozenset(range(graph.n))))
    return counts + [0] * (graph.n + 1 - len(counts))


def hardcore_histogram(counts: list[int], fugacity: float) -> np.ndarray:
    """Share of the hard-core gas weight on sets of each size: count * fugacity**k, normalised."""
    if fugacity <= 0:
        raise ValueError("the fugacity must be positive")
    sizes = np.arange(len(counts))
    with np.errstate(divide="ignore"):
        logs = np.log(np.array(counts, dtype=float)) + sizes * np.log(fugacity)
    weights = np.exp(logs - logs.max())
    return weights / weights.sum()
