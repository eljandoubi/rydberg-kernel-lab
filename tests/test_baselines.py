import itertools
import math

import numpy as np
import pytest

from rydkernel.baselines import (
    degree_shares,
    hardcore_histogram,
    independent_set_counts,
    size_features,
    wl_counts,
    wl_grams,
)
from rydkernel.graphs import Graph


def graph(n, edges, labels=None, label=0, idx=0):
    return Graph(idx, label, tuple(labels or [0] * n), tuple(edges))


def path(n):
    return graph(n, [(i, i + 1) for i in range(n - 1)])


def cycle(n):
    return graph(n, [(i, i + 1) for i in range(n - 1)] + [(0, n - 1)])


def brute_force_counts(g):
    edges = set(g.edges)
    counts = [0] * (g.n + 1)
    for size in range(g.n + 1):
        for subset in itertools.combinations(range(g.n), size):
            if not any((a, b) in edges for a, b in itertools.combinations(subset, 2)):
                counts[size] += 1
    return counts


def test_size_features_are_nodes_and_edges():
    x = size_features([path(3), cycle(4)])
    assert x.tolist() == [[3.0, 2.0], [4.0, 4.0]]


def test_degree_shares_of_a_star():
    star = graph(4, [(0, 1), (0, 2), (0, 3)])
    shares = degree_shares([star, path(2)])
    assert shares[0].tolist() == [0.0, 0.75, 0.0, 0.25]
    assert shares[1].tolist() == [0.0, 1.0, 0.0, 0.0]


def test_wl_counts_by_hand_for_a_path_and_a_triangle():
    stages = wl_counts([path(3), cycle(3)], depth=1, labeled=False)
    assert [dict(c) for c in stages[0]] == [{0: 3}, {0: 3}]
    path_counts, triangle_counts = stages[1]
    assert sorted(path_counts.values()) == [1, 2]
    assert list(triangle_counts.values()) == [3]
    shared = set(path_counts) & set(triangle_counts)
    assert len(shared) == 1


def test_wl_gram_by_hand_for_a_path_and_a_triangle():
    grams = wl_grams([path(3), cycle(3)], depth=1, labeled=False)
    assert grams[0] == pytest.approx(np.ones((2, 2)))
    # stage 0 adds 3*3, stage 1 adds 2*2+1*1 for the path, 3*3 for the triangle, 1*3 across
    expected = 12 / math.sqrt(14 * 18)
    assert grams[1][0, 1] == pytest.approx(expected)
    assert np.diag(grams[1]) == pytest.approx(1.0)


def test_wl_labels_separate_graphs_that_look_alike_without_them():
    a = graph(2, [(0, 1)], labels=[0, 0])
    b = graph(2, [(0, 1)], labels=[0, 1])
    assert wl_grams([a, b], depth=0, labeled=False)[0][0, 1] == pytest.approx(1.0)
    assert wl_grams([a, b], depth=0, labeled=True)[0][0, 1] == pytest.approx(2 / math.sqrt(2 * 4))


def test_wl_gram_does_not_depend_on_node_order():
    a = graph(4, [(0, 1), (1, 2), (2, 3)], labels=[0, 1, 1, 0])
    permuted = graph(4, [(0, 1), (0, 3), (2, 3)], labels=[1, 0, 0, 1])
    other = graph(4, [(0, 1), (0, 2), (0, 3)], labels=[0, 1, 1, 0])
    gram = wl_grams([a, permuted, other], depth=3, labeled=True)[3]
    assert gram[0, 1] == pytest.approx(1.0)
    assert gram[0, 2] < 1.0


def test_wl_refinement_ignores_the_order_in_which_the_neighbours_are_listed():
    # the centre sees the colours 1 and 2 in one order in `a` and in the other in `b`
    a = graph(3, [(0, 1), (0, 2)], labels=[0, 1, 2])
    b = graph(3, [(0, 1), (0, 2)], labels=[0, 2, 1])
    assert wl_grams([a, b], depth=1, labeled=True)[1][0, 1] == pytest.approx(1.0)


def test_independent_set_counts_for_graphs_known_by_hand():
    complete = graph(4, [(j, i) for i in range(4) for j in range(i)])
    assert independent_set_counts(complete) == [1, 4, 0, 0, 0]
    assert independent_set_counts(path(4)) == [1, 4, 3, 0, 0]
    assert independent_set_counts(cycle(5)) == [1, 5, 5, 0, 0, 0]
    assert independent_set_counts(graph(3, [])) == [1, 3, 3, 1]
    assert independent_set_counts(graph(4, [(0, 1), (0, 2), (0, 3)])) == [1, 4, 3, 1, 0]
    assert independent_set_counts(graph(0, [])) == [1]


def test_independent_set_counts_match_brute_force_on_random_graphs():
    rng = np.random.default_rng(5)
    for n in (5, 8, 10):
        for _ in range(6):
            edges = [(i, j) for i in range(n) for j in range(i + 1, n) if rng.random() < 0.3]
            g = graph(n, edges)
            assert independent_set_counts(g) == brute_force_counts(g)


def test_independent_set_counts_scale_to_long_paths_and_cycles():
    fibonacci = [1, 2]
    for _ in range(30):
        fibonacci.append(fibonacci[-1] + fibonacci[-2])
    assert sum(independent_set_counts(path(30))) == fibonacci[30]
    lucas = [2, 1]
    for _ in range(30):
        lucas.append(lucas[-1] + lucas[-2])
    assert sum(independent_set_counts(cycle(30))) == lucas[30]


def test_hardcore_histogram_follows_count_times_fugacity_power():
    assert hardcore_histogram([1, 3], 2.0).tolist() == pytest.approx([1 / 7, 6 / 7])
    assert hardcore_histogram([1, 3, 1], 1.0).tolist() == pytest.approx([0.2, 0.6, 0.2])
    assert hardcore_histogram([1, 3, 0, 0], 4.0).sum() == pytest.approx(1.0)
    assert hardcore_histogram([1, 3, 0, 0], 4.0)[2:].tolist() == [0.0, 0.0]


def test_hardcore_histogram_needs_a_positive_fugacity():
    with pytest.raises(ValueError, match="positive"):
        hardcore_histogram([1, 1], 0.0)
