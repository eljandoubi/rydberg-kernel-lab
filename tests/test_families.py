import math

import numpy as np
import pytest
from toy import toy_archive

from rydkernel.baselines import hardcore_histogram, wl_grams
from rydkernel.dataset import load_dataset
from rydkernel.families import (
    FUGACITIES,
    MU_GRID,
    build_families,
    hardcore_family,
    hardcore_hist,
    qek_family,
    rbf_family,
    standardize,
    wl_family,
)
from rydkernel.fetch import archive_name
from rydkernel.graphs import Graph
from rydkernel.kernels import js_divergence


def graph(n, edges, label=0, idx=0):
    return Graph(idx, label, tuple([0] * n), tuple(edges))


def toy_graphs():
    return [
        graph(3, [(0, 1), (1, 2)]),
        graph(3, [(0, 1), (1, 2), (0, 2)]),
        graph(4, [(0, 1), (1, 2), (2, 3)]),
        graph(2, []),
    ]


def test_standardize_gives_zero_mean_unit_variance_and_tolerates_constants():
    x = np.array([[1.0, 5.0], [3.0, 5.0], [5.0, 5.0]])
    z = standardize(x)
    assert z.mean(axis=0) == pytest.approx([0.0, 0.0])
    assert z[:, 0].std() == pytest.approx(1.0)
    assert z[:, 1].tolist() == [0.0, 0.0, 0.0]


def test_rbf_family_matches_a_value_worked_out_by_hand():
    family = rbf_family("x", np.array([[0.0], [2.0]]), gammas=(0.1,))
    # standardised to -1 and 1: squared distance 4
    assert family.grams[(0.1,)][0, 1] == pytest.approx(math.exp(-0.4))
    assert family.grams[(0.1,)][0, 0] == 1.0


def test_wl_family_has_one_gram_per_depth_taken_from_the_wl_kernel():
    graphs = toy_graphs()
    family = wl_family("wl", graphs, labeled=False, depths=(0, 2))
    reference = wl_grams(graphs, 2, labeled=False)
    assert list(family.grams) == [(0.0,), (2.0,)]
    assert family.grams[(2.0,)] == pytest.approx(reference[2])


def test_qek_family_uses_the_last_time_or_the_mean_over_times():
    hist = np.array(
        [
            [[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
            [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        ]
    )
    final = qek_family("q", hist, pooled=False, mu_grid=(1.0, 2.0))
    pooled = qek_family("q", hist, pooled=True, mu_grid=(1.0, 2.0))
    assert list(final.grams) == [(1.0,), (2.0,)]
    # disjoint histograms are log 2 apart, identical ones are 0 apart
    assert final.grams[(2.0,)][0, 1] == pytest.approx(math.exp(-2 * math.log(2)))
    assert pooled.grams[(2.0,)][0, 1] == pytest.approx((1 + math.exp(-2 * math.log(2))) / 2)


def test_hardcore_hist_pads_to_the_largest_graph_and_follows_the_histogram():
    counts = [[1, 3, 1], [1, 3, 0, 0]]
    hist = hardcore_hist(counts, 1.0)
    assert hist.shape == (2, 4)
    assert hist[0].tolist() == pytest.approx([0.2, 0.6, 0.2, 0.0])
    assert hist[1] == pytest.approx(hardcore_histogram([1, 3, 0, 0], 1.0))


def test_hardcore_family_single_has_a_gram_per_fugacity_and_mu_and_pooled_one_per_mu():
    graphs = toy_graphs()
    single = hardcore_family("h", graphs, pooled=False, mu_grid=(1.0, 10.0), fugacities=(0.5, 2.0))
    pooled = hardcore_family("h", graphs, pooled=True, mu_grid=(1.0, 10.0), fugacities=(0.5, 2.0))
    assert list(single.grams) == [(0.5, 1.0), (0.5, 10.0), (2.0, 1.0), (2.0, 10.0)]
    assert list(pooled.grams) == [(1.0,), (10.0,)]
    assert not np.allclose(single.grams[(0.5, 10.0)], single.grams[(2.0, 10.0)])
    mean = (single.grams[(0.5, 10.0)] + single.grams[(2.0, 10.0)]) / 2
    assert pooled.grams[(10.0,)] == pytest.approx(mean)


def test_the_hardcore_kernel_cannot_tell_isomorphic_graphs_apart():
    twin = graph(3, [(0, 2), (2, 1)])
    family = hardcore_family("h", [toy_graphs()[0], twin], pooled=True)
    assert family.grams[(10.0,)][0, 1] == pytest.approx(1.0)


def test_build_families_names_and_properties_on_a_toy_dataset(tmp_path):
    (tmp_path / "raw").mkdir()
    for detuning, shift in (("global", 0), ("local", 5)):
        toy_archive(tmp_path / "raw" / archive_name("TOY", 1, detuning), shift=shift)
    data = load_dataset(tmp_path, "TOY", durations=(1,))
    families = build_families(data)
    assert list(families) == [
        "size",
        "degree",
        "wl",
        "wl_labeled",
        "hardcore",
        "hardcore_pooled",
        "qek_1us_global",
        "qek_1us_global_pooled",
        "qek_1us_global_library",
        "qek_1us_local",
        "qek_1us_local_pooled",
    ]
    for family in families.values():
        for gram in family.grams.values():
            assert gram.shape == (4, 4)
            assert gram == pytest.approx(gram.T)
            assert np.linalg.eigvalsh(gram).min() > -1e-9
    assert len(families["qek_1us_global"].grams) == len(MU_GRID)
    assert len(families["hardcore"].grams) == len(MU_GRID) * len(FUGACITIES)


def test_the_library_family_empties_the_all_excited_bin_of_every_graph(tmp_path):
    (tmp_path / "raw").mkdir()
    for detuning in ("global", "local"):
        toy_archive(tmp_path / "raw" / archive_name("TOY", 1, detuning))
    families = build_families(load_dataset(tmp_path, "TOY", durations=(1,)))
    mu = 10.0
    plain = families["qek_1us_global"].grams[(mu,)]
    library = families["qek_1us_global_library"].grams[(mu,)]
    # archive order 0, 1, 2, 3: at the last time graph 0 has 0.8 of its shots in the full bin
    full = np.array([[0.2, 0.0, 0.8, 0.0, 0.0], [0.5, 0.5, 0.0, 0.0, 0.0]])
    emptied = np.array([[1.0, 0.0, 0.0, 0.0, 0.0], [0.5, 0.5, 0.0, 0.0, 0.0]])
    assert plain[0, 1] == pytest.approx(math.exp(-mu * js_divergence(full[:1], full[1:])[0, 0]))
    assert library[0, 1] == pytest.approx(
        math.exp(-mu * js_divergence(emptied[:1], emptied[1:])[0, 0])
    )
    assert library[0, 1] != pytest.approx(plain[0, 1])
    assert library[1:, 1:] == pytest.approx(plain[1:, 1:])
