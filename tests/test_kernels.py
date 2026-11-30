import math

import numpy as np
import pytest
from scipy.spatial.distance import jensenshannon

from rydkernel.kernels import entropy, exp_gram, js_divergence, library_histograms, pooled_gram


def hand_entropy(p):
    return -sum(x * math.log(x) for x in p if x > 0)


def random_histograms(rng, rows, bins):
    return rng.dirichlet(np.ones(bins), size=rows)


def test_entropy_of_a_uniform_histogram_is_log_of_the_bin_count():
    assert entropy(np.full(4, 0.25)) == pytest.approx(math.log(4))
    assert entropy(np.array([1.0, 0.0, 0.0])) == 0.0


def test_divergence_of_disjoint_histograms_is_log_two():
    d = js_divergence(np.array([[1.0, 0.0]]), np.array([[0.0, 1.0]]))
    assert d[0, 0] == pytest.approx(math.log(2))


def test_divergence_matches_a_value_worked_out_by_hand():
    p, q = [0.5, 0.5], [1.0, 0.0]
    mixture = [0.75, 0.25]
    expected = hand_entropy(mixture) - 0.5 * (hand_entropy(p) + hand_entropy(q))
    d = js_divergence(np.array([p]), np.array([q]))
    assert d[0, 0] == pytest.approx(expected, abs=1e-15)
    assert expected == pytest.approx(0.2157616, abs=1e-6)


def test_divergence_equals_the_square_of_scipy_distance():
    rng = np.random.default_rng(0)
    a, b = random_histograms(rng, 6, 9), random_histograms(rng, 5, 9)
    d = js_divergence(a, b)
    assert d.shape == (6, 5)
    for i in range(6):
        for j in range(5):
            assert d[i, j] == pytest.approx(jensenshannon(a[i], b[j]) ** 2, abs=1e-12)


def test_divergence_is_symmetric_zero_on_the_diagonal_and_ignores_zero_padding():
    rng = np.random.default_rng(1)
    a = random_histograms(rng, 7, 6)
    d = js_divergence(a, a)
    assert d == pytest.approx(d.T)
    assert np.diag(d) == pytest.approx(0.0, abs=1e-15)
    padded = np.pad(a, ((0, 0), (0, 5)))
    assert js_divergence(padded, padded) == pytest.approx(d)


def test_gram_has_unit_diagonal_and_is_positive_semidefinite():
    rng = np.random.default_rng(2)
    a = random_histograms(rng, 30, 12)
    for mu in (0.5, 5.0, 100.0):
        gram = exp_gram(js_divergence(a, a), mu)
        assert np.diag(gram) == pytest.approx(1.0)
        assert np.linalg.eigvalsh(gram).min() > -1e-10


def test_gram_value_is_exp_of_minus_mu_times_the_divergence():
    gram = exp_gram(np.array([[0.0, 0.3], [0.3, 0.0]]), mu=2.0)
    assert gram[0, 1] == pytest.approx(math.exp(-0.6))


def test_library_histograms_empty_the_full_bin_of_each_graph_and_rescale_the_rest():
    hist = np.array(
        [
            [[0.5, 0.0, 0.3, 0.2, 0.0], [0.1, 0.2, 0.3, 0.4, 0.0]],
            [[0.9, 0.1, 0.0, 0.0, 0.0], [0.2, 0.4, 0.4, 0.0, 0.0]],
        ]
    )
    out = library_histograms(hist, np.array([3, 2]))
    assert out[0, 0].tolist() == pytest.approx([0.5 / 0.8, 0.0, 0.3 / 0.8, 0.0, 0.0])
    assert out[0, 1].tolist() == pytest.approx([1 / 6, 2 / 6, 3 / 6, 0.0, 0.0])
    assert out[1, 0].tolist() == pytest.approx([0.9, 0.1, 0.0, 0.0, 0.0])
    assert out[1, 1].tolist() == pytest.approx([1 / 3, 2 / 3, 0.0, 0.0, 0.0])
    assert hist[0, 0, 3] == 0.2


def test_library_histograms_match_scipy_on_the_vectors_the_library_builds():
    rng = np.random.default_rng(4)
    hist = random_histograms(rng, 6, 7)[:, None, :]
    sizes = np.array([6, 6, 5, 4, 3, 6])
    out = library_histograms(hist, sizes)[:, 0]
    for a, b in ((0, 1), (2, 3), (4, 5)):
        raw_a, raw_b = hist[a, 0].copy(), hist[b, 0].copy()
        raw_a[sizes[a]] = raw_b[sizes[b]] = 0.0
        expected = jensenshannon(raw_a, raw_b) ** 2
        assert js_divergence(out[a : a + 1], out[b : b + 1])[0, 0] == pytest.approx(expected)


def test_library_histograms_refuse_a_graph_with_every_shot_in_the_full_bin():
    hist = np.array([[[0.0, 0.0, 1.0]]])
    with pytest.raises(ValueError, match="every atom is excited"):
        library_histograms(hist, np.array([2]))


def test_pooled_gram_is_the_mean_of_the_stage_kernels():
    rng = np.random.default_rng(3)
    stages = [random_histograms(rng, 10, 5) for _ in range(3)]
    divergences = [js_divergence(s, s) for s in stages]
    gram = pooled_gram(divergences, mu=3.0)
    expected = sum(np.exp(-3.0 * d) for d in divergences) / 3
    assert gram == pytest.approx(expected)
    assert np.linalg.eigvalsh(gram).min() > -1e-10
