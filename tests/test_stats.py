import numpy as np
import pytest

from rydkernel.stats import (
    accuracy_interval,
    auc,
    balanced_accuracy,
    bootstrap_indices,
    interval,
    paired_difference,
    per_graph_accuracy,
)


def test_per_graph_accuracy_is_the_share_of_repeats_that_were_right():
    correct = np.array([[True, False], [True, True]])
    assert per_graph_accuracy(correct).tolist() == [1.0, 0.5]


def test_balanced_accuracy_averages_the_two_classes():
    per_graph = np.array([1.0, 0.0, 0.5])
    y = np.array([0, 0, 1])
    assert balanced_accuracy(per_graph, y) == pytest.approx(0.5)
    assert balanced_accuracy(np.array([1.0, 1.0, 0.0]), y) == pytest.approx(0.5)


def test_bootstrap_indices_are_reproducible_and_in_range():
    first = bootstrap_indices(10, 50, seed=1)
    assert first.shape == (50, 10)
    assert (first == bootstrap_indices(10, 50, seed=1)).all()
    assert not (first == bootstrap_indices(10, 50, seed=2)).all()
    assert first.min() >= 0 and first.max() < 10


def test_interval_takes_the_central_share_of_the_draws():
    low, high = interval(np.arange(101.0), 0.9)
    assert low == pytest.approx(5.0)
    assert high == pytest.approx(95.0)


def test_accuracy_interval_of_a_constant_is_that_constant():
    assert accuracy_interval(np.ones(20)) == (1.0, 1.0, 1.0)


def test_accuracy_interval_width_matches_the_binomial_formula():
    rng = np.random.default_rng(0)
    per_graph = (rng.random(1000) < 0.7).astype(float)
    mean, low, high = accuracy_interval(per_graph, n_boot=4000)
    p = per_graph.mean()
    expected_width = 2 * 1.96 * np.sqrt(p * (1 - p) / 1000)
    assert low < mean < high
    assert (high - low) == pytest.approx(expected_width, rel=0.1)


def test_paired_difference_of_identical_methods_is_zero():
    a = np.random.default_rng(1).random(50)
    result = paired_difference(a, a)
    assert result["diff"] == 0.0
    assert result["low"] == result["high"] == 0.0


def test_paired_difference_is_signed_and_contains_the_true_gap():
    rng = np.random.default_rng(2)
    b = (rng.random(400) < 0.6).astype(float)
    a = np.clip(b + (rng.random(400) < 0.15) - (rng.random(400) < 0.05), 0, 1)
    result = paired_difference(a, b)
    assert result["diff"] == pytest.approx((a - b).mean())
    assert result["low"] < result["diff"] < result["high"]
    assert paired_difference(b, a)["diff"] == pytest.approx(-result["diff"])


def test_min_detectable_difference_is_the_power_multiple_of_the_standard_error():
    rng = np.random.default_rng(3)
    a, b = rng.random(100), rng.random(100)
    result = paired_difference(a, b)
    assert result["min_detectable"] == pytest.approx(2.8 * result["se"])
    assert result["se"] == pytest.approx((a - b).std(ddof=1) / 10, rel=0.15)


def test_auc_uses_the_scores_averaged_over_repeats():
    y = np.array([0, 0, 1, 1])
    scores = np.array([[-2.0, -1.0, 1.0, 2.0], [-1.0, -2.0, 2.0, 1.0]])
    assert auc(scores, y) == 1.0
    assert auc(-scores, y) == 0.0


def test_auc_needs_both_classes():
    with pytest.raises(ValueError, match="both classes"):
        auc(np.zeros((1, 3)), np.array([1, 1, 1]))
