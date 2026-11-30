import numpy as np
import pytest

from rydkernel.protocol import (
    Family,
    evaluate_family,
    evaluate_majority,
    outer_splits,
    select,
    shuffled_labels,
)


def rbf(x, gamma):
    sq = ((x[:, None, :] - x[None, :, :]) ** 2).sum(axis=-1)
    return np.exp(-gamma * sq)


def toy_problem(n=80, seed=0, noise=0.0):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, 2))
    y = (x[:, 0] + noise * rng.normal(size=n) > 0).astype(int)
    return x, y


def test_a_separable_problem_is_learned_in_every_repeat():
    x, y = toy_problem()
    family = Family("rbf", {(g,): rbf(x, g) for g in (0.1, 1.0)})
    out = evaluate_family(family, y, repeats=3, folds=5)
    assert out.correct.shape == (3, 80)
    assert out.correct.mean(axis=1).min() > 0.9
    assert len(out.chosen) == 15


def test_every_graph_is_tested_once_per_repeat_and_labels_are_the_truth():
    x, y = toy_problem()
    family = Family("rbf", {(1.0,): rbf(x, 1.0)})
    out = evaluate_family(family, y, repeats=2, folds=4)
    predicted = np.where(out.correct, y, 1 - y)
    assert predicted.shape == (2, 80)
    assert ((out.score > 0).astype(int) == predicted).all()


def test_a_test_graph_cannot_inform_its_own_prediction():
    rng = np.random.default_rng(1)
    y = (rng.random(100) < 0.7).astype(int)
    family = Family("identity", {(0.0,): np.eye(100)})
    out = evaluate_family(family, y, repeats=2, folds=5)
    assert out.correct.mean() == pytest.approx(y.mean(), abs=0.05)


def test_same_seed_gives_the_same_outcome_and_another_seed_other_splits():
    x, y = toy_problem(noise=1.0)
    family = Family("rbf", {(g,): rbf(x, g) for g in (0.1, 1.0)})
    first = evaluate_family(family, y, repeats=2, folds=5, seed=3)
    again = evaluate_family(family, y, repeats=2, folds=5, seed=3)
    other = evaluate_family(family, y, repeats=2, folds=5, seed=4)
    assert (first.correct == again.correct).all()
    assert first.chosen == again.chosen
    assert not (first.correct == other.correct).all()


def test_threads_give_the_same_outcome_as_one_process():
    x, y = toy_problem(noise=1.0)
    family = Family("rbf", {(g,): rbf(x, g) for g in (0.1, 1.0)})
    one = evaluate_family(family, y, repeats=2, folds=5, n_jobs=1)
    many = evaluate_family(family, y, repeats=2, folds=5, n_jobs=2)
    assert (one.correct == many.correct).all()
    assert one.chosen == many.chosen


def test_inner_selection_prefers_the_informative_gram():
    x, y = toy_problem(noise=0.3)
    noise = np.random.default_rng(9).normal(size=(80, 2))
    family = Family("two", {(0.0,): rbf(noise, 1.0), (1.0,): rbf(x, 1.0)})
    out = evaluate_family(family, y, repeats=2, folds=5)
    keys = [key for _, _, key, _ in out.chosen]
    assert keys.count((1.0,)) >= 9


def test_select_returns_the_first_candidate_when_all_tie():
    y = np.array([0, 1] * 20)
    gram = np.ones((40, 40))
    family = Family("flat", {(5.0,): gram, (6.0,): gram})
    key, c = select(family, np.arange(40), y, inner=4, c_grid=(0.1, 1.0), seed=0)
    assert (key, c) == ((5.0,), 0.1)


def test_majority_baseline_scores_the_share_of_the_commonest_class():
    y = np.array([0] * 70 + [1] * 30)
    out = evaluate_majority(y, repeats=2, folds=10)
    assert out.correct.mean() == pytest.approx(0.7)
    assert out.correct.shape == (2, 100)


def test_shuffled_labels_keep_the_class_counts_and_change_the_order():
    y = np.array([0] * 7 + [1] * 3)
    shuffled = shuffled_labels(y, seed=1)
    assert sorted(shuffled) == sorted(y)
    assert (shuffled != y).any()
    assert (shuffled_labels(y, seed=1) == shuffled).all()


def test_outer_splits_test_each_graph_once_per_repeat_with_disjoint_train_parts():
    y = np.array([0] * 30 + [1] * 20)
    splits = list(outer_splits(y, repeats=2, folds=5, seed=0))
    assert len(splits) == 10
    for repeat in (0, 1):
        tested = np.concatenate([test for r, _, _, test in splits if r == repeat])
        assert sorted(tested) == list(range(50))
    for _, _, train, test in splits:
        assert set(train).isdisjoint(test)
        assert set(y[test]) == {0, 1}
        assert y[test].sum() == 4
    first = [test for r, f, _, test in splits if (r, f) == (0, 0)][0]
    second = [test for r, f, _, test in splits if (r, f) == (1, 0)][0]
    assert not np.array_equal(first, second)
    again = list(outer_splits(y, repeats=2, folds=5, seed=0))
    assert all(np.array_equal(a[3], b[3]) for a, b in zip(splits, again, strict=True))
