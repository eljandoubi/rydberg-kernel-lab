"""Repeated, stratified, nested cross-validation of kernel SVMs on precomputed Gram matrices."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from joblib import Parallel, delayed
from sklearn.model_selection import StratifiedKFold
from sklearn.svm import SVC

C_GRID = (0.1, 1.0, 10.0, 100.0)


@dataclass(frozen=True)
class Family:
    """One method: a Gram matrix per setting of its hyperparameters (the SVM's C is added later)."""

    name: str
    grams: dict[tuple[float, ...], np.ndarray]


@dataclass(frozen=True)
class Outcome:
    correct: np.ndarray
    score: np.ndarray
    chosen: list[tuple[int, int, tuple[float, ...], float]]


def select(
    family: Family,
    train: np.ndarray,
    y: np.ndarray,
    inner: int,
    c_grid: tuple[float, ...],
    seed: int,
) -> tuple[tuple[float, ...], float]:
    """Hyperparameters with the best inner accuracy; the first one wins a tie."""
    folds = list(
        StratifiedKFold(inner, shuffle=True, random_state=seed).split(
            np.zeros(len(train)), y[train]
        )
    )
    best, best_accuracy = None, -1.0
    for key, gram in family.grams.items():
        block = gram[np.ix_(train, train)]
        for c in c_grid:
            accuracies = []
            for fit, held in folds:
                model = SVC(C=c, kernel="precomputed").fit(block[np.ix_(fit, fit)], y[train][fit])
                predicted = model.predict(block[np.ix_(held, fit)])
                accuracies.append(np.mean(predicted == y[train][held]))
            accuracy = float(np.mean(accuracies))
            if accuracy > best_accuracy + 1e-12:
                best, best_accuracy = (key, c), accuracy
    assert best is not None
    return best


def one_fold(
    family: Family,
    y: np.ndarray,
    train: np.ndarray,
    test: np.ndarray,
    inner: int,
    c_grid: tuple[float, ...],
    seed: int,
):
    key, c = select(family, train, y, inner, c_grid, seed)
    gram = family.grams[key]
    model = SVC(C=c, kernel="precomputed").fit(gram[np.ix_(train, train)], y[train])
    block = gram[np.ix_(test, train)]
    return model.predict(block) == y[test], model.decision_function(block), key, c


def outer_splits(y: np.ndarray, repeats: int, folds: int, seed: int):
    """Stratified train and test indices; each repeat reshuffles the graphs."""
    for repeat in range(repeats):
        outer = StratifiedKFold(folds, shuffle=True, random_state=seed * 1000 + repeat)
        for fold, (train, test) in enumerate(outer.split(np.zeros(len(y)), y)):
            yield repeat, fold, train, test


def evaluate_family(
    family: Family,
    y: np.ndarray,
    repeats: int = 5,
    folds: int = 10,
    inner: int = 5,
    c_grid: tuple[float, ...] = C_GRID,
    seed: int = 0,
    n_jobs: int = 1,
) -> Outcome:
    """Nested cross-validation repeated with new splits; every graph is tested once per repeat."""
    jobs, tests = [], []
    for repeat, fold, train, test in outer_splits(y, repeats, folds, seed):
        inner_seed = (seed * 1000 + repeat) * 100 + fold
        jobs.append(delayed(one_fold)(family, y, train, test, inner, c_grid, inner_seed))
        tests.append((repeat, fold, test))
    results = Parallel(n_jobs=n_jobs, prefer="threads")(jobs)
    correct = np.full((repeats, len(y)), -1, dtype=np.int8)
    score = np.zeros((repeats, len(y)))
    chosen = []
    for (repeat, fold, test), (hit, decision, key, c) in zip(tests, results, strict=True):
        correct[repeat, test] = hit
        score[repeat, test] = decision
        chosen.append((repeat, fold, key, c))
    if (correct < 0).any():
        raise RuntimeError("a graph was not tested in every repeat")
    return Outcome(correct=correct.astype(bool), score=score, chosen=chosen)


def evaluate_majority(y: np.ndarray, repeats: int = 5, folds: int = 10, seed: int = 0) -> Outcome:
    """Always predict the commonest class of the training folds, on the same splits."""
    correct = np.zeros((repeats, len(y)), dtype=bool)
    for repeat, _, train, test in outer_splits(y, repeats, folds, seed):
        correct[repeat, test] = y[test] == np.bincount(y[train]).argmax()
    return Outcome(correct=correct, score=np.zeros(correct.shape), chosen=[])


def shuffled_labels(y: np.ndarray, seed: int) -> np.ndarray:
    return np.random.default_rng(seed).permutation(y)
