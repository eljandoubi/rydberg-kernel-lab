import numpy as np
import pytest

from rydkernel.dataset import Dataset, Quantum
from rydkernel.graphs import Graph
from rydkernel.protocol import Outcome
from rydkernel.study import (
    SHUFFLED,
    chosen_counts,
    labels_for,
    load_outcomes,
    merge_outcomes,
    run_dataset,
    save_outcomes,
)


def synthetic_dataset(count=24):
    rng = np.random.default_rng(0)
    graphs, hists = [], []
    for i in range(count):
        n = 4 + i % 5
        graphs.append(Graph(i, i % 2, (0,) * n, tuple((a, a + 1) for a in range(n - 1))))
        hist = np.zeros((2, 9))
        hist[:, : n + 1] = rng.dirichlet(np.ones(n + 1), size=2)
        hists.append(hist)
    quantum = {(1, "global"): Quantum(np.array([100, 200]), np.stack(hists))}
    return Dataset("SYN", graphs, quantum)


def test_labels_for_shuffles_only_the_control_runs():
    y = np.arange(10) % 2
    assert (labels_for("wl", y) == y).all()
    shuffled = labels_for("wl" + SHUFFLED, y)
    assert sorted(shuffled) == sorted(y) and (shuffled != y).any()
    assert (labels_for("size" + SHUFFLED, y) == shuffled).all()


def test_run_dataset_scores_the_requested_methods_and_the_shuffled_controls():
    logged = []
    outcomes = run_dataset(
        synthetic_dataset(),
        repeats=1,
        folds=3,
        inner=2,
        only=["size", "qek_1us_global"],
        gin=False,
        log=logged.append,
    )
    assert list(outcomes) == [
        "majority",
        "size",
        "qek_1us_global",
        "qek_1us_global@shuffled",
        "size@shuffled",
    ]
    assert all(out.correct.shape == (1, 24) for out in outcomes.values())
    assert not (outcomes["size"].correct == outcomes["size@shuffled"].correct).all()
    assert [line.split(":")[0] for line in logged] == ["SYN size", "SYN qek_1us_global"]


def test_outcomes_survive_a_save_and_load(tmp_path):
    y = np.array([0, 1, 0, 1])
    outcomes = {
        "a": Outcome(np.array([[True, False, True, True]]), np.array([[0.1, -0.2, 0.3, 0.4]]), []),
        "b@shuffled": Outcome(np.zeros((1, 4), bool), np.zeros((1, 4)), []),
    }
    save_outcomes(tmp_path / "o.npz", y, outcomes)
    loaded_y, loaded = load_outcomes(tmp_path / "o.npz")
    assert (loaded_y == y).all()
    assert set(loaded) == {"a", "b@shuffled"}
    assert (loaded["a"].correct == outcomes["a"].correct).all()
    assert np.allclose(loaded["a"].score, outcomes["a"].score)


def test_merge_adds_new_methods_replaces_repeated_ones_and_keeps_the_controls_last():
    def out(value):
        return Outcome(np.full((1, 4), value, bool), np.zeros((1, 4)), [])

    stored = {"majority": out(True), "size": out(True), "size@shuffled": out(True)}
    new = {"majority": out(True), "wl": out(False), "size": out(False)}
    merged = merge_outcomes(stored, new)
    assert list(merged) == ["majority", "size", "wl", "size@shuffled"]
    assert not merged["size"].correct.any()
    assert merged["size@shuffled"].correct.all()


def test_merge_refuses_outcomes_with_another_number_of_repeats():
    stored = {"size": Outcome(np.ones((5, 4), bool), np.zeros((5, 4)), [])}
    new = {"wl": Outcome(np.ones((1, 4), bool), np.zeros((1, 4)), [])}
    with pytest.raises(ValueError, match="other repeats"):
        merge_outcomes(stored, new)


def test_chosen_counts_tally_the_winning_settings():
    out = Outcome(
        np.zeros((1, 2), bool),
        np.zeros((1, 2)),
        [(0, 0, (10.0,), 1.0), (0, 1, (10.0,), 1.0), (0, 2, (3.0,), 0.1)],
    )
    counts = chosen_counts({"qek": out, "majority": Outcome(out.correct, out.score, [])})
    assert counts == {"qek": {"(10.0,), C=1.0": 2, "(3.0,), C=0.1": 1}}
