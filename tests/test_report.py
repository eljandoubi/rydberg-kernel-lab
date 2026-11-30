import numpy as np
import pytest

from rydkernel.protocol import Outcome
from rydkernel.report import (
    MARKERS,
    contrast_table,
    fill_markers,
    markdown,
    method_table,
    summarize,
    verdicts,
)


def outcome(rows, score=None):
    correct = np.array(rows, dtype=bool)
    return Outcome(correct, np.zeros(correct.shape) if score is None else np.array(score), [])


def test_summarize_reports_accuracy_balanced_accuracy_and_the_best_classical_method():
    y = np.array([0, 0, 0, 0, 0, 0, 1, 1, 1, 1])
    strong = [[1, 1, 1, 1, 1, 1, 1, 1, 0, 0], [1, 1, 1, 1, 1, 1, 1, 0, 0, 0]]
    weak = [[1, 1, 1, 1, 1, 1, 0, 0, 0, 0]] * 2
    scores = np.linspace(-1, 1, 10)[None, :].repeat(2, axis=0)
    outcomes = {
        "majority": outcome(weak),
        "size": outcome(weak, scores),
        "wl": outcome(strong, scores),
        "wl@shuffled": outcome(weak, scores),
    }
    summary = summarize(y, outcomes, n_boot=200)
    assert summary["n"] == 10
    assert summary["majority_rate"] == 0.6
    assert summary["best_classical"] == "wl"
    wl = summary["methods"]["wl"]
    assert wl["accuracy"] == pytest.approx(0.75)
    assert wl["balanced"] == pytest.approx((1.0 + 0.375) / 2)
    assert wl["low"] <= 0.75 <= wl["high"]
    assert wl["sd_repeats"] == pytest.approx(np.std([0.8, 0.7], ddof=1))
    assert summary["methods"]["majority"]["auc"] is None
    assert "vs_majority" not in summary["methods"]["majority"]
    assert "vs_majority" not in summary["methods"]["wl@shuffled"]
    assert summary["methods"]["wl"]["vs_majority"]["diff"] == pytest.approx(0.75 - 0.6)
    assert summary["methods"]["wl"]["auc"] == pytest.approx(1.0)


def test_best_classical_resolves_the_last_two_contrasts():
    y = np.array([0, 1] * 5)
    right = [[1] * 10] * 2
    half = [[1, 0] * 5] * 2
    flat = np.zeros((2, 10))
    outcomes = {
        "majority": outcome(half),
        "size": outcome(half, flat),
        "wl": outcome(right, flat),
        "qek_1us_global_pooled": outcome(half, flat),
        "qek_1us_local_pooled": outcome(right, flat),
    }
    summary = summarize(y, outcomes, n_boot=100)
    assert summary["contrasts"]["C8"]["b"] == "wl"
    assert summary["contrasts"]["C8"]["diff"] == pytest.approx(-0.5)
    assert summary["contrasts"]["C9"]["diff"] == pytest.approx(0.0)
    assert "C1" not in summary["contrasts"]
    assert summary["exploratory"] == {}


def test_exploratory_contrasts_are_computed_and_labelled_in_the_tables():
    y = np.array([0, 1] * 5)
    flat = np.zeros((2, 10))
    outcomes = {
        "qek_2us_global": outcome([[1] * 10] * 2, flat),
        "wl": outcome([[1, 0] * 5] * 2, flat),
    }
    summary = summarize(y, outcomes, n_boot=100)
    assert summary["exploratory"]["E1"]["diff"] == pytest.approx(0.5)
    text = markdown({"X": summary}, {})
    assert "Exploratory contrasts, added after the results were seen:" in text
    assert "| E1: qek_2us_global minus wl | +50.0" in text


def test_the_library_convention_is_compared_with_the_kernel_as_defined_here():
    y = np.array([0, 1] * 5)
    flat = np.zeros((2, 10))
    outcomes = {
        "qek_1us_global": outcome([[1, 0] * 5] * 2, flat),
        "qek_1us_global_library": outcome([[1] * 10] * 2, flat),
    }
    e4 = summarize(y, outcomes, n_boot=100)["exploratory"]["E4"]
    assert (e4["a"], e4["b"]) == ("qek_1us_global_library", "qek_1us_global")
    assert e4["diff"] == pytest.approx(0.5)


def fake(c1=0.0, c5=0.0, c6=0.0, c7=0.0, low8=-0.1, low9=-0.1, shuffled=0.6, mdd=0.06):
    def contrast(diff, low=-0.1):
        return {"diff": diff, "low": low, "min_detectable": mdd}

    return {
        "majority_rate": 0.6,
        "contrasts": {
            "C1": contrast(c1),
            "C5": contrast(c5),
            "C6": contrast(c6),
            "C7": contrast(c7),
            "C8": contrast(0.0, low8),
            "C9": contrast(0.0, low9),
        },
        "methods": {"wl@shuffled": {"accuracy": shuffled}},
    }


def test_each_hypothesis_flips_at_its_committed_threshold():
    base = verdicts({"A": fake(), "B": fake()})
    assert {h["status"] for h in base.values()} == {"supported", "contradicted"}
    assert base["H2"]["status"] == "contradicted"
    assert verdicts({"A": fake(c1=0.029)})["H1"]["status"] == "supported"
    assert verdicts({"A": fake(c1=-0.031)})["H1"]["status"] == "contradicted"
    assert verdicts({"A": fake(), "B": fake(c1=0.05)})["H1"]["status"] == "contradicted"
    assert verdicts({"A": fake(c5=0.049)})["H3"]["status"] == "supported"
    assert verdicts({"A": fake(c5=0.051)})["H3"]["status"] == "contradicted"
    assert verdicts({"A": fake(c6=0.019, c7=-0.019)})["H4"]["status"] == "supported"
    assert verdicts({"A": fake(c6=0.021)})["H4"]["status"] == "contradicted"
    assert verdicts({"A": fake(c7=-0.021)})["H4"]["status"] == "contradicted"
    assert verdicts({"A": fake(low8=0.01)})["H2"]["status"] == "supported"
    assert verdicts({"A": fake(), "B": fake(low9=0.01)})["H2"]["status"] == "supported"
    assert verdicts({"A": fake(shuffled=0.63)})["H5"]["status"] == "supported"
    assert verdicts({"A": fake(shuffled=0.55)})["H5"]["status"] == "contradicted"
    assert verdicts({"A": fake(mdd=0.041)})["H6"]["status"] == "supported"
    assert verdicts({"A": fake(mdd=0.039)})["H6"]["status"] == "contradicted"


def test_tables_round_accuracies_to_a_tenth_of_a_percent():
    summary = {
        "n": 3,
        "majority_rate": 2 / 3,
        "methods": {
            "wl": {
                "accuracy": 0.6667,
                "low": 0.5,
                "high": 0.8333,
                "balanced": 0.6,
                "auc": 0.71234,
                "sd_repeats": 0.012,
                "vs_majority": {"diff": 0.0467, "low": -0.021, "high": 0.1},
            },
            "majority": {
                "accuracy": 0.5,
                "low": 0.4,
                "high": 0.6,
                "balanced": 0.5,
                "auc": None,
                "sd_repeats": 0.0,
            },
        },
        "contrasts": {
            "C1": {
                "a": "wl",
                "b": "majority",
                "diff": 0.1667,
                "low": -0.02,
                "high": 0.3,
                "min_detectable": 0.0561,
            }
        },
    }
    methods = "\n".join(method_table(summary))
    assert "| wl | 66.7 [50.0, 83.3] | +4.7 [-2.1, +10.0] | 60.0 | 0.712 | 1.2 |" in methods
    assert "| majority | 50.0 [40.0, 60.0] | n/a | 50.0 | n/a | 0.0 |" in methods
    contrasts = "\n".join(contrast_table(summary))
    assert "| C1: wl minus majority | +16.7 [-2.0, +30.0] | 5.6 |" in contrasts
    text = markdown({"MUTAG": summary}, {"H1": {"status": "supported"}})
    assert "### MUTAG: 3 graphs, majority class 66.7%" in text
    assert "| H1 | supported |" in text


def test_fill_markers_replaces_only_the_block_between_them():
    start, end = MARKERS
    page = f"before\n{start}\nold\n{end}\nafter\n"
    filled = fill_markers(page, "new block")
    assert filled == f"before\n{start}\n\nnew block\n{end}\nafter\n"
    assert fill_markers(filled, "new block") == filled
    with pytest.raises(ValueError, match="markers"):
        fill_markers("no markers here", "x")


def test_one_repeat_has_a_spread_of_zero_not_nan():
    y = np.array([0, 1] * 5)
    summary = summarize(y, {"majority": outcome([[1, 0] * 5])}, n_boot=50)
    assert summary["methods"]["majority"]["sd_repeats"] == 0.0
