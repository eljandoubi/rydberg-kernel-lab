"""Run every method of the study on one benchmark and save the per-graph outcomes."""

from __future__ import annotations

import sys
import time
from collections import Counter
from collections.abc import Callable
from pathlib import Path

import numpy as np

from rydkernel.dataset import Dataset
from rydkernel.families import build_families
from rydkernel.protocol import (
    Outcome,
    evaluate_family,
    evaluate_majority,
    shuffled_labels,
)

CONTROLS = ("qek_1us_global", "wl_labeled", "size")
SHUFFLE_SEED = 0
SHUFFLED = "@shuffled"


def labels_for(name: str, y: np.ndarray) -> np.ndarray:
    """The labels a method was scored against: shuffled ones for the control runs."""
    return shuffled_labels(y, SHUFFLE_SEED) if name.endswith(SHUFFLED) else y


def run_dataset(
    data: Dataset,
    repeats: int = 5,
    folds: int = 10,
    inner: int = 5,
    n_jobs: int = 1,
    only: list[str] | None = None,
    gin: bool = True,
    log: Callable[[str], None] = lambda message: None,
) -> dict[str, Outcome]:
    y = data.y
    outcomes = {"majority": evaluate_majority(y, repeats, folds)}
    families = build_families(data)
    for name, family in families.items():
        if only and name not in only:
            continue
        started = time.time()
        outcomes[name] = evaluate_family(family, y, repeats, folds, inner, n_jobs=n_jobs)
        log(f"{data.name} {name}: {time.time() - started:.0f} s")
    if gin and (not only or "gin" in only):
        try:
            from rydkernel.gin import evaluate_gin
        except ImportError:
            print("torch is not installed: the GIN is skipped", file=sys.stderr)
        else:
            started = time.time()
            outcomes["gin"] = evaluate_gin(data.graphs, y, repeats, folds)
            log(f"{data.name} gin: {time.time() - started:.0f} s")
    shuffled = shuffled_labels(y, SHUFFLE_SEED)
    for name in CONTROLS:
        if name in families and (not only or name in only):
            outcomes[name + SHUFFLED] = evaluate_family(
                families[name], shuffled, repeats, folds, inner, n_jobs=n_jobs
            )
    return outcomes


def merge_outcomes(stored: dict[str, Outcome], new: dict[str, Outcome]) -> dict[str, Outcome]:
    """Outcomes of a partial run added to the stored ones; the shuffled controls stay last."""
    for name, out in new.items():
        if any(other.correct.shape != out.correct.shape for other in stored.values()):
            raise ValueError(
                f"{name} was run with other repeats or on other graphs than the stored outcomes"
            )
    merged = {**stored, **new}
    plain = {name: out for name, out in merged.items() if not name.endswith(SHUFFLED)}
    controls = {name: out for name, out in merged.items() if name.endswith(SHUFFLED)}
    return {**plain, **controls}


def chosen_counts(outcomes: dict[str, Outcome]) -> dict[str, dict[str, int]]:
    """How often each hyperparameter setting won the inner folds, per method."""
    return {
        name: dict(Counter(f"{key}, C={c}" for _, _, key, c in out.chosen))
        for name, out in outcomes.items()
        if out.chosen
    }


def save_outcomes(path: Path, y: np.ndarray, outcomes: dict[str, Outcome]) -> None:
    arrays = {"y": y}
    for name, out in outcomes.items():
        arrays[f"correct__{name}"] = out.correct
        arrays[f"score__{name}"] = out.score
    np.savez_compressed(path, **arrays)


def load_outcomes(path: Path) -> tuple[np.ndarray, dict[str, Outcome]]:
    with np.load(path) as archive:
        names = [k.removeprefix("correct__") for k in archive.files if k.startswith("correct__")]
        outcomes = {
            name: Outcome(archive[f"correct__{name}"], archive[f"score__{name}"], [])
            for name in names
        }
        return archive["y"], outcomes
