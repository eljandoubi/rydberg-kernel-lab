"""A benchmark with its graphs and the authors' excitation histograms for every setting."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from rydkernel.archives import Record, read_archive
from rydkernel.fetch import DETUNINGS, DURATIONS, archive_name
from rydkernel.graphs import Graph


@dataclass(frozen=True)
class Quantum:
    times: np.ndarray
    hist: np.ndarray


@dataclass(frozen=True)
class Dataset:
    name: str
    graphs: list[Graph]
    quantum: dict[tuple[int, str], Quantum]

    @property
    def y(self) -> np.ndarray:
        return np.array([g.label for g in self.graphs])


def stack(records: list[Record]) -> Quantum:
    """Pad every histogram to the largest graph so the setting becomes one (G, T, K + 1) array."""
    times = records[0].times
    if any(r.times != times for r in records):
        raise ValueError("the graphs of one archive do not share a time grid")
    width = max(r.graph.n for r in records) + 1
    hist = np.zeros((len(records), len(times), width))
    for row, record in enumerate(records):
        hist[row, :, : record.graph.n + 1] = record.hist
    return Quantum(times=np.array(times), hist=hist)


def load_dataset(
    work: Path,
    name: str,
    durations: tuple[int, ...] = DURATIONS,
    detunings: tuple[str, ...] = DETUNINGS,
) -> Dataset:
    graphs: list[Graph] | None = None
    quantum = {}
    for duration in durations:
        for detuning in detunings:
            records = read_archive(work / "raw" / archive_name(name, duration, detuning))
            found = [r.graph for r in records]
            if graphs is None:
                graphs = found
            elif found != graphs:
                raise ValueError(f"{name}: the {duration} us {detuning} archive holds other graphs")
            quantum[(duration, detuning)] = stack(records)
    if graphs is None:
        raise ValueError("no archive requested")
    return Dataset(name=name, graphs=graphs, quantum=quantum)
