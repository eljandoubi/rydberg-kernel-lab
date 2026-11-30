"""Read one archive of the authors' feature files: graph, label and excitation-count histograms."""

from __future__ import annotations

import json
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from rydkernel.graphs import Graph, from_pyg


@dataclass(frozen=True)
class Record:
    graph: Graph
    times: tuple[int, ...]
    hist: np.ndarray


def excitation_histogram(counts: dict[str, int], n: int) -> np.ndarray:
    """Share of the shots with k excited atoms, for k = 0..n."""
    hist = np.zeros(n + 1)
    for bits, count in counts.items():
        if len(bits) != n:
            raise ValueError(f"bitstring {bits!r} does not have {n} atoms")
        hist[bits.count("1")] += count
    return hist / hist.sum()


def read_archive(path: Path) -> list[Record]:
    """One Record per graph, ordered by the index of the graph in the original benchmark."""
    records = []
    with zipfile.ZipFile(path) as archive:
        for name in archive.namelist():
            if not name.endswith(".json"):
                continue
            doc = json.loads(archive.read(name))
            graph = from_pyg(doc["data"], idx=int(doc["original_idx"]))
            times = sorted(doc["bitstrings"], key=int)
            hist = np.stack([excitation_histogram(doc["bitstrings"][t], graph.n) for t in times])
            records.append(Record(graph, tuple(int(t) for t in times), hist))
    return sorted(records, key=lambda record: record.graph.idx)
