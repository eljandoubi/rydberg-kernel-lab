import json
import zipfile

import numpy as np


def graph_doc(idx, x, edges, label, bitstrings):
    """One JSON document in the schema of the authors' archives (correlation matrices omitted)."""
    sources = [a for a, b in edges] + [b for a, b in edges]
    targets = [b for a, b in edges] + [a for a, b in edges]
    return {
        "original_idx": idx,
        "data": {"x": x, "edge_index": [sources, targets], "y": [label]},
        "bitstrings": {str(t): counts for t, counts in bitstrings.items()},
    }


def write_archive(path, docs):
    with zipfile.ZipFile(path, "w") as archive:
        for doc in docs:
            name = f"archive/original_idx_{doc['original_idx']}.json"
            archive.writestr(name, json.dumps(doc))


def toy_docs(shift=0):
    """Four tiny graphs; `shift` moves one shot between bitstrings to mimic another detuning."""
    one_hot = {0: [1.0, 0.0], 1: [0.0, 1.0]}
    docs = [
        graph_doc(
            3,
            [one_hot[0], one_hot[0], one_hot[1]],
            [(0, 1), (1, 2)],
            1,
            {100: {"000": 50, "101": 30 + shift, "111": 20 - shift}, 200: {"100": 60, "011": 40}},
        ),
        graph_doc(
            1,
            [one_hot[1], one_hot[1]],
            [(0, 1)],
            0,
            {100: {"00": 90, "01": 10}, 200: {"00": 50, "10": 25, "01": 25}},
        ),
        graph_doc(
            2,
            [one_hot[0], one_hot[0], one_hot[0], one_hot[1]],
            [(0, 1), (1, 2), (2, 3), (3, 0)],
            1,
            {100: {"0000": 100}, 200: {"1010": 70, "0101": 30}},
        ),
        graph_doc(
            0,
            [one_hot[0], one_hot[1]],
            [],
            0,
            {100: {"11": 10, "00": 90}, 200: {"11": 80, "00": 20}},
        ),
    ]
    return docs


def toy_histograms():
    """Expected histograms per original index and time, worked out by hand from toy_docs()."""
    return {
        3: {100: [0.5, 0.0, 0.3, 0.2], 200: [0.0, 0.6, 0.4, 0.0]},
        1: {100: [0.9, 0.1, 0.0], 200: [0.5, 0.5, 0.0]},
        2: {100: [1.0, 0, 0, 0, 0], 200: [0, 0, 1.0, 0, 0]},
        0: {100: [0.9, 0.0, 0.1], 200: [0.2, 0.0, 0.8]},
    }


def toy_archive(path, shift=0):
    write_archive(path, toy_docs(shift))


def synthetic_docs(count=24, seed=0, shift=0.0):
    """Path graphs whose shots excite more atoms for class 1, so a kernel can learn the label."""
    rng = np.random.default_rng(seed)
    docs = []
    for i in range(count):
        n, label = 4 + i % 5, i % 2
        edges = [(a, a + 1) for a in range(n - 1)]
        bitstrings = {}
        for time in (100, 200):
            counts = {}
            for _ in range(40):
                bits = "".join(
                    "1" if rng.random() < 0.2 + 0.4 * label + shift else "0" for _ in range(n)
                )
                counts[bits] = counts.get(bits, 0) + 1
            bitstrings[time] = counts
        docs.append(graph_doc(i, [[1.0, 0.0]] * n, edges, label, bitstrings))
    return docs
