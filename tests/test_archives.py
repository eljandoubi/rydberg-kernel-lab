import numpy as np
import pytest
from toy import toy_archive, toy_histograms

from rydkernel.archives import excitation_histogram, read_archive


def test_histogram_counts_ones_per_bitstring():
    hist = excitation_histogram({"00": 2, "01": 1, "10": 3, "11": 4}, n=2)
    assert hist.tolist() == [0.2, 0.4, 0.4]


def test_histogram_has_n_plus_one_bins_and_sums_to_one():
    hist = excitation_histogram({"0000": 5}, n=4)
    assert hist.shape == (5,)
    assert hist.sum() == pytest.approx(1.0)


def test_histogram_rejects_a_bitstring_of_the_wrong_length():
    with pytest.raises(ValueError, match="does not have 3 atoms"):
        excitation_histogram({"01": 1}, n=3)


def test_read_archive_orders_graphs_by_original_index(tmp_path):
    toy_archive(tmp_path / "a.zip")
    records = read_archive(tmp_path / "a.zip")
    assert [r.graph.idx for r in records] == [0, 1, 2, 3]


def test_read_archive_returns_the_graph_and_the_hand_computed_histograms(tmp_path):
    toy_archive(tmp_path / "a.zip")
    by_idx = {r.graph.idx: r for r in read_archive(tmp_path / "a.zip")}
    path3 = by_idx[3]
    assert path3.graph.label == 1
    assert path3.graph.node_labels == (0, 0, 1)
    assert path3.graph.edges == ((0, 1), (1, 2))
    assert path3.times == (100, 200)
    for idx, record in by_idx.items():
        for row, time in enumerate(record.times):
            assert record.hist[row] == pytest.approx(np.array(toy_histograms()[idx][time]))


def test_read_archive_sorts_times_numerically(tmp_path):
    import json
    import zipfile

    doc = {
        "original_idx": 0,
        "data": {"x": [[1.0], [1.0]], "edge_index": [[0, 1], [1, 0]], "y": [0]},
        "bitstrings": {"1000": {"00": 1}, "200": {"01": 1}, "40": {"11": 1}},
    }
    with zipfile.ZipFile(tmp_path / "t.zip", "w") as archive:
        archive.writestr("x/original_idx_0.json", json.dumps(doc))
        archive.writestr("x/readme.txt", "not a graph")
    record = read_archive(tmp_path / "t.zip")[0]
    assert record.times == (40, 200, 1000)
    assert record.hist[0].tolist() == [0.0, 0.0, 1.0]
