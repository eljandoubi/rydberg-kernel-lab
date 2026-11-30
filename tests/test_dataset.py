import numpy as np
import pytest
from toy import toy_archive, toy_docs, toy_histograms, write_archive

from rydkernel.dataset import load_dataset
from rydkernel.fetch import archive_name


def write_toy_dataset(work, shifts, name="TOY"):
    (work / "raw").mkdir(parents=True)
    for (duration, detuning), shift in shifts.items():
        toy_archive(work / "raw" / archive_name(name, duration, detuning), shift=shift)


def test_load_dataset_stacks_padded_histograms_per_setting(tmp_path):
    write_toy_dataset(tmp_path, {(1, "global"): 0, (1, "local"): 5})
    data = load_dataset(tmp_path, "TOY", durations=(1,))
    assert data.name == "TOY"
    assert [g.idx for g in data.graphs] == [0, 1, 2, 3]
    assert data.y.tolist() == [0, 0, 1, 1]
    glob = data.quantum[(1, "global")]
    assert glob.times.tolist() == [100, 200]
    assert glob.hist.shape == (4, 2, 5)
    expected = toy_histograms()
    for row, graph in enumerate(data.graphs):
        n_bins = graph.n + 1
        assert glob.hist[row, 0, :n_bins] == pytest.approx(np.array(expected[graph.idx][100]))
        assert glob.hist[row, 1, n_bins:].sum() == 0.0
    local = data.quantum[(1, "local")]
    assert not np.allclose(local.hist, glob.hist)


def test_load_dataset_refuses_archives_with_different_graphs(tmp_path):
    write_toy_dataset(tmp_path, {(1, "global"): 0})
    docs = toy_docs()
    docs[0]["data"]["y"] = [0]
    write_archive(tmp_path / "raw" / archive_name("TOY", 1, "local"), docs)
    with pytest.raises(ValueError, match="other graphs"):
        load_dataset(tmp_path, "TOY", durations=(1,))


def test_load_dataset_refuses_graphs_with_different_time_grids(tmp_path):
    (tmp_path / "raw").mkdir()
    docs = toy_docs()
    docs[0]["bitstrings"].pop("200")
    write_archive(tmp_path / "raw" / archive_name("TOY", 1, "global"), docs)
    with pytest.raises(ValueError, match="time grid"):
        load_dataset(tmp_path, "TOY", durations=(1,), detunings=("global",))


def test_load_dataset_needs_at_least_one_archive(tmp_path):
    with pytest.raises(ValueError, match="no archive"):
        load_dataset(tmp_path, "TOY", durations=(), detunings=())
