from rydkernel.graphs import Graph, from_pyg


def test_neighbors_and_degrees_of_a_path():
    g = Graph(idx=0, label=1, node_labels=(0, 0, 0), edges=((0, 1), (1, 2)))
    assert g.n == 3
    assert g.neighbors() == [(1,), (0, 2), (1,)]
    assert g.degrees() == [1, 2, 1]


def test_from_pyg_merges_both_directions_and_takes_argmax_labels():
    payload = {
        "x": [[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]],
        "edge_index": [[0, 1, 1, 2], [1, 0, 2, 1]],
        "y": [1],
    }
    g = from_pyg(payload, idx=7)
    assert g.idx == 7
    assert g.label == 1
    assert g.node_labels == (0, 2, 1)
    assert g.edges == ((0, 1), (1, 2))


def test_from_pyg_drops_self_loops_and_duplicates():
    payload = {
        "x": [[1.0], [1.0]],
        "edge_index": [[0, 0, 0, 1], [0, 1, 1, 0]],
        "y": 0,
    }
    g = from_pyg(payload, idx=0)
    assert g.edges == ((0, 1),)
    assert g.label == 0
