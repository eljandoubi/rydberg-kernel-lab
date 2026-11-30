import numpy as np
import pytest

torch = pytest.importorskip("torch")

from rydkernel.gin import GIN, evaluate_gin, fit_predict, pad  # noqa: E402
from rydkernel.graphs import Graph  # noqa: E402


def random_graph(rng, n, idx=0, label=0, n_types=3, p=0.3):
    edges = [(i, j) for i in range(n) for j in range(i + 1, n) if rng.random() < p]
    return Graph(idx, label, tuple(int(t) for t in rng.integers(0, n_types, n)), tuple(edges))


def test_pad_builds_one_hot_types_symmetric_adjacency_and_masks():
    g = Graph(0, 1, (2, 0, 1), ((0, 1), (1, 2)))
    small = Graph(1, 0, (1,), ())
    x, adj, mask = pad([g, small], n_types=3)
    assert x.shape == (2, 3, 3) and adj.shape == (2, 3, 3) and mask.shape == (2, 3)
    assert x[0].argmax(dim=1).tolist() == [2, 0, 1]
    assert adj[0].tolist() == [[0, 1, 0], [1, 0, 1], [0, 1, 0]]
    assert mask.tolist() == [[1, 1, 1], [1, 0, 0]]
    assert x[1, 1:].sum() == 0


def test_the_network_ignores_node_order():
    rng = np.random.default_rng(0)
    g = random_graph(rng, 7)
    order = rng.permutation(7)
    position = {int(old): new for new, old in enumerate(order)}
    permuted = Graph(
        0,
        0,
        tuple(g.node_labels[int(old)] for old in order),
        tuple(
            sorted(
                (min(position[i], position[j]), max(position[i], position[j])) for i, j in g.edges
            )
        ),
    )
    torch.manual_seed(0)
    model = GIN(3).eval()
    a = model(*pad([g], 3))
    b = model(*pad([permuted], 3))
    assert torch.allclose(a, b, atol=1e-5)


def test_the_network_reads_the_edges():
    bare = Graph(0, 0, (0, 1, 2, 0), ())
    linked = Graph(0, 0, (0, 1, 2, 0), ((0, 1), (1, 2)))
    torch.manual_seed(0)
    model = GIN(3).eval()
    assert not torch.allclose(model(*pad([bare], 3)), model(*pad([linked], 3)), atol=1e-4)


def test_the_network_ignores_padding():
    rng = np.random.default_rng(1)
    g = random_graph(rng, 5)
    filler = random_graph(rng, 9)
    torch.manual_seed(0)
    model = GIN(3).eval()
    alone = model(*pad([g], 3))
    padded = model(*pad([g, filler], 3))[:1]
    assert torch.allclose(alone, padded, atol=1e-5)


def test_the_network_learns_to_tell_large_graphs_from_small_ones():
    rng = np.random.default_rng(2)
    graphs = [random_graph(rng, 4 + 8 * (i % 2), idx=i, label=i % 2) for i in range(60)]
    y = np.array([g.label for g in graphs])
    tensors = pad(graphs, 3)
    train, test = np.arange(40), np.arange(40, 60)
    logits = fit_predict(tensors, y, train, test, seed=0)
    assert (logits.argmax(axis=1) == y[test]).mean() >= 0.9


def test_evaluate_gin_scores_every_graph_once_per_repeat_and_is_reproducible():
    rng = np.random.default_rng(3)
    graphs = [random_graph(rng, 4 + 8 * (i % 2), idx=i, label=i % 2) for i in range(40)]
    y = np.array([g.label for g in graphs])
    first = evaluate_gin(graphs, y, repeats=2, folds=4, seed=1, epochs=5)
    again = evaluate_gin(graphs, y, repeats=2, folds=4, seed=1, epochs=5)
    assert first.correct.shape == (2, 40)
    assert (first.correct == again.correct).all()
    assert np.allclose(first.score, again.score)
    assert ((first.score > 0) == np.where(first.correct, y == 1, y == 0)).all()
