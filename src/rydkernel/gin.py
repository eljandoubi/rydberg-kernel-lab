"""A small graph isomorphism network on dense, padded graphs (needs the gnn extra)."""

from __future__ import annotations

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn.functional import cross_entropy

from rydkernel.graphs import Graph
from rydkernel.protocol import Outcome, outer_splits


def pad(graphs: list[Graph], n_types: int) -> tuple[Tensor, Tensor, Tensor]:
    """One-hot atom types, adjacency matrices and node masks, padded to the largest graph."""
    n_max = max(g.n for g in graphs)
    x = torch.zeros(len(graphs), n_max, n_types)
    adj = torch.zeros(len(graphs), n_max, n_max)
    mask = torch.zeros(len(graphs), n_max)
    for row, g in enumerate(graphs):
        for node, kind in enumerate(g.node_labels):
            x[row, node, kind] = 1.0
        for i, j in g.edges:
            adj[row, i, j] = adj[row, j, i] = 1.0
        mask[row, : g.n] = 1.0
    return x, adj, mask


class GIN(nn.Module):
    """GIN with epsilon fixed at zero, layer norm per node and a sum readout of every layer."""

    def __init__(self, n_types: int, hidden: int = 32, layers: int = 3, dropout: float = 0.5):
        super().__init__()
        sizes = [n_types] + [hidden] * layers
        self.blocks = nn.ModuleList(
            nn.Sequential(
                nn.Linear(sizes[k], hidden),
                nn.LayerNorm(hidden),
                nn.ReLU(),
                nn.Linear(hidden, hidden),
                nn.ReLU(),
            )
            for k in range(layers)
        )
        self.heads = nn.ModuleList(nn.Linear(hidden, 2) for _ in range(layers))
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: Tensor, adj: Tensor, mask: Tensor) -> Tensor:
        h, logits = x, 0.0
        for block, head in zip(self.blocks, self.heads, strict=True):
            h = block(h + adj @ h) * mask.unsqueeze(-1)
            logits = logits + head(self.dropout(h.sum(dim=1)))
        return logits


def fit_predict(
    tensors: tuple[Tensor, Tensor, Tensor],
    y: np.ndarray,
    train: np.ndarray,
    test: np.ndarray,
    seed: int,
    epochs: int = 60,
    batch: int = 32,
    lr: float = 0.005,
    weight_decay: float = 1e-4,
) -> np.ndarray:
    """Train on the train graphs for a fixed number of epochs and return the test logits."""
    x, adj, mask = tensors
    generator = torch.Generator().manual_seed(seed)
    torch.manual_seed(seed)
    model = GIN(x.shape[-1])
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    labels = torch.as_tensor(y)
    train_idx = torch.as_tensor(train)
    for _ in range(epochs):
        model.train()
        order = train_idx[torch.randperm(len(train_idx), generator=generator)]
        for start in range(0, len(order), batch):
            rows = order[start : start + batch]
            optimizer.zero_grad()
            loss = cross_entropy(model(x[rows], adj[rows], mask[rows]), labels[rows])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
    model.eval()
    rows = torch.as_tensor(test)
    with torch.no_grad():
        return model(x[rows], adj[rows], mask[rows]).numpy()


def evaluate_gin(
    graphs: list[Graph], y: np.ndarray, repeats: int = 5, folds: int = 10, seed: int = 0, **kwargs
) -> Outcome:
    """The same outer splits as the kernel methods; no hyperparameter search for the network."""
    tensors = pad(graphs, max(max(g.node_labels) for g in graphs) + 1)
    correct = np.zeros((repeats, len(y)), dtype=bool)
    score = np.zeros((repeats, len(y)))
    for repeat, fold, train, test in outer_splits(y, repeats, folds, seed):
        logits = fit_predict(tensors, y, train, test, (seed * 1000 + repeat) * 100 + fold, **kwargs)
        correct[repeat, test] = logits.argmax(axis=1) == y[test]
        score[repeat, test] = logits[:, 1] - logits[:, 0]
    return Outcome(correct=correct, score=score, chosen=[])
