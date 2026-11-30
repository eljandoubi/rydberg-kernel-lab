"""A small undirected graph with one integer label per node, as the baselines need it."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Graph:
    idx: int
    label: int
    node_labels: tuple[int, ...]
    edges: tuple[tuple[int, int], ...]

    @property
    def n(self) -> int:
        return len(self.node_labels)

    def neighbors(self) -> list[tuple[int, ...]]:
        adjacent: list[list[int]] = [[] for _ in range(self.n)]
        for i, j in self.edges:
            adjacent[i].append(j)
            adjacent[j].append(i)
        return [tuple(sorted(nodes)) for nodes in adjacent]

    def degrees(self) -> list[int]:
        return [len(nodes) for nodes in self.neighbors()]


def from_pyg(payload: dict, idx: int) -> Graph:
    """Build a Graph from the dict dump of a torch_geometric Data object (x, edge_index, y)."""
    node_labels = tuple(max(range(len(row)), key=row.__getitem__) for row in payload["x"])
    sources, targets = payload["edge_index"]
    edges = {(min(a, b), max(a, b)) for a, b in zip(sources, targets, strict=True) if a != b}
    label = payload["y"][0] if isinstance(payload["y"], list) else payload["y"]
    return Graph(idx=idx, label=int(label), node_labels=node_labels, edges=tuple(sorted(edges)))
