"""Legacy HyperRD 0.1 data structures (kept for backward compatibility).

New code should use :class:`HyperRD.Hypergraph`, :class:`HyperRD.DiHypergraph`
and :class:`HyperRD.MultilayerHypergraph`. Every legacy object converts with
``.to_hypergraph()`` and ``Create.from_hypergraph(H)``.

Bugs fixed relative to 0.1: ``Create_Normal.copy`` crashed; ``remove_vertex``
could leave empty edges; ``Create_Direct.add_edge_direct`` validated the
tail twice; ``Multilayer.add_interlink`` ignored the layer and raised on
lists; vertex ordering failed for mixed, unsortable vertex types.
"""

from __future__ import annotations

import numpy as np

from .core import DiHypergraph, Hypergraph, MultilayerHypergraph

# ``np`` is re-exported because 0.1 notebooks relied on ``from HyperRD.Hgraph import *``.
__all__ = ["Create", "Create_Normal", "Create_Direct", "Multilayer", "np"]


def _sorted(values):
    try:
        return sorted(values)
    except TypeError:
        return sorted(values, key=repr)


class Create:
    """Undirected simple hypergraph (legacy API; edges are a set of frozensets)."""

    def __init__(self) -> None:
        self.vertices: set = set()
        self.vertices_dict: dict = {}
        self.vertices_weight: list = []
        self.edges: set = set()
        self.edges_dict: dict = {}
        self.edges_weight: list = []
        self.inci_matrix = []

    def add_vertex(self, vertex) -> None:
        self.vertices.add(vertex)
        self.vertices_dict = self.dict_of_vertices()

    def add_edge(self, edge) -> None:
        edge = frozenset(edge)
        if edge:
            self.edges.add(edge)
            self.vertices.update(edge)
            self.vertices_dict = self.dict_of_vertices()
            self.edges_dict = self.dict_of_edges()

    def dict_of_vertices(self) -> dict:
        return dict(enumerate(_sorted(self.vertices)))

    def dict_of_edges(self) -> dict:
        return dict(enumerate(self.edges))

    def _ensure_matrix(self) -> None:
        if len(self.inci_matrix) == 0 or np.shape(self.inci_matrix) != (len(self.vertices), len(self.edges)):
            self.incidence_matrix()

    def degree_vertex(self, vertex) -> float:
        if vertex not in self.vertices:
            return 0.0
        self._ensure_matrix()
        key = next(k for k, v in self.vertices_dict.items() if v == vertex)
        return float(np.sum(self.inci_matrix[key, :]))

    def degree_edge(self, edge) -> float:
        edge = frozenset(edge)
        if edge not in self.edges:
            return 0.0
        self._ensure_matrix()
        key = next(k for k, v in self.edges_dict.items() if v == edge)
        return float(np.sum(self.inci_matrix[:, key]))

    def diag_vertex(self) -> np.matrix:
        return np.matrix(np.diag([self.degree_vertex(self.vertices_dict[i]) for i in range(len(self.vertices_dict))]))

    def diag_edge(self) -> np.matrix:
        return np.matrix(np.diag([self.degree_edge(self.edges_dict[i]) for i in range(len(self.edges_dict))]))

    def remove_vertex(self, vertex) -> None:
        """Remove ``vertex`` from the hypergraph and from every edge (empty edges are dropped)."""
        self.vertices.remove(vertex)
        self.edges = {e - {vertex} for e in self.edges if e - {vertex}}
        self.vertices_dict = self.dict_of_vertices()
        self.edges_dict = self.dict_of_edges()
        self.inci_matrix = []

    def remove_edge(self, edge) -> None:
        self.edges.remove(frozenset(edge))
        self.edges_dict = self.dict_of_edges()
        self.inci_matrix = []

    def incidence_matrix(self) -> np.matrix:
        self.vertices_dict = self.dict_of_vertices()
        self.edges_dict = self.dict_of_edges()
        pos = {v: i for i, v in self.vertices_dict.items()}
        M = np.zeros((len(self.vertices_dict), len(self.edges_dict)))
        for j, e in self.edges_dict.items():
            for v in e:
                M[pos[v], j] = 1
        self.inci_matrix = np.matrix(M)
        return self.inci_matrix

    def copy(self) -> Create:
        g = Create()
        g.vertices = set(self.vertices)
        g.vertices_dict = dict(self.vertices_dict)
        g.vertices_weight = list(self.vertices_weight)
        g.edges = set(self.edges)
        g.edges_dict = dict(self.edges_dict)
        g.edges_weight = list(self.edges_weight)
        g.inci_matrix = g.incidence_matrix()
        return g

    # -- bridges to the modern API ------------------------------------- #
    def to_hypergraph(self) -> Hypergraph:
        H = Hypergraph(nodes=_sorted(self.vertices))
        for j in range(len(self.edges_dict)):
            H.add_edge(self.edges_dict[j], id=j)
        for e in self.edges:
            if not H.has_edge(e):
                H.add_edge(e)
        return H

    @classmethod
    def from_hypergraph(cls, H: Hypergraph) -> Create:
        g = cls()
        for v in H.nodes:
            g.vertices.add(v)
        for mem in H.edges.values():
            g.edges.add(frozenset(mem))
        g.incidence_matrix()
        return g


class Create_Normal:  # noqa: N801 - legacy name
    """Undirected graph on vertices ``0..n-1`` stored as adjacency lists (legacy API)."""

    def __init__(self, vertices: int) -> None:
        self.vertices = int(vertices)
        self.adj: list[list[int]] = [[] for _ in range(self.vertices)]

    def add_edge(self, start: int, end: int) -> None:
        self.adj[start].append(end)
        self.adj[end].append(start)

    def dfs_utility(self, temp: list, vertex: int, visited: list) -> list:
        """Iterative DFS (the recursive 0.1 version overflowed on large components)."""
        stack = [vertex]
        visited[vertex] = True
        while stack:
            v = stack.pop()
            temp.append(v)
            for w in self.adj[v]:
                if not visited[w]:
                    visited[w] = True
                    stack.append(w)
        return temp

    def connected_components(self) -> list:
        visited = [False] * self.vertices
        comps = []
        for v in range(self.vertices):
            if not visited[v]:
                comps.append(sorted(self.dfs_utility([], v, visited)))
        return comps

    def copy(self) -> Create_Normal:
        g = Create_Normal(self.vertices)
        g.adj = [list(a) for a in self.adj]
        return g

    def to_networkx(self):
        import networkx as nx

        G = nx.MultiGraph() if any(len(a) != len(set(a)) for a in self.adj) else nx.Graph()
        G.add_nodes_from(range(self.vertices))
        for u, nbrs in enumerate(self.adj):
            for v in nbrs:
                if u <= v:
                    G.add_edge(u, v)
        return G


class Create_Direct(Create):  # noqa: N801 - legacy name
    """Directed hypergraph (legacy API): ``edges_direct`` holds ``(tail, head)`` pairs."""

    def __init__(self) -> None:
        super().__init__()
        self.edges_direct: set = set()

    def add_edge_direct(self, start, end) -> None:
        start, end = frozenset(start), frozenset(end)
        if start and end:
            self.edges_direct.add((start, end))
        self.add_edge(start)
        self.add_edge(end)

    def to_dihypergraph(self) -> DiHypergraph:
        D = DiHypergraph()
        for v in _sorted(self.vertices):
            D.add_node(v)
        for tail, head in self.edges_direct:
            D.add_edge(tail, head)
        return D


class Multilayer:
    """Multilayer hypergraph (legacy API): a list of layers plus inter-layer links."""

    def __init__(self) -> None:
        self.layers: list = []
        self.interlink: set = set()

    def add_graph(self, graph) -> None:
        self.layers.append(graph)

    def add_interlink(self, index_start: int, inter_edge) -> None:
        """Record an inter-layer hyperedge originating in layer ``index_start``.

        ``inter_edge`` is an iterable of ``(layer, vertex)`` pairs (or a
        mapping ``{layer: vertices}``); it is stored as
        ``(index_start, frozenset of (layer, vertex))``.
        """
        if isinstance(inter_edge, dict):
            items = []
            for layer, vs in inter_edge.items():
                vs = vs if isinstance(vs, (list, tuple, set, frozenset)) else [vs]
                items += [(layer, v) for v in vs]
        else:
            items = [tuple(x) if isinstance(x, (list, tuple)) else x for x in inter_edge]
        self.interlink.add((int(index_start), frozenset(items)))

    def number_of_layers(self) -> int:
        return len(self.layers)

    def to_multilayer(self) -> MultilayerHypergraph:
        M = MultilayerHypergraph()
        for i, g in enumerate(self.layers):
            M.add_layer(i, g.to_hypergraph() if isinstance(g, Create) else g)
        return M
