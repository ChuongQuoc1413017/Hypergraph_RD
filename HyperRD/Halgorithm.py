"""Legacy HyperRD 0.1 algorithms; see :mod:`HyperRD.algorithms` for the modern API."""

from __future__ import annotations

import itertools

import numpy as np

from . import algorithms as _alg
from .Hgraph import Create, Create_Normal

__all__ = [
    "vertex_connected",
    "graph_connected",
    "components_connected",
    "simple_reduction",
    "graph_expansion",
    "Create",
    "Create_Normal",
    "itertools",
    "np",
]


def vertex_connected(graph: Create, start, end) -> bool:
    """Whether a hyperpath joins ``start`` and ``end``."""
    if start not in graph.vertices or end not in graph.vertices:
        return False
    if start == end:
        return True
    return _alg.node_connected(graph.to_hypergraph(), start, end)


def graph_connected(graph: Create) -> bool:
    """Whether the hypergraph is connected (linear time; 0.1 used O(n^2) BFS calls)."""
    if not graph.vertices:
        return True
    return _alg.is_connected(graph.to_hypergraph())


def components_connected(graph: Create) -> list:
    """Connected components as lists of vertices."""
    comps = _alg.connected_components(graph.to_hypergraph())
    order = {v: i for i, v in graph.dict_of_vertices().items()}
    return sorted((sorted(c, key=order.get) for c in comps), key=lambda c: order[c[0]])


def simple_reduction(graph: Create) -> Create:
    """Remove every edge strictly contained in another edge."""
    return Create.from_hypergraph(_alg.reduced_hypergraph(graph.to_hypergraph()))


def graph_expansion(graph: Create, mode: str) -> Create_Normal:
    """Expand to a normal graph: ``'clique'``, ``'star'`` or ``'line'``.

    Vertex ``i`` of the result is ``graph.vertices_dict[i]``; in star mode
    vertex ``n + j`` is edge ``graph.edges_dict[j]``; in line mode vertices are
    the incidences ``(v, e)`` enumerated edge by edge.
    """
    vertices = graph.dict_of_vertices()
    edges = graph.dict_of_edges()
    graph.vertices_dict, graph.edges_dict = vertices, edges
    pos = {v: k for k, v in vertices.items()}
    n, m = len(vertices), len(edges)
    if mode == "clique":
        g = Create_Normal(n)
        for j in range(m):
            for u, v in itertools.combinations(edges[j], 2):
                g.add_edge(pos[u], pos[v])
    elif mode == "star":
        g = Create_Normal(n + m)
        for j in range(m):
            for v in edges[j]:
                g.add_edge(j + n, pos[v])
    elif mode == "line":
        incid = [(v, j) for j in range(m) for v in edges[j]]
        idx = {x: i for i, x in enumerate(incid)}
        g = Create_Normal(len(incid))
        for a, b in itertools.combinations(incid, 2):
            if a[0] == b[0] or a[1] == b[1]:
                g.add_edge(idx[a], idx[b])
    else:
        raise ValueError("mode must be 'clique', 'star' or 'line'")
    return g
