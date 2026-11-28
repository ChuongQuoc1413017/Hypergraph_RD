"""Legacy HyperRD 0.1 metrics; see :mod:`HyperRD.metrics` for the modern API."""

from __future__ import annotations

import numpy as np

from .Hgraph import Create

__all__ = ["density", "girth", "average_vertex_degree", "average_edge_size", "Create", "np"]


def density(graph: Create) -> float:
    """Number of edges divided by the ``2^n - 1`` possible non-empty edges."""
    return len(graph.edges) / (2 ** len(graph.vertices) - 1)


def girth(graph: Create) -> int:
    """Size of the smallest edge.

    .. deprecated:: 0.2
       In hypergraph theory *girth* means the length of the shortest Berge
       cycle; use :func:`HyperRD.metrics.min_edge_size` instead.
    """
    return min(len(edge) for edge in graph.edges)


def average_vertex_degree(graph: Create) -> float:
    graph.incidence_matrix()
    degrees = [graph.degree_vertex(v) for v in graph.dict_of_vertices().values()]
    return sum(degrees) / len(degrees)


def average_edge_size(graph: Create) -> float:
    sizes = [len(edge) for edge in graph.edges]
    return sum(sizes) / len(sizes)
