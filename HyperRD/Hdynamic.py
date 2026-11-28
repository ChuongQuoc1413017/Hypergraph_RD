"""Legacy HyperRD 0.1 dynamics; see :mod:`HyperRD.dynamics` for the modern API."""

from __future__ import annotations

import numpy as np

from .dynamics.random_walks import transition_matrix
from .Hgraph import Create

__all__ = ["transit_prob_matrix", "Create", "np"]


def transit_prob_matrix(graph_input: Create, lazy: bool = False) -> np.matrix:
    """Transition matrix of the Carletti et al. (2020) hypergraph random walk.

    ``lazy=False``: ``T_ij ∝ sum_{e ∋ i,j} (|e| - 1)`` for ``j != i``.
    ``lazy=True``:  ``T_ij ∝ sum_{e ∋ i,j} |e|`` including ``j = i``.
    Rows follow ``graph.dict_of_vertices()``. Isolated vertices (which gave
    NaN rows in 0.1) now receive a self-loop.
    """
    H = graph_input.to_hypergraph()
    P = transition_matrix(H, kind="size" if lazy else "carletti", weighted=False)
    order = [H.node_index[v] for v in graph_input.dict_of_vertices().values()]
    return np.matrix(P.toarray()[np.ix_(order, order)])
