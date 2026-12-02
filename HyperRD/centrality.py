"""Node centralities for hypergraphs.

Implements the linear and nonlinear spectral centralities that are now
standard in the higher-order network literature:

* clique eigenvector centrality (CEC) - Perron vector of the clique adjacency;
* H-eigenvector centrality (HEC) for uniform hypergraphs - Benson, SIAM J.
  Math. Data Sci. 2019;
* node/edge nonlinear eigenvector centrality (NEC) - Tudisco & Higham,
  Commun. Phys. 2021;
* hypergraph PageRank built on any HyperRD random walk.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from .core import Hypergraph
from .linalg import adjacency_matrix

__all__ = [
    "degree",
    "clique_eigenvector",
    "h_eigenvector",
    "nonlinear_eigenvector",
    "pagerank",
]


def _as_dict(H: Hypergraph, x: np.ndarray) -> dict:
    return dict(zip(H.nodes, np.asarray(x, float).tolist()))


def degree(H: Hypergraph, weighted: bool = False) -> dict:
    k = H.degree_array(weighted=weighted)
    return _as_dict(H, k / k.max() if k.size and k.max() > 0 else k)


def clique_eigenvector(H: Hypergraph, weighted: bool = True) -> dict:
    """Leading eigenvector of the (weighted) clique adjacency, normalized to sum 1."""
    A = adjacency_matrix(H, weighted=weighted)
    n = A.shape[0]
    if n == 0:
        return {}
    if n <= 200:  # dense eigendecomposition is O(n^3): use Lanczos beyond small sizes
        vals, vecs = np.linalg.eigh(A.toarray())
        v = vecs[:, -1]
    else:
        _, vecs = spla.eigsh(sp.csr_array(A, dtype=float), k=1, which="LA")
        v = vecs[:, 0]
    v = np.abs(v)
    return _as_dict(H, v / v.sum() if v.sum() > 0 else v)


def h_eigenvector(H: Hypergraph, max_iter: int = 1000, tol: float = 1e-10) -> dict:
    """H-eigenvector centrality of a k-uniform hypergraph (Benson 2019).

    Solves ``T x^{k-1} = lambda x^{[k-1]}`` where
    ``(T x^{k-1})_i = sum_{e ∋ i} prod_{j ∈ e \\ i} x_j``, using the shifted
    power method of Ng, Qi & Zhou (SIAM J. Matrix Anal. Appl. 2010) which converges for connected
    hypergraphs. The returned vector is positive and sums to 1.
    """
    k = H.is_uniform()
    if not k or k < 2:
        raise ValueError("H-eigenvector centrality requires a k-uniform hypergraph with k >= 2")
    edges = np.array([[H.node_index[v] for v in m] for m in H.edges.values()])
    n = H.num_nodes
    x = np.full(n, 1.0 / n)
    for _ in range(max_iter):
        y = np.zeros(n)
        logx = np.log(x)
        tot = logx[edges].sum(axis=1)
        for p in range(k):
            np.add.at(y, edges[:, p], np.exp(tot - logx[edges[:, p]]))
        y = y + x ** (k - 1)  # shift guarantees convergence (NQZ algorithm)
        xn = y ** (1.0 / (k - 1))
        xn /= xn.sum()
        if np.abs(xn - x).sum() < tol:
            x = xn
            break
        x = xn
    return _as_dict(H, x)


_PRESETS: dict[str, tuple[Callable, Callable, Callable, Callable]] = {
    "linear": (lambda x: x, lambda x: x, lambda x: x, lambda x: x),
    "log-exp": (lambda x: x, np.sqrt, np.log, np.exp),
    "max": (lambda x: x, np.sqrt, lambda x: x**10, lambda x: x ** (1 / 10)),
}


def nonlinear_eigenvector(
    H: Hypergraph,
    mappings: str | tuple[Callable, Callable, Callable, Callable] = "log-exp",
    max_iter: int = 1000,
    tol: float = 1e-8,
    return_edges: bool = False,
):
    """Node (and edge) nonlinear eigenvector centrality (Tudisco & Higham 2021).

    Finds positive ``x`` (nodes), ``y`` (edges) with
    ``x ∝ g(B W f(y))`` and ``y ∝ psi(B^T phi(x))`` using the convergent
    fixed-point iteration ``u = sqrt(x * g(B W f(y)))``,
    ``v = sqrt(y * psi(B^T phi(x)))``. ``mappings`` is one of the presets
    ``"linear"``, ``"log-exp"``, ``"max"`` or a tuple ``(f, g, phi, psi)``.
    """
    f, g, phi, psi = _PRESETS[mappings] if isinstance(mappings, str) else mappings
    B_full = H.incidence_matrix()
    # isolated nodes have zero centrality; drop them so log-type mappings stay finite
    active = np.flatnonzero(np.asarray(B_full.sum(axis=1)).ravel() > 0)
    B = sp.csr_array(B_full[active])
    w = H.edge_weights()
    BW = B @ sp.diags_array(w)
    n, m = B.shape
    x, y = np.full(n, 1.0 / n), np.full(m, 1.0 / m)
    for _ in range(max_iter):
        u = np.sqrt(x * g(BW @ f(y)))
        v = np.sqrt(y * psi(B.T @ phi(np.maximum(x, np.finfo(float).tiny))))
        xn, yn = u / np.linalg.norm(u, 1), v / np.linalg.norm(v, 1)
        if np.linalg.norm(xn - x, 1) + np.linalg.norm(yn - y, 1) < tol:
            x, y = xn, yn
            break
        x, y = xn, yn
    x_full = np.zeros(H.num_nodes)
    x_full[active] = x
    nodes = _as_dict(H, x_full)
    if return_edges:
        return nodes, dict(zip(H.edge_ids, y.tolist()))
    return nodes


def pagerank(
    H: Hypergraph, alpha: float = 0.85, kind: str = "zhou", max_iter: int = 1000, tol: float = 1e-12
) -> dict:
    """PageRank of a hypergraph random walk (``kind`` as in :func:`transition_matrix`)."""
    from .dynamics.random_walks import transition_matrix

    P = transition_matrix(H, kind=kind)
    n = P.shape[0]
    x = np.full(n, 1.0 / n)
    PT = P.T.tocsr()
    for _ in range(max_iter):
        xn = alpha * (PT @ x) + (1 - alpha) / n
        xn /= xn.sum()
        if np.abs(xn - x).sum() < tol:
            x = xn
            break
        x = xn
    return _as_dict(H, x)


# Long names of HyperRD 0.2.0 (also exported at package level), kept as aliases.
degree_centrality = degree
clique_eigenvector_centrality = clique_eigenvector
h_eigenvector_centrality = h_eigenvector
nonlinear_eigenvector_centrality = nonlinear_eigenvector
