"""Random walks on hypergraphs.

Transition kernels (``B`` incidence, ``w_e`` weights, ``|e|`` sizes):

``"zhou"``     Zhou et al. (2006): pick an incident edge ∝ ``w_e``, then a
               uniformly random member (self included).
               ``P = D_v^{-1} B W D_e^{-1} B^T``; stationary ``pi_i ∝ d_i^w``.
``"carletti"`` Carletti, Battiston, Cencetti & Fanelli (PRE 2020): move to
               ``j != i`` with weight ``sum_{e ∋ i,j} w_e (|e| - 1)``. This is
               the non-lazy kernel of the original HyperRD ``transit_prob_matrix``.
``"size"``     Lazy variant with weight ``sum_{e ∋ i,j} w_e |e|`` including
               ``j = i`` (the original ``lazy=True`` kernel).
``"clique"``   Simple random walk on the weighted clique expansion.

Rows of isolated nodes become self-loops so every ``P`` is stochastic.
"""

from __future__ import annotations

from collections.abc import Hashable

import numpy as np
import scipy.sparse as sp

from ..core import Hypergraph, _row_normalize_with_self_loops
from ..linalg import adjacency_matrix
from ..utils import RNGLike, check_rng

__all__ = [
    "transition_matrix",
    "stationary",
    "mfpt",
    "spectral_gap",
    "relaxation_time",
    "entropy_rate",
    "simulate",
]


def transition_matrix(H: Hypergraph, kind: str = "zhou", weighted: bool = True) -> sp.csr_array:
    """Row-stochastic transition matrix of a hypergraph random walk (see module docs)."""
    B = H.incidence_matrix()
    w = H.edge_weights() if weighted else np.ones(H.num_edges)
    sizes = H.edge_sizes().astype(float)
    if kind == "zhou":
        M = B @ sp.diags_array(w / np.where(sizes > 0, sizes, 1)) @ B.T
    elif kind == "carletti":
        M = sp.csr_array(B @ sp.diags_array(w * (sizes - 1)) @ B.T)
        M.setdiag(0)
        M.eliminate_zeros()
    elif kind == "size":
        M = B @ sp.diags_array(w * sizes) @ B.T
    elif kind == "clique":
        M = adjacency_matrix(H, weighted=weighted)
    else:
        raise ValueError(f"unknown random walk kind {kind!r}")
    return _row_normalize_with_self_loops(sp.csr_array(M))


def stationary(P: sp.sparray | np.ndarray, tol: float = 1e-13, max_iter: int = 100_000) -> np.ndarray:
    """Stationary distribution ``pi P = pi`` (power iteration on the lazy chain).

    The lazy chain ``(I + P) / 2`` has the same stationary distribution and is
    aperiodic, so the iteration converges for every irreducible ``P``.
    """
    P = sp.csr_array(P)
    n = P.shape[0]
    PT = P.T.tocsr()
    pi = np.full(n, 1.0 / n)
    for _ in range(max_iter):
        new = 0.5 * (pi + PT @ pi)
        new /= new.sum()
        if np.abs(new - pi).sum() < tol:
            return new
        pi = new
    return pi


def mfpt(P: sp.sparray | np.ndarray) -> np.ndarray:
    """Matrix ``M[i, j]`` of expected hitting times from ``i`` to ``j`` (``M[i, i]`` = return time).

    Uses the fundamental matrix ``Z = (I - P + 1 pi^T)^{-1}`` (Kemeny & Snell):
    ``M_ij = (Z_jj - Z_ij) / pi_j`` for ``i != j`` and ``M_ii = 1 / pi_i``.
    Requires an irreducible chain; ``O(n^3)``.
    """
    Pd = P.toarray() if sp.issparse(P) else np.asarray(P, float)
    n = Pd.shape[0]
    pi = stationary(Pd)
    Z = np.linalg.inv(np.eye(n) - Pd + np.outer(np.ones(n), pi))
    M = (np.diag(Z)[None, :] - Z) / pi[None, :]
    M[np.diag_indices(n)] = 1.0 / pi
    return M


def spectral_gap(P: sp.sparray | np.ndarray) -> float:
    """``1 - |lambda_2|`` of the transition matrix (dense, ``O(n^3)``)."""
    Pd = P.toarray() if sp.issparse(P) else np.asarray(P, float)
    mags = np.sort(np.abs(np.linalg.eigvals(Pd)))[::-1]
    return float(1.0 - mags[1]) if mags.size > 1 else 1.0


def relaxation_time(P: sp.sparray | np.ndarray) -> float:
    gap = spectral_gap(P)
    return float("inf") if gap <= 0 else 1.0 / gap


def entropy_rate(P: sp.sparray | np.ndarray, base: float = 2.0) -> float:
    """Entropy rate ``h = -sum_i pi_i sum_j P_ij log P_ij`` of the stationary walk."""
    P = sp.csr_array(P)
    pi = stationary(P)
    Pc = P.tocoo()
    p = Pc.data
    contrib = np.zeros_like(p)
    nz = p > 0
    contrib[nz] = -p[nz] * np.log(p[nz])
    h = float(np.bincount(Pc.row, weights=contrib * pi[Pc.row], minlength=P.shape[0]).sum())
    return h / np.log(base)


def simulate(
    H: Hypergraph, start: Hashable, n_steps: int, kind: str = "zhou", seed: RNGLike = None
) -> list:
    """Sample a trajectory of ``n_steps`` moves starting at node ``start``."""
    rng = check_rng(seed)
    P = transition_matrix(H, kind=kind)
    nodes = H.nodes
    i = H.node_index[start]
    path = [start]
    indptr, indices, data = P.indptr, P.indices, P.data
    cums = [None] * P.shape[0]
    for _ in range(int(n_steps)):
        if cums[i] is None:
            cums[i] = np.cumsum(data[indptr[i] : indptr[i + 1]])
        c = cums[i]
        j = indices[indptr[i] + min(int(np.searchsorted(c, rng.random() * c[-1], side="right")), c.size - 1)]
        i = int(j)
        path.append(nodes[i])
    return path


# Long names of HyperRD 0.2.0 (also exported at package level), kept as aliases.
stationary_distribution = stationary
mean_first_passage_times = mfpt
simulate_random_walk = simulate
