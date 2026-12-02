"""Matrix representations and spectral operators of hypergraphs.

All functions return ``scipy.sparse`` arrays whose rows/columns follow
``H.node_index``. Conventions (with ``B`` the binary incidence matrix,
``W = diag(w_e)``, ``D_e = diag(|e|)`` and ``D_v = diag(sum_e w_e B_ie)``):

* clique adjacency      ``A = B W B^T - diag(.)``
* Zhou normalized Laplacian (Zhou, Huang & Schölkopf, NeurIPS 2006)
  ``L = I - D_v^{-1/2} B W D_e^{-1} B^T D_v^{-1/2}``
* Bolla / unnormalized Laplacian ``L = D_v - B W D_e^{-1} B^T``
* generalized order-d Laplacian (Lucas, Cencetti & Battiston, PRR 2020)
  ``L^(d) = d K^(d) - A^(d)``, and the multiorder Laplacian
  ``L^mul = sum_d (gamma_d / <K^(d)>) L^(d)``.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from .core import Hypergraph

__all__ = [
    "incidence",
    "adjacency",
    "degree",
    "laplacian",
    "normalized_laplacian",
    "generalized_laplacian",
    "multiorder_laplacian",
    "spectrum",
    "algebraic_connectivity",
]


def incidence(H: Hypergraph, weighted: bool = False) -> sp.csr_array:
    return H.incidence_matrix(weighted=weighted)


def _edge_mask(H: Hypergraph, size: int | None) -> np.ndarray:
    sizes = H.edge_sizes()
    return np.ones(sizes.shape, bool) if size is None else sizes == size


def adjacency(
    H: Hypergraph, *, weighted: bool = False, size: int | None = None, binary: bool = False
) -> sp.csr_array:
    """Clique-expansion adjacency: ``A_ij`` = (weighted) number of edges containing ``i`` and ``j``.

    Parameters
    ----------
    weighted : bool
        Multiply each edge's contribution by its weight.
    size : int, optional
        Only count edges of this cardinality (``A^(d)`` with ``d = size - 1``).
    binary : bool
        Return the 0/1 pattern of ``A``.
    """
    B = H.incidence_matrix()
    w = H.edge_weights() if weighted else np.ones(H.num_edges)
    w = w * _edge_mask(H, size)
    A = sp.csr_array(B @ sp.diags_array(w) @ B.T)
    A.setdiag(0)
    A.eliminate_zeros()
    if binary:
        A.data[:] = 1.0
    return A


def degree(H: Hypergraph, weighted: bool = False) -> sp.dia_array:
    return sp.diags_array(H.degree_array(weighted=weighted))


def _inv(x: np.ndarray, power: float = 1.0) -> np.ndarray:
    out = np.zeros_like(x, dtype=float)
    nz = x > 0
    out[nz] = x[nz] ** (-power)
    return out


def normalized_laplacian(H: Hypergraph, weighted: bool = True) -> sp.csr_array:
    """Zhou et al. (2006) normalized hypergraph Laplacian.

    ``L = I - D_v^{-1/2} B W D_e^{-1} B^T D_v^{-1/2}``; it is symmetric
    positive semi-definite with eigenvalues in ``[0, 1]`` (rows of isolated
    nodes equal the identity).
    """
    B = H.incidence_matrix()
    w = H.edge_weights() if weighted else np.ones(H.num_edges)
    dv = B @ w
    Dv = sp.diags_array(_inv(dv, 0.5))
    Theta = Dv @ B @ sp.diags_array(w / H.edge_sizes()) @ B.T @ Dv
    return sp.csr_array(sp.eye_array(H.num_nodes) - Theta)


def laplacian(H: Hypergraph, kind: str = "combinatorial", weighted: bool = True) -> sp.csr_array:
    """Hypergraph Laplacian of the requested ``kind``.

    ``"combinatorial"``  Bolla (1993) / unnormalized Zhou: ``D_v - B W D_e^{-1} B^T``.
    ``"normalized"``     Zhou et al. (2006) symmetric normalized Laplacian.
    ``"random_walk"``    ``I - D_v^{-1} B W D_e^{-1} B^T`` (generator of the Zhou walk).
    ``"clique"``         graph Laplacian of the weighted clique expansion ``D_A - A``.
    """
    if kind == "normalized":
        return normalized_laplacian(H, weighted=weighted)
    B = H.incidence_matrix()
    w = H.edge_weights() if weighted else np.ones(H.num_edges)
    if kind == "clique":
        A = adjacency(H, weighted=weighted)
        return sp.csr_array(sp.diags_array(np.asarray(A.sum(axis=1)).ravel()) - A)
    dv = B @ w
    M = B @ sp.diags_array(w / H.edge_sizes()) @ B.T
    if kind == "combinatorial":
        return sp.csr_array(sp.diags_array(dv) - M)
    if kind == "random_walk":
        return sp.csr_array(sp.eye_array(H.num_nodes) - sp.diags_array(_inv(dv)) @ M)
    raise ValueError(f"Unknown Laplacian kind {kind!r}")


def generalized_laplacian(H: Hypergraph, order: int) -> sp.csr_array:
    """Order-``d`` generalized Laplacian ``L^(d) = d K^(d) - A^(d)`` (Lucas et al. 2020).

    ``K^(d)_i`` is the number of edges of size ``d + 1`` containing ``i`` and
    ``A^(d)_ij`` the number of such edges containing both ``i`` and ``j``.
    Rows sum to zero, so ``L^(d)`` generates diffusion driven only by
    ``(d+1)``-body interactions.
    """
    if order < 1:
        raise ValueError("order must be >= 1")
    A = adjacency(H, size=order + 1)
    K = np.asarray(H.incidence_matrix() @ _edge_mask(H, order + 1).astype(float)).ravel()
    return sp.csr_array(sp.diags_array(order * K) - A)


def multiorder_laplacian(
    H: Hypergraph, orders: Iterable[int] | None = None, weights: Mapping[int, float] | None = None
) -> sp.csr_array:
    """Multiorder Laplacian ``sum_d gamma_d / <K^(d)> * L^(d)`` (Lucas et al. 2020).

    ``orders`` defaults to every order present; ``weights`` (``gamma_d``)
    default to 1. Orders whose mean generalized degree is 0 are skipped.
    """
    sizes = H.edge_sizes()
    if orders is None:
        orders = sorted({int(s) - 1 for s in sizes if s >= 2})
    B = H.incidence_matrix()
    L = sp.csr_array((H.num_nodes, H.num_nodes))
    for d in orders:
        K = B @ (sizes == d + 1).astype(float)
        meanK = K.mean() if K.size else 0.0
        if meanK == 0:
            continue
        g = 1.0 if weights is None else weights.get(d, 0.0)
        L = L + (g / meanK) * generalized_laplacian(H, d)
    return sp.csr_array(L)


def spectrum(L: sp.sparray | np.ndarray, k: int | None = None, which: str = "SA") -> np.ndarray:
    """Eigenvalues of a symmetric Laplacian, ascending.

    Dense ``eigh`` is used for ``n <= 2000`` or when ``k`` is None; otherwise
    ARPACK (``eigsh``) computes ``k`` extremal eigenvalues.
    """
    n = L.shape[0]
    if k is None or n <= 2000:
        dense = L.toarray() if sp.issparse(L) else np.asarray(L)
        vals = np.linalg.eigvalsh((dense + dense.T) / 2)
        return vals if k is None else (vals[:k] if which == "SA" else vals[-k:])
    vals = spla.eigsh(sp.csr_array(L, dtype=float), k=k, which=which, return_eigenvectors=False)
    return np.sort(vals)


def algebraic_connectivity(H: Hypergraph, kind: str = "normalized") -> float:
    """Second-smallest Laplacian eigenvalue (0 iff ``H`` is disconnected)."""
    from .algorithms import is_connected

    if H.num_nodes < 2 or not is_connected(H):
        return 0.0
    vals = spectrum(laplacian(H, kind=kind), k=2)
    return float(max(vals[1], 0.0))


# Long names of HyperRD 0.2.0 (also exported at package level), kept as aliases.
incidence_matrix = incidence
adjacency_matrix = adjacency
degree_matrix = degree
laplacian_spectrum = spectrum
