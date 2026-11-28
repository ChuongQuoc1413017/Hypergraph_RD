"""Descriptive statistics of hypergraphs."""

from __future__ import annotations

import math

import numpy as np
import scipy.sparse as sp

from .core import Hypergraph
from .linalg import adjacency_matrix
from .utils import RNGLike, check_rng

__all__ = [
    "density",
    "average_degree",
    "average_edge_size",
    "min_edge_size",
    "degree_distribution",
    "edge_size_distribution",
    "degree_heterogeneity",
    "degree_assortativity",
    "local_clustering",
    "average_clustering",
    "edge_overlap",
    "summary",
]


def density(H: Hypergraph, max_size: int | None = None, ignore_singletons: bool = False) -> float:
    """Fraction of possible edges present: ``m / sum_{k=kmin}^{K} C(n, k)``.

    ``max_size`` defaults to ``n`` (all non-empty subsets; ``2^n - 1``
    candidates, the definition of the original HyperRD). For realistic
    data set ``max_size=H.max_edge_size()``.
    """
    n = H.num_nodes
    if n == 0:
        return 0.0
    K = n if max_size is None else min(int(max_size), n)
    kmin = 2 if ignore_singletons else 1
    m = H.num_edges if not ignore_singletons else int((H.edge_sizes() >= 2).sum())
    if max_size is None and not ignore_singletons:
        return m / (2.0**n - 1.0)
    possible = sum(math.comb(n, k) for k in range(kmin, K + 1))
    return m / possible if possible else 0.0


def average_degree(H: Hypergraph, weighted: bool = False) -> float:
    return float(H.degree_array(weighted=weighted).mean()) if H.num_nodes else 0.0


def average_edge_size(H: Hypergraph) -> float:
    return float(H.edge_sizes().mean()) if H.num_edges else 0.0


def min_edge_size(H: Hypergraph) -> int:
    """Size of the smallest edge (called ``girth`` in HyperRD <= 0.1)."""
    return int(H.edge_sizes().min()) if H.num_edges else 0


def degree_distribution(H: Hypergraph, normalized: bool = True) -> np.ndarray:
    """``P[k]`` = fraction (or count) of nodes with hyperdegree ``k``."""
    counts = np.bincount(H.degree_array().astype(int)) if H.num_nodes else np.zeros(1)
    return counts / counts.sum() if normalized and counts.sum() else counts


def edge_size_distribution(H: Hypergraph, normalized: bool = True) -> np.ndarray:
    counts = np.bincount(H.edge_sizes()) if H.num_edges else np.zeros(1)
    return counts / counts.sum() if normalized and counts.sum() else counts


def degree_heterogeneity(H: Hypergraph) -> float:
    """``<k^2> / <k>^2``, which controls epidemic thresholds on heterogeneous structures."""
    k = H.degree_array()
    return float((k**2).mean() / k.mean() ** 2) if k.size and k.mean() > 0 else float("nan")


def degree_assortativity(
    H: Hypergraph, kind: str = "uniform", seed: RNGLike = None, samples: int | None = None
) -> float:
    """Degree assortativity for hypergraphs (Chodrow, J. Complex Netw. 2020).

    For each sampled edge a pair of distinct members is chosen and the
    Pearson correlation of their degrees is computed (symmetrized).

    kind : ``"uniform"`` (random pair), ``"top-2"`` (two highest degrees) or
        ``"top-bottom"`` (highest and lowest degree).
    """
    rng = check_rng(seed)
    deg = H.degree()
    edges = [m for m in H.edges.values() if len(m) >= 2]
    if not edges:
        return float("nan")
    if samples is not None and kind == "uniform":
        edges = [edges[i] for i in rng.integers(len(edges), size=samples)]
    xs, ys = [], []
    for mem in edges:
        ks = sorted((deg[v] for v in mem), reverse=True)
        if kind == "uniform":
            a, b = rng.choice(len(ks), 2, replace=False)
            u, v = ks[a], ks[b]
        elif kind == "top-2":
            u, v = ks[0], ks[1]
        elif kind == "top-bottom":
            u, v = ks[0], ks[-1]
        else:
            raise ValueError(f"unknown kind {kind!r}")
        xs += [u, v]
        ys += [v, u]
    xs, ys = np.asarray(xs, float), np.asarray(ys, float)
    if xs.std() == 0 or ys.std() == 0:
        return float("nan")
    return float(np.corrcoef(xs, ys)[0, 1])


def local_clustering(H: Hypergraph) -> dict:
    """Local clustering coefficient of each node on the clique expansion."""
    A = adjacency_matrix(H, binary=True)
    k = np.asarray(A.sum(axis=1)).ravel()
    tri = np.asarray((A @ A).multiply(A).sum(axis=1)).ravel() / 2.0
    denom = k * (k - 1) / 2.0
    c = np.divide(tri, denom, out=np.zeros_like(tri), where=denom > 0)
    return dict(zip(H.nodes, c.tolist()))


def average_clustering(H: Hypergraph) -> float:
    vals = list(local_clustering(H).values())
    return float(np.mean(vals)) if vals else 0.0


def edge_overlap(H: Hypergraph) -> float:
    """Mean Jaccard similarity over pairs of intersecting edges.

    High values indicate strongly overlapping/nested group structure, a key
    structural driver of higher-order contagion outcomes.
    """
    B = H.incidence_matrix()
    inter = sp.triu(sp.csr_array(B.T @ B), k=1).tocoo()
    if inter.nnz == 0:
        return 0.0
    s = H.edge_sizes()
    union = s[inter.row] + s[inter.col] - inter.data
    return float(np.mean(inter.data / union))


def summary(H: Hypergraph) -> dict:
    """Dictionary of headline statistics for tables in papers."""
    sizes = H.edge_sizes()
    k = H.degree_array()
    from .algorithms import number_connected_components

    return {
        "nodes": H.num_nodes,
        "edges": H.num_edges,
        "incidences": int(sizes.sum()),
        "mean_degree": float(k.mean()) if k.size else 0.0,
        "max_degree": int(k.max()) if k.size else 0,
        "mean_edge_size": float(sizes.mean()) if sizes.size else 0.0,
        "max_edge_size": int(sizes.max()) if sizes.size else 0,
        "components": number_connected_components(H) if H.num_nodes else 0,
        "isolated_nodes": len(H.isolated_nodes()),
        "edge_overlap": edge_overlap(H),
    }
