"""Legacy HyperRD 0.1 random generators; see :mod:`HyperRD.generators` for the modern API.

All functions now accept ``seed`` for reproducibility. In 0.1 probabilities
were quantized to multiples of 1e-3 (``randint(1000)/1000 < p``), so e.g.
``p = 0.0005`` behaved like ``p = 0.001``; Bernoulli draws are now exact.
"""

from __future__ import annotations

import itertools
import random

import numpy as np

from .Hgraph import Create
from .utils import RNGLike, check_rng

__all__ = ["simple_matrix", "simple_bipartite", "simple_powersets", "simple_order", "k_uniform",
           "Create", "np", "random", "itertools"]


def _build(n: int, edges) -> Create:
    g = Create()
    g.vertices = set(range(n))
    g.vertices_dict = g.dict_of_vertices()
    for e in edges:
        g.add_edge(e)
    g.incidence_matrix()
    return g


def simple_matrix(n: int, m: int, p: float, seed: RNGLike = None) -> Create:
    """Random ``n x m`` incidence matrix with i.i.d. Bernoulli(p) entries (empty/duplicate columns dropped)."""
    rng = check_rng(seed)
    M = rng.random((n, m)) < p
    return _build(n, (np.flatnonzero(M[:, j]).tolist() for j in range(m)))


def simple_bipartite(n: int, m: int, iteration: int, p: float, seed: RNGLike = None) -> Create:
    """``iteration`` rounds: pick a random edge slot and add each vertex to it w.p. ``p``."""
    rng = check_rng(seed)
    edges = [set() for _ in range(m)]
    for _ in range(iteration):
        j = int(rng.integers(m))
        edges[j].update(np.flatnonzero(rng.random(n) < p).tolist())
    return _build(n, edges)


def simple_powersets(n: int, p: float, seed: RNGLike = None) -> Create:
    """Each non-empty subset of the ``n`` vertices is an edge w.p. ``p`` (``2^n`` candidates)."""
    rng = check_rng(seed)
    cands = itertools.chain.from_iterable(itertools.combinations(range(n), r) for r in range(1, n + 1))
    return _build(n, (c for c in cands if rng.random() < p))


def simple_order(n: int, d: int, p: float, seed: RNGLike = None) -> Create:
    """Each subset of size ``2..d`` is an edge w.p. ``p``."""
    rng = check_rng(seed)
    cands = itertools.chain.from_iterable(itertools.combinations(range(n), r) for r in range(2, d + 1))
    return _build(n, (c for c in cands if rng.random() < p))


def k_uniform(n: int, k: int, p: float, seed: RNGLike = None) -> Create:
    """Each k-subset is an edge w.p. ``p``."""
    rng = check_rng(seed)
    return _build(n, (c for c in itertools.combinations(range(n), k) if rng.random() < p))
