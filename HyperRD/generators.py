"""Random hypergraph models and null models.

Every generator takes ``seed`` (int, ``SeedSequence`` or ``numpy.random.Generator``)
and is exactly reproducible. Sampling avoids enumerating all ``C(n, k)``
candidate edges whenever that would be wasteful: the number of edges is
drawn from the exact binomial law and distinct edges are drawn uniformly by
vectorized rejection, giving ``O(m k log k)`` cost for sparse hypergraphs.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable, Mapping, Sequence

import numpy as np

from .core import Hypergraph
from .utils import RNGLike, check_rng

__all__ = [
    "erdos_renyi",
    "uniform",
    "random",
    "simplicial",
    "simplicial_probabilities",
    "chung_lu",
    "configuration",
    "edge_swap",
    "sbm",
    "preferential_attachment",
]

_ENUMERATE_LIMIT = 200_000


def _binomial(total: int, p: float, rng: np.random.Generator) -> int:
    if p <= 0 or total <= 0:
        return 0
    if p >= 1:
        return int(total)
    if total < 2**62:
        return int(rng.binomial(int(total), p))
    lam = total * p  # Poisson limit for astronomically large candidate sets
    return int(rng.poisson(lam)) if lam < 1e18 else int(round(lam))


def _sample_subsets(
    n: int,
    k: int,
    count: int,
    rng: np.random.Generator,
    accept: Callable[[np.ndarray], np.ndarray] | None = None,
    pool: np.ndarray | None = None,
) -> list[tuple[int, ...]]:
    """Draw ``count`` distinct k-subsets of ``pool`` (default ``range(n)``) uniformly.

    ``accept`` optionally filters candidate rows (vectorized predicate).
    """
    pool = np.arange(n) if pool is None else np.asarray(pool)
    n = pool.size
    out: set[tuple[int, ...]] = set()
    if count <= 0:
        return []
    if k > n:
        raise ValueError("edge size exceeds the number of available nodes")
    while len(out) < count:
        batch = max(64, int(1.3 * (count - len(out))) + 16)
        idx = np.sort(rng.integers(0, n, size=(batch, k)), axis=1)
        ok = np.all(np.diff(idx, axis=1) > 0, axis=1) if k > 1 else np.ones(batch, bool)
        cand = pool[idx[ok]]
        if accept is not None and cand.size:
            cand = cand[accept(cand)]
        for row in map(tuple, cand.tolist()):
            if len(out) >= count:
                break
            out.add(row)
    result = list(out)
    rng.shuffle(result)
    return result


def _uniform_layer(n: int, k: int, p: float, rng: np.random.Generator) -> list[tuple[int, ...]]:
    total = math.comb(n, k)
    if total <= _ENUMERATE_LIMIT:
        combos = list(itertools.combinations(range(n), k))
        mask = rng.random(len(combos)) < p
        return [c for c, keep in zip(combos, mask) if keep]
    count = _binomial(total, p, rng)
    if count > 0.5 * total:
        raise MemoryError(
            f"p={p} yields ~{count} of {total} possible {k}-edges; the hypergraph is too dense to sample"
        )
    return _sample_subsets(n, k, count, rng)


def erdos_renyi(n: int, k: int, p: float, seed: RNGLike = None) -> Hypergraph:
    """k-uniform Erdős–Rényi hypergraph ``H_k(n, p)``: each k-subset is an edge w.p. ``p``."""
    rng = check_rng(seed)
    H = Hypergraph(nodes=range(n), name=f"ER_{k}({n},{p})")
    H.add_edges_from(_uniform_layer(n, k, p, rng))
    return H


def uniform(n: int, k: int, m: int, seed: RNGLike = None) -> Hypergraph:
    """k-uniform hypergraph with exactly ``m`` distinct edges chosen uniformly (``H_k(n, m)``)."""
    rng = check_rng(seed)
    total = math.comb(n, k)
    if m > total:
        raise ValueError(f"only {total} distinct {k}-edges exist on {n} nodes")
    H = Hypergraph(nodes=range(n), name=f"ER_{k}({n},m={m})")
    if total <= _ENUMERATE_LIMIT:
        combos = list(itertools.combinations(range(n), k))
        H.add_edges_from(combos[i] for i in rng.choice(total, size=m, replace=False))
    else:
        H.add_edges_from(_sample_subsets(n, k, m, rng))
    return H


def random(n: int, ps: Mapping[int, float], seed: RNGLike = None) -> Hypergraph:
    """Non-uniform Erdős–Rényi hypergraph: k-edges appear independently with ``ps[k]``.

    Example: ``random(100, {2: 0.05, 3: 1e-3})``.
    """
    rng = check_rng(seed)
    H = Hypergraph(nodes=range(n), name=f"ER({n})")
    for k in sorted(ps):
        H.add_edges_from(_uniform_layer(n, int(k), float(ps[k]), rng))
    return H


def simplicial_probabilities(n: int, k1: float, k2: float) -> tuple[float, float]:
    """Edge/triangle probabilities of the Iacopini et al. (2019) random simplicial complex.

    Returns ``(p1, p2)`` giving expected pairwise degree ``k1`` and expected
    number of triangles per node ``k2``:
    ``p2 = 2 k2 / ((n-1)(n-2))`` and ``p1 = (k1 - 2 k2) / (n - 1 - 2 k2)``.
    """
    p2 = 2.0 * k2 / ((n - 1) * (n - 2))
    p1 = (k1 - 2.0 * k2) / ((n - 1) - 2.0 * k2)
    if not (0 <= p1 <= 1 and 0 <= p2 <= 1):
        raise ValueError("requested (k1, k2) is not attainable for this n")
    return p1, p2


def simplicial(
    n: int,
    p1: float | None = None,
    p2: float | None = None,
    seed: RNGLike = None,
    *,
    k1: float | None = None,
    k2: float | None = None,
    include_faces: bool = True,
) -> Hypergraph:
    """Random simplicial complex model of Iacopini, Petri, Barrat & Latora (Nat. Commun. 2019).

    Triangles (2-simplices) appear independently with probability ``p2`` and
    links with probability ``p1``. With ``include_faces=True`` the three
    links bounding each triangle are added as well (downward closure), so
    the result is a genuine simplicial complex. Instead of ``(p1, p2)`` one may
    give the target mean pairwise degree ``k1`` and mean number of triangles
    per node ``k2``; they are converted with :func:`simplicial_probabilities`.

    >>> H = simplicial(1000, k1=20, k2=6, seed=1)
    """
    if k1 is not None or k2 is not None:
        if p1 is not None or p2 is not None or k1 is None or k2 is None:
            raise ValueError("give either (p1, p2) or (k1, k2)")
        p1, p2 = simplicial_probabilities(n, k1, k2)
    elif p1 is None or p2 is None:
        raise ValueError("give either (p1, p2) or (k1, k2)")
    rng = check_rng(seed)
    H = Hypergraph(nodes=range(n), name=f"RSC({n},{p1:.3g},{p2:.3g})")
    links = set(_uniform_layer(n, 2, p1, rng))
    triangles = _uniform_layer(n, 3, p2, rng)
    if include_faces:
        for t in triangles:
            links.update(itertools.combinations(t, 2))
    H.add_edges_from(sorted(links))
    H.add_edges_from(triangles)
    return H


def chung_lu(
    node_degrees: Sequence[float], edge_sizes: Sequence[float], seed: RNGLike = None
) -> Hypergraph:
    """Bipartite Chung–Lu hypergraph (Aksoy, Kolda & Pinar, J. Complex Netw. 2017).

    Node ``i`` joins edge ``j`` independently with probability
    ``min(1, d_i s_j / S)``, ``S = sum(d) = sum(s)``, so expected degrees and
    sizes match the targets. Empty edges are discarded. Cost ``O(n m)``.
    """
    rng = check_rng(seed)
    d = np.asarray(node_degrees, float)
    s = np.asarray(edge_sizes, float)
    S = d.sum()
    if not np.isclose(S, s.sum()):
        raise ValueError("sum of node degrees must equal sum of edge sizes")
    H = Hypergraph(nodes=range(d.size), name="ChungLu")
    for sj in s:
        mem = np.flatnonzero(rng.random(d.size) < np.minimum(1.0, d * sj / S))
        if mem.size:
            H.add_edge(mem.tolist())
    return H


def configuration(
    node_degrees: Sequence[int],
    edge_sizes: Sequence[int],
    seed: RNGLike = None,
    *,
    n_swaps: int | None = None,
) -> Hypergraph:
    """Hypergraph configuration model (Chodrow, J. Complex Netw. 2020).

    Stub matching assigns node "stubs" to edge slots at random. Degenerate
    edges (repeated members) are then removed with the degree- and
    size-preserving pairwise reshuffle MCMC of Chodrow (2020); ``n_swaps``
    extra mixing steps (default ``10 * m``) are applied afterwards. The
    resulting hypergraph has exactly the requested degree and edge-size
    sequences whenever such a hypergraph exists and the chain reaches it.
    """
    rng = check_rng(seed)
    d = np.asarray(node_degrees, int)
    s = np.asarray(edge_sizes, int)
    if d.sum() != s.sum():
        raise ValueError("sum of node degrees must equal sum of edge sizes")
    if (s < 1).any() or (d < 0).any():
        raise ValueError("edge sizes must be >= 1 and degrees >= 0")
    stubs = np.repeat(np.arange(d.size), d)
    rng.shuffle(stubs)
    slots = np.split(stubs, np.cumsum(s)[:-1])
    edges = [list(map(int, e)) for e in slots]

    def degenerate(e: list[int]) -> bool:
        return len(set(e)) < len(e)

    # Repair degeneracies with multiset pairwise reshuffles.
    m = len(edges)
    bad = [j for j in range(m) if degenerate(edges[j])]
    tries = 0
    while bad and tries < 1000 * max(1, m):
        tries += 1
        j = bad[rng.integers(len(bad))]
        k = int(rng.integers(m))
        if k == j:
            continue
        pooled = edges[j] + edges[k]
        rng.shuffle(pooled)
        a, b = pooled[: len(edges[j])], pooled[len(edges[j]) :]
        if degenerate(a) + degenerate(b) <= degenerate(edges[j]) + degenerate(edges[k]):
            edges[j], edges[k] = a, b
            bad = [i for i in range(m) if degenerate(edges[i])]
    if bad:
        raise RuntimeError("could not find a simple configuration; degree/size sequences may be infeasible")
    H = Hypergraph(nodes=range(d.size), name="ConfigurationModel")
    H.add_edges_from(edges)
    return edge_swap(H, n_swaps=10 * m if n_swaps is None else n_swaps, seed=rng, inplace=True)


def edge_swap(
    H: Hypergraph, n_swaps: int, seed: RNGLike = None, *, inplace: bool = False
) -> Hypergraph:
    """Degree- and edge-size-preserving pairwise reshuffle MCMC (Chodrow 2020).

    Each step picks two edges ``e, f``, keeps ``e ∩ f`` and redistributes the
    symmetric difference uniformly at random between them. Use it to build
    null models that randomize higher-order structure while preserving the
    degree and size sequences.
    """
    rng = check_rng(seed)
    S = H if inplace else H.copy()
    ids = S.edge_ids
    if len(ids) < 2:
        return S
    for _ in range(int(n_swaps)):
        i, j = rng.choice(len(ids), 2, replace=False)
        e, f = ids[i], ids[j]
        me, mf = S.members(e), S.members(f)
        inter = me & mf
        rest = np.array(list((me | mf) - inter), dtype=object)
        if rest.size == 0:
            continue
        rng.shuffle(rest)
        k = len(me) - len(inter)
        ne, nf = inter | set(rest[:k].tolist()), inter | set(rest[k:].tolist())
        we, wf = S.edge_attrs(e), S.edge_attrs(f)
        S.remove_edge(e)
        S.remove_edge(f)
        S.add_edge(ne, id=e, **we)
        S.add_edge(nf, id=f, **wf)
    return S


def sbm(
    block_sizes: Sequence[int],
    p_in: Mapping[int, float],
    p_out: Mapping[int, float],
    seed: RNGLike = None,
) -> Hypergraph:
    """Planted-partition hypergraph stochastic block model.

    A k-subset is an edge with probability ``p_in[k]`` if all its members are
    in the same block, and ``p_out[k]`` otherwise (the "all-or-nothing"
    affinity of Chodrow, Veldt & Benson, Sci. Adv. 2021). Node attribute
    ``block`` stores the planted label.
    """
    rng = check_rng(seed)
    sizes = list(map(int, block_sizes))
    n = sum(sizes)
    labels = np.repeat(np.arange(len(sizes)), sizes)
    H = Hypergraph(name="HSBM")
    for i, b in enumerate(labels):
        H.add_node(i, block=int(b))
    starts = np.concatenate([[0], np.cumsum(sizes)])
    for k in sorted(set(p_in) | set(p_out)):
        pin, pout = float(p_in.get(k, 0.0)), float(p_out.get(k, 0.0))
        for b, nb in enumerate(sizes):
            if nb < k:
                continue
            pool = np.arange(starts[b], starts[b + 1])
            total = math.comb(nb, k)
            if total <= _ENUMERATE_LIMIT:
                combos = list(itertools.combinations(pool.tolist(), k))
                H.add_edges_from(c for c, keep in zip(combos, rng.random(total) < pin) if keep)
            else:
                H.add_edges_from(_sample_subsets(nb, k, _binomial(total, pin, rng), rng, pool=pool))
        total_mixed = math.comb(n, k) - sum(math.comb(nb, k) for nb in sizes)
        count = _binomial(total_mixed, pout, rng)
        if count:
            mixed = lambda rows: labels[rows].min(axis=1) != labels[rows].max(axis=1)  # noqa: E731
            H.add_edges_from(_sample_subsets(n, k, count, rng, accept=mixed))
    return H


def preferential_attachment(
    n: int,
    edge_size: int | Sequence[int] = 3,
    edges_per_step: int = 1,
    seed: RNGLike = None,
) -> Hypergraph:
    """Growing hypergraph with linear preferential attachment.

    Starting from one edge on ``k`` nodes, each new node creates
    ``edges_per_step`` edges, joining ``k - 1`` distinct existing nodes chosen
    with probability proportional to their degree (``edge_size`` may be a
    sequence, sampled uniformly per edge). This yields heavy-tailed
    hyperdegrees analogous to the Barabási–Albert graph; see Avin, Lotker,
    Nahum & Peleg (2019) for the general theory.
    """
    rng = check_rng(seed)
    sizes = np.atleast_1d(np.asarray(edge_size, int))
    k0 = int(sizes.max())
    if n < k0:
        raise ValueError("n must be at least the largest edge size")
    deg = np.zeros(n)
    H = Hypergraph(nodes=range(n), name="PA")
    H.add_edge(range(k0))
    deg[:k0] = 1
    for v in range(k0, n):
        for _ in range(edges_per_step):
            k = int(rng.choice(sizes))
            existing = v
            if k - 1 > existing:
                k = existing + 1
            p = deg[:existing] / deg[:existing].sum()
            others = rng.choice(existing, size=k - 1, replace=False, p=p)
            H.add_edge([v, *others.tolist()])
            deg[others] += 1
            deg[v] += 1
    return H


# Long names of HyperRD 0.2.0 (also exported at package level), kept as aliases.
uniform_erdos_renyi = erdos_renyi
uniform_random_hypergraph = uniform
random_hypergraph = random
random_simplicial_complex = simplicial
rsc_probabilities = simplicial_probabilities
chung_lu_hypergraph = chung_lu
configuration_model = configuration
stochastic_block_model = sbm
preferential_attachment_hypergraph = preferential_attachment
