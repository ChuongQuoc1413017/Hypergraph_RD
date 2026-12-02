"""Structural algorithms: connectivity, s-walks, distances, reductions, expansions."""

from __future__ import annotations

import itertools
from collections.abc import Hashable

import networkx as nx
import numpy as np
import scipy.sparse as sp
from scipy.sparse import csgraph

from .core import Hypergraph

__all__ = [
    "components",
    "n_components",
    "is_connected",
    "node_connected",
    "largest_component",
    "s_line_graph",
    "s_components",
    "s_distance",
    "s_diameter",
    "distance_matrix",
    "diameter",
    "remove_duplicate_edges",
    "remove_singleton_edges",
    "reduced",
    "k_core",
    "clique",
    "star",
    "line_graph",
    "line_expansion",
]


# ---------------------------------------------------------------------- #
# Node connectivity (via the bipartite node-edge graph)
# ---------------------------------------------------------------------- #
def _node_labels(H: Hypergraph) -> np.ndarray:
    n, m = H.num_nodes, H.num_edges
    B = H.incidence_matrix()
    bip = sp.block_array([[None, B], [B.T, None]], format="csr") if m else sp.csr_array((n, n))
    _, labels = csgraph.connected_components(bip, directed=False)
    return labels[:n]


def components(H: Hypergraph) -> list[set]:
    """Connected components as node sets, largest first (isolated nodes are singletons)."""
    if H.num_nodes == 0:
        return []
    labels = _node_labels(H)
    nodes = H.nodes
    comps: dict[int, set] = {}
    for node, lab in zip(nodes, labels):
        comps.setdefault(int(lab), set()).add(node)
    return sorted(comps.values(), key=len, reverse=True)


def n_components(H: Hypergraph) -> int:
    return len(components(H))


def is_connected(H: Hypergraph) -> bool:
    if H.num_nodes == 0:
        raise ValueError("Connectivity is undefined for the null hypergraph")
    return n_components(H) == 1


def node_connected(H: Hypergraph, u: Hashable, v: Hashable) -> bool:
    """Whether a hyperpath joins ``u`` and ``v``."""
    if u not in H or v not in H:
        raise KeyError("both nodes must belong to the hypergraph")
    labels = _node_labels(H)
    idx = H.node_index
    return bool(labels[idx[u]] == labels[idx[v]])


def largest_component(H: Hypergraph) -> Hypergraph:
    comps = components(H)
    return H.subhypergraph(comps[0]) if comps else Hypergraph()


# ---------------------------------------------------------------------- #
# s-walks (Aksoy, Joslyn, Ortiz Marrero, Praggastis & Purvine, EPJ DS 2020)
# ---------------------------------------------------------------------- #
def s_line_graph(H: Hypergraph, s: int = 1, weighted: bool = False) -> sp.csr_array:
    """Adjacency of the s-line graph: edges ``e != f`` adjacent iff ``|e ∩ f| >= s``.

    With ``weighted=True`` entries hold ``|e ∩ f|``.
    """
    B = H.incidence_matrix()
    C = sp.csr_array(B.T @ B)
    C.setdiag(0)
    C.data[C.data < s] = 0
    C.eliminate_zeros()
    if not weighted:
        C.data[:] = 1.0
    return C


def s_components(H: Hypergraph, s: int = 1, return_nodes: bool = False) -> list[set]:
    """s-connected components (edge sets, or the nodes they cover), largest first.

    Edges smaller than ``s`` cannot be s-adjacent to anything and are excluded,
    following Aksoy et al. (2020).
    """
    ids = H.edge_ids
    keep = np.flatnonzero(H.edge_sizes() >= s)
    L = s_line_graph(H, s)[keep][:, keep]
    if keep.size == 0:
        return []
    _, labels = csgraph.connected_components(L, directed=False)
    comps: dict[int, set] = {}
    for j, lab in zip(keep, labels):
        comps.setdefault(int(lab), set()).add(ids[j])
    out = sorted(comps.values(), key=len, reverse=True)
    if return_nodes:
        out = [set().union(*(H.members(e) for e in c)) for c in out]
        out.sort(key=len, reverse=True)
    return out


def s_distance(H: Hypergraph, e: Hashable, f: Hashable, s: int = 1) -> float:
    """Length of the shortest s-walk between edges ``e`` and ``f`` (``inf`` if none)."""
    idx = H.edge_index
    D = csgraph.shortest_path(s_line_graph(H, s), unweighted=True, directed=False, indices=[idx[e]])
    return float(D[0, idx[f]])


def s_diameter(H: Hypergraph, s: int = 1) -> float:
    """Largest finite s-distance between edges in the same s-component."""
    D = csgraph.shortest_path(s_line_graph(H, s), unweighted=True, directed=False)
    finite = D[np.isfinite(D)]
    return float(finite.max()) if finite.size else 0.0


def distance_matrix(H: Hypergraph) -> np.ndarray:
    """Node-to-node hyperpath lengths (number of edges traversed); ``inf`` if disconnected."""
    from .linalg import adjacency_matrix

    return csgraph.shortest_path(adjacency_matrix(H, binary=True), unweighted=True, directed=False)


def diameter(H: Hypergraph) -> float:
    D = distance_matrix(H)
    finite = D[np.isfinite(D)]
    return float(finite.max()) if finite.size else 0.0


# ---------------------------------------------------------------------- #
# Reductions
# ---------------------------------------------------------------------- #
def remove_duplicate_edges(H: Hypergraph) -> Hypergraph:
    """Keep the first edge of each group of identical edges (weights are not summed)."""
    S = H.copy()
    seen: set[frozenset] = set()
    for eid, mem in H.edges.items():
        if mem in seen:
            S.remove_edge(eid)
        else:
            seen.add(mem)
    return S


def remove_singleton_edges(H: Hypergraph) -> Hypergraph:
    S = H.copy()
    S.remove_edges_from([e for e, m in H.edges.items() if len(m) == 1])
    return S


def reduced(H: Hypergraph) -> Hypergraph:
    """Simple (Sperner) reduction: drop duplicate edges and edges contained in another edge.

    This is the ``simple_reduction`` of the original HyperRD, re-implemented in
    ``O(sum_e |e| * deg)`` time by only comparing edges that share a node.
    """
    S = remove_duplicate_edges(H)
    order = sorted(S.edges.items(), key=lambda kv: len(kv[1]), reverse=True)
    kept: list[Hashable] = []
    kept_set: set[Hashable] = set()
    for eid, mem in order:
        first = next(iter(mem))
        candidates = (f for f in S.memberships(first) if f in kept_set)
        if any(mem < S.members(f) for f in candidates):
            continue
        kept.append(eid)
        kept_set.add(eid)
    S.remove_edges_from([e for e in S.edge_ids if e not in kept_set])
    return S


def k_core(H: Hypergraph, k: int) -> Hypergraph:
    """Maximal induced sub-hypergraph whose nodes all have degree ``>= k``.

    Nodes are removed *strongly* (with all their edges), so the result is an
    induced sub-hypergraph of ``H``.
    """
    S = H.copy()
    while True:
        low = [n for n in S.nodes if S.degree(n) < k]
        if not low:
            return S
        S.remove_nodes_from(low, strong=True)


# ---------------------------------------------------------------------- #
# Graph expansions (Dai & Gao, *Hypergraph Computation*, ch. 2)
# ---------------------------------------------------------------------- #
def clique(H: Hypergraph, weighted: bool = False) -> nx.Graph:
    """Graph on the same nodes with an edge between every pair sharing a hyperedge.

    With ``weighted=True`` the ``weight`` attribute counts (weighted) shared edges.
    """
    G = nx.Graph()
    G.add_nodes_from(H.nodes)
    for eid, mem in H.edges.items():
        w = H.edge_weight(eid)
        for u, v in itertools.combinations(mem, 2):
            if weighted:
                G.add_edge(u, v, weight=G.get_edge_data(u, v, {"weight": 0.0})["weight"] + w)
            else:
                G.add_edge(u, v)
    return G


def star(H: Hypergraph) -> nx.Graph:
    """Bipartite node-edge graph. Edge vertices are labelled ``("edge", id)``."""
    G = nx.Graph()
    G.add_nodes_from(H.nodes, bipartite=0)
    for eid, mem in H.edges.items():
        en = ("edge", eid)
        G.add_node(en, bipartite=1, weight=H.edge_weight(eid))
        G.add_edges_from((en, v) for v in mem)
    return G


def line_graph(H: Hypergraph, s: int = 1) -> nx.Graph:
    """s-line graph as a NetworkX graph; ``weight`` = size of the intersection."""
    L = s_line_graph(H, s, weighted=True)
    ids = H.edge_ids
    G = nx.Graph()
    G.add_nodes_from(ids)
    Lc = sp.coo_array(sp.triu(L, k=1))
    G.add_weighted_edges_from((ids[i], ids[j], float(w)) for i, j, w in zip(Lc.row, Lc.col, Lc.data))
    return G


def line_expansion(H: Hypergraph) -> nx.Graph:
    """Line expansion of Yang et al. (2022, *ACM TKDD*).

    Every incidence ``(v, e)`` becomes a vertex; two incidences are adjacent
    when they share the node or the edge. Unlike the clique and star
    expansions it treats nodes and edges symmetrically and is bijective.
    """
    G = nx.Graph()
    for eid, mem in H.edges.items():
        verts = [(v, eid) for v in mem]
        G.add_nodes_from(verts)
        G.add_edges_from(itertools.combinations(verts, 2))
    for v in H.nodes:
        verts = [(v, e) for e in H.memberships(v)]
        G.add_edges_from(itertools.combinations(verts, 2))
    return G


# Long names of HyperRD 0.2.0 (also exported at package level), kept as aliases.
connected_components = components
number_connected_components = n_components
largest_connected_component = largest_component
s_connected_components = s_components
reduced_hypergraph = reduced
clique_expansion = clique
star_expansion = star
