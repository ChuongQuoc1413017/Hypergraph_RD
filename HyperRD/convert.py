"""Interoperability with NetworkX, XGI, HyperNetX and Hypergraphx.

Optional libraries are imported lazily, so HyperRD works without them.
"""

from __future__ import annotations

from typing import Any

import networkx as nx

from .algorithms import clique_expansion, star_expansion
from .core import Hypergraph
from .utils import optional_import

__all__ = [
    "to_networkx",
    "from_networkx",
    "to_xgi",
    "from_xgi",
    "to_hypernetx",
    "from_hypernetx",
    "to_hypergraphx",
    "from_hypergraphx",
]


def to_networkx(H: Hypergraph, kind: str = "clique", weighted: bool = False) -> nx.Graph:
    """Project to a NetworkX graph (``kind`` = ``"clique"`` or ``"bipartite"``)."""
    if kind == "clique":
        return clique_expansion(H, weighted=weighted)
    if kind == "bipartite":
        return star_expansion(H)
    raise ValueError("kind must be 'clique' or 'bipartite'")


def from_networkx(G: nx.Graph, kind: str = "edges", max_size: int | None = None) -> Hypergraph:
    """Build a hypergraph from a graph.

    kind : ``"edges"`` (every graph edge is a 2-edge), ``"cliques"`` (maximal
        cliques become hyperedges) or ``"flag"`` (the clique/flag complex:
        every clique up to ``max_size`` nodes becomes a hyperedge).
    """
    H = Hypergraph(nodes=G.nodes)
    if kind == "edges":
        H.add_edges_from([u, v] for u, v in G.edges if u != v)
    elif kind == "cliques":
        for c in nx.find_cliques(G):
            if max_size is None or len(c) <= max_size:
                H.add_edge(c)
    elif kind == "flag":
        for c in nx.enumerate_all_cliques(G):
            if len(c) < 2:
                continue
            if max_size is not None and len(c) > max_size:
                break
            H.add_edge(c)
    else:
        raise ValueError("kind must be 'edges', 'cliques' or 'flag'")
    return H


def to_xgi(H: Hypergraph) -> Any:
    xgi = optional_import("xgi", "interop")
    X = xgi.Hypergraph()
    X.add_nodes_from(H.nodes)
    for e, mem in H.edges.items():
        X.add_edge(list(mem), id=e, weight=H.edge_weight(e))
    return X


def from_xgi(X: Any) -> Hypergraph:
    H = Hypergraph(nodes=list(X.nodes))
    members = X.edges.members(dtype=dict)
    for e, mem in members.items():
        attrs = dict(X.edges[e]) if hasattr(X.edges, "__getitem__") else {}
        w = attrs.pop("weight", 1.0)
        H.add_edge(mem, id=e, weight=w)
    return H


def to_hypernetx(H: Hypergraph) -> Any:
    hnx = optional_import("hypernetx", "interop")
    return hnx.Hypergraph({e: list(mem) for e, mem in H.edges.items()})


def from_hypernetx(X: Any) -> Hypergraph:
    H = Hypergraph()
    H.add_nodes_from(list(X.nodes))
    for e, mem in X.incidence_dict.items():
        if len(mem):
            H.add_edge(mem, id=e)
    return H


def to_hypergraphx(H: Hypergraph) -> Any:
    hgx = optional_import("hypergraphx", "interop")
    weighted = bool((H.edge_weights() != 1).any())
    edges = [tuple(sorted(mem, key=repr)) for mem in H.edges.values()]
    if weighted:
        return hgx.Hypergraph(edge_list=edges, weighted=True, weights=H.edge_weights().tolist())
    return hgx.Hypergraph(edge_list=edges)


def from_hypergraphx(X: Any) -> Hypergraph:
    H = Hypergraph(nodes=list(X.get_nodes()))
    weighted = X.is_weighted()
    for e in X.get_edges():
        H.add_edge(e, weight=X.get_weight(e) if weighted else 1.0)
    return H
