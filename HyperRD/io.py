"""Reading and writing hypergraphs.

Supports the community **Hypergraph Interchange Format (HIF)** JSON schema
(shared by HyperNetX, XGI and Hypergraphx), plain edge lists, and a lossless
HyperRD JSON dictionary.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from os import PathLike
from typing import Any

from .core import DiHypergraph, Hypergraph

__all__ = [
    "to_hif",
    "from_hif",
    "write_hif",
    "read_hif",
    "write_edgelist",
    "read_edgelist",
    "to_dict",
    "from_dict",
]


def to_hif(H: Hypergraph | DiHypergraph) -> dict[str, Any]:
    """Serialize to an HIF-compliant dictionary."""
    if isinstance(H, DiHypergraph):
        incid = []
        for e, (tail, head) in H.edges.items():
            incid += [{"edge": e, "node": v, "direction": "tail"} for v in tail]
            incid += [{"edge": e, "node": v, "direction": "head"} for v in head]
        return {
            "network-type": "directed",
            "metadata": dict(H.graph),
            "nodes": [{"node": v, "attrs": dict(H._nodes[v])} for v in H.nodes],
            "edges": [{"edge": e, "weight": H._arc_attrs[e]["weight"],
                       "attrs": {k: a for k, a in H._arc_attrs[e].items() if k != "weight"}} for e in H.edges],
            "incidences": incid,
        }
    edges = []
    for e in H.edge_ids:
        attrs = dict(H.edge_attrs(e))
        w = attrs.pop("weight", 1.0)
        edges.append({"edge": e, "weight": w, "attrs": attrs})
    return {
        "network-type": "undirected",
        "metadata": dict(H.graph),
        "nodes": [{"node": v, "attrs": dict(H.node_attrs(v))} for v in H.nodes],
        "edges": edges,
        "incidences": [{"edge": e, "node": v} for e, mem in H.edges.items() for v in mem],
    }


def from_hif(data: dict[str, Any]) -> Hypergraph | DiHypergraph:
    """Build a hypergraph from an HIF dictionary (``network-type`` undirected or directed)."""
    ntype = data.get("network-type", "undirected")
    incid = data["incidences"]
    edge_info = {d["edge"]: d for d in data.get("edges", [])}
    if ntype == "directed":
        D = DiHypergraph()
        D.graph.update(data.get("metadata", {}))
        tails: dict[Any, list] = {}
        heads: dict[Any, list] = {}
        for inc in incid:
            side = heads if inc.get("direction") == "head" else tails
            side.setdefault(inc["edge"], []).append(inc["node"])
        for e in dict.fromkeys(list(tails) + list(heads)):
            info = edge_info.get(e, {})
            D.add_edge(tails.get(e, []), heads.get(e, []), id=e, weight=info.get("weight", 1.0),
                       **info.get("attrs", {}))
        for nd in data.get("nodes", []):
            D.add_node(nd["node"], **nd.get("attrs", {}))
        return D
    H = Hypergraph()
    H.graph.update(data.get("metadata", {}))
    for nd in data.get("nodes", []):
        H.add_node(nd["node"], **nd.get("attrs", {}))
    members: dict[Any, list] = {}
    for inc in incid:
        members.setdefault(inc["edge"], []).append(inc["node"])
    order = list(edge_info) + [e for e in members if e not in edge_info]
    for e in order:
        if e not in members:
            continue  # HIF allows empty edges; HyperRD does not store them
        info = edge_info.get(e, {})
        H.add_edge(members[e], id=e, weight=info.get("weight", 1.0), **info.get("attrs", {}))
    return H


def write_hif(H: Hypergraph | DiHypergraph, path: str | PathLike, indent: int | None = 2) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(to_hif(H), fh, indent=indent, default=str)


def read_hif(path: str | PathLike) -> Hypergraph | DiHypergraph:
    with open(path, encoding="utf-8") as fh:
        return from_hif(json.load(fh))


def write_edgelist(H: Hypergraph, path: str | PathLike, delimiter: str = " ") -> None:
    """One hyperedge per line, members separated by ``delimiter``."""
    with open(path, "w", encoding="utf-8") as fh:
        for mem in H.edges.values():
            fh.write(delimiter.join(map(str, mem)) + "\n")


def read_edgelist(
    path: str | PathLike, delimiter: str | None = None, nodetype: Callable[[str], Any] = str, comments: str = "#"
) -> Hypergraph:
    """Read one hyperedge per line (blank lines and ``comments`` are skipped)."""
    H = Hypergraph()
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.split(comments, 1)[0].strip()
            if line:
                H.add_edge([nodetype(tok) for tok in line.split(delimiter)])
    return H


def to_dict(H: Hypergraph) -> dict[str, Any]:
    """Lossless dictionary representation (alias of :func:`to_hif`)."""
    return to_hif(H)


def from_dict(data: dict[str, Any]) -> Hypergraph | DiHypergraph:
    return from_hif(data)
