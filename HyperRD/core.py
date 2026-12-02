"""Core data structures: undirected, directed and multilayer hypergraphs.

The :class:`Hypergraph` stores a (possibly weighted, possibly multi-) hypergraph
as two mutually consistent dictionaries (edge -> members, node -> memberships)
and lazily builds sparse incidence matrices that are cached until the next
mutation. All matrix-based algorithms in HyperRD operate on these
``scipy.sparse`` matrices, which makes them scale to hypergraphs with
hundreds of thousands of incidences.

Node and edge order is *insertion order*; ``H.node_index`` and
``H.edge_index`` give the row/column of each node/edge in every matrix
returned by the library.
"""

from __future__ import annotations

from collections.abc import Hashable, Iterable, Iterator, Mapping, Sequence
from types import MappingProxyType
from typing import Any

import numpy as np
import scipy.sparse as sp

__all__ = ["Hypergraph", "DiHypergraph", "MultilayerHypergraph"]

Node = Hashable
EdgeID = Hashable


def _as_members(members: Iterable[Node]) -> frozenset:
    if isinstance(members, (str, bytes)):
        raise TypeError(
            "A hyperedge must be an iterable of nodes; got a string. "
            "Use ['abc'] for a singleton edge containing node 'abc'."
        )
    return frozenset(members)


def _ordered_members(members: Iterable[Node]) -> tuple[frozenset, list]:
    """Member set plus the members in the order given (first occurrence), so that new nodes are
    registered in a reproducible order: iterating a frozenset of strings depends on the per-process
    hash seed."""
    if isinstance(members, (str, bytes)):
        _as_members(members)  # raises
    seq = list(dict.fromkeys(members))
    return frozenset(seq), seq


class Hypergraph:
    """Undirected, edge-weighted hypergraph with optional multi-edges.

    Parameters
    ----------
    edges : iterable of iterables, or mapping {edge_id: members}, optional
        Initial hyperedges.
    nodes : iterable, optional
        Nodes to add (useful for isolated nodes).
    weights : sequence of float, optional
        Edge weights aligned with ``edges`` (default weight is 1).
    name : str
        Human-readable name stored in ``H.graph["name"]``.

    Examples
    --------
    >>> H = Hypergraph([[1, 2, 3], [2, 4]])
    >>> H.num_nodes, H.num_edges
    (4, 2)
    >>> H.degree(2)
    2
    >>> H.incidence_matrix().toarray()
    array([[1., 0.],
           [1., 1.],
           [1., 0.],
           [0., 1.]])
    """

    def __init__(
        self,
        edges: Iterable[Iterable[Node]] | Mapping[EdgeID, Iterable[Node]] | None = None,
        *,
        nodes: Iterable[Node] | None = None,
        weights: Sequence[float] | None = None,
        name: str = "",
        **graph_attrs: Any,
    ) -> None:
        self._node_attrs: dict[Node, dict[str, Any]] = {}
        self._memberships: dict[Node, set[EdgeID]] = {}
        self._edges: dict[EdgeID, frozenset] = {}
        self._edge_attrs: dict[EdgeID, dict[str, Any]] = {}
        self._next_id = 0
        self._cache: dict[Any, Any] = {}
        self.graph: dict[str, Any] = {"name": name, **graph_attrs}

        if nodes is not None:
            self.add_nodes_from(nodes)
        if edges is not None:
            if isinstance(edges, Mapping):
                items = list(edges.items())
                ws = weights if weights is not None else [1.0] * len(items)
                if len(ws) != len(items):
                    raise ValueError("weights must have the same length as edges")
                for (eid, mem), w in zip(items, ws):
                    self.add_edge(mem, id=eid, weight=w)
            else:
                self.add_edges_from(edges, weights=weights)

    # ------------------------------------------------------------------ #
    # Basic views
    # ------------------------------------------------------------------ #
    @property
    def nodes(self) -> list[Node]:
        """Nodes in insertion order (a copy)."""
        return list(self._node_attrs)

    @property
    def edges(self) -> Mapping[EdgeID, frozenset]:
        """Read-only mapping ``{edge_id: frozenset(members)}``."""
        return MappingProxyType(self._edges)

    @property
    def edge_ids(self) -> list[EdgeID]:
        return list(self._edges)

    @property
    def num_nodes(self) -> int:
        return len(self._node_attrs)

    @property
    def num_edges(self) -> int:
        return len(self._edges)

    @property
    def num_incidences(self) -> int:
        return sum(len(e) for e in self._edges.values())

    def __len__(self) -> int:
        return self.num_nodes

    def __contains__(self, node: object) -> bool:
        return node in self._node_attrs

    def __iter__(self) -> Iterator[Node]:
        return iter(self._node_attrs)

    def __repr__(self) -> str:
        name = self.graph.get("name") or ""
        label = f" '{name}'" if name else ""
        return (
            f"<{type(self).__name__}{label} with {self.num_nodes} nodes, "
            f"{self.num_edges} edges, max edge size {self.max_edge_size()}>"
        )

    # ------------------------------------------------------------------ #
    # Mutation
    # ------------------------------------------------------------------ #
    def _invalidate(self) -> None:
        self._cache.clear()

    def add_node(self, node: Node, **attrs: Any) -> None:
        """Add ``node`` (or update its attributes if it already exists)."""
        if node not in self._node_attrs:
            self._node_attrs[node] = {}
            self._memberships[node] = set()
            self._invalidate()
        self._node_attrs[node].update(attrs)

    def add_nodes_from(self, nodes: Iterable[Node], **attrs: Any) -> None:
        for n in nodes:
            self.add_node(n, **attrs)

    def _new_id(self) -> int:
        while self._next_id in self._edges:
            self._next_id += 1
        eid = self._next_id
        self._next_id += 1
        return eid

    def add_edge(
        self,
        members: Iterable[Node],
        id: EdgeID | None = None,  # noqa: A002 - mirrors XGI/NetworkX naming
        weight: float = 1.0,
        **attrs: Any,
    ) -> EdgeID:
        """Add a hyperedge and return its id.

        Repeated members collapse (``[1, 1, 2]`` is the edge ``{1, 2}``).
        Multi-edges (two edges with identical members) are allowed and receive
        distinct ids; use :func:`HyperRD.algorithms.remove_duplicate_edges` to
        obtain a simple hypergraph.
        """
        mem, seq = _ordered_members(members)
        if not mem:
            raise ValueError("Empty hyperedges are not allowed")
        if id is None:
            id = self._new_id()
        elif id in self._edges:
            raise KeyError(f"Edge id {id!r} already exists")
        for n in seq:
            if n not in self._node_attrs:
                self._node_attrs[n] = {}
                self._memberships[n] = set()
            self._memberships[n].add(id)
        self._edges[id] = mem
        self._edge_attrs[id] = {"weight": float(weight), **attrs}
        self._invalidate()
        return id

    def add_edges_from(
        self, edges: Iterable[Iterable[Node]], weights: Sequence[float] | None = None
    ) -> list[EdgeID]:
        """Bulk insertion (fast path: one cache invalidation, no per-edge attribute merging)."""
        edges = list(edges)
        if weights is not None and len(weights) != len(edges):
            raise ValueError("weights must have the same length as edges")
        ws = weights if weights is not None else [1.0] * len(edges)
        node_attrs, memb, E, EA = self._node_attrs, self._memberships, self._edges, self._edge_attrs
        ids = []
        for e, w in zip(edges, ws):
            mem, seq = _ordered_members(e)
            if not mem:
                raise ValueError("Empty hyperedges are not allowed")
            eid = self._new_id()
            for n in seq:
                s = memb.get(n)
                if s is None:
                    node_attrs[n] = {}
                    s = memb[n] = set()
                s.add(eid)
            E[eid] = mem
            EA[eid] = {"weight": float(w)}
            ids.append(eid)
        self._invalidate()
        return ids

    def remove_edge(self, id: EdgeID) -> None:  # noqa: A002
        mem = self._edges.pop(id)
        self._edge_attrs.pop(id)
        for n in mem:
            self._memberships[n].discard(id)
        self._invalidate()

    def remove_edges_from(self, ids: Iterable[EdgeID]) -> None:
        for i in list(ids):
            self.remove_edge(i)

    def remove_node(self, node: Node, *, strong: bool = False) -> None:
        """Remove ``node``.

        With ``strong=False`` (default, "weak" deletion) the node is removed
        from every edge containing it and edges that become empty are
        deleted. With ``strong=True`` every edge containing the node is
        deleted entirely.
        """
        for eid in list(self._memberships[node]):
            if strong:
                self.remove_edge(eid)
                continue
            new = self._edges[eid] - {node}
            if new:
                self._edges[eid] = new
            else:
                self._edges.pop(eid)
                self._edge_attrs.pop(eid)
        del self._memberships[node]
        del self._node_attrs[node]
        self._invalidate()

    def remove_nodes_from(self, nodes: Iterable[Node], *, strong: bool = False) -> None:
        for n in list(nodes):
            self.remove_node(n, strong=strong)

    def set_edge_weight(self, id: EdgeID, weight: float) -> None:  # noqa: A002
        self._edge_attrs[id]["weight"] = float(weight)
        self._invalidate()

    # ------------------------------------------------------------------ #
    # Queries
    # ------------------------------------------------------------------ #
    def members(self, id: EdgeID) -> frozenset:  # noqa: A002
        return self._edges[id]

    def memberships(self, node: Node) -> frozenset:
        """Ids of the edges that contain ``node``."""
        return frozenset(self._memberships[node])

    def node_attrs(self, node: Node) -> dict[str, Any]:
        return self._node_attrs[node]

    def edge_attrs(self, id: EdgeID) -> dict[str, Any]:  # noqa: A002
        return self._edge_attrs[id]

    def edge_weight(self, id: EdgeID) -> float:  # noqa: A002
        return self._edge_attrs[id]["weight"]

    def neighbors(self, node: Node) -> set[Node]:
        """Nodes sharing at least one edge with ``node`` (excluding itself)."""
        out: set[Node] = set()
        for eid in self._memberships[node]:
            out |= self._edges[eid]
        out.discard(node)
        return out

    def degree(self, node: Node | None = None, *, weighted: bool = False, size: int | None = None):
        """Hyperdegree of ``node`` (number, or total weight, of incident edges).

        If ``node`` is ``None`` a ``{node: degree}`` dict is returned. ``size``
        restricts the count to edges of that size (the order-``size-1``
        generalized degree of Lucas et al. 2020).
        """

        def _deg(n: Node) -> float:
            ids = self._memberships[n]
            if size is not None:
                ids = [e for e in ids if len(self._edges[e]) == size]
            if weighted:
                return float(sum(self._edge_attrs[e]["weight"] for e in ids))
            return len(ids)

        if node is None:
            return {n: _deg(n) for n in self._node_attrs}
        return _deg(node)

    def degree_array(self, *, weighted: bool = False) -> np.ndarray:
        """Degrees aligned with ``H.nodes`` (vectorized)."""
        B = self.incidence_matrix(weighted=weighted)
        return np.asarray(B.sum(axis=1)).ravel()

    def edge_size(self, id: EdgeID) -> int:  # noqa: A002
        return len(self._edges[id])

    def edge_sizes(self) -> np.ndarray:
        """Edge cardinalities aligned with ``H.edge_ids``."""
        return np.fromiter((len(e) for e in self._edges.values()), dtype=np.int64, count=self.num_edges)

    def edge_weights(self) -> np.ndarray:
        return np.fromiter(
            (a["weight"] for a in self._edge_attrs.values()), dtype=float, count=self.num_edges
        )

    def max_edge_size(self) -> int:
        return max((len(e) for e in self._edges.values()), default=0)

    def is_uniform(self) -> int | bool:
        """Return ``k`` if every edge has size ``k``, else ``False``."""
        sizes = {len(e) for e in self._edges.values()}
        return sizes.pop() if len(sizes) == 1 else False

    def isolated_nodes(self) -> list[Node]:
        return [n for n, m in self._memberships.items() if not m]

    def find_edges(self, members: Iterable[Node]) -> list[EdgeID]:
        """Ids of all edges whose member set equals ``members``."""
        mem = _as_members(members)
        if not mem:
            return []
        first = next(iter(mem))
        if first not in self._memberships:
            return []
        return [e for e in self._memberships[first] if self._edges[e] == mem]

    def has_edge(self, members: Iterable[Node]) -> bool:
        return bool(self.find_edges(members))

    # ------------------------------------------------------------------ #
    # Matrix representations (cached)
    # ------------------------------------------------------------------ #
    @property
    def node_index(self) -> dict[Node, int]:
        if "node_index" not in self._cache:
            self._cache["node_index"] = {n: i for i, n in enumerate(self._node_attrs)}
        return self._cache["node_index"]

    @property
    def edge_index(self) -> dict[EdgeID, int]:
        if "edge_index" not in self._cache:
            self._cache["edge_index"] = {e: j for j, e in enumerate(self._edges)}
        return self._cache["edge_index"]

    def _incidence_coo(self) -> tuple[np.ndarray, np.ndarray]:
        if "coo" not in self._cache:
            nidx = self.node_index
            rows = np.fromiter((nidx[n] for mem in self._edges.values() for n in mem), dtype=np.int64)
            cols = np.repeat(np.arange(self.num_edges, dtype=np.int64), self.edge_sizes())
            self._cache["coo"] = (rows, cols)
        return self._cache["coo"]

    def incidence_matrix(self, *, weighted: bool = False) -> sp.csr_array:
        """Sparse ``n x m`` incidence matrix ``B`` with ``B[i, j] = 1`` if node ``i`` is in edge ``j``.

        With ``weighted=True`` entry ``(i, j)`` holds the weight of edge ``j``.
        """
        key = ("B", weighted)
        if key not in self._cache:
            rows, cols = self._incidence_coo()
            data = self.edge_weights()[cols] if weighted else np.ones(rows.size)
            B = sp.csr_array((data, (rows, cols)), shape=(self.num_nodes, self.num_edges))
            self._cache[key] = B
        return self._cache[key].copy()

    # ------------------------------------------------------------------ #
    # Derived hypergraphs
    # ------------------------------------------------------------------ #
    def copy(self) -> Hypergraph:
        H = type(self).__new__(type(self))
        H._node_attrs = {n: dict(a) for n, a in self._node_attrs.items()}
        H._memberships = {n: set(m) for n, m in self._memberships.items()}
        H._edges = dict(self._edges)
        H._edge_attrs = {e: dict(a) for e, a in self._edge_attrs.items()}
        H._next_id = self._next_id
        H._cache = {}
        H.graph = dict(self.graph)
        return H

    def dual(self) -> Hypergraph:
        """Dual hypergraph: nodes become edges and vice versa.

        Edge ids of the dual are the original nodes; nodes of the dual are the
        original edge ids. Isolated nodes are dropped (they would be empty edges).
        """
        D = Hypergraph(name=f"dual({self.graph.get('name', '')})")
        D.add_nodes_from(self._edges)
        for n, mem in self._memberships.items():
            if mem:
                D.add_edge(mem, id=n, **self._node_attrs[n])
        return D

    def subhypergraph(self, nodes: Iterable[Node]) -> Hypergraph:
        """Induced sub-hypergraph: the given nodes and edges fully inside them."""
        keep = set(nodes)
        S = Hypergraph(name=self.graph.get("name", ""))
        for n in self._node_attrs:
            if n in keep:
                S.add_node(n, **self._node_attrs[n])
        for eid, mem in self._edges.items():
            if mem <= keep:
                S.add_edge(mem, id=eid, **self._edge_attrs[eid])
        return S

    def edge_subhypergraph(self, ids: Iterable[EdgeID]) -> Hypergraph:
        """Sub-hypergraph spanned by the given edges (and their members)."""
        S = Hypergraph(name=self.graph.get("name", ""))
        for eid in ids:
            S.add_edge(self._edges[eid], id=eid, **self._edge_attrs[eid])
        for n in S.nodes:
            S._node_attrs[n].update(self._node_attrs[n])
        return S

    def edge_list(self, sort: bool = False) -> list[list[Node]]:
        out = [list(m) for m in self._edges.values()]
        if sort:
            out = [sorted(m, key=repr) for m in out]
        return out

    @classmethod
    def from_incidence_matrix(
        cls, B: Any, nodes: Sequence[Node] | None = None, edge_ids: Sequence[EdgeID] | None = None
    ) -> Hypergraph:
        """Build a hypergraph from a dense or sparse ``n x m`` incidence matrix.

        Non-zero entries denote membership; if all non-zeros in a column share
        one value it is used as that edge's weight.
        """
        B = sp.csc_array(B)
        n, m = B.shape
        nodes = list(range(n)) if nodes is None else list(nodes)
        edge_ids = list(range(m)) if edge_ids is None else list(edge_ids)
        H = cls(nodes=nodes)
        for j in range(m):
            start, end = B.indptr[j], B.indptr[j + 1]
            rows, vals = B.indices[start:end], B.data[start:end]
            mask = vals != 0
            if not mask.any():
                continue
            vals = vals[mask]
            w = float(vals[0]) if np.allclose(vals, vals[0]) else 1.0
            H.add_edge((nodes[i] for i in rows[mask]), id=edge_ids[j], weight=w)
        return H


class DiHypergraph:
    """Directed hypergraph: each hyperarc maps a *tail* set onto a *head* set.

    Directed hypergraphs model non-reciprocal group interactions such as
    chemical reactions (reactants -> products) or broadcast communication.
    """

    def __init__(self, arcs: Iterable[tuple[Iterable[Node], Iterable[Node]]] | None = None, name: str = ""):
        self._nodes: dict[Node, dict[str, Any]] = {}
        self._tails: dict[EdgeID, frozenset] = {}
        self._heads: dict[EdgeID, frozenset] = {}
        self._arc_attrs: dict[EdgeID, dict[str, Any]] = {}
        self._next_id = 0
        self.graph: dict[str, Any] = {"name": name}
        for tail, head in arcs or []:
            self.add_edge(tail, head)

    @property
    def nodes(self) -> list[Node]:
        return list(self._nodes)

    @property
    def edges(self) -> dict[EdgeID, tuple[frozenset, frozenset]]:
        return {e: (self._tails[e], self._heads[e]) for e in self._tails}

    @property
    def num_nodes(self) -> int:
        return len(self._nodes)

    @property
    def num_edges(self) -> int:
        return len(self._tails)

    def __repr__(self) -> str:
        return f"<DiHypergraph with {self.num_nodes} nodes and {self.num_edges} hyperarcs>"

    def add_node(self, node: Node, **attrs: Any) -> None:
        self._nodes.setdefault(node, {}).update(attrs)

    def add_edge(
        self, tail: Iterable[Node], head: Iterable[Node], id: EdgeID | None = None, weight: float = 1.0, **attrs: Any  # noqa: A002
    ) -> EdgeID:
        t, h = _as_members(tail), _as_members(head)
        if not t or not h:
            raise ValueError("Both tail and head of a hyperarc must be non-empty")
        if id is None:
            while self._next_id in self._tails:
                self._next_id += 1
            id = self._next_id
            self._next_id += 1
        elif id in self._tails:
            raise KeyError(f"Edge id {id!r} already exists")
        for n in t | h:
            self._nodes.setdefault(n, {})
        self._tails[id], self._heads[id] = t, h
        self._arc_attrs[id] = {"weight": float(weight), **attrs}
        return id

    def remove_edge(self, id: EdgeID) -> None:  # noqa: A002
        for d in (self._tails, self._heads, self._arc_attrs):
            d.pop(id)

    def tail(self, id: EdgeID) -> frozenset:  # noqa: A002
        return self._tails[id]

    def head(self, id: EdgeID) -> frozenset:  # noqa: A002
        return self._heads[id]

    def edge_weights(self) -> np.ndarray:
        return np.array([a["weight"] for a in self._arc_attrs.values()], dtype=float)

    def _matrix(self, side: dict[EdgeID, frozenset]) -> sp.csr_array:
        idx = {n: i for i, n in enumerate(self._nodes)}
        rows, cols = [], []
        for j, mem in enumerate(side.values()):
            rows.extend(idx[n] for n in mem)
            cols.extend([j] * len(mem))
        return sp.csr_array(
            (np.ones(len(rows)), (rows, cols)), shape=(self.num_nodes, self.num_edges)
        )

    def tail_incidence_matrix(self) -> sp.csr_array:
        return self._matrix(self._tails)

    def head_incidence_matrix(self) -> sp.csr_array:
        return self._matrix(self._heads)

    def out_degree(self) -> dict[Node, int]:
        d = dict.fromkeys(self._nodes, 0)
        for t in self._tails.values():
            for n in t:
                d[n] += 1
        return d

    def in_degree(self) -> dict[Node, int]:
        d = dict.fromkeys(self._nodes, 0)
        for h in self._heads.values():
            for n in h:
                d[n] += 1
        return d

    def to_undirected(self) -> Hypergraph:
        H = Hypergraph(nodes=self._nodes, name=self.graph.get("name", ""))
        for e in self._tails:
            H.add_edge(self._tails[e] | self._heads[e], id=e, **self._arc_attrs[e])
        return H

    def transition_matrix(self) -> sp.csr_array:
        """Random walk on hyperarcs (Ducournau & Bretto, 2014).

        From node ``i`` choose an out-arc ``e`` (``i`` in tail) with probability
        proportional to ``w_e``, then move to a node chosen uniformly from the
        head of ``e``. Nodes without out-arcs receive a self-loop.
        """
        T = self.tail_incidence_matrix()
        Hd = self.head_incidence_matrix()
        w = self.edge_weights()
        head_sizes = np.asarray(Hd.sum(axis=0)).ravel()
        M = T @ sp.diags_array(w / head_sizes) @ Hd.T
        return _row_normalize_with_self_loops(sp.csr_array(M))


class MultilayerHypergraph:
    """Multiplex hypergraph: several hypergraph layers over a shared node set.

    Each layer is a :class:`Hypergraph`; every node is replicated in every
    layer and replicas are coupled with strength ``omega`` (node-aligned
    multiplex coupling, as in De Domenico et al. 2013 and the multiorder
    framework of Lucas et al. 2020).
    """

    def __init__(self, layers: Mapping[Hashable, Hypergraph] | None = None):
        self._layers: dict[Hashable, Hypergraph] = {}
        for name, H in (layers or {}).items():
            self.add_layer(name, H)

    def add_layer(self, name: Hashable, H: Hypergraph) -> None:
        if name in self._layers:
            raise KeyError(f"Layer {name!r} already exists")
        self._layers[name] = H

    @property
    def layers(self) -> dict[Hashable, Hypergraph]:
        return dict(self._layers)

    @property
    def num_layers(self) -> int:
        return len(self._layers)

    @property
    def nodes(self) -> list[Node]:
        seen: dict[Node, None] = {}
        for H in self._layers.values():
            for n in H.nodes:
                seen.setdefault(n, None)
        return list(seen)

    def __repr__(self) -> str:
        return f"<MultilayerHypergraph with {self.num_layers} layers over {len(self.nodes)} nodes>"

    def aggregate(self) -> Hypergraph:
        """Union of all layers; each edge records its layer in ``attrs['layer']``."""
        A = Hypergraph(nodes=self.nodes)
        for name, H in self._layers.items():
            for eid, mem in H.edges.items():
                A.add_edge(mem, weight=H.edge_weight(eid), layer=name)
        return A

    def supra_laplacian(self, omega: float = 1.0, kind: str = "combinatorial") -> sp.csr_array:
        """Supra-Laplacian ``L = blockdiag(L_1..L_M) + omega * (L_K ⊗ I_N)``.

        ``L_K`` is the Laplacian of the complete graph on layers, so every
        node is coupled to all its replicas. The spectrum of this operator
        governs diffusion and synchronization across layers.
        """
        from .linalg import laplacian

        nodes = self.nodes
        N, M = len(nodes), self.num_layers
        blocks = []
        for H in self._layers.values():
            Hn = H.copy()
            Hn.add_nodes_from(nodes)
            perm = [Hn.node_index[n] for n in nodes]
            L = laplacian(Hn, kind=kind)
            blocks.append(L[perm][:, perm])
        LK = M * sp.eye_array(M) - np.ones((M, M))
        return sp.csr_array(sp.block_diag(blocks) + omega * sp.kron(LK, sp.eye_array(N)))


def _row_normalize_with_self_loops(M: sp.csr_array) -> sp.csr_array:
    """Row-normalize a non-negative matrix; empty rows become self-loops."""
    M = sp.csr_array(M, dtype=float)
    rs = np.asarray(M.sum(axis=1)).ravel()
    empty = rs == 0
    inv = np.zeros_like(rs)
    inv[~empty] = 1.0 / rs[~empty]
    P = sp.diags_array(inv) @ M
    if empty.any():
        P = P + sp.diags_array(empty.astype(float))
    return sp.csr_array(P)
