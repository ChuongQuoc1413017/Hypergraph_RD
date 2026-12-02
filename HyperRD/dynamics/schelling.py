"""Generalized Schelling segregation model on hypergraphs (Nguyen & Le, arXiv:2401.03917).

Each node carries a label in ``{0, ..., L-1}`` or is vacant (``-1``). The
neighbourhood coefficient of a labelled node ``v`` is

.. math::  G(v) = \\frac{1}{K_v} \\sum_{e \\ni v, |e| > 1} \\frac{|N_e(v)|}{|e| - 1},

where ``N_e(v)`` are the other members of ``e`` sharing ``v``'s label and
``K_v`` the number of edges (``|e| > 1``) containing ``v``. At each step a
random labelled node with ``G(v) < tau`` relocates to a random vacant node.
For ``|e| = 2`` the model reduces to Schelling's original network model.

With ``rule="fraction"`` (the default, as above) and edges of equal size, ``G(v)`` equals the
fraction of same-label co-members in the projected multigraph, so the hypergraph enters only
through that projection. ``rule="majority"`` is a group-level alternative: an edge counts as
favourable when at least half of ``v``'s co-members share its label, and ``G(v)`` is the fraction
of favourable edges. For ``|e| = 2`` both rules coincide.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

from ..core import Hypergraph
from ..utils import RNGLike, check_rng

__all__ = ["Model", "SchellingModel", "SchellingResult"]

VACANT = -1


@dataclass
class SchellingResult:
    labels: np.ndarray
    satisfaction: list[float] = field(default_factory=list)
    unhappy_fraction: list[float] = field(default_factory=list)
    segregation: list[float] = field(default_factory=list)
    moves: int = 0
    converged: bool = False


class SchellingModel:
    """Agent-based Schelling model on a hypergraph.

    Parameters
    ----------
    H : Hypergraph
    group_sizes : number of agents of each label; the remaining nodes are vacant.
    tolerance : tau in ``[0, 1]``; agents with ``G(v) < tau`` want to move.
    rule : ``"fraction"`` (mean same-label share per edge) or ``"majority"`` (share of edges in
        which at least half of the co-members share the agent's label).
    require_connected_destination : only move into vacant nodes that belong
        to at least one edge of size > 1 (as in the original implementation).
    """

    def __init__(
        self,
        H: Hypergraph,
        group_sizes: Sequence[int],
        tolerance: float,
        *,
        seed: RNGLike = None,
        require_connected_destination: bool = True,
        rule: str = "fraction",
    ) -> None:
        if not 0 <= tolerance <= 1:
            raise ValueError("tolerance must lie in [0, 1]")
        if rule not in ("fraction", "majority"):
            raise ValueError("rule must be 'fraction' or 'majority'")
        self.rule = rule
        n = H.num_nodes
        if sum(group_sizes) >= n:
            raise ValueError("at least one node must be vacant")
        self.H = H
        self.tolerance = float(tolerance)
        self.rng = check_rng(seed)
        labels = np.full(n, VACANT, dtype=np.int64)
        start = 0
        for lab, g in enumerate(group_sizes):
            labels[start : start + g] = lab
            start += g
        self.rng.shuffle(labels)
        self.labels = labels
        idx = H.node_index
        self._edges = [np.array([idx[v] for v in m]) for m in H.edges.values() if len(m) > 1]
        self._node_edges: list[list[int]] = [[] for _ in range(n)]
        for j, e in enumerate(self._edges):
            for i in e:
                self._node_edges[i].append(j)
        self._connected = np.array([len(es) > 0 for es in self._node_edges])
        self.require_connected_destination = require_connected_destination

    def coefficient(self, i: int) -> float:
        """``G(v_i)``; ``nan`` for nodes in no edge of size > 1."""
        es = self._node_edges[i]
        if not es:
            return float("nan")
        lab = self.labels[i]
        vals = np.array([((self.labels[self._edges[j]] == lab).sum() - 1) / (self._edges[j].size - 1) for j in es])
        if self.rule == "majority":
            vals = vals >= 0.5
        return float(np.mean(vals))

    def coefficients(self) -> np.ndarray:
        return np.array([self.coefficient(i) if self.labels[i] != VACANT else np.nan
                         for i in range(self.labels.size)])

    def segregation_index(self) -> float:
        """Mean fraction of same-label pairs among labelled pairs inside each edge."""
        vals = []
        for e in self._edges:
            lab = self.labels[e]
            lab = lab[lab != VACANT]
            if lab.size >= 2:
                _, counts = np.unique(lab, return_counts=True)
                vals.append((counts * (counts - 1)).sum() / (lab.size * (lab.size - 1)))
        return float(np.mean(vals)) if vals else float("nan")

    def _record(self, res: SchellingResult) -> bool:
        G = self.coefficients()
        lab = self.labels != VACANT
        valid = lab & ~np.isnan(G)
        res.satisfaction.append(float(np.nanmean(G[valid])) if valid.any() else float("nan"))
        unhappy = valid & (self.tolerance > G)
        res.unhappy_fraction.append(float(unhappy.sum() / max(1, lab.sum())))
        res.segregation.append(self.segregation_index())
        return not unhappy.any()

    def run(self, n_iter: int = 1000, record_every: int = 10) -> SchellingResult:
        res = SchellingResult(labels=self.labels)
        if self._record(res):
            res.converged = True
            return res
        for it in range(1, int(n_iter) + 1):
            citizens = np.flatnonzero(self.labels != VACANT)
            v = int(self.rng.choice(citizens))
            g = self.coefficient(v)
            if not np.isnan(g) and g < self.tolerance:
                vacant = self.labels == VACANT
                if self.require_connected_destination:
                    vacant &= self._connected
                options = np.flatnonzero(vacant)
                if options.size:
                    d = int(self.rng.choice(options))
                    self.labels[d], self.labels[v] = self.labels[v], VACANT
                    res.moves += 1
            if (it % record_every == 0 or it == n_iter) and self._record(res):
                res.converged = True
                break
        res.labels = self.labels.copy()
        return res


Model = SchellingModel  # short name: hrd.schelling.Model
