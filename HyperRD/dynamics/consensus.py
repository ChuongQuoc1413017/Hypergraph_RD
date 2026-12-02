"""Nonlinear consensus dynamics with group interactions.

Generalizes the multibody consensus model of Neuhäuser, Mellor & Lambiotte
(PRE 2020) to arbitrary hypergraphs:

.. math::

   \\dot x_i = \\sum_{e \\ni i} s\\big(\\Delta_{e\\setminus i}\\big)
               \\sum_{j \\in e \\setminus i} (x_j - x_i),

where ``Delta`` is the range (max - min) of the opinions of the *other*
members and ``s`` a scaling function. For 3-uniform hypergraphs this is
exactly the 3CM model (``Delta = |x_j - x_k|``); for pairwise edges ``Delta = 0``
and the dynamics reduce to linear consensus. With ``s(x) = exp(lambda x)``,
``lambda < 0`` models peer pressure (groups in agreement pull harder) and
``lambda > 0`` the opposite; both shift the consensus away from the mean.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

from ..core import Hypergraph
from ._integrate import integrate
from .synchronization import _groups

__all__ = [
    "ConsensusResult",
    "nonlinear",
]


@dataclass
class ConsensusResult:
    t: np.ndarray
    x: np.ndarray

    @property
    def final(self) -> np.ndarray:
        return self.x[-1]

    @property
    def spread(self) -> np.ndarray:
        """Opinion range ``max - min`` over time (0 at consensus)."""
        return self.x.max(axis=1) - self.x.min(axis=1)


def nonlinear(
    H: Hypergraph,
    x0: Sequence[float],
    *,
    lam: float = 0.0,
    scale: Callable[[np.ndarray], np.ndarray] | None = None,
    t_max: float = 20.0,
    dt: float = 0.01,
    record_every: int = 10,
) -> ConsensusResult:
    """Integrate the hypergraph nonlinear consensus model with RK4.

    ``scale`` overrides the default ``s(x) = exp(lam * x)``.
    """
    s = scale if scale is not None else (lambda d: np.exp(lam * d))
    n = H.num_nodes
    groups = _groups(H)

    def rhs(_t, x):
        dx = np.zeros(n)
        for k, E in groups.items():
            X = x[E]  # (m_k, k)
            total = X.sum(axis=1, keepdims=True)
            for p in range(k):
                others = np.delete(X, p, axis=1)
                rng_ = others.max(axis=1) - others.min(axis=1) if k > 2 else np.zeros(X.shape[0])
                pull = (total[:, 0] - X[:, p]) - (k - 1) * X[:, p]
                dx += np.bincount(E[:, p], weights=s(rng_) * pull, minlength=n)
        return dx

    t, X = integrate(rhs, np.asarray(x0, float), t_max, dt, record_every=record_every)
    return ConsensusResult(t=t, x=X)


# Long names of HyperRD 0.2.0 (also exported at package level), kept as aliases.
nonlinear_consensus = nonlinear
