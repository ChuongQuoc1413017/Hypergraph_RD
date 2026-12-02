"""Phase-oscillator synchronization with higher-order interactions.

The hypergraph Kuramoto model of Skardal & Arenas (Commun. Phys. 2020),
written edge-wise so it applies to arbitrary hypergraphs:

.. math::

   \\dot\\theta_i = \\omega_i + \\sum_{e \\ni i} \\frac{\\sigma_{|e|}}{\\langle K_{|e|}\\rangle}
                 \\sin\\Big(\\sum_{j \\in e \\setminus i} \\theta_j - (|e|-1)\\,\\theta_i\\Big)

For ``|e| = 2`` this is the classical Kuramoto term ``sin(theta_j - theta_i)``;
for ``|e| = 3`` it is the triadic term ``sin(theta_j + theta_l - 2 theta_i)``
that produces abrupt (explosive) synchronization and hysteresis.
``<K_k>`` is the mean number of size-``k`` edges per node (set
``normalize=False`` to use raw ``sigma``).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np

from ..core import Hypergraph
from ..utils import RNGLike, check_rng
from ._integrate import integrate

__all__ = [
    "SyncResult",
    "order_parameter",
    "kuramoto",
    "sweep",
]


@dataclass
class SyncResult:
    t: np.ndarray
    theta: np.ndarray
    R: np.ndarray
    params: dict = field(default_factory=dict)

    @property
    def final_theta(self) -> np.ndarray:
        return self.theta[-1]

    def mean_order(self, fraction: float = 0.5) -> float:
        """Time-averaged order parameter over the last ``fraction`` of the run."""
        k = max(1, int(round(fraction * self.R.size)))
        return float(self.R[-k:].mean())


def order_parameter(theta: np.ndarray, harmonic: int = 1) -> np.ndarray:
    """Kuramoto order parameter ``R_m = |<exp(i m theta)>|`` along the last axis."""
    return np.abs(np.exp(1j * harmonic * np.asarray(theta)).mean(axis=-1))


def _groups(H: Hypergraph) -> dict[int, np.ndarray]:
    idx = H.node_index
    groups: dict[int, list[list[int]]] = {}
    for mem in H.edges.values():
        if len(mem) >= 2:
            groups.setdefault(len(mem), []).append([idx[v] for v in mem])
    return {k: np.asarray(v, dtype=np.int64) for k, v in groups.items()}


def _coupling(H: Hypergraph, sigma, normalize: bool, groups) -> dict[int, float]:
    n = H.num_nodes
    out = {}
    for k, E in groups.items():
        s = float(sigma.get(k, 0.0)) if isinstance(sigma, Mapping) else float(sigma)
        meanK = k * E.shape[0] / n
        out[k] = s / meanK if normalize and meanK > 0 else s
    return out


def kuramoto(
    H: Hypergraph,
    omega: float | Sequence[float],
    sigma: float | Mapping[int, float],
    *,
    theta0: Sequence[float] | None = None,
    t_max: float = 100.0,
    dt: float = 0.01,
    noise: float = 0.0,
    normalize: bool = True,
    record_every: int = 10,
    seed: RNGLike = None,
) -> SyncResult:
    """Integrate the hypergraph Kuramoto model (RK4; optional additive noise).

    Parameters
    ----------
    omega : natural frequencies (scalar or one per node, ``H.nodes`` order).
    sigma : coupling, scalar or ``{edge size: sigma_k}`` e.g. ``{2: 1.0, 3: 2.5}``.
    theta0 : initial phases (default uniform on ``[0, 2 pi)``).
    noise : amplitude of additive Gaussian white noise, ``d theta += noise * dW``
        (Euler–Maruyama on top of the RK4 drift step).
    """
    rng = check_rng(seed)
    n = H.num_nodes
    omega = np.broadcast_to(np.asarray(omega, float), (n,)).copy()
    theta = rng.uniform(0, 2 * np.pi, n) if theta0 is None else np.asarray(theta0, float)
    groups = _groups(H)
    coef = _coupling(H, sigma, normalize, groups)
    flat = {k: E.ravel() for k, E in groups.items()}

    def rhs(_t, th):
        d = omega.copy()
        for k, E in groups.items():
            if coef[k] == 0:
                continue
            ph = th[E]
            S = ph.sum(axis=1, keepdims=True)
            d += coef[k] * np.bincount(flat[k], weights=np.sin(S - k * ph).ravel(), minlength=n)
        return d

    t, X = integrate(rhs, theta, t_max, dt, noise=noise, rng=rng, record_every=record_every)
    return SyncResult(t=t, theta=X, R=order_parameter(X), params={"sigma": sigma, "noise": noise, "dt": dt})


def sweep(
    H: Hypergraph,
    omega: float | Sequence[float],
    sigmas: Sequence[float | Mapping[int, float]],
    *,
    theta0: Sequence[float] | None = None,
    t_transient: float = 50.0,
    t_measure: float = 50.0,
    dt: float = 0.01,
    seed: RNGLike = None,
    **kwargs,
) -> np.ndarray:
    """Adiabatic continuation: run each coupling starting from the previous final state.

    Sweeping ``sigmas`` forward and then backward reveals hysteresis loops
    (bistability) characteristic of higher-order interactions. Returns the
    time-averaged order parameter for each coupling value.
    """
    rng = check_rng(seed)
    theta = theta0
    out = []
    for s in sigmas:
        res = kuramoto(H, omega, s, theta0=theta, t_max=t_transient + t_measure, dt=dt,
                                    seed=rng, **kwargs)
        out.append(res.mean_order(t_measure / (t_transient + t_measure)))
        theta = res.final_theta
    return np.asarray(out)


# Long names of HyperRD 0.2.0 (also exported at package level), kept as aliases.
higher_order_kuramoto = kuramoto
kuramoto_sweep = sweep
