"""Information-theoretic analysis of trajectories.

Estimators
----------
* plug-in (histogram) entropy, mutual information and transfer entropy on
  discretized data (equal-width or equiprobable bins);
* the Kraskov–Stögbauer–Grassberger (KSG, PRE 2004) k-nearest-neighbour
  mutual-information estimator for continuous data, which is far less
  biased than binning for short series.

.. note::
   The histogram MI used in the HyperRD 0.1 notebooks combined
   ``density=True`` histograms without bin widths, which is not a valid
   estimator unless bins have unit width. :func:`mi` uses
   probabilities from counts and is consistent.
"""

from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree
from scipy.special import digamma

__all__ = [
    "discretize",
    "entropy",
    "mi",
    "lagged_mi",
    "te",
]


def discretize(x: np.ndarray, bins: int = 10, strategy: str = "uniform") -> np.ndarray:
    """Map samples to integer symbols ``0..bins-1`` (``"uniform"`` width or ``"quantile"``)."""
    x = np.asarray(x, float)
    if strategy == "uniform":
        lo, hi = x.min(), x.max()
        if hi == lo:
            return np.zeros(x.size, dtype=np.int64)
        edges = np.linspace(lo, hi, bins + 1)
    elif strategy == "quantile":
        edges = np.unique(np.quantile(x, np.linspace(0, 1, bins + 1)))
        if edges.size < 2:
            return np.zeros(x.size, dtype=np.int64)
    else:
        raise ValueError("strategy must be 'uniform' or 'quantile'")
    return np.clip(np.searchsorted(edges, x, side="right") - 1, 0, edges.size - 2)


def _joint_symbols(*cols: np.ndarray) -> np.ndarray:
    stacked = np.stack(cols, axis=1)
    _, inv = np.unique(stacked, axis=0, return_inverse=True)
    return inv.ravel()


def _H(symbols: np.ndarray) -> float:
    _, c = np.unique(symbols, return_counts=True)
    p = c / c.sum()
    return float(-(p * np.log(p)).sum())


def entropy(x: np.ndarray, bins: int = 10, base: float = 2.0, strategy: str = "uniform") -> float:
    """Plug-in Shannon entropy of a discretized series."""
    return _H(discretize(x, bins, strategy)) / np.log(base)


def _ksg(x: np.ndarray, y: np.ndarray, k: int) -> float:
    x = np.asarray(x, float).reshape(len(x), -1)
    y = np.asarray(y, float).reshape(len(y), -1)
    n = x.shape[0]
    xy = np.hstack([x, y])
    tree = cKDTree(xy)
    eps = tree.query(xy, k=k + 1, p=np.inf)[0][:, -1]
    tx, ty = cKDTree(x), cKDTree(y)
    r = np.nextafter(eps, 0)  # strict inequality ||.|| < eps
    nx = tx.query_ball_point(x, r, p=np.inf, return_length=True) - 1
    ny = ty.query_ball_point(y, r, p=np.inf, return_length=True) - 1
    return float(digamma(k) + digamma(n) - np.mean(digamma(nx + 1) + digamma(ny + 1)))


def mi(
    x: np.ndarray,
    y: np.ndarray,
    method: str = "ksg",
    *,
    bins: int = 10,
    k: int = 3,
    base: float = 2.0,
    strategy: str = "uniform",
    jitter: float = 1e-10,
    seed: int | None = 0,
) -> float:
    """Mutual information ``I(X; Y)`` in units of ``log(base)``.

    method : ``"ksg"`` (Kraskov et al. 2004, algorithm 1) or ``"histogram"``.
    jitter : tiny noise added for KSG to break ties in discrete-valued data
        (e.g. integer epidemic counts); set to 0 to disable.
    """
    x, y = np.asarray(x, float), np.asarray(y, float)
    if x.shape[0] != y.shape[0]:
        raise ValueError("x and y must have the same length")
    if method == "histogram":
        sx, sy = discretize(x, bins, strategy), discretize(y, bins, strategy)
        mi = _H(sx) + _H(sy) - _H(_joint_symbols(sx, sy))
    elif method == "ksg":
        if jitter:
            rng = np.random.default_rng(seed)
            scale = lambda a: jitter * (np.std(a) or 1.0)  # noqa: E731
            x = x + scale(x) * rng.standard_normal(x.shape)
            y = y + scale(y) * rng.standard_normal(y.shape)
        mi = _ksg(x, y, k)
    else:
        raise ValueError("method must be 'ksg' or 'histogram'")
    return max(mi, 0.0) / np.log(base) if method == "histogram" else mi / np.log(base)


def lagged_mi(
    x: np.ndarray, y: np.ndarray, max_lag: int = 10, **kwargs
) -> np.ndarray:
    """``I(X_t; Y_{t+lag})`` for ``lag = 0..max_lag``."""
    x, y = np.asarray(x), np.asarray(y)
    return np.array([mi(x[: x.size - L], y[L:], **kwargs) for L in range(max_lag + 1)])


def te(
    source: np.ndarray,
    target: np.ndarray,
    lag: int = 1,
    *,
    bins: int = 4,
    base: float = 2.0,
    strategy: str = "quantile",
) -> float:
    """Transfer entropy ``T_{X->Y} = I(Y_{t+lag}; X_t | Y_t)`` (Schreiber, PRL 2000), plug-in estimator.

    ``T = H(Y+, Y) + H(Y, X) - H(Y) - H(Y+, Y, X)`` on discretized series.
    Quantile bins and small ``bins`` reduce the strong positive bias of the
    plug-in estimator; compare against shuffled surrogates for significance.
    """
    sx = discretize(source, bins, strategy)
    sy = discretize(target, bins, strategy)
    yf, yp, xp = sy[lag:], sy[:-lag], sx[:-lag]
    te = (
        _H(_joint_symbols(yf, yp))
        + _H(_joint_symbols(yp, xp))
        - _H(yp)
        - _H(_joint_symbols(yf, yp, xp))
    )
    return max(te, 0.0) / np.log(base)


# Long names of HyperRD 0.2.0 (also exported at package level), kept as aliases.
mutual_information = mi
lagged_mutual_information = lagged_mi
transfer_entropy = te
