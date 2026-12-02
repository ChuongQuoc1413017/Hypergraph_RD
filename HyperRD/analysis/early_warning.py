"""Early-warning signals (EWS) of critical transitions.

Implements the generic indicators of critical slowing down (Scheffer et al.,
Nature 2009; Dakos et al., PLoS ONE 2012): rolling-window variance, lag-1
autocorrelation, coefficient of variation, skewness and kurtosis of the
detrended series, Kendall's tau trend statistics, and surrogate-based
significance tests. Typical use is on the prevalence time series of a
hypergraph epidemic as infection pressure is slowly ramped towards the
(possibly discontinuous) higher-order epidemic threshold.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
from scipy import stats
from scipy.ndimage import gaussian_filter1d

from ..utils import RNGLike, check_rng

__all__ = [
    "EWSResult",
    "detrend",
    "rolling",
    "signals",
]

_INDICATORS = ("variance", "ac1", "cv", "skewness", "kurtosis")


@dataclass
class EWSResult:
    time: np.ndarray
    residuals: np.ndarray
    trend: np.ndarray
    indicators: dict[str, np.ndarray]
    kendall_tau: dict[str, float]
    p_values: dict[str, float] = field(default_factory=dict)
    window: int = 0

    def summary(self) -> dict[str, dict[str, float]]:
        return {k: {"tau": self.kendall_tau[k], "p": self.p_values.get(k, float("nan"))}
                for k in self.kendall_tau}


def detrend(x: np.ndarray, method: str = "gaussian", bandwidth: float = 0.1) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(residuals, trend)``.

    method : ``"gaussian"`` kernel smoother with standard deviation
        ``bandwidth * len(x)`` samples (Dakos et al. 2012), ``"linear"``,
        ``"first_difference"`` or ``"none"``.
    """
    x = np.asarray(x, float)
    if method == "gaussian":
        trend = gaussian_filter1d(x, sigma=max(bandwidth * x.size, 1e-9), mode="nearest")
    elif method == "linear":
        t = np.arange(x.size)
        trend = np.polyval(np.polyfit(t, x, 1), t)
    elif method == "first_difference":
        res = np.diff(x, prepend=x[0])
        return res, x - res
    elif method == "none":
        trend = np.zeros_like(x)
    else:
        raise ValueError(f"unknown detrending method {method!r}")
    return x - trend, trend


def _window_len(n: int, window: float | int) -> int:
    w = int(round(window * n)) if isinstance(window, float) and window <= 1 else int(window)
    if not 3 <= w <= n:
        raise ValueError("rolling window must contain between 3 and len(x) samples")
    return w


def rolling(
    residuals: np.ndarray,
    window: float | int = 0.5,
    indicators: Sequence[str] = _INDICATORS,
    raw: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Rolling-window statistics; value ``i`` uses samples ``i-w+1..i`` (NaN before the first full window)."""
    r = np.asarray(residuals, float)
    n = r.size
    w = _window_len(n, window)
    W = np.lib.stride_tricks.sliding_window_view(r, w)
    out: dict[str, np.ndarray] = {}
    pad = np.full(w - 1, np.nan)
    for name in indicators:
        if name == "variance":
            v = W.var(axis=1, ddof=1)
        elif name == "std":
            v = W.std(axis=1, ddof=1)
        elif name == "ac1":
            a, b = W[:, :-1], W[:, 1:]
            a = a - a.mean(axis=1, keepdims=True)
            b = b - b.mean(axis=1, keepdims=True)
            den = np.sqrt((a**2).sum(axis=1) * (b**2).sum(axis=1))
            v = np.divide((a * b).sum(axis=1), den, out=np.full(den.shape, np.nan), where=den > 0)
        elif name == "cv":
            base = raw if raw is not None else r
            Wb = np.lib.stride_tricks.sliding_window_view(np.asarray(base, float), w)
            mu = Wb.mean(axis=1)
            v = np.divide(W.std(axis=1, ddof=1), np.abs(mu), out=np.full(mu.shape, np.nan), where=mu != 0)
        elif name == "skewness":
            v = stats.skew(W, axis=1, bias=False)
        elif name == "kurtosis":
            v = stats.kurtosis(W, axis=1, bias=False)
        else:
            raise ValueError(f"unknown indicator {name!r}")
        out[name] = np.concatenate([pad, v])
    return out


def _tau(time: np.ndarray, values: np.ndarray) -> float:
    ok = np.isfinite(values)
    if ok.sum() < 3:
        return float("nan")
    return float(stats.kendalltau(time[ok], values[ok]).statistic)


def _surrogate(r: np.ndarray, method: str, rng: np.random.Generator) -> np.ndarray:
    if method == "shuffle":
        return rng.permutation(r)
    if method == "phase":
        f = np.fft.rfft(r - r.mean())
        ph = rng.uniform(0, 2 * np.pi, f.size)
        ph[0] = 0.0
        if r.size % 2 == 0:
            ph[-1] = 0.0
        return np.fft.irfft(np.abs(f) * np.exp(1j * ph), n=r.size) + r.mean()
    if method == "ar1":
        a = np.corrcoef(r[:-1], r[1:])[0, 1] if r.size > 2 and r.std() > 0 else 0.0
        a = float(np.clip(np.nan_to_num(a), -0.999, 0.999))
        sd = r.std() * np.sqrt(1 - a**2)
        out = np.empty_like(r)
        out[0] = rng.normal(0, r.std() or 1.0)
        eps = rng.normal(0, sd or 1.0, r.size)
        for i in range(1, r.size):
            out[i] = a * out[i - 1] + eps[i]
        return out + r.mean()
    raise ValueError("surrogate method must be 'shuffle', 'phase' or 'ar1'")


def signals(
    x: Sequence[float],
    time: Sequence[float] | None = None,
    *,
    window: float | int = 0.5,
    detrending: str = "gaussian",
    bandwidth: float = 0.1,
    indicators: Sequence[str] = _INDICATORS,
    n_surrogates: int = 0,
    surrogate: str = "ar1",
    seed: RNGLike = None,
) -> EWSResult:
    """Compute rolling EWS indicators and their Kendall-tau trends.

    With ``n_surrogates > 0`` a one-sided p-value
    ``(1 + #{tau_surrogate >= tau}) / (1 + n_surrogates)`` is computed for each
    indicator against stationary surrogates of the residuals (``"ar1"`` -
    the null of Dakos et al. 2012 - ``"phase"`` or ``"shuffle"``).
    """
    x = np.asarray(x, float)
    t = np.arange(x.size, dtype=float) if time is None else np.asarray(time, float)
    res, trend = detrend(x, detrending, bandwidth)
    ind = rolling(res, window, indicators, raw=x)
    taus = {k: _tau(t, v) for k, v in ind.items()}
    pvals: dict[str, float] = {}
    if n_surrogates > 0:
        rng = check_rng(seed)
        exceed = dict.fromkeys(ind, 0)
        for _ in range(int(n_surrogates)):
            sur = _surrogate(res, surrogate, rng)
            sind = rolling(sur, window, indicators, raw=sur + trend)
            for k, v in sind.items():
                if _tau(t, v) >= taus[k]:
                    exceed[k] += 1
        pvals = {k: (1 + exceed[k]) / (1 + n_surrogates) for k in ind}
    return EWSResult(time=t, residuals=res, trend=trend, indicators=ind, kendall_tau=taus,
                     p_values=pvals, window=_window_len(x.size, window))


# Long names of HyperRD 0.2.0 (also exported at package level), kept as aliases.
early_warning_signals = signals
rolling_indicators = rolling
