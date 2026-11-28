"""Small fixed-step integrators shared by the deterministic/stochastic ODE models."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np


def integrate(
    rhs: Callable[[float, np.ndarray], np.ndarray],
    x0: np.ndarray,
    t_max: float,
    dt: float,
    *,
    noise: float = 0.0,
    rng: np.random.Generator | None = None,
    record_every: int = 1,
    post: Callable[[np.ndarray], np.ndarray] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Classical RK4 for the drift, plus additive Euler–Maruyama noise ``noise * dW``.

    With ``noise=0`` this is plain 4th-order Runge–Kutta. Returns ``(t, X)``
    with ``X`` of shape ``(len(t), n)``.
    """
    n_steps = int(round(t_max / dt))
    x = np.array(x0, dtype=float)
    ts, xs = [0.0], [x.copy()]
    sq = np.sqrt(dt)
    for step in range(1, n_steps + 1):
        t = (step - 1) * dt
        k1 = rhs(t, x)
        k2 = rhs(t + dt / 2, x + dt / 2 * k1)
        k3 = rhs(t + dt / 2, x + dt / 2 * k2)
        k4 = rhs(t + dt, x + dt * k3)
        x = x + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        if noise:
            x = x + noise * sq * rng.standard_normal(x.size)
        if post is not None:
            x = post(x)
        if step % record_every == 0 or step == n_steps:
            ts.append(step * dt)
            xs.append(x.copy())
    return np.asarray(ts), np.asarray(xs)
