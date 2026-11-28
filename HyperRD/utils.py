"""Internal utilities: random-number handling, optional imports, validation."""

from __future__ import annotations

import importlib
from collections.abc import Mapping
from numbers import Integral, Real
from typing import Any

import numpy as np

__all__ = ["check_rng", "optional_import", "per_size_values", "RNGLike"]

RNGLike = int | np.random.Generator | np.random.SeedSequence | None


def check_rng(seed: RNGLike = None) -> np.random.Generator:
    """Return a :class:`numpy.random.Generator` from ``seed``.

    Every stochastic routine in HyperRD accepts ``seed`` so that results are
    exactly reproducible (a requirement for published computational work).

    Parameters
    ----------
    seed : None, int, SeedSequence or Generator
        ``None`` draws fresh OS entropy; an ``int``/``SeedSequence`` seeds a new
        PCG64 generator; an existing ``Generator`` is returned unchanged so that
        callers can share one stream across several calls.
    """
    if isinstance(seed, np.random.Generator):
        return seed
    if seed is None or isinstance(seed, (Integral, np.integer, np.random.SeedSequence)):
        return np.random.default_rng(seed)
    raise TypeError(
        f"seed must be None, an int, a SeedSequence or a numpy Generator, got {type(seed)!r}"
    )


def optional_import(module: str, extra: str | None = None) -> Any:
    """Import an optional dependency, raising an informative error if missing."""
    try:
        return importlib.import_module(module)
    except ImportError as exc:  # pragma: no cover - depends on environment
        hint = f"pip install 'hyperrd[{extra}]'" if extra else f"pip install {module}"
        raise ImportError(
            f"The optional dependency '{module}' is required for this feature. "
            f"Install it with: {hint}"
        ) from exc


def per_size_values(
    value: Real | Mapping[int, Real], sizes: np.ndarray, name: str, default: float = 0.0
) -> np.ndarray:
    """Broadcast a scalar or a ``{edge size: value}`` mapping onto edges.

    Many higher-order models use one parameter per interaction order, e.g. a
    pairwise infection rate ``beta[2]`` and a triadic rate ``beta[3]``. Sizes
    missing from the mapping receive ``default``.
    """
    sizes = np.asarray(sizes)
    if isinstance(value, Mapping):
        out = np.full(sizes.shape, float(default))
        for k, v in value.items():
            out[sizes == int(k)] = float(v)
        return out
    if isinstance(value, (Real, np.floating, np.integer)):
        return np.full(sizes.shape, float(value))
    raise TypeError(f"{name} must be a number or a mapping {{edge_size: value}}")
