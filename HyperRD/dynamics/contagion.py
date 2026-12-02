"""Higher-order (group) contagion on hypergraphs.

A susceptible node ``i`` feels an infection pressure from every edge
``e ∋ i`` equal to ``beta_{|e|} * f(n_e, |e|)``, where ``n_e`` is the number
of infected members of ``e`` (all of them "others", since ``i`` is
susceptible). Built-in infection kernels ``f``:

``"linear"``      ``f = n_e``  (independent pairwise-like exposures)
``"collective"``  ``f = 1[n_e = |e| - 1]``  - simplicial contagion of
                  Iacopini, Petri, Barrat & Latora (Nat. Commun. 2019)
``"threshold"``   ``f = 1[n_e >= max(1, ceil(theta (|e|-1)))]`` - critical-mass
                  contagion (de Arruda, Petri & Moreno, PRR 2020;
                  St-Onge et al., Chaos 2022)
``"nonlinear"``   ``f = n_e ** nu`` - nonlinear group reinforcement
                  (St-Onge, Thibeault, Allard, Dubé & Hébert-Dufresne, PRL 2021)

or any callable ``f(n_e, sizes) -> array``. ``beta`` may be a scalar or a
``{edge size: rate}`` mapping (e.g. ``{2: beta_1, 3: beta_Delta}``).

Three solvers share these conventions:

* :func:`sis` / :func:`sir` with ``method="gillespie"`` -
  exact continuous-time stochastic simulation (rates);
* the same with ``method="discrete"`` - synchronous discrete-time updates
  where ``beta`` and ``mu`` are per-step *probabilities*:
  ``P(S->I) = 1 - prod_e (1 - beta_e)^{f_e}`` (for ``"linear"`` this is
  ``1 - (1 - beta)^{k_i}``, the model of the original HyperRD paper);
* :func:`mean_field_sis` / :func:`mean_field_sir` - individual-based
  (quenched) mean-field ODEs for validating simulations.
"""

from __future__ import annotations

from collections.abc import Callable, Hashable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from numbers import Integral, Real

import numpy as np
import scipy.sparse as sp
from scipy.integrate import solve_ivp

from ..core import Hypergraph
from ..linalg import adjacency_matrix
from ..utils import RNGLike, check_rng, per_size_values

__all__ = [
    "EpidemicResult",
    "sis",
    "sir",
    "mean_field_sis",
    "mean_field_sir",
    "threshold",
    "ensemble",
]

S_STATE, I_STATE, R_STATE = 0, 1, 2
Kernel = str | Callable[[np.ndarray, np.ndarray], np.ndarray]


@dataclass
class EpidemicResult:
    """Trajectory of a compartmental epidemic.

    ``t`` are event (or step) times; ``S``, ``I``, ``R`` are counts (``R`` is
    zero for SIS). ``states`` (if recorded) is a ``len(t) x n`` int8 array
    with 0 = S, 1 = I, 2 = R in ``H.nodes`` order.
    """

    t: np.ndarray
    S: np.ndarray
    I: np.ndarray  # noqa: E741
    R: np.ndarray
    n: int
    model: str
    method: str
    final_states: np.ndarray
    states: np.ndarray | None = None
    params: dict = field(default_factory=dict)

    @property
    def prevalence(self) -> np.ndarray:
        return self.I / self.n

    @property
    def final_size(self) -> float:
        """Fraction ever infected (SIR) or final prevalence (SIS)."""
        return float((self.R[-1] if self.model == "SIR" else self.I[-1]) / self.n)

    def on_grid(self, times: Sequence[float]) -> EpidemicResult:
        """Resample the piecewise-constant trajectory onto ``times``."""
        times = np.asarray(times, float)
        idx = np.clip(np.searchsorted(self.t, times, side="right") - 1, 0, self.t.size - 1)
        return EpidemicResult(
            t=times,
            S=self.S[idx],
            I=self.I[idx],
            R=self.R[idx],
            n=self.n,
            model=self.model,
            method=self.method,
            final_states=self.final_states,
            states=None if self.states is None else self.states[idx],
            params=self.params,
        )

    def to_dict(self) -> dict:
        return {"t": self.t.tolist(), "S": self.S.tolist(), "I": self.I.tolist(), "R": self.R.tolist()}


def _kernel(kind: Kernel, n_inf: np.ndarray, sizes: np.ndarray, threshold: float, nu: float) -> np.ndarray:
    n_inf = np.asarray(n_inf, float)
    if callable(kind):
        out = np.asarray(kind(n_inf, sizes), float)
    elif kind == "linear":
        out = n_inf
    elif kind == "collective":
        out = (n_inf == sizes - 1).astype(float)
    elif kind == "threshold":
        out = (n_inf >= np.maximum(1.0, np.ceil(threshold * (sizes - 1) - 1e-12))).astype(float)
    elif kind == "nonlinear":
        out = n_inf**nu
    else:
        raise ValueError(f"unknown infection kernel {kind!r}")
    return out * (sizes >= 2)


def _initial_states(H: Hypergraph, initial_infected, rng: np.random.Generator) -> np.ndarray:
    n = H.num_nodes
    state = np.zeros(n, dtype=np.int8)
    if isinstance(initial_infected, Real) and not isinstance(initial_infected, Integral):
        if not 0 < initial_infected <= 1:
            raise ValueError("a float initial_infected is a fraction in (0, 1]")
        k = max(1, int(round(initial_infected * n)))
        state[rng.choice(n, k, replace=False)] = I_STATE
    elif isinstance(initial_infected, Integral):
        state[rng.choice(n, int(initial_infected), replace=False)] = I_STATE
    else:
        idx = H.node_index
        state[[idx[v] for v in initial_infected]] = I_STATE
    return state


def _structure(H: Hypergraph, beta):
    B = H.incidence_matrix().tocsr()
    BT = sp.csr_array(B.T)
    sizes = H.edge_sizes().astype(float)
    beta_e = per_size_values(beta, sizes, "beta")
    return B, BT, sizes, beta_e


class _SumTree:
    """Binary sum tree over non-negative rates: O(log N) update and sampling.

    Leaves hold the event rates; every internal node holds the sum of its two children, so the root is
    the total rate. Internal sums are recomputed from the children after each update (never
    accumulated), so rounding errors do not build up over millions of events. Descending from the root
    with ``u ~ U(0, total)`` returns the first index whose prefix sum exceeds ``u``, which is the node
    a cumulative-sum search would select.
    """

    def __init__(self, rates: np.ndarray) -> None:
        self.n = int(rates.size)
        self.size = 1 << max(1, int(np.ceil(np.log2(max(self.n, 2)))))
        self.tree = np.zeros(2 * self.size)
        self.tree[self.size : self.size + self.n] = rates
        for lo in range(self.size.bit_length() - 2, -1, -1):  # build level by level, bottom-up
            a = np.arange(1 << lo, 1 << (lo + 1))
            self.tree[a] = self.tree[2 * a] + self.tree[2 * a + 1]

    @property
    def total(self) -> float:
        return float(self.tree[1])

    def update(self, idx: np.ndarray, values: np.ndarray) -> None:
        tree = self.tree
        pos = idx + self.size
        tree[pos] = values
        pos = pos >> 1
        while pos[0] >= 1:  # all positions sit on the same level
            tree[pos] = tree[2 * pos] + tree[2 * pos + 1]
            pos = pos >> 1

    def sample(self, u: float) -> int:
        tree, pos, size = self.tree, 1, self.size
        while pos < size:
            left = tree[2 * pos]
            if u < left:
                pos = 2 * pos
            else:
                u -= left
                pos = 2 * pos + 1
        i = pos - size
        if i >= self.n or tree[pos] <= 0.0:  # rounding at a boundary: fall back to the last positive leaf
            i = int(np.flatnonzero(tree[size : size + self.n] > 0)[-1])
        return i


class _LinearRates:
    """Rate vector with O(N) total and cumulative-sum selection; faster than :class:`_SumTree` for small N,
    where the per-level array operations of the tree dominate. Selects exactly the same node."""

    def __init__(self, rates: np.ndarray) -> None:
        self.r = np.array(rates, dtype=float)
        self.n = int(self.r.size)

    @property
    def total(self) -> float:
        return float(self.r.sum())

    def update(self, idx: np.ndarray, values: np.ndarray) -> None:
        self.r[idx] = values

    def sample(self, u: float) -> int:
        return min(int(np.searchsorted(np.cumsum(self.r), u, side="right")), self.n - 1)


#: event selection switches from the cumulative-sum search to the sum tree at this many nodes
TREE_THRESHOLD = 5000


def _simulate(
    H: Hypergraph,
    model: str,
    beta,
    mu: float,
    *,
    infection: Kernel,
    threshold: float,
    nu: float,
    initial_infected,
    t_max: float,
    method: str,
    seed: RNGLike,
    record_states: bool,
    max_events: int,
) -> EpidemicResult:
    rng = check_rng(seed)
    n = H.num_nodes
    B, BT, sizes, beta_e = _structure(H, beta)
    state = _initial_states(H, initial_infected, rng)
    recovered_to = S_STATE if model == "SIS" else R_STATE
    params = {"beta": beta, "mu": mu, "infection": infection if isinstance(infection, str) else "custom",
              "threshold": threshold, "nu": nu}

    ts, Ss, Is, Rs, hist = [0.0], [], [], [], []

    def record():
        Ss.append(int((state == S_STATE).sum()))
        Is.append(int((state == I_STATE).sum()))
        Rs.append(int((state == R_STATE).sum()))
        if record_states:
            hist.append(state.copy())

    record()
    if mu < 0 or np.any(beta_e < 0):
        raise ValueError("rates/probabilities must be non-negative")
    if method == "discrete":
        if mu > 1 or np.any(beta_e > 1):
            raise ValueError("with method='discrete', beta and mu are per-step probabilities in [0, 1]")
        with np.errstate(divide="ignore"):
            log_escape = np.log1p(-np.clip(beta_e, 0, 1))
        for step in range(1, int(t_max) + 1):
            infected = state == I_STATE
            if not infected.any():
                break
            n_inf = BT @ infected.astype(float)
            f = _kernel(infection, n_inf, sizes, threshold, nu)
            with np.errstate(invalid="ignore"):
                contrib = np.where(f > 0, f * log_escape, 0.0)
            p_inf = -np.expm1(B @ contrib)
            u = rng.random(n)
            new = state.copy()
            new[(state == S_STATE) & (u < p_inf)] = I_STATE
            new[infected & (rng.random(n) < mu)] = recovered_to
            state = new
            ts.append(float(step))
            record()
    elif method == "gillespie":
        node_edges = [B.indices[B.indptr[i] : B.indptr[i + 1]] for i in range(n)]
        e_ptr, e_idx = BT.indptr, BT.indices
        n_inf = BT @ (state == I_STATE).astype(float)
        # pressure_j = sum_{e ∋ j} beta_e f(n_e): the infection rate whenever j is susceptible
        pressure = B @ (beta_e * _kernel(infection, n_inf, sizes, threshold, nu))
        rates = np.where(state == S_STATE, pressure, np.where(state == I_STATE, mu, 0.0))
        tree = _SumTree(rates) if n >= TREE_THRESHOLD else _LinearRates(rates)
        counts = [Ss[0], Is[0], Rs[0]]
        t = 0.0
        for _ in range(int(max_events)):
            total = tree.total
            if total <= 1e-300 or counts[I_STATE] == 0:
                break
            t += rng.exponential(1.0 / total)
            if t > t_max:
                break
            i = tree.sample(rng.random() * total)
            counts[state[i]] -= 1
            if state[i] == S_STATE:
                state[i], delta = I_STATE, 1.0
            else:
                state[i], delta = recovered_to, -1.0
            counts[state[i]] += 1
            es = node_edges[i]
            idx, vals = [i], [mu if state[i] == I_STATE else (max(pressure[i], 0.0) if state[i] == S_STATE else 0.0)]
            if es.size:
                old = n_inf[es]
                n_inf[es] = old + delta
                df = beta_e[es] * (
                    _kernel(infection, old + delta, sizes[es], threshold, nu)
                    - _kernel(infection, old, sizes[es], threshold, nu)
                )
                changed = df != 0.0
                if changed.any():
                    ec, dc = es[changed], df[changed]
                    starts, lens = e_ptr[ec], e_ptr[ec + 1] - e_ptr[ec]
                    offs = np.repeat(starts - (np.cumsum(lens) - lens), lens)
                    members = e_idx[np.arange(lens.sum()) + offs]
                    np.add.at(pressure, members, np.repeat(dc, lens))
                    sus = members[state[members] == S_STATE]
                    if state[i] == S_STATE:
                        vals[0] = max(pressure[i], 0.0)
                    if sus.size:
                        tree.update(np.r_[sus, i], np.r_[np.maximum(pressure[sus], 0.0), vals[0]])
                        idx = None
            if idx is not None:
                tree.update(np.asarray(idx), np.asarray(vals, float))
            ts.append(t)
            Ss.append(counts[S_STATE])
            Is.append(counts[I_STATE])
            Rs.append(counts[R_STATE])
            if record_states:
                hist.append(state.copy())
    else:
        raise ValueError("method must be 'gillespie' or 'discrete'")

    return EpidemicResult(
        t=np.asarray(ts),
        S=np.asarray(Ss),
        I=np.asarray(Is),
        R=np.asarray(Rs),
        n=n,
        model=model,
        method=method,
        final_states=state,
        states=np.asarray(hist) if record_states else None,
        params=params,
    )


def sis(
    H: Hypergraph,
    beta: float | Mapping[int, float],
    mu: float,
    *,
    infection: Kernel = "linear",
    threshold: float = 0.5,
    nu: float = 2.0,
    initial_infected: float | int | Iterable[Hashable] = 0.05,
    t_max: float = 100.0,
    method: str = "gillespie",
    seed: RNGLike = None,
    record_states: bool = False,
    max_events: int = 10_000_000,
) -> EpidemicResult:
    """Stochastic SIS dynamics with higher-order infection (see module docs)."""
    return _simulate(H, "SIS", beta, mu, infection=infection, threshold=threshold, nu=nu,
                     initial_infected=initial_infected, t_max=t_max, method=method, seed=seed,
                     record_states=record_states, max_events=max_events)


def sir(
    H: Hypergraph,
    beta: float | Mapping[int, float],
    mu: float,
    *,
    infection: Kernel = "linear",
    threshold: float = 0.5,
    nu: float = 2.0,
    initial_infected: float | int | Iterable[Hashable] = 0.05,
    t_max: float = 100.0,
    method: str = "gillespie",
    seed: RNGLike = None,
    record_states: bool = False,
    max_events: int = 10_000_000,
) -> EpidemicResult:
    """Stochastic SIR dynamics with higher-order infection (see module docs)."""
    return _simulate(H, "SIR", beta, mu, infection=infection, threshold=threshold, nu=nu,
                     initial_infected=initial_infected, t_max=t_max, method=method, seed=seed,
                     record_states=record_states, max_events=max_events)


# ---------------------------------------------------------------------- #
# Mean-field
# ---------------------------------------------------------------------- #
def _mf_pressure(B, BT, sizes, beta_e, rho, infection, threshold, nu):
    """Expected infection rate on each node (individual-based mean field)."""
    if infection == "collective":
        # P(all others infected) under independence = prod_{j in e \ i} rho_j
        logr = np.log(np.clip(rho, 1e-300, 1.0))
        tot = BT @ logr
        Bc = B.tocoo()
        others = np.exp(tot[Bc.col] - logr[Bc.row]) * (sizes[Bc.col] >= 2)
        return np.bincount(Bc.row, weights=beta_e[Bc.col] * others, minlength=B.shape[0])
    Bc = B.tocoo()
    expected_others = (BT @ rho)[Bc.col] - rho[Bc.row]
    f = _kernel(infection, expected_others, sizes[Bc.col], threshold, nu)
    return np.bincount(Bc.row, weights=beta_e[Bc.col] * f, minlength=B.shape[0])


def _rho0(H: Hypergraph, rho0) -> np.ndarray:
    if isinstance(rho0, Real):
        return np.full(H.num_nodes, float(rho0))
    return np.asarray(rho0, float)


def mean_field_sis(
    H: Hypergraph,
    beta: float | Mapping[int, float],
    mu: float,
    *,
    infection: str = "linear",
    threshold: float = 0.5,
    nu: float = 2.0,
    rho0: float | Sequence[float] = 0.05,
    t_max: float = 100.0,
    t_eval: Sequence[float] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Individual-based mean-field SIS: ``drho_i/dt = -mu rho_i + (1 - rho_i) lambda_i(rho)``.

    For ``"collective"`` infection, ``lambda_i`` uses the exact probability
    that all other members are infected under independence; for the other
    kernels it applies ``f`` to the expected number of infected others.

    Returns ``(t, rho)`` with ``rho`` of shape ``(len(t), n)``.
    """
    B, BT, sizes, beta_e = _structure(H, beta)

    def rhs(_t, rho):
        lam = _mf_pressure(B, BT, sizes, beta_e, rho, infection, threshold, nu)
        return -mu * rho + (1.0 - rho) * lam

    t_eval = np.linspace(0, t_max, 201) if t_eval is None else np.asarray(t_eval)
    sol = solve_ivp(rhs, (0, t_max), _rho0(H, rho0), t_eval=t_eval, method="LSODA", rtol=1e-8, atol=1e-10)
    return sol.t, sol.y.T


def mean_field_sir(
    H: Hypergraph,
    beta: float | Mapping[int, float],
    mu: float,
    *,
    infection: str = "linear",
    threshold: float = 0.5,
    nu: float = 2.0,
    rho0: float | Sequence[float] = 0.05,
    t_max: float = 100.0,
    t_eval: Sequence[float] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Individual-based mean-field SIR. Returns ``(t, s, i, r)`` arrays of shape ``(len(t), n)``."""
    B, BT, sizes, beta_e = _structure(H, beta)
    n = H.num_nodes
    i0 = _rho0(H, rho0)

    def rhs(_t, y):
        s, i = y[:n], y[n:]
        lam = _mf_pressure(B, BT, sizes, beta_e, i, infection, threshold, nu)
        return np.concatenate([-s * lam, s * lam - mu * i])

    t_eval = np.linspace(0, t_max, 201) if t_eval is None else np.asarray(t_eval)
    sol = solve_ivp(rhs, (0, t_max), np.concatenate([1 - i0, i0]), t_eval=t_eval,
                    method="LSODA", rtol=1e-8, atol=1e-10)
    s, i = sol.y[:n].T, sol.y[n:].T
    return sol.t, s, i, 1.0 - s - i


def threshold(H: Hypergraph, weighted: bool = False) -> float:
    """Quenched mean-field threshold ``(beta/mu)_c = 1 / lambda_max(A)`` for linear SIS.

    ``A`` is the clique adjacency counting shared edges (with ``weighted=True``
    each edge counts with its weight, matching ``beta_e = beta * w_e``).
    """
    from ..linalg import laplacian_spectrum

    A = adjacency_matrix(H, weighted=weighted)
    lam = laplacian_spectrum(A, k=1, which="LA")[-1]
    return float("inf") if lam <= 0 else float(1.0 / lam)


def ensemble(
    H: Hypergraph,
    model: str = "SIS",
    n_runs: int = 50,
    t_grid: Sequence[float] | None = None,
    seed: RNGLike = None,
    **kwargs,
) -> dict[str, np.ndarray]:
    """Average many independent realizations on a common time grid.

    Each run receives an independent child stream spawned from ``seed``
    (``numpy.random.SeedSequence``), so the ensemble is reproducible and
    trivially parallelizable. Returns mean/std/quantiles of prevalence.
    """
    sim = {"SIS": sis, "SIR": sir}[model.upper()]
    ss = seed if isinstance(seed, np.random.SeedSequence) else np.random.SeedSequence(
        seed if not isinstance(seed, np.random.Generator) else seed.integers(2**63)
    )
    t_max = kwargs.get("t_max", 100.0)
    t_grid = np.linspace(0, t_max, 101) if t_grid is None else np.asarray(t_grid)
    curves = np.empty((n_runs, t_grid.size))
    for r, child in enumerate(ss.spawn(n_runs)):
        res = sim(H, seed=np.random.default_rng(child), **kwargs)
        curves[r] = res.on_grid(t_grid).I / res.n
    return {
        "t": t_grid,
        "mean": curves.mean(axis=0),
        "std": curves.std(axis=0, ddof=1) if n_runs > 1 else np.zeros(t_grid.size),
        "q05": np.quantile(curves, 0.05, axis=0),
        "q95": np.quantile(curves, 0.95, axis=0),
        "runs": curves,
    }


# Long names of HyperRD 0.2.0 (also exported at package level), kept as aliases.
simulate_sis = sis
simulate_sir = sir
sis_epidemic_threshold = threshold
epidemic_ensemble = ensemble
