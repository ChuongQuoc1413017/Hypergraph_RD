"""Gillespie SIS benchmark: scaling of HyperRD and a like-for-like comparison with HyperNetX.

Part A - scaling: wall time per event of ``hrd.simulate_sis(method="gillespie")`` (linear kernel) on
sparse random hypergraphs with fixed mean pairwise degree 20 and 6 triangles per node, for growing N.

Part B - comparison with ``hypernetx.algorithms.temporal.contagion.Gillespie_SIS`` using the
collective kernel (a susceptible node is infected through an edge at rate tau_|e| when every other
member is infected), identical hypergraphs, initial conditions, rates and horizon. Because the
HyperNetX implementation costs tens of milliseconds per event, the horizon is short (t_max = 0.5);
reported are wall time per event and the prevalence at t_max, compared with the mean-field value
(both codes sample the same Markov process, so prevalence should agree within sampling error).

Usage: python benchmarks/bench_gillespie.py
Output: benchmarks/gillespie_results.json, paper/figures/fig_gillespie.{pdf,png}
"""

from __future__ import annotations

import json
import platform
import random
import time
from pathlib import Path

import numpy as np

import HyperRD as hrd

ROOT = Path(__file__).resolve().parents[1]
K1, K2 = 20, 6


def make(n: int, seed: int) -> hrd.Hypergraph:
    return hrd.random_hypergraph(n, {2: K1 / (n - 1), 3: 2 * K2 / ((n - 1) * (n - 2))}, seed=seed)


def part_a(sizes=(1000, 3000, 10000, 30000, 100000), events=20000):
    rows = []
    for n in sizes:
        H = make(n, seed=1)
        t0 = time.perf_counter()
        r = hrd.simulate_sis(H, 0.06, 1.0, initial_infected=0.3, t_max=1e9, max_events=events, seed=2)
        wall = time.perf_counter() - t0
        ev = r.t.size - 1
        rows.append({"n": n, "edges": H.num_edges, "events": ev, "seconds": wall, "us_per_event": 1e6 * wall / ev})
        print(f"A n={n:>6d} m={H.num_edges:>7d} events={ev} {wall:7.2f}s  {1e6 * wall / ev:7.1f} us/event")
    return rows


def prevalence_late(t, I, n, t_max):
    """Prevalence at time t_max (piecewise-constant trajectory)."""
    t, I = np.asarray(t, float), np.asarray(I, float)
    idx = int(np.clip(np.searchsorted(t, t_max, side="right") - 1, 0, t.size - 1))
    return float(I[idx] / n)


def part_b(sizes=(1000, 3000), runs=3, tau=0.08, mu=1.0, t_max=0.5):
    import hypernetx as hnx
    from hypernetx.algorithms.temporal import contagion as hc

    from HyperRD import convert

    rows = []
    for n in sizes:
        H = make(n, seed=3)
        X = convert.to_hypernetx(H)
        assert isinstance(X, hnx.Hypergraph)
        nodes = H.nodes
        for r in range(runs):
            rng = np.random.default_rng(100 + r)
            init = list(rng.choice(nodes, size=int(0.3 * n), replace=False))
            t0 = time.perf_counter()
            res = hrd.simulate_sis(H, {2: tau, 3: tau}, mu, infection="collective", method="gillespie",
                                   initial_infected=init, t_max=t_max, seed=200 + r)
            w1 = time.perf_counter() - t0
            random.seed(300 + r)
            np.random.seed(300 + r)  # noqa: NPY002 - HyperNetX draws from the global NumPy RNG
            t0 = time.perf_counter()
            t, S, I = hc.Gillespie_SIS(X, {2: tau, 3: tau}, mu, transmission_function=hc.collective_contagion,
                                       initial_infecteds=[int(v) for v in init], tmax=t_max)
            w2 = time.perf_counter() - t0
            row = {"n": n, "run": r,
                   "hyperrd_seconds": w1, "hyperrd_events": int(res.t.size - 1),
                   "hyperrd_prevalence": prevalence_late(res.t, res.I, n, t_max),
                   "hypernetx_seconds": w2, "hypernetx_events": int(len(t) - 1),
                   "hypernetx_prevalence": prevalence_late(t, I, n, t_max)}
            rows.append(row)
            row["hyperrd_ms_per_event"] = 1e3 * w1 / max(1, row["hyperrd_events"])
            row["hypernetx_ms_per_event"] = 1e3 * w2 / max(1, row["hypernetx_events"])
            print("B", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()})
        _, rho = hrd.mean_field_sis(H, {2: tau, 3: tau}, mu, infection="collective", rho0=0.3, t_max=t_max)
        rows.append({"n": n, "mean_field_prevalence": float(rho[-1].mean())})
        print("B mean-field", n, rows[-1]["mean_field_prevalence"])
    return rows


def main():
    import hypernetx

    meta = {"platform": platform.platform(), "python": platform.python_version(),
            "hyperrd": hrd.__version__, "hypernetx": hypernetx.__version__, "numpy": np.__version__}
    a = part_a()
    b = part_b()
    out = {"meta": meta, "scaling": a, "comparison": b}
    (ROOT / "benchmarks" / "gillespie_results.json").write_text(json.dumps(out, indent=2))
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(4.2, 3.2))
        ns = [r["n"] for r in a]
        ax.loglog(ns, [r["us_per_event"] for r in a], "o-", label="HyperRD (linear kernel)")
        ref = np.array(ns, float)
        ax.loglog(ref, a[0]["us_per_event"] * ref / ref[0], "k:", lw=1, label=r"$\propto N$")
        ax.set_xlabel("nodes $N$")
        ax.set_ylabel(r"wall time per event ($\mu$s)")
        ax.legend(frameon=False, fontsize=8)
        fig.tight_layout()
        for ext in ("pdf", "png"):
            fig.savefig(ROOT / "paper" / "figures" / f"fig_gillespie.{ext}", dpi=200)
    except ImportError:
        pass


if __name__ == "__main__":
    main()
