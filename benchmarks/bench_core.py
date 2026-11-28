"""Runtime benchmark of core operations: HyperRD vs XGI vs Hypergraphx.

Usage:  python benchmarks/bench_core.py [--sizes 1000 10000 100000] [--repeats 3]
Writes benchmarks/results.csv and paper/figures/fig_benchmark.{pdf,png}.
Timings are wall-clock medians of ``repeats`` runs on the same random
hypergraph (m = 5n edges with sizes uniform in 2..5); record the machine,
OS and library versions alongside any published numbers.
"""

from __future__ import annotations

import argparse
import csv
import platform
import statistics
import time
from pathlib import Path

import numpy as np

import HyperRD as hrd

ROOT = Path(__file__).resolve().parents[1]


def make_edges(n: int, seed: int = 0) -> list[list[int]]:
    rng = np.random.default_rng(seed)
    m = 5 * n
    sizes = rng.integers(2, 6, m)
    return [rng.choice(n, k, replace=False).tolist() for k in sizes]


def timeit(fn, repeats):
    out = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        out.append(time.perf_counter() - t0)
    return statistics.median(out)


def suites(edges):
    s = {}
    # HyperRD ---------------------------------------------------------------
    H = hrd.Hypergraph(edges)
    s["HyperRD"] = {
        "build": lambda: hrd.Hypergraph(edges),
        "incidence": lambda: hrd.Hypergraph(edges).incidence_matrix(),
        "degrees": lambda: H.copy().degree_array(),
        "components": lambda: hrd.connected_components(H),
        "laplacian": lambda: hrd.normalized_laplacian(H),
        "SIS (1000 events)": lambda: hrd.simulate_sis(H, 0.05, 1.0, method="gillespie", max_events=1000,
                                                      t_max=1e9, seed=1),
    }
    # XGI -------------------------------------------------------------------
    try:
        import xgi

        X = xgi.Hypergraph(edges)
        s["XGI " + xgi.__version__] = {
            "build": lambda: xgi.Hypergraph(edges),
            "incidence": lambda: xgi.incidence_matrix(xgi.Hypergraph(edges), sparse=True),
            "degrees": lambda: xgi.Hypergraph(edges).nodes.degree.asnumpy(),
            "components": lambda: list(xgi.connected_components(X)),
            "laplacian": lambda: xgi.normalized_hypergraph_laplacian(X, sparse=True),
        }
    except ImportError:
        pass
    # Hypergraphx -----------------------------------------------------------
    try:
        import hypergraphx as hgx

        G = hgx.Hypergraph(edge_list=[tuple(sorted(e)) for e in edges])
        s["Hypergraphx"] = {
            "build": lambda: hgx.Hypergraph(edge_list=[tuple(sorted(e)) for e in edges]),
            "incidence": lambda: hgx.Hypergraph(edge_list=[tuple(sorted(e)) for e in edges]).binary_incidence_matrix(),
            "components": lambda: G.connected_components(),
        }
    except ImportError:
        pass
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", type=int, nargs="+", default=[1000, 10000, 100000])
    ap.add_argument("--repeats", type=int, default=3)
    args = ap.parse_args()
    rows = []
    for n in args.sizes:
        edges = make_edges(n)
        for lib, ops in suites(edges).items():
            for op, fn in ops.items():
                try:
                    t = timeit(fn, args.repeats)
                except Exception as exc:  # noqa: BLE001 - report and continue
                    print(f"  {lib:16s} {op:18s} failed: {exc!r}")
                    continue
                rows.append({"n": n, "m": len(edges), "library": lib, "operation": op, "seconds": t})
                print(f"n={n:>7d}  {lib:16s} {op:18s} {t:9.4f} s")
    out = ROOT / "benchmarks" / "results.csv"
    with open(out, "w", newline="") as fh:
        fh.write(f"# {platform.platform()} | Python {platform.python_version()} | HyperRD {hrd.__version__}\n")
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        ops = ["build", "incidence", "components", "laplacian"]
        libs = sorted({r["library"] for r in rows})
        fig, axes = plt.subplots(1, len(ops), figsize=(10, 2.8), sharey=True)
        for ax, op in zip(axes, ops):
            for lib in libs:
                pts = [(r["n"], r["seconds"]) for r in rows if r["library"] == lib and r["operation"] == op]
                if pts:
                    ax.loglog(*zip(*pts), "o-", label=lib, ms=4)
            ax.set_title(op, fontsize=9)
            ax.set_xlabel("nodes $n$ ($m = 5n$)")
        axes[0].set_ylabel("seconds (median)")
        axes[0].legend(fontsize=7, frameon=False)
        fig.tight_layout()
        for ext in ("pdf", "png"):
            fig.savefig(ROOT / "paper" / "figures" / f"fig_benchmark.{ext}", dpi=200)
    except ImportError:
        pass
    print("wrote", out)


if __name__ == "__main__":
    main()
