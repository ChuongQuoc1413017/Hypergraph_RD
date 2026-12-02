"""Runtime benchmark of core structural operations: HyperRD vs XGI vs Hypergraphx.

Operations and the function called in each library (the hypergraph is already constructed, except in
"construction"; every call runs on a fresh object so that no cached result is reused):

  construction       hrd.Hypergraph(edges)            xgi.Hypergraph(edges)           hgx.Hypergraph(edge_list=edges)
  incidence matrix   hrd.linalg.incidence(H)          xgi.incidence_matrix(X)         G.binary_incidence_matrix()
  components         hrd.algorithms.components(H)     xgi.connected_components(X)     G.connected_components()
  normalized Lapl.   hrd.linalg.normalized_laplacian  xgi.normalized_hypergraph_laplacian   (no equivalent)

Random hypergraphs with n nodes and m = 5n edges, sizes uniform in {2, ..., 5}; medians of ``repeats``
runs. Record the machine, OS and library versions with any published number.

Usage:  python benchmarks/bench_core.py [--sizes ...] [--repeats 3]
Writes benchmarks/results.csv and paper/figures/fig_benchmark.{pdf,png}.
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
SIZES = [1000, 2000, 5000, 10000, 20000, 50000, 100000, 200000]
OPS = ["construction", "incidence matrix", "components", "normalized Laplacian"]


def make_edges(n: int, seed: int = 0) -> list[list[int]]:
    rng = np.random.default_rng(seed)
    sizes = rng.integers(2, 6, 5 * n)
    return [rng.choice(n, k, replace=False).tolist() for k in sizes]


def timeit(fn, repeats, setup=None):
    out = []
    for _ in range(repeats):
        obj = setup() if setup else None
        t0 = time.perf_counter()
        fn(obj) if setup else fn()
        out.append(time.perf_counter() - t0)
    return statistics.median(out)


def suites(edges):
    s = {"HyperRD": {
        "construction": (lambda: hrd.Hypergraph(edges), None),
        "incidence matrix": (lambda H: hrd.linalg.incidence(H), lambda: hrd.Hypergraph(edges)),
        "components": (lambda H: hrd.algorithms.components(H), lambda: hrd.Hypergraph(edges)),
        "normalized Laplacian": (lambda H: hrd.linalg.normalized_laplacian(H), lambda: hrd.Hypergraph(edges)),
    }}
    try:
        import xgi

        s["XGI " + xgi.__version__] = {
            "construction": (lambda: xgi.Hypergraph(edges), None),
            "incidence matrix": (lambda X: xgi.incidence_matrix(X, sparse=True), lambda: xgi.Hypergraph(edges)),
            "components": (lambda X: list(xgi.connected_components(X)), lambda: xgi.Hypergraph(edges)),
            "normalized Laplacian": (lambda X: xgi.normalized_hypergraph_laplacian(X, sparse=True),
                                     lambda: xgi.Hypergraph(edges)),
        }
    except ImportError:
        pass
    try:
        import hypergraphx as hgx

        el = [tuple(sorted(e)) for e in edges]
        s["Hypergraphx " + getattr(hgx, "__version__", "1.8.0")] = {
            "construction": (lambda: hgx.Hypergraph(edge_list=el), None),
            "incidence matrix": (lambda G: G.binary_incidence_matrix(), lambda: hgx.Hypergraph(edge_list=el)),
            "components": (lambda G: G.connected_components(), lambda: hgx.Hypergraph(edge_list=el)),
        }
    except ImportError:
        pass
    return s


def plot(rows):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 10})
    libs = sorted({r["library"] for r in rows}, key=lambda x: (not x.startswith("HyperRD"), x))
    style = {lib: s for lib, s in zip(libs, [("C3", "o"), ("C0", "s"), ("C2", "^")])}
    fig, axes = plt.subplots(2, 2, figsize=(7.0, 5.6), sharex=True)
    for ax, op in zip(axes.flat, OPS):
        for lib in libs:
            pts = sorted((r["n"], r["seconds"]) for r in rows if r["library"] == lib and r["operation"] == op)
            if pts:
                c, m = style[lib]
                ax.loglog(*zip(*pts), marker=m, color=c, ms=5, lw=1.4, label=lib)
        n = np.array(sorted({r["n"] for r in rows}), float)
        ref = [r["seconds"] for r in rows if r["library"].startswith("HyperRD") and r["operation"] == op]
        if ref:
            ax.loglog(n, ref[0] * n / n[0], "k:", lw=1, label=r"$\propto n$")
        ax.set_title(op, fontsize=10.5)
        ax.grid(True, which="major", alpha=0.25)
    for ax in axes[1]:
        ax.set_xlabel("nodes $n$ (edges $m = 5n$)")
    for ax in axes[:, 0]:
        ax.set_ylabel("wall time (s, median)")
    axes[0, 0].legend(fontsize=8.5, frameon=False)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(ROOT / "paper" / "figures" / f"fig_benchmark.{ext}", dpi=200)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", type=int, nargs="+", default=SIZES)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--plot-only", action="store_true")
    args = ap.parse_args()
    out = ROOT / "benchmarks" / "results.csv"
    if args.plot_only:
        with open(out) as fh:
            next(fh)
            rows = [{**r, "n": int(r["n"]), "seconds": float(r["seconds"])} for r in csv.DictReader(fh)]
        plot(rows)
        return
    rows = []
    for n in args.sizes:
        edges = make_edges(n)
        for lib, ops in suites(edges).items():
            for op, (fn, setup) in ops.items():
                try:
                    t = timeit(fn, args.repeats, setup)
                except Exception as exc:  # noqa: BLE001 - report and continue
                    print(f"  {lib:16s} {op:20s} failed: {exc!r}")
                    continue
                rows.append({"n": n, "m": len(edges), "library": lib, "operation": op, "seconds": t})
                print(f"n={n:>7d}  {lib:18s} {op:20s} {t:9.4f} s", flush=True)
    with open(out, "w", newline="") as fh:
        fh.write(f"# {platform.platform()} | Python {platform.python_version()} | HyperRD {hrd.__version__}\n")
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    plot(rows)
    print("wrote", out)


if __name__ == "__main__":
    main()
