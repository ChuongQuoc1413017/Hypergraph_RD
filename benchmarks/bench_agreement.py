"""Agreement and runtime of HyperRD against XGI, Hypergraphx and HyperNetX on common test cases.

For each test hypergraph, the same quantity is computed with every package that provides it, and
the result is compared element-wise with HyperRD's:

  Q1 node degrees              max |k_HRD - k_other|                      (exact integers)
  Q2 connected components      |#comp_HRD - #comp_other| and partition equality
  Q3 clique adjacency          number of differing entries of the binary pairwise adjacency
  Q4 normalized Laplacian      max |L_HRD - L_other| (Zhou et al. 2006; XGI)
  Q5 multiorder Laplacian      max |L_HRD - L_other| (Lucas et al. 2020; XGI, Hypergraphx)
  Q6 clique eigenvector cent.  max |c_HRD - c_other| after normalization to unit sum
  Q7 H-eigenvector centrality  max |c_HRD - c_other| after normalization (uniform test case only)

Test cases (fixed seeds): T1 mixed-size Erdos-Renyi (sizes 2-5, m = 5n), T2 random simplicial complex
(<k1> = 20, <k_Delta> = 6), T3 3-uniform random hypergraph (m = 3n), T4 Chung-Lu hypergraph with
heavy-tailed degrees. Runtime is the median of three repetitions of the call on a hypergraph that is
already constructed in each package (construction time is reported in bench_core.py). Every
hypergraph is converted from the same HyperRD object, so node labels and edge sets are identical.

Usage: python benchmarks/bench_agreement.py [--n 2000]
Output: benchmarks/agreement_results.json
"""

from __future__ import annotations

import argparse
import json
import platform
import statistics
import time
import warnings
from pathlib import Path

import numpy as np
import scipy.sparse as sp

import HyperRD as hrd

ROOT = Path(__file__).resolve().parents[1]
warnings.filterwarnings("ignore")


def timed(fn, repeats=3):
    out, val = [], None
    for _ in range(repeats):
        t0 = time.perf_counter()
        val = fn()
        out.append(time.perf_counter() - t0)
    return val, statistics.median(out)


def cases(n: int) -> dict[str, hrd.Hypergraph]:
    rng = np.random.default_rng(0)
    sizes = rng.integers(2, 6, 5 * n)
    t1 = hrd.Hypergraph([rng.choice(n, k, replace=False).tolist() for k in sizes], nodes=range(n))
    t2 = hrd.generators.simplicial(n, k1=20, k2=6, seed=1)
    t3 = hrd.generators.uniform(n, 3, 3 * n, seed=2)
    w = (np.arange(1, n + 1) ** -0.5)
    deg = np.maximum(1, np.round(8 * w / w.mean())).astype(int)
    k = 4
    deg[-1] += (-deg.sum()) % k
    t4 = hrd.generators.chung_lu(deg.tolist(), [k] * (deg.sum() // k), seed=3)
    out = {"T1 ER (sizes 2-5)": t1, "T2 simplicial complex": t2, "T3 3-uniform": t3, "T4 Chung-Lu": t4}
    for H in out.values():  # identical edge sets everywhere: drop multi-edges and singletons
        H.remove_edges_from([e for e in H.edge_ids if H.edge_size(e) < 2])
    out = {k: hrd.algorithms.remove_duplicate_edges(H) for k, H in out.items()}
    # isolated nodes have no defined normalized Laplacian row (XGI raises): keep nodes in >= 1 edge
    return {k: H.subhypergraph([v for v in H.nodes if H.degree(v) > 0]) for k, H in out.items()}


def vec(d, nodes):
    return np.array([float(d.get(v, 0.0)) for v in nodes])


def unit(x):
    x = np.abs(np.asarray(x, float))
    return x / x.sum()


def partition(comps):
    return sorted(sorted(map(int, c)) for c in comps)


def run_case(name: str, H: hrd.Hypergraph) -> list[dict]:
    import hypergraphx as hgx
    import hypernetx as hnx
    import xgi
    from hypergraphx.linalg import compute_multiorder_laplacian
    from hypergraphx.measures.eigen_centralities import CEC_centrality, HEC_centrality

    nodes = list(H.nodes)
    uniform = len(set(H.edge_sizes().tolist())) == 1
    X = hrd.convert.to_xgi(H)
    G = hgx.Hypergraph(edge_list=[tuple(sorted(m)) for m in H.edges.values()])
    G.add_nodes(nodes) if hasattr(G, "add_nodes") else None
    N = hrd.convert.to_hypernetx(H)
    rows = []

    def add(q, lib, diff, t, note=""):
        rows.append({"case": name, "quantity": q, "library": lib, "max_abs_diff": float(diff), "seconds": t,
                     "note": note})

    # Q1 degrees
    k_ref, t = timed(lambda: H.degree_array())
    add("degree", "HyperRD", 0, t)
    k, t = timed(lambda: X.nodes.degree.asdict())
    add("degree", "XGI", np.abs(vec(k, nodes) - k_ref).max(), t)
    k, t = timed(lambda: G.degree_sequence())
    add("degree", "Hypergraphx", np.abs(vec(k, nodes) - k_ref).max(), t)
    in_hnx = set(N.nodes)
    k, t = timed(lambda: {v: N.degree(v) for v in nodes if v in in_hnx})
    add("degree", "HyperNetX", np.abs(vec(k, nodes) - k_ref).max(), t)

    # Q2 components (partition of the nodes that belong to at least one edge)
    c_ref, t = timed(lambda: hrd.algorithms.components(H))
    p_ref = partition(c for c in c_ref if len(c) > 1 or H.degree(next(iter(c))) > 0)
    add("components", "HyperRD", 0, t, f"{len(p_ref)} components")
    for lib, fn in (("XGI", lambda: list(xgi.connected_components(X))),
                    ("Hypergraphx", lambda: G.connected_components()),
                    ("HyperNetX", lambda: list(N.connected_components()))):
        c, t = timed(fn)
        p = partition(x for x in c if len(x) > 1 or H.degree(next(iter(x))) > 0)
        add("components", lib, abs(len(p) - len(p_ref)) + (0 if p == p_ref else 1), t,
            "identical partition" if p == p_ref else "different partition")

    # Q3 binary clique adjacency
    A_ref, t = timed(lambda: (hrd.linalg.adjacency(H) > 0).astype(int))
    add("adjacency", "HyperRD", 0, t)
    (A, rowdict), t = timed(lambda: xgi.adjacency_matrix(X, sparse=True, index=True))
    pos = {v: i for i, v in rowdict.items()}
    A = sp.csr_array(A)[[pos[v] for v in nodes]][:, [pos[v] for v in nodes]]
    add("adjacency", "XGI", abs((A > 0).astype(int) - A_ref).sum(), t)
    (A, idx), t = timed(lambda: G.adjacency_matrix(return_mapping=True))
    pos = {v: i for i, v in idx.items()}  # Hypergraphx returns {row: node}
    A = sp.csr_array(A)[[pos[v] for v in nodes]][:, [pos[v] for v in nodes]]
    add("adjacency", "Hypergraphx", abs((A > 0).astype(int) - A_ref).sum(), t)

    # Q4 normalized (Zhou) Laplacian
    L_ref, t = timed(lambda: hrd.linalg.normalized_laplacian(H).toarray())
    add("normalized Laplacian", "HyperRD", 0, t)
    (L, rowdict), t = timed(lambda: xgi.normalized_hypergraph_laplacian(X, sparse=True, index=True))
    pos = {v: i for i, v in rowdict.items()}
    o = [pos[v] for v in nodes if v in pos]
    keep = [i for i, v in enumerate(nodes) if v in pos]
    L = sp.csr_array(L)[o][:, o].toarray()
    add("normalized Laplacian", "XGI", np.abs(L - L_ref[np.ix_(keep, keep)]).max(), t)

    # Q5 multiorder Laplacian, orders 1..max present, unit weights
    orders = sorted({int(s) - 1 for s in H.edge_sizes()})
    L_ref, t = timed(lambda: hrd.linalg.multiorder_laplacian(H, orders=orders).toarray())
    add("multiorder Laplacian", "HyperRD", 0, t)
    (L, rowdict), t = timed(lambda: xgi.multiorder_laplacian(X, orders, [1.0] * len(orders), sparse=True,
                                                             rescale_per_node=False, index=True))
    pos = {v: i for i, v in rowdict.items()}
    o = [pos[v] for v in nodes if v in pos]
    keep = [i for i, v in enumerate(nodes) if v in pos]
    L = sp.csr_array(L)[o][:, o].toarray()
    add("multiorder Laplacian", "XGI", np.abs(L - L_ref[np.ix_(keep, keep)]).max(), t)
    try:
        # Hypergraphx pairs sigmas with orders 1..max_order by position (absent orders included)
        L, t = timed(lambda: compute_multiorder_laplacian(G, sigmas=[1.0] * G.max_order()))
        L = np.asarray(L.toarray() if sp.issparse(L) else L)
        _, mp = G.binary_incidence_matrix(return_mapping=True)
        pos = {v: i for i, v in mp.items()}
        o = [pos[v] for v in nodes if v in pos]
        keep = [i for i, v in enumerate(nodes) if v in pos]
        add("multiorder Laplacian", "Hypergraphx", np.abs(L[np.ix_(o, o)] - L_ref[np.ix_(keep, keep)]).max(), t)
    except Exception as exc:  # noqa: BLE001 - report, do not hide, an incompatibility
        add("multiorder Laplacian", "Hypergraphx", np.nan, np.nan, f"failed: {type(exc).__name__}")

    # Q6 clique eigenvector centrality (largest component only: the eigenvector is unique there)
    lcc = hrd.algorithms.largest_component(H)
    Hc = H.subhypergraph(lcc) if hasattr(H, "subhypergraph") else H
    Xc = hrd.convert.to_xgi(Hc)
    nc = list(Hc.nodes)
    lab = {v: i for i, v in enumerate(nc)}  # Hypergraphx centralities assume labels 0..n-1
    Gc = hgx.Hypergraph(edge_list=[tuple(sorted(lab[v] for v in m)) for m in Hc.edges.values()])

    def back(c):  # Hypergraphx result keyed 0..n-1 -> original labels
        return {nc[int(i)]: v for i, v in dict(c).items()}

    c_ref, t = timed(lambda: hrd.centrality.clique_eigenvector(Hc))
    c_ref = unit(vec(c_ref, nc))
    add("clique eigenvector centrality", "HyperRD", 0, t)
    c, t = timed(lambda: xgi.clique_eigenvector_centrality(Xc))
    add("clique eigenvector centrality", "XGI", np.abs(unit(vec(c, nc)) - c_ref).max(), t)
    if uniform:
        c, t = timed(lambda: CEC_centrality(Gc))
        add("clique eigenvector centrality", "Hypergraphx", np.abs(unit(vec(back(c), nc)) - c_ref).max(), t)
    else:
        add("clique eigenvector centrality", "Hypergraphx", np.nan, np.nan, "requires a uniform hypergraph")

    # Q7 H-eigenvector centrality (defined for uniform hypergraphs)
    if uniform:
        c_ref, t = timed(lambda: hrd.centrality.h_eigenvector(Hc, tol=1e-10, max_iter=5000))
        c_ref = unit(vec(c_ref, nc))
        add("H-eigenvector centrality", "HyperRD", 0, t)
        c, t = timed(lambda: xgi.h_eigenvector_centrality(Xc, max_iter=5000, tol=1e-10))
        add("H-eigenvector centrality", "XGI", np.abs(unit(vec(c, nc)) - c_ref).max(), t)
        c, t = timed(lambda: HEC_centrality(Gc, max_iter=5000, tol=1e-10))
        add("H-eigenvector centrality", "Hypergraphx", np.abs(unit(vec(back(c), nc)) - c_ref).max(), t)
    del hnx
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=2000)
    args = ap.parse_args()
    import hypergraphx
    import hypernetx
    import xgi

    meta = {"platform": platform.platform(), "python": platform.python_version(), "n": args.n,
            "hyperrd": hrd.__version__, "xgi": xgi.__version__, "hypernetx": hypernetx.__version__,
            "hypergraphx": getattr(hypergraphx, "__version__", "1.8.0"), "numpy": np.__version__}
    rows, info = [], {}
    for name, H in cases(args.n).items():
        info[name] = {"nodes": H.num_nodes, "edges": H.num_edges,
                      "sizes": sorted(set(H.edge_sizes().tolist()))}
        print(name, info[name], flush=True)
        for r in run_case(name, H):
            rows.append(r)
            print(f"  {r['quantity']:<30s} {r['library']:<12s} diff={r['max_abs_diff']:.3g} "
                  f"t={r['seconds']:.4f}s {r['note']}", flush=True)
    (ROOT / "benchmarks" / "agreement_results.json").write_text(
        json.dumps({"meta": meta, "cases": info, "rows": rows}, indent=2))


if __name__ == "__main__":
    main()
