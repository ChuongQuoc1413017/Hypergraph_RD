"""Measured residuals of the analytical conditions used to verify HyperRD (Table 3 of the paper).

Each check states a condition that must hold exactly (or within a sampling bound) and reports the
measured residual on a fixed instance. The same conditions are asserted in ``tests/``; this script
reports the numbers instead of pass/fail.

Instances: R = random simplicial complex, N = 300, <k1> = 20, <k_Delta> = 6 (seed 7);
K_n = complete hypergraph with one edge on n = 6 nodes; small hand-made hypergraphs where stated.

Usage: python benchmarks/validation_report.py
Output: benchmarks/validation_results.json
"""

from __future__ import annotations

import json
from pathlib import Path

import networkx as nx
import numpy as np

import HyperRD as hrd
from HyperRD.centrality import _PRESETS

ROOT = Path(__file__).resolve().parents[1]


def inf(x) -> float:
    return float(np.max(np.abs(np.asarray(x))))


def main() -> None:
    R = hrd.generators.simplicial(300, k1=20, k2=6, seed=7)
    n_R = R.num_nodes
    one = np.ones(n_R)
    d = R.degree_array(weighted=True)
    out = []

    def add(group, condition, instance, residual, bound):
        out.append({"group": group, "condition": condition, "instance": instance,
                    "residual": float(residual), "bound": float(bound), "holds": bool(residual <= bound)})

    # ------------------------------------------------------------------ operators
    for kind in ("combinatorial", "clique", "random_walk"):
        add("operators", f"||L 1||_inf = 0 ({kind})", "R", inf(hrd.linalg.laplacian(R, kind=kind) @ one), 1e-10)
    Ln = hrd.linalg.normalized_laplacian(R).toarray()
    add("operators", "||L_norm D^{1/2} 1||_inf = 0", "R", inf(Ln @ np.sqrt(d)), 1e-10)
    add("operators", "||L - L^T||_inf = 0 (normalized)", "R", inf(Ln - Ln.T), 1e-12)
    ev = np.linalg.eigvalsh(Ln)
    add("operators", "spec(L_norm) in [0, 1]", "R", max(0.0, -ev.min(), ev.max() - 1), 1e-10)
    for dd in (1, 2):
        add("operators", f"||L^({dd}) 1||_inf = 0", "R", inf(hrd.linalg.generalized_laplacian(R, dd) @ one), 1e-10)
    G2 = nx.Graph([tuple(m) for m in R.edges.values() if len(m) == 2])
    G2.add_nodes_from(R.nodes)
    ref = nx.laplacian_matrix(G2, nodelist=R.nodes).toarray()
    add("operators", "L^(1) = L(graph of 2-edges)", "R", inf(hrd.linalg.generalized_laplacian(R, 1).toarray() - ref), 0)
    M = hrd.MultilayerHypergraph({"a": hrd.Hypergraph([[0, 1, 2]]), "b": hrd.Hypergraph([[2, 3]])})
    S = M.supra_laplacian(omega=0.5).toarray()
    add("operators", "supra-Laplacian: S 1 = 0, S = S^T", "two layers", max(inf(S.sum(1)), inf(S - S.T)), 1e-12)

    # ------------------------------------------------------------------ random walks
    pi = hrd.walks.stationary(hrd.walks.transition_matrix(R, "zhou"))
    k = R.degree_array()
    add("random walks", "Zhou walk: pi_i = d_i / sum_j d_j", "R", inf(pi - k / k.sum()), 1e-8)
    n = 6
    K = hrd.Hypergraph([list(range(n))])
    P = hrd.walks.transition_matrix(K, "carletti")
    T = hrd.walks.mfpt(P)
    off = T[~np.eye(n, dtype=bool)]
    add("random walks", "K_n: T_ij = n - 1 (i != j), T_ii = n", "K_6",
        max(inf(off - (n - 1)), inf(np.diag(T) - n)), 1e-9)
    add("random walks", "K_n: entropy rate = log2(n - 1)", "K_6",
        abs(hrd.walks.entropy_rate(P) - np.log2(n - 1)), 1e-12)

    # ------------------------------------------------------------------ structure
    comps = sorted(sorted(c) for c in hrd.algorithms.components(R))
    ref = sorted(sorted(c) for c in nx.connected_components(hrd.algorithms.clique(R)))
    add("structure", "components = components of clique expansion (NetworkX)", "R", float(comps != ref), 0)
    loc = hrd.metrics.local_clustering(R)
    nxc = nx.clustering(hrd.algorithms.clique(R))
    add("structure", "local clustering = NetworkX on clique expansion", "R", inf([loc[v] - nxc[v] for v in R.nodes]),
        1e-12)
    S = hrd.generators.edge_swap(R, 2000, seed=1)
    add("structure", "edge swap preserves degree and size sequences", "R, 2000 swaps",
        max(inf(S.degree_array() - R.degree_array()), inf(np.sort(S.edge_sizes()) - np.sort(R.edge_sizes()))), 0)
    rng = np.random.default_rng(0)
    deg = rng.integers(1, 6, 60)
    tot = int(deg.sum())
    sizes = [3] * (tot // 3) + ([tot % 3] if tot % 3 else [])
    C = hrd.generators.configuration(deg, sizes, seed=2)
    add("structure", "configuration model: k_i = target, |e| = target", "60 nodes",
        max(inf(C.degree_array() - deg), inf(np.sort(C.edge_sizes()) - np.sort(sizes))), 0)

    # ------------------------------------------------------------------ centralities
    Hreg = hrd.Hypergraph([[0, 1, 2], [1, 2, 3], [2, 3, 0], [3, 0, 1]])
    add("centrality", "HEC uniform on a regular uniform hypergraph: x_i = 1/N", "3-regular, N = 4",
        inf(np.array(list(hrd.centrality.h_eigenvector(Hreg).values())) - 0.25), 1e-8)
    B = R.incidence_matrix()
    worst = 0.0
    for preset in ("linear", "log-exp", "max"):
        f, g, phi, psi = _PRESETS[preset]
        xd, yd = hrd.centrality.nonlinear_eigenvector(R, preset, return_edges=True, tol=1e-12, max_iter=5000)
        x, y = np.array(list(xd.values())), np.array(list(yd.values()))
        gx, py = g(B @ f(y)), psi(B.T @ phi(x))
        worst = max(worst, inf(x - gx / gx.sum()) / x.max(), inf(y - py / py.sum()) / y.max())
    add("centrality", "NEC: x = g(B f(y))/|.|, y = psi(B^T phi(x))/|.| (3 presets, relative)", "R", worst, 1e-5)

    # ------------------------------------------------------------------ dynamics
    Hk = hrd.Hypergraph([[0, 1], [0, 1, 2], [1, 2, 3]])
    th = np.array([0.1, 0.7, -0.4, 1.3])
    res = hrd.sync.kuramoto(Hk, 0.0, {2: 1.0, 3: 1.0}, theta0=th, t_max=1e-6, dt=1e-6, normalize=False,
                            record_every=1)
    brute = np.zeros(4)
    for e in Hk.edges.values():
        e = list(e)
        for i in e:
            brute[i] += np.sin(sum(th[j] for j in e if j != i) - (len(e) - 1) * th[i])
    add("dynamics", "Kuramoto RHS = brute-force evaluation of Eq. (kuramoto)", "3 edges",
        inf((res.theta[1] - th) / 1e-6 - brute), 1e-4)
    sir = hrd.contagion.sir(R, {2: 0.05, 3: 0.2}, 0.1, infection="collective", initial_infected=0.05, t_max=200,
                            seed=3)
    add("dynamics", "SIR: S + I + R = N at every event", "R", inf(sir.S + sir.I + sir.R - n_R), 0)
    add("dynamics", "SIR: S non-increasing, R non-decreasing", "R",
        max(0, np.diff(sir.S).max(), -np.diff(sir.R).min()), 0)
    Ht = hrd.Hypergraph([[0, 1, 2]])
    beta, trials, hits = 0.3, 20000, 0
    rng = np.random.default_rng(0)
    for _ in range(trials):
        r = hrd.contagion.sir(Ht, beta, 0.0, method="discrete", t_max=1, initial_infected=[1, 2], seed=rng)
        hits += r.final_states[Ht.node_index[0]] == 1
    p = 1 - (1 - beta) ** 2
    add("dynamics", "discrete step: P(S->I) = 1 - (1 - beta)^2 (bound: 3 standard errors)", "20000 trials",
        abs(hits / trials - p), 3 * np.sqrt(p * (1 - p) / trials))
    for label, Hx, init, kernel, beta, mu, exact in (
            ("Gillespie, edge {0,1}, node 1 infected: P(0 infected) = beta/(beta+mu)",
             hrd.Hypergraph([[0, 1]]), [1], "linear", 0.7, 0.5, 0.7 / 1.2),
            ("Gillespie, triangle, collective, nodes 1,2 infected: P(0 infected) = beta/(beta+2mu)",
             hrd.Hypergraph([[0, 1, 2]]), [1, 2], "collective", 0.8, 0.3, 0.8 / 1.4)):
        rng, runs, hits = np.random.default_rng(0), 4000, 0
        for _ in range(runs):
            r = hrd.contagion.sir(Hx, beta, mu, infection=kernel, initial_infected=init, t_max=1e9, seed=rng)
            hits += r.final_states[Hx.node_index[0]] == 2
        add("dynamics", label + " (bound: 4 standard errors)", f"{runs} runs", abs(hits / runs - exact),
            4 * np.sqrt(exact * (1 - exact) / runs))
    from HyperRD.dynamics.contagion import _SumTree

    rng = np.random.default_rng(1)
    mism = draws = 0
    for size in (3, 100, 5000):
        rates = rng.random(size) * (rng.random(size) < 0.6)
        rates[0] = 1.0
        tree, cum = _SumTree(rates), np.cumsum(rates)
        for u in rng.random(20000) * rates.sum():
            draws += 1
            mism += tree.sample(u) != min(int(np.searchsorted(cum, u, side="right")), size - 1)
    add("dynamics", "sum-tree event selection = cumulative-sum search (mismatches)", f"{draws} draws", mism, 0)

    # ------------------------------------------------------------------ analysis
    worst = 0.0
    for rho in (0.0, 0.6, 0.9):
        rng = np.random.default_rng(1)
        x = rng.standard_normal(4000)
        y = rho * x + np.sqrt(1 - rho**2) * rng.standard_normal(4000)
        worst = max(worst, abs(hrd.info.mi(x, y, base=np.e) + 0.5 * np.log(1 - rho**2)))
    add("analysis", "KSG: I = -0.5 ln(1 - rho^2) (nats), rho in {0, 0.6, 0.9}", "n = 4000", worst, 0.04)

    # ------------------------------------------------------------------ solver consistency
    # exact (Gillespie) ensemble vs individual-based mean field on a dense hypergraph, where the
    # mean-field closure is expected to be accurate; 8 runs, stationary average over t in [20, 30]
    D = hrd.generators.random(200, {2: 0.15, 3: 0.004}, seed=2)
    tau_c = hrd.contagion.threshold(D)
    consistency = []
    for factor in (1.5, 2.0, 3.0, 5.0):
        beta, mu = factor * tau_c * 0.5, 0.5
        ens = hrd.contagion.ensemble(D, "SIS", n_runs=8, beta=beta, mu=mu, t_max=30.0, initial_infected=0.3,
                                     seed=5, t_grid=np.linspace(0, 30, 61))
        sim = float(ens["mean"][-21:].mean())
        sd = float(ens["std"][-21:].mean()) if "std" in ens else float("nan")
        _, rho = hrd.contagion.mean_field_sis(D, beta, mu, rho0=0.3, t_max=30.0)
        consistency.append({"beta_over_threshold": factor, "gillespie": sim, "std_between_runs": sd,
                            "mean_field": float(rho[-1].mean())})
        print(f"beta = {factor} beta_c: Gillespie {sim:.4f} (sd {sd:.4f})  mean field {rho[-1].mean():.4f}")

    (ROOT / "benchmarks" / "validation_results.json").write_text(
        json.dumps({"conditions": out, "gillespie_vs_mean_field": consistency}, indent=2))
    for r in out:
        print(f"{'ok ' if r['holds'] else 'FAIL'} {r['group']:<12s} {r['residual']:9.2e} <= {r['bound']:8.1e}  "
              f"{r['condition']}  [{r['instance']}]")


if __name__ == "__main__":
    main()
