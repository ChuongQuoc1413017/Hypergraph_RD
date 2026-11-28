"""Group size and segregation in the hypergraph Schelling model.

Protocol (fixed before running; do not tune after seeing results):
  * structures: uniform random hypergraphs with N = 1000 nodes, edge size k in {2, 3, 4, 6} and
    m = 6N/k edges (mean of 6 edge memberships per node); one realization per k; plus a control
    "3 -> pairs": the pairwise projection (clique expansion) of the k = 3 hypergraph, which contains
    exactly the same co-member pairs but evaluates satisfaction pair by pair;
  * agents: two labels with 450 agents each, 100 vacant nodes;
  * dynamics: SchellingModel with tolerance tau in {0.1, 0.2, ..., 0.9}, 200 000 update steps
    (about 222 attempted moves per agent), recorded every 5000 steps;
  * observables at the end of each run: pair homophily h, the fraction of same-label pairs among
    labelled co-member pairs (counted with multiplicity over the structure's own edges), the
    fraction of dissatisfied agents and the number of moves;
  * repetitions: 5 per (structure, tau), different label assignments and update sequences.
Part B (designed after Part A showed that, for uniform edge sizes, the fraction rule depends on the
hypergraph only through its pairwise projection; fixed before Part B was run):
  * rule="majority": an edge is favourable when at least half of the co-members share the agent's
    label; G(v) is the fraction of favourable edges;
  * structures: the k = 3 and k = 6 hypergraphs of Part A and their pairwise projections (on pairs
    the two rules coincide, so the projections are the pairwise counterparts);
  * everything else as in Part A.
Seeds: numpy SeedSequence(2027) (Part A) and SeedSequence(2028) (Part B) spawned per run; structure
seeds 31 + k.
Usage: python examples/05_schelling_group_size.py [--plot-only]
Output: benchmarks/schelling_phase.json, paper/figures/fig_schelling.{pdf,png}
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

import HyperRD as hrd

N, D, GROUP, STEPS, REC, R = 1000, 6, 450, 200_000, 5000, 5
TAUS = np.round(np.arange(0.1, 0.95, 0.1), 2)
ROOT = Path(__file__).resolve().parents[1]


def structures() -> dict[str, hrd.Hypergraph]:
    out = {}
    for k in (2, 3, 4, 6):
        out[str(k)] = hrd.uniform_random_hypergraph(N, k, D * N // k, seed=31 + k)
    G = hrd.clique_expansion(out["3"])
    P = hrd.Hypergraph()
    P.add_nodes_from(out["3"].nodes)
    P.add_edges_from([tuple(e) for e in G.edges()])
    out["3 -> pairs"] = P
    G6 = hrd.clique_expansion(out["6"])
    P6 = hrd.Hypergraph()
    P6.add_nodes_from(out["6"].nodes)
    P6.add_edges_from([tuple(e) for e in G6.edges()])
    out["6 -> pairs"] = P6
    return out


def pair_homophily(model: hrd.SchellingModel) -> float:
    same = tot = 0
    for e in model._edges:
        lab = model.labels[e]
        lab = lab[lab != hrd.dynamics.schelling.VACANT]
        if lab.size >= 2:
            _, c = np.unique(lab, return_counts=True)
            same += int((c * (c - 1)).sum())
            tot += int(lab.size * (lab.size - 1))
    return same / tot if tot else float("nan")


def sweep(S, names, rule, entropy, t0):
    seeds = iter(np.random.SeedSequence(entropy).spawn(len(names) * TAUS.size * R))
    rows = []
    for name in names:
        H = S[name]
        for tau in TAUS:
            for r in range(R):
                model = hrd.SchellingModel(H, [GROUP, GROUP], float(tau), seed=np.random.default_rng(next(seeds)),
                                           rule=rule)
                h0 = pair_homophily(model)
                res = model.run(n_iter=STEPS, record_every=REC)
                rows.append({"structure": name, "rule": rule, "tau": float(tau), "run": r, "h0": h0,
                             "h": pair_homophily(model), "unhappy": res.unhappy_fraction[-1],
                             "moves": res.moves, "converged": res.converged})
            sel = [x for x in rows if x["structure"] == name and x["tau"] == float(tau)]
            print(f"{rule:>8s} {name:>10s} tau={tau:.1f} h={np.mean([x['h'] for x in sel]):.3f} "
                  f"unhappy={np.mean([x['unhappy'] for x in sel]):.3f} "
                  f"moves={np.mean([x['moves'] for x in sel]):8.0f}  [{time.perf_counter() - t0:6.0f}s]", flush=True)
    return rows


def summary(rows, name, rule, key):
    sel = [[x[key] for x in rows if x["structure"] == name and x["rule"] == rule and x["tau"] == t] for t in TAUS]
    return np.array([np.mean(v) for v in sel]), np.array([np.std(v) for v in sel])


def main() -> None:
    S = structures()
    t0 = time.perf_counter()
    rows = sweep(S, ["2", "3", "4", "6", "3 -> pairs"], "fraction", 2027, t0)
    rows += sweep(S, ["3", "6", "6 -> pairs"], "majority", 2028, t0)
    meta = {"N": N, "mean_memberships": D, "group": GROUP, "steps": STEPS, "runs": R,
            "edges": {k: H.num_edges for k, H in S.items()}, "hyperrd": hrd.__version__}
    (ROOT / "benchmarks" / "schelling_phase.json").write_text(json.dumps({"meta": meta, "runs": rows}, indent=2))
    plot(rows)


def plot(rows) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.6))
    col = {"2": "k", "3": "C0", "4": "C1", "6": "C3"}
    mk = {"2": "o", "3": "s", "4": "^", "6": "D"}

    def curve(ax, name, rule, key, label, dashed=False):
        m, sd = summary(rows, name, rule, key)
        base = name.split()[0]
        ax.errorbar(TAUS, m, yerr=sd, fmt=mk[base] + ("--" if dashed else "-"), color=col[base], ms=3.5, lw=1.1,
                    capsize=2, label=label, mfc="white" if dashed else col[base])

    for name in ("2", "3", "4", "6"):
        curve(axes[0], name, "fraction", "h", f"$k={name}$")
        curve(axes[1], name, "fraction", "unhappy", f"$k={name}$")
    curve(axes[0], "3 -> pairs", "fraction", "h", "$k=3$, projected", dashed=True)
    curve(axes[1], "3 -> pairs", "fraction", "unhappy", "$k=3$, projected", dashed=True)
    curve(axes[2], "3", "majority", "h", "$k=3$, majority")
    curve(axes[2], "6", "majority", "h", "$k=6$, majority")
    curve(axes[2], "3 -> pairs", "fraction", "h", "$k=3$, projected", dashed=True)
    curve(axes[2], "6 -> pairs", "majority", "h", "$k=6$, projected", dashed=True)
    h0 = np.mean([x["h0"] for x in rows])
    for ax in (axes[0], axes[2]):
        ax.axhline(h0, color="0.6", lw=0.8, ls=":")
        ax.set_ylabel("pair homophily $h$")
    axes[1].set_ylabel("dissatisfied fraction")
    for ax, t in zip(axes, ("(a) fraction rule", "(b) fraction rule", "(c) majority rule")):
        ax.set_xlabel(r"tolerance $\tau$")
        ax.set_title(t, fontsize=8)
    axes[0].legend(frameon=False, fontsize=6, loc="upper left")
    axes[2].legend(frameon=False, fontsize=6)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(ROOT / "paper" / "figures" / f"fig_schelling.{ext}", dpi=200)


if __name__ == "__main__":
    import sys

    if "--plot-only" in sys.argv:  # redraw the figure from benchmarks/schelling_phase.json
        plot(json.loads((ROOT / "benchmarks" / "schelling_phase.json").read_text())["runs"])
    else:
        main()
