"""Ensemble test of early-warning signals before the explosive collapse of simplicial contagion.

Protocol (fixed before running; do not tune after seeing results):
  * structure: random simplicial complex, N = 1000, <k1> = 20, <kD> = 6 (one fixed realization, seed 11);
  * dynamics: discrete-time simplicial SIS, mu = 0.05, lambda_D = 2.5, initial prevalence 50%;
  * ramp runs (R = 30): lambda decreases linearly 1.1 -> 0.4 over 400 segments of 5 steps;
    the analysed series is prevalence up to 90% of the collapse time (first prevalence < 0.05);
  * control runs (R = 30): lambda fixed at 1.1; each control is truncated to the length of the
    ramp run with the same index (pair-matched lengths);
  * indicators: rolling variance and lag-1 autocorrelation, window 50% of the series, Gaussian
    detrending with bandwidth 10%; trend statistic: Kendall tau;
  * performance: ROC AUC of tau (ramp = positive class) = P(tau_ramp > tau_control), with a
    2000-sample bootstrap 95% CI; also the fraction of ramps significant at p < 0.05 against
    99 AR(1) surrogates, and the same fraction for controls (false-positive rate).
Seeds: numpy SeedSequence(2026) spawned per run.
Output: benchmarks/ews_ensemble.json, paper/figures/fig_ews_roc.{pdf,png}
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

import HyperRD as hrd

N, MU, LAM_D, SEG, N_SEG, R = 1000, 0.05, 2.5, 5, 400, 30
ROOT = Path(__file__).resolve().parents[1]
IND = ("variance", "ac1")


def run(H, k1, k2, lams, rng):
    infected = list(rng.choice(N, N // 2, replace=False))
    prev = []
    for lam in lams:
        beta = {2: lam * MU / k1, 3: LAM_D * MU / k2}
        r = hrd.simulate_sis(H, beta, MU, infection="collective", method="discrete", t_max=SEG,
                             initial_infected=infected, seed=rng)
        prev.extend(r.prevalence[1:].tolist() + [0.0] * (SEG - (r.t.size - 1)))
        infected = [H.nodes[i] for i in np.flatnonzero(r.final_states == 1)]
        if not infected:
            break
    prev += [0.0] * (SEG * len(lams) - len(prev))
    return np.asarray(prev)


def auc(pos, neg):
    pos, neg = np.asarray(pos)[:, None], np.asarray(neg)[None, :]
    return float(((pos > neg) + 0.5 * (pos == neg)).mean())


def main():
    p1, p2 = hrd.rsc_probabilities(N, 20, 6)
    H = hrd.random_simplicial_complex(N, p1, p2, seed=11)
    sizes = H.edge_sizes()
    k1, k2 = 2 * (sizes == 2).sum() / N, 3 * (sizes == 3).sum() / N
    seeds = np.random.SeedSequence(2026).spawn(2 * R)
    ramp_l = np.linspace(1.1, 0.4, N_SEG)
    out = {"ramp": [], "control": []}
    for i in range(R):
        x = run(H, k1, k2, ramp_l, np.random.default_rng(seeds[i]))
        below = np.flatnonzero(x < 0.05)
        collapse = int(below[0]) if below.size else x.size
        L = int(0.9 * collapse)
        ews = hrd.early_warning_signals(x[:L], window=0.5, bandwidth=0.1, indicators=IND,
                                        n_surrogates=99, seed=int(seeds[i].generate_state(1)[0]))
        lam_c = float(np.repeat(ramp_l, SEG)[collapse - 1]) if collapse < x.size else float("nan")
        out["ramp"].append({"length": L, "collapse_step": collapse, "lambda_at_collapse": lam_c,
                            **{f"tau_{k}": ews.kendall_tau[k] for k in IND},
                            **{f"p_{k}": ews.p_values[k] for k in IND}})
        y = run(H, k1, k2, np.full(N_SEG, 1.1), np.random.default_rng(seeds[R + i]))[:L]
        ews0 = hrd.early_warning_signals(y, window=0.5, bandwidth=0.1, indicators=IND,
                                         n_surrogates=99, seed=int(seeds[R + i].generate_state(1)[0]))
        out["control"].append({"length": L, "collapsed": bool((y < 0.05).any()),
                               **{f"tau_{k}": ews0.kendall_tau[k] for k in IND},
                               **{f"p_{k}": ews0.p_values[k] for k in IND}})
        print(i, out["ramp"][-1], out["control"][-1], flush=True)

    rng = np.random.default_rng(0)
    summary = {}
    for k in IND:
        pos = np.array([r[f"tau_{k}"] for r in out["ramp"]])
        neg = np.array([r[f"tau_{k}"] for r in out["control"]])
        boot = [auc(rng.choice(pos, R), rng.choice(neg, R)) for _ in range(2000)]
        summary[k] = {
            "auc": auc(pos, neg), "auc_ci95": [float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))],
            "tau_ramp_median": float(np.median(pos)), "tau_control_median": float(np.median(neg)),
            "ramp_significant_frac": float(np.mean([r[f"p_{k}"] < 0.05 for r in out["ramp"]])),
            "control_significant_frac": float(np.mean([r[f"p_{k}"] < 0.05 for r in out["control"]])),
        }
    summary["lambda_at_collapse_median"] = float(np.nanmedian([r["lambda_at_collapse"] for r in out["ramp"]]))
    out["summary"] = summary
    print(json.dumps(summary, indent=2))
    (ROOT / "benchmarks" / "ews_ensemble.json").write_text(json.dumps(out, indent=2))

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.0))
    for ax, k, lab in zip(axes, IND, ("variance", "lag-1 autocorrelation")):
        pos = [r[f"tau_{k}"] for r in out["ramp"]]
        neg = [r[f"tau_{k}"] for r in out["control"]]
        bins = np.linspace(-1, 1, 21)
        ax.hist(neg, bins=bins, alpha=0.6, color="tab:blue", label="control (constant $\\lambda$)")
        ax.hist(pos, bins=bins, alpha=0.6, color="tab:red", label="ramp (towards collapse)")
        s = summary[k]
        ax.set_title(f"{lab}: AUC = {s['auc']:.2f} [{s['auc_ci95'][0]:.2f}, {s['auc_ci95'][1]:.2f}]", fontsize=9)
        ax.set_xlabel(r"Kendall $\tau$")
    axes[0].set_ylabel("runs")
    axes[0].legend(fontsize=7, frameon=False)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(ROOT / "paper" / "figures" / f"fig_ews_roc.{ext}", dpi=200)


if __name__ == "__main__":
    main()
