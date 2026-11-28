"""Early-warning signals before the explosive collapse of higher-order contagion.

Simplicial SIS (lambda_Delta = 2.5) on a random simplicial complex starts in
the endemic state; the pairwise infectivity lambda is slowly decreased past
the fold (saddle-node) of the bistable region, where prevalence collapses
abruptly. We test whether the generic indicators of critical slowing down
(rolling variance and lag-1 autocorrelation of the detrended prevalence)
rise before the collapse, against (i) AR(1) surrogates and (ii) a
stationary control run at constant lambda.

Output: paper/figures/fig_ews_collapse.{pdf,png}
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import HyperRD as hrd

N, MU, LAM_D, SEG = 1000, 0.05, 2.5, 5
OUT = Path(__file__).resolve().parents[1] / "paper" / "figures"


def ramp(H, k1, k2, lams, seed):
    """Run SIS with a piecewise-constant lambda schedule, carrying the state across segments."""
    rng = np.random.default_rng(seed)
    infected = list(rng.choice(N, N // 2, replace=False))
    prev = []
    for lam in lams:
        beta = {2: lam * MU / k1, 3: LAM_D * MU / k2}
        r = hrd.simulate_sis(H, beta, MU, infection="collective", method="discrete", t_max=SEG,
                             initial_infected=infected, seed=rng)
        prev.extend(r.prevalence[1:].tolist() + [0.0] * (SEG - (r.t.size - 1)))
        infected = [H.nodes[i] for i in np.flatnonzero(r.final_states == 1)]
        if not infected:
            prev.extend([0.0] * SEG * (len(lams) - len(prev) // SEG))
            break
    return np.asarray(prev[: SEG * len(lams)])


def main():
    p1, p2 = hrd.rsc_probabilities(N, 20, 6)
    H = hrd.random_simplicial_complex(N, p1, p2, seed=11)
    sizes = H.edge_sizes()
    k1, k2 = 2 * (sizes == 2).sum() / N, 3 * (sizes == 3).sum() / N
    n_seg = 400
    lams = np.linspace(1.1, 0.4, n_seg)
    x = ramp(H, k1, k2, lams, seed=5)
    t = np.arange(x.size)
    lam_t = np.repeat(lams, SEG)
    collapse = int(np.argmax(x < 0.05))
    print(f"collapse at step {collapse}, lambda = {lam_t[collapse]:.3f}")
    pre = x[: int(0.9 * collapse)]  # analyse only data well before the transition
    ews = hrd.early_warning_signals(pre, window=0.5, detrending="gaussian", bandwidth=0.1,
                                    indicators=("variance", "ac1"), n_surrogates=199, seed=1)
    control = ramp(H, k1, k2, np.full(n_seg, 1.1), seed=6)[: pre.size]
    ews0 = hrd.early_warning_signals(control, window=0.5, indicators=("variance", "ac1"), n_surrogates=199, seed=2)
    print("ramp   :", {k: (round(v["tau"], 3), round(v["p"], 3)) for k, v in ews.summary().items()})
    print("control:", {k: (round(v["tau"], 3), round(v["p"], 3)) for k, v in ews0.summary().items()})

    fig, axes = plt.subplots(3, 1, figsize=(4.6, 5.6), sharex=True)
    axes[0].plot(t, x, lw=0.6, color="0.3")
    axes[0].plot(t[: pre.size], ews.trend, color="tab:red", lw=1)
    axes[0].axvline(collapse, color="k", ls=":", lw=1)
    axes[0].set_ylabel("prevalence")
    sec = axes[0].secondary_xaxis("top", functions=(lambda s: np.interp(s, t, lam_t),
                                                   lambda l: np.interp(l, lam_t[::-1], t[::-1])))
    sec.set_xlabel(r"$\lambda$")
    for ax, key, lab in ((axes[1], "variance", "variance"), (axes[2], "ac1", "lag-1 autocorr.")):
        ax.plot(t[: pre.size], ews.indicators[key], color="tab:red",
                label=fr"ramp ($\tau$={ews.kendall_tau[key]:.2f}, p={ews.p_values[key]:.3f})")
        ax.plot(t[: pre.size], ews0.indicators[key], color="tab:blue", alpha=0.7,
                label=fr"control ($\tau$={ews0.kendall_tau[key]:.2f})")
        ax.axvline(collapse, color="k", ls=":", lw=1)
        ax.set_ylabel(lab)
        ax.legend(fontsize=6.5, frameon=False, loc="upper left")
    axes[2].set_xlabel("time step")
    fig.tight_layout()
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"fig_ews_collapse.{ext}", dpi=200)
    print("saved", OUT / "fig_ews_collapse.png")


if __name__ == "__main__":
    main()
