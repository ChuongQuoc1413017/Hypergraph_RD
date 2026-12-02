"""Reproduce the bistability of simplicial contagion (Iacopini et al., Nat. Commun. 10, 2485, 2019).

Stationary prevalence of the simplicial SIS model on a random simplicial
complex as a function of the rescaled pairwise infectivity
lambda = beta_1 <k_1> / mu, for lambda_Delta = beta_Delta <k_Delta> / mu in {0, 2.5}.
Simulations start from a small (1%) and a large (40%) seed; the gap between
the two branches for lambda_Delta = 2.5 is the bistable region predicted by
mean-field theory (lines). Output: paper/figures/fig_simplicial_bistability.{pdf,png}
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import HyperRD as hrd

N, K1, K2, MU, T, RUNS = 500, 20, 6, 0.05, 600, 5
OUT = Path(__file__).resolve().parents[1] / "paper" / "figures"


def stationary(H, lam, lam_d, k1, k2, init, seed):
    beta = {2: lam * MU / k1, 3: lam_d * MU / k2}
    vals = []
    for child in np.random.SeedSequence(seed).spawn(RUNS):
        r = hrd.contagion.sis(H, beta, MU, infection="collective", method="discrete", t_max=T,
                             initial_infected=init, seed=np.random.default_rng(child))
        if r.t[-1] == T:  # quasi-stationary state: average over surviving runs only
            vals.append(r.prevalence[-100:].mean())
    return float(np.mean(vals)) if vals else 0.0


def mean_field(lam, lam_d):
    """Homogeneous MF fixed points: 0 = -rho + lam rho (1-rho) + lam_d rho^2 (1-rho)."""
    # non-trivial roots of lam_d rho^2 + (lam - lam_d) rho + (1 - lam) = 0 (after dividing by rho)
    a, b, c = -lam_d, lam_d - lam, lam - 1
    if lam_d == 0:
        return max(0.0, 1 - 1 / lam) if lam > 0 else 0.0
    disc = b * b - 4 * a * c
    if disc < 0:
        return 0.0
    roots = sorted(((-b - np.sqrt(disc)) / (2 * a), (-b + np.sqrt(disc)) / (2 * a)))
    stable = max(roots)
    return stable if stable > 0 else 0.0


def main():
    p1, p2 = hrd.generators.simplicial_probabilities(N, K1, K2)
    H = hrd.generators.simplicial(N, p1, p2, seed=2019)
    sizes = H.edge_sizes()
    k1, k2 = 2 * (sizes == 2).sum() / N, 3 * (sizes == 3).sum() / N
    print(H, f"<k1>={k1:.2f} <kD>={k2:.2f}")
    lams = np.linspace(0.2, 1.6, 15)
    fig, ax = plt.subplots(figsize=(4.6, 3.4))
    for lam_d, color in ((0.0, "tab:blue"), (2.5, "tab:red")):
        for init, marker in ((0.01, "o"), (0.40, "s")):
            ys = [stationary(H, lam, lam_d, k1, k2, init, seed=int(100 * lam) + int(10 * lam_d)) for lam in lams]
            ax.plot(lams, ys, marker, mfc="none" if init < 0.1 else color, color=color, ms=5,
                    label=fr"$\lambda_\Delta={lam_d}$, $\rho_0={init:.0%}$".replace("%", r"\%"))
        grid = np.linspace(0.2, 1.6, 300)
        ax.plot(grid, [mean_field(x, lam_d) for x in grid], "-", color=color, lw=1, alpha=0.6,
                label="mean field (upper branch)" if lam_d else None)
    ax.set_xlabel(r"$\lambda = \beta_1\langle k_1\rangle/\mu$")
    ax.set_ylabel(r"stationary prevalence $\rho^*$")
    ax.legend(fontsize=7, frameon=False)
    fig.tight_layout()
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"fig_simplicial_bistability.{ext}", dpi=200)
    print("saved", OUT / "fig_simplicial_bistability.png")


if __name__ == "__main__":
    main()
