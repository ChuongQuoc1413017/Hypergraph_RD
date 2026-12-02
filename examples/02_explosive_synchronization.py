"""Abrupt synchronization and hysteresis from triadic coupling (Skardal & Arenas, Commun. Phys. 3, 218, 2020).

Adiabatic forward/backward sweeps of the pairwise coupling sigma_1 for
triadic coupling sigma_2 in {0, 8} on a random simplicial complex with
Lorentzian natural frequencies. Pairwise-only coupling gives a continuous
transition; strong triadic coupling produces an abrupt transition with a
hysteresis loop. Output: paper/figures/fig_explosive_sync.{pdf,png}
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import HyperRD as hrd

N = 300
OUT = Path(__file__).resolve().parents[1] / "paper" / "figures"


def main():
    p1, p2 = hrd.generators.simplicial_probabilities(N, 20, 6)
    H = hrd.generators.simplicial(N, p1, p2, seed=7)
    rng = np.random.default_rng(3)
    omega = np.clip(0.5 * rng.standard_cauchy(N), -15, 15)  # Lorentzian, width Delta = 0.5
    s1 = np.linspace(0.0, 3.0, 21)
    fig, ax = plt.subplots(figsize=(4.6, 3.4))
    for s2, color in ((0.0, "tab:blue"), (8.0, "tab:red")):
        kw = dict(t_transient=30, t_measure=20, dt=0.05)
        theta_sync = np.zeros(N) + 0.01 * rng.standard_normal(N)
        fwd = hrd.sync.sweep(H, omega, [{2: s, 3: s2} for s in s1], seed=1, **kw)
        bwd = hrd.sync.sweep(H, omega, [{2: s, 3: s2} for s in s1[::-1]], theta0=theta_sync, seed=2, **kw)
        ax.plot(s1, fwd, "o-", color=color, ms=4, lw=1, label=fr"$\sigma_2={s2:g}$ forward")
        ax.plot(s1[::-1], bwd, "s--", mfc="none", color=color, ms=4, lw=1, label=fr"$\sigma_2={s2:g}$ backward")
        print(f"sigma2={s2}: forward R={np.round(fwd, 2)}\n           backward R={np.round(bwd[::-1], 2)}")
    ax.set_xlabel(r"pairwise coupling $\sigma_1$")
    ax.set_ylabel(r"order parameter $R$")
    ax.legend(fontsize=7, frameon=False)
    fig.tight_layout()
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"fig_explosive_sync.{ext}", dpi=200)
    print("saved", OUT / "fig_explosive_sync.png")


if __name__ == "__main__":
    main()
