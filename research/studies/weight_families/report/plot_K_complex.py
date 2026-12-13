#!/usr/bin/env python3
"""Eigenvalues of the spatial kernel K on the complex plane.

READ-ONLY on `kernel_spectrum.npz` (research/studies/weight_families/src/kernel_spectrum.jl).

K is a deterministic function of distance on a torus, so r_ij = r_ji forces K = K' and
every eigenvalue is real. On the complex plane that is a LINE, not a cloud -- which is
the whole content of the figure, and the reason K is never a weight family on its own:
a real spectrum cannot produce chaos.

    python3 research/studies/weight_families/report/plot_K_complex.py
"""
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

INK, INK2, GRID = "#0b0b0b", "#52514e", "#dcdcd8"
plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
                     "text.color": INK, "figure.facecolor": "white",
                     "axes.edgecolor": INK2, "axes.linewidth": 0.7})


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    src = sys.argv[1] if len(sys.argv) > 1 else os.path.join(
        here, "..", "results", "weight_dist", "kernel_spectrum.npz")
    z = np.load(src)

    fig, axes = plt.subplots(2, 1, figsize=(8.6, 6.4), sharex=True,
                             gridspec_kw=dict(height_ratios=[1.35, 1], hspace=0.16))

    for lam, col, mk in ((1, "#00b894", "o"), (3, "#0f4a96", "s")):
        ev = z["ev_lam%d" % lam]                 # real, by construction
        rho = np.abs(ev).max()

        axes[0].scatter(ev, np.zeros_like(ev), s=18, marker=mk, facecolors="none",
                        edgecolors=col, linewidths=0.8, alpha=0.55,
                        label="λ = %d   (ρ = %.1f, %d eigenvalues)" % (lam, rho, ev.size))
        axes[1].hist(ev, bins=160, color=col, alpha=0.55, lw=0, label="λ = %d" % lam)

    axes[0].axhline(0, color=INK2, lw=0.6, zorder=0)
    axes[0].axvline(0, color=INK2, lw=0.6, ls=":", zorder=0)
    axes[0].set_ylim(-60, 60)                    # ±60 on an axis whose Re span is ~870:
    axes[0].set_ylabel("Im λ")                   # if any Im were nonzero it would show here
    axes[0].set_title("Eigenvalues of the spatial kernel K on the complex plane\n"
                      "55 × 55 torus, N = 3025, unit rms")
    axes[0].legend(frameon=False, fontsize=8, loc="upper left")
    axes[0].text(0.985, 0.08,
                 "every eigenvalue is exactly real:  max |Im λ| = 0\n"
                 "K is a function of distance, so $r_{ij}=r_{ji}$ and $K=K^{\\top}$",
                 transform=axes[0].transAxes, ha="right", fontsize=8, color=INK2)

    axes[1].set_yscale("log")
    axes[1].set_xlabel("Re λ")
    axes[1].set_ylabel("count")
    axes[1].set_title("the same eigenvalues, as a density along the real axis", fontsize=9)
    axes[1].legend(frameon=False, fontsize=8)

    for ax in axes:
        ax.tick_params(labelsize=8, colors=INK2)
        ax.grid(True, color=GRID, lw=0.5, alpha=0.6)
        ax.set_axisbelow(True)

    fig.text(0.5, 0.012,
             "A real spectrum cannot produce chaos, which is why K is only ever ADDED to a "
             "random matrix rather than used as a weight family on its own.",
             ha="center", fontsize=8, color=INK2)
    fig.tight_layout(rect=(0, 0.035, 1, 1))
    p = os.path.join(here, "..", "results", "weight_dist", "K_complex_plane.png")
    fig.savefig(p, dpi=170)
    print("wrote", os.path.normpath(p))


if __name__ == "__main__":
    main()
