#!/usr/bin/env python3
"""Spectrum of W = √(1−c)·R + √c·K on the complex plane, as c runs 0 → 1.

READ-ONLY on `c_sweep_spectra.npz` (research/studies/weight_families/src/c_sweep_spectra.jl).

    python3 research/studies/weight_families/report/plot_c_sweep.py

c is the fraction of synaptic weight budget carried by the distance kernel. At c = 0 the
spectrum is the circular law; at c = 1 it is K's, which is entirely real. The panels show
the handover, and the point is that it is NOT gradual in c: by c = 0.05 the leading
eigenvalue is already on the real axis and the bulk has already shrunk away from it.

Every panel is the SAME random matrix R, so differences across panels are the kernel
arriving, not a different draw. Each panel is divided by its own ρ (the raw radius runs
55.9 → 303.9, and a shared raw axis would show nothing but the last panel); ρ is printed
in each title, and the red circle marks the leading eigenvalue.
"""
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

INK, INK2, GRID = "#0b0b0b", "#52514e", "#dcdcd8"
plt.rcParams.update({"font.size": 8.5, "axes.titlesize": 9, "axes.labelsize": 8,
                     "text.color": INK, "figure.facecolor": "white",
                     "axes.edgecolor": INK2, "axes.linewidth": 0.7})
CORPUS = {0.01, 0.032, 0.05}


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    src = sys.argv[1] if len(sys.argv) > 1 else os.path.join(
        here, "..", "results", "weight_dist", "c_sweep_spectra.npz")
    z = np.load(src)
    cs = list(z["panels"])

    fig = plt.figure(figsize=(10.6, 12.0))
    gs = fig.add_gridspec(4, 3, height_ratios=[1, 1, 1, 0.85], hspace=0.38, wspace=0.26)
    cmap = plt.get_cmap("viridis")

    for i, c in enumerate(cs):
        ax = fig.add_subplot(gs[i // 3, i % 3])
        ev = z["c_" + ("%.3f" % c).replace(".", "p")]
        rho = np.hypot(ev[:, 0], ev[:, 1]).max()
        col = cmap(0.08 + 0.78 * np.sqrt(c))
        ax.scatter(ev[:, 0] / rho, ev[:, 1] / rho, s=1.3, color=col, alpha=0.45, lw=0)
        th = np.linspace(0, 2 * np.pi, 400)
        ax.plot(np.cos(th), np.sin(th), color=INK, lw=0.8)
        top = ev[np.argmax(np.hypot(ev[:, 0], ev[:, 1]))] / rho
        ax.plot(top[0], top[1], "o", mfc="none", mec="#d6336c", ms=9, mew=1.3)
        ax.set_xlim(-1.18, 1.18); ax.set_ylim(-1.18, 1.18); ax.set_aspect("equal")
        mark = "  ← corpus" if c in CORPUS else ""
        ax.set_title("c = %g%s\nρ = %.1f   |Im|/ρ = %.3f"
                     % (c, mark, rho, abs(top[1])), fontsize=8.5,
                     color="#d6336c" if c in CORPUS else INK)
        if i % 3 == 0:
            ax.set_ylabel("Im λ / ρ")
        if i // 3 == 2:
            ax.set_xlabel("Re λ / ρ")

    # --- the two summary curves, on a log-c axis
    cc = z["curve_c"]; m = cc > 0
    ax = fig.add_subplot(gs[3, 0:2])
    ax.plot(cc[m], z["curve_rho"][m], "o-", color="#00b894", ms=3.2, lw=1.3, label="ρ(W)")
    ax.axhline(z["curve_rho"][0], color=INK2, lw=0.8, ls="--",
               label="ρ at c = 0  (%.1f)" % z["curve_rho"][0])
    ax.set_xscale("log"); ax.set_xlabel("c   (fraction of weight budget that is spatial)")
    ax.set_ylabel("ρ(W)"); ax.legend(frameon=False, fontsize=7.5, loc="upper left")
    ax.set_title("spectral radius against c", fontsize=9)
    for cv in sorted(CORPUS):
        ax.axvline(cv, color="#d6336c", lw=0.7, ls=":")
    ax.text(0.052, ax.get_ylim()[0] + 0.06 * np.ptp(ax.get_ylim()),
            " corpus c", color="#d6336c", fontsize=7.5)

    ax = fig.add_subplot(gs[3, 2])
    ax.plot(cc[m], z["curve_im"][m], "o-", color="#d6336c", ms=3.2, lw=1.3)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("c"); ax.set_ylabel("|Im λ| / ρ  of the leading eigenvalue")
    ax.set_title("how fast the top mode\nbecomes real", fontsize=9)
    for cv in sorted(CORPUS):
        ax.axvline(cv, color="#d6336c", lw=0.7, ls=":")

    for ax in fig.get_axes():
        ax.tick_params(labelsize=7, colors=INK2)
        ax.grid(True, color=GRID, lw=0.5, alpha=0.55); ax.set_axisbelow(True)

    fig.suptitle("W = √(1−c)·R + √c·K  on the complex plane, c = 0 → 1\n"
                 "same random matrix in every panel, each divided by its own ρ   "
                 "(Gaussian R, λ = 1, N = 3025)", fontsize=11)
    fig.tight_layout(rect=(0, 0.004, 1, 0.945))
    p = os.path.join(here, "..", "results", "weight_dist", "c_sweep_complex_plane.png")
    fig.savefig(p, dpi=160)
    print("wrote", os.path.normpath(p))


if __name__ == "__main__":
    main()
