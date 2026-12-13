#!/usr/bin/env python3
"""The eigenspectrum of the spatial kernel K, and what it does to the sum it goes into.

READ-ONLY on `kernel_spectrum.npz`, written by
`research/studies/weight_families/src/kernel_spectrum.jl`. Nothing is simulated here.

    python3 research/studies/weight_families/report/plot_kernel_spectrum.py

K is a deterministic function of distance on a torus, so r_ij = r_ji forces K = K' and the
spectrum is REAL. That is the reason K is never a weight family on its own: a symmetric
matrix cannot produce chaos. What it contributes is structure, and the bottom row shows
that contribution arriving in the spectrum of the matrix that is actually used.

Periodic boundaries also make K block-circulant, so its eigenvalues are exactly the 2D DFT
of its first column, indexed by the wavevector (kx, ky). Panel C is that transform -- the
same numbers as panel B, but laid out so each eigenvalue sits at the spatial frequency of
its eigenvector, which is what makes the spectrum readable as a physical object.
"""
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

INK, INK2, GRID = "#0b0b0b", "#52514e", "#dcdcd8"
C1, C3, CR = "#00b894", "#0f8a6f", "#84b9f3"
plt.rcParams.update({"font.size": 8.5, "axes.titlesize": 9, "axes.labelsize": 8,
                     "text.color": INK, "figure.facecolor": "white",
                     "axes.edgecolor": INK2, "axes.linewidth": 0.7})
SIDE = 55


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    src = sys.argv[1] if len(sys.argv) > 1 else os.path.join(
        here, "..", "results", "weight_dist", "kernel_spectrum.npz")
    z = np.load(src)
    out_dir = os.path.join(here, "..", "results", "weight_dist")

    fig = plt.figure(figsize=(11.2, 7.0))
    gs = fig.add_gridspec(2, 3, height_ratios=[1, 1], hspace=0.42, wspace=0.30)

    # --- A: the kernel itself, as a function of distance
    ax = fig.add_subplot(gs[0, 0])
    for lam, c in ((1, C1), (3, C3)):
        row = z["row_lam%d" % lam]
        d = np.minimum(np.arange(SIDE), SIDE - np.arange(SIDE))
        o = np.argsort(d)
        ax.plot(d[o], row[o], "o-", color=c, ms=3, lw=1.2, label="λ = %d" % lam)
    ax.set_yscale("log"); ax.set_xlabel("distance along one axis (wraps at 27.5)")
    ax.set_ylabel("K  (unit rms)")
    ax.set_title("A. the kernel\n$K_{ij} \\propto e^{-r_{ij}/\\lambda}$, torus, zero diagonal")
    ax.legend(frameon=False, fontsize=7.5)

    # --- B: the spectrum, sorted. real, by construction
    ax = fig.add_subplot(gs[0, 1])
    for lam, c in ((1, C1), (3, C3)):
        ev = z["ev_lam%d" % lam]
        ax.plot(np.arange(1, len(ev) + 1), ev, lw=1.3, color=c, label="λ = %d" % lam)
    ax.axhline(0, color=INK2, lw=0.7, ls=":")
    ax.set_xscale("log")
    ax.set_xlabel("rank"); ax.set_ylabel("eigenvalue (real)")
    ev1 = z["ev_lam1"]
    ax.set_title("B. spectrum, sorted\nreal: $r_{ij}=r_{ji}\\Rightarrow K=K^{\\top}$")
    ax.annotate("ρ = %.1f,  2nd/1st = %.3f\n(top mode is not isolated)" % (ev1[0], ev1[1] / ev1[0]),
                xy=(1, ev1[0]), xytext=(1.6, ev1[0] * 1.55), fontsize=7.5, color=INK2,
                arrowprops=dict(arrowstyle="->", color=INK2, lw=0.6))
    ax.legend(frameon=False, fontsize=7.5, loc="upper right")

    # --- C: the same eigenvalues, placed at their wavevector
    ax = fig.add_subplot(gs[0, 2])
    dft = np.fft.fftshift(z["dft_lam1"])
    k = np.arange(SIDE) - SIDE // 2
    im = ax.imshow(dft, origin="lower", cmap="viridis",
                   extent=(k[0], k[-1], k[0], k[-1]))
    ax.set_xlabel("$k_y$"); ax.set_ylabel("$k_x$")
    ax.set_title("C. eigenvalue at each wavevector\n2D DFT of K's first column")
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cb.ax.tick_params(labelsize=7, colors=INK2)

    # --- D,E: the spectrum of the matrix K is actually used in
    for i, (cval, ttl) in enumerate([("0p0", "D. random only, c = 0"),
                                     ("0p05", "E. + spatial, c = 0.05  (the corpus)")]):
        ax = fig.add_subplot(gs[1, i])
        ev = z["sum_c%s" % cval]
        ax.scatter(ev[:, 0], ev[:, 1], s=1.4, color=CR if i == 0 else "#00b894",
                   alpha=0.45, lw=0)
        th = np.linspace(0, 2 * np.pi, 400)
        ax.plot(np.cos(th), np.sin(th), color=INK, lw=0.9)
        top = ev[np.argmax(np.hypot(ev[:, 0], ev[:, 1]))]
        ax.plot(top[0], top[1], "o", mfc="none", mec="#d6336c", ms=9, mew=1.4)
        ax.set_xlim(-1.15, 1.15); ax.set_ylim(-1.15, 1.15); ax.set_aspect("equal")
        ax.set_xlabel("Re λ / ρ"); ax.set_ylabel("Im λ / ρ")
        ax.set_title("%s\nleading λ = %.3f %+.3fi" % (ttl, top[0], top[1]))

    # --- F: the text that makes the bottom row mean something
    ax = fig.add_subplot(gs[1, 2]); ax.axis("off")
    ax.text(0, 1.0, "Why 5% of the variance is not a small perturbation", fontsize=9,
            va="top", color=INK)
    ax.text(0, 0.90,
            "W = √(1−c)·R + √c·K, mixed at equal mean-square,\n"
            "so c is the fraction of weight budget that is spatial.\n\n"
            "ρ(R) = 55.9   (random, unit rms, ≈ √N)\n"
            "ρ(K) = 303.9  (kernel, unit rms)\n\n"
            "At c = 0.05 the kernel contributes\n"
            "    √0.05 × 303.9 = 68.0\n"
            "against the random part's\n"
            "    √0.95 × 55.9 = 54.5\n\n"
            "so the structured term already sets the radius:\n"
            "ρ goes 55.9 → 70.1 and the leading eigenvalue is\n"
            "pulled onto the real axis (Im/ρ = 0.014 from 0.705).\n\n"
            "K's power sits in a few modes, so its ρ is large\n"
            "relative to its Frobenius norm — which is why c is\n"
            "swept and λ held fixed. Past c ≈ 0.05 the structured\n"
            "mode owns the spectrum, the network saturates above\n"
            "g*_eig, and there is no g*_MLE to find.",
            fontsize=7.2, va="top", color=INK2, linespacing=1.38, family="monospace")

    for ax in fig.get_axes():
        ax.tick_params(labelsize=7, colors=INK2)
        if ax.get_title():
            ax.grid(True, color=GRID, lw=0.5, alpha=0.5); ax.set_axisbelow(True)

    fig.suptitle("The spatial kernel K: its spectrum, and what it does to the sum — "
                 "55 × 55 torus, N = 3025", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.955))
    p = os.path.join(out_dir, "kernel_spectrum.png")
    fig.savefig(p, dpi=165)
    print("wrote", os.path.normpath(p))


if __name__ == "__main__":
    main()
