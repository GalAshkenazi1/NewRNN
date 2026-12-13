#!/usr/bin/env python3
"""The ENTRY distribution of W0, next to the spectrum it produces.

    python3 research/studies/weight_families/report/plot_weight_dist.py

Written to answer one question: the signed log-normal spectrum and its metrics sit on top
of the Gaussian ones, so is the sampler secretly drawing Gaussians?

It is not, and this figure is the evidence. The left column is the law the entries are
drawn from; the right column is the spectrum of the matrix built from them. At sigma = 1
the two columns disagree completely -- the entries are nothing like Gaussian (kurtosis 46
against 3, one entry at 63 sigma against 5.1) while the spectra are indistinguishable.
That is the circular law's universality, which asks only for iid entries with zero mean
and finite variance and does not care what else is true of them.

The control is the sigma row: the SAME sampler at sigma = 2 leaves the disc visibly. A
code path that had collapsed to a Gaussian draw could not do that.

Reads `lognorm_check.npz` (entries + spectra, written by the check script); pass its path
as the only argument. Nothing is simulated here.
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

# house colours (research/studies/weight_families/report/cmpseries.py)
ROWS = [
    ("gauss",   "Gaussian",                      "#84b9f3"),
    ("ln1",     "signed log-normal  σ = 1",      "#f47230"),
    ("ln2",     "signed log-normal  σ = 2",      "#b4480f"),
    ("levy1p5", "α-stable  α = 1.5",             "#257de0"),
]


def main():
    src = sys.argv[1] if len(sys.argv) > 1 else "lognorm_check.npz"
    z = np.load(src)
    out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           "..", "results", "weight_dist")
    os.makedirs(out_dir, exist_ok=True)

    fig, axes = plt.subplots(len(ROWS), 3, figsize=(11.2, 2.45 * len(ROWS)))
    grid = np.linspace(-6, 6, 241)

    for i, (key, label, col) in enumerate(ROWS):
        w = z["w_" + key].astype(np.float64)       # already unit-rms
        ev = z["ev_" + key].astype(np.float64)     # already divided by rho

        # --- column 1: the bulk, linear axis, against a unit Gaussian
        ax = axes[i, 0]
        ax.hist(w, bins=grid, density=True, color=col, alpha=0.85, lw=0)
        ax.plot(grid, np.exp(-grid ** 2 / 2) / np.sqrt(2 * np.pi), color=INK,
                lw=1.1, ls="--", label="unit Gaussian")
        ax.set_xlim(-6, 6); ax.set_ylim(0, 1.15)
        ax.set_ylabel(label, fontsize=8.5)
        if i == 0:
            ax.set_title("entry law, bulk\n(each divided by its own rms)")
            ax.legend(frameon=False, fontsize=7, loc="upper right")

        # --- column 2: the tail, log density. this is where the families separate
        ax = axes[i, 1]
        ax.hist(np.abs(w), bins=np.logspace(-4, 2.2, 90), density=True,
                color=col, alpha=0.85, lw=0)
        g = np.logspace(-4, 2.2, 400)
        ax.plot(g, 2 * np.exp(-g ** 2 / 2) / np.sqrt(2 * np.pi), color=INK, lw=1.1, ls="--")
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xlim(1e-4, 160); ax.set_ylim(1e-7, 1e4)
        kurt = np.mean(w ** 4) / np.mean(w ** 2) ** 2
        ax.text(0.03, 0.06, "kurtosis %.1f\nmax %.0f rms" % (kurt, np.abs(w).max()),
                transform=ax.transAxes, fontsize=7.5, color=INK2, va="bottom")
        if i == 0:
            ax.set_title("entry law, tail\n|w| on log axes, Gaussian dashed")

        # --- column 3: the spectrum the above produces
        ax = axes[i, 2]
        ax.scatter(ev[:, 0], ev[:, 1], s=1.4, color=col, alpha=0.5, lw=0)
        th = np.linspace(0, 2 * np.pi, 400)
        ax.plot(np.cos(th), np.sin(th), color=INK, lw=0.9)
        ax.plot(0.5 * np.cos(th), 0.5 * np.sin(th), color=INK2, lw=0.7, ls=":")
        ax.set_xlim(-1.12, 1.12); ax.set_ylim(-1.12, 1.12); ax.set_aspect("equal")
        r = np.hypot(ev[:, 0], ev[:, 1])
        ax.text(0.02, 0.02, "%.0f%% inside ½ρ" % (100 * np.mean(r < 0.5)),
                transform=ax.transAxes, fontsize=7.5, color=INK2)
        if i == 0:
            ax.set_title("spectrum of W₀ ÷ ρ\nsolid: ρ.  dotted: ½ρ (circular law → 25%)")

        for ax in axes[i]:
            ax.tick_params(labelsize=7, colors=INK2)
            ax.grid(True, color=GRID, lw=0.5, alpha=0.6)
            ax.set_axisbelow(True)

    axes[-1, 0].set_xlabel("w / rms")
    axes[-1, 1].set_xlabel("|w| / rms")
    axes[-1, 2].set_xlabel("Re λ / ρ")

    fig.suptitle("The entry law and the spectrum it produces — N = 3025, one draw per row",
                 fontsize=11)
    fig.text(0.5, 0.030,
             "Gaussian and σ = 1 have completely different entry laws and the same spectrum:",
             ha="center", fontsize=7.5, color=INK2)
    fig.text(0.5, 0.013,
             "the circular law needs only iid entries, zero mean and finite variance. "
             "σ = 2 is the same sampler and leaves the disc — a Gaussian draw could not.",
             ha="center", fontsize=7.5, color=INK2)
    fig.tight_layout(rect=(0, 0.045, 1, 0.962))
    p = os.path.join(out_dir, "weight_dist_vs_spectrum.png")
    fig.savefig(p, dpi=165)
    print("wrote", os.path.normpath(p))


if __name__ == "__main__":
    main()
