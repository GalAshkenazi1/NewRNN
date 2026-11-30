#!/usr/bin/env python3
"""Figures for study 3.

alpha is an ordered quantity, so it is mapped to a perceptually uniform ramp (dark = heavy tails)
rather than to categorical hues, and every line is directly labelled at its right end so identity
never rests on colour alone. Surface, ink and grid match the rest of this project's figures.

Usage: python3 plots.py
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FixedLocator, FuncFormatter

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(os.path.dirname(HERE), "results")
OUT = os.path.join(RES, "figures")

INK, INK2, INK3 = "#0b0b0b", "#52514e", "#8a8984"
SURFACE, GRID = "#fcfcfb", "#e3e2dd"
PUB = "#eb6834"          # the published rule, the thing under question
BAND = "#2a78d6"

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": INK3, "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": INK2, "ytick.color": INK2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False,
    "font.size": 9, "axes.titlesize": 10, "legend.frameon": False,
})

PUBLISHED = "thr=0 (published)"
CONSTANTS = [1e-4, 3e-4, 1e-3, 3e-3, 1e-2]


def alpha_colors(alphas):
    cm = matplotlib.colormaps["viridis"]
    return {a: cm(0.08 + 0.84 * i / max(1, len(alphas) - 1))
            for i, a in enumerate(sorted(alphas))}


def fig_plateau(d):
    """The robustness figure: does the answer depend on the threshold, or only on having one?"""
    med = d.pivot_table(index="alpha", columns="rule", values="ratio_eig", aggfunc="median")
    alphas = sorted(med.index)
    col = alpha_colors(alphas)

    fig, ax = plt.subplots(figsize=(8.4, 5.0))
    # The published rule has no threshold at all, so it cannot sit on a log axis. It is drawn in
    # its own margin at the left, separated by a break, rather than pretended to be at some x.
    x_pub = 3.0e-5
    xs = np.array(CONSTANTS)

    ends = {}
    for a in alphas:
        c = col[a]
        ys = np.array([med.loc[a, f"thr={v:g}"] for v in CONSTANTS])
        ax.plot(xs, ys, "-o", color=c, ms=4, lw=1.7, zorder=3)
        yp = med.loc[a, PUBLISHED]
        ax.plot([x_pub], [yp], marker="X", color=c, ms=8, zorder=4,
                markeredgecolor=SURFACE, markeredgewidth=0.8)
        ax.plot([x_pub, xs[0]], [yp, ys[0]], ":", color=c, lw=1.0, alpha=0.55, zorder=2)
        ends[a] = ys[-1]

    # The high-alpha curves converge, so their right-hand labels would overlap. Push them apart
    # by the minimum needed and draw a leader to the true endpoint, rather than let them stack.
    span = max(ends.values()) - min(ends.values())
    gap = 0.052 * span
    lab = sorted(ends.items(), key=lambda kv: kv[1])
    placed = []
    for a, y in lab:
        y_adj = y if not placed else max(y, placed[-1][1] + gap)
        placed.append((a, y_adj))
    for a, y_adj in placed:
        c, y = col[a], ends[a]
        ax.annotate(f"α={a:g}", (xs[-1], y_adj), xytext=(9, 0),
                    textcoords="offset points", color=c, fontsize=8.5,
                    va="center", fontweight="medium")
        if abs(y_adj - y) > 1e-9:
            ax.plot([xs[-1], xs[-1] * 1.085], [y, y_adj], "-", color=c, lw=0.7,
                    alpha=0.6, zorder=2, clip_on=False)

    ax.axvspan(xs[0] * 0.78, xs[-1] * 1.28, color=BAND, alpha=0.05, zorder=0)
    ax.axvline(x_pub * 2.6, color=INK3, lw=0.9, ls=(0, (4, 3)), zorder=1)
    ax.set_xscale("log")
    ax.set_xlim(1.6e-5, 2.4e-2)
    ax.set_xlabel("threshold a probe must clear before its sign counts  (Lyapunov units)")
    ax.set_ylabel("chaos onset,  median  $g^*_{MLE}\\,/\\,g^*_{eig}$")
    ax.set_title("Raising the threshold moves the answer once, then stops\n"
                 "the plateau spans a 100× range of thresholds; only 'no threshold' sits apart",
                 loc="left", color=INK)

    t = [1e-4, 3e-4, 1e-3, 3e-3, 1e-2]
    ax.xaxis.set_major_locator(FixedLocator([x_pub] + t))
    ax.xaxis.set_minor_locator(FixedLocator([]))
    ax.xaxis.set_major_formatter(FuncFormatter(
        lambda v, _: "none\n(published)" if v < 6e-5 else f"{v:g}"))
    ax.tick_params(axis="x", pad=4)
    ax.set_xmargin(0)
    fig.subplots_adjust(right=0.9)

    p = os.path.join(OUT, "onset_vs_threshold.png")
    fig.savefig(p, dpi=170, bbox_inches="tight")
    plt.close(fig)
    return p


def fig_claims(d):
    """What the correction does to the two claims Q2 actually makes."""
    c = "thr=0.001"
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.4))
    specs = [
        ("ratio_eig", "$g^*_{MLE}\\,/\\,g^*_{eig}$",
         "Chaos starts above the eigenvalue criterion", None),
        ("ratio_mass", "$g^*_{MLE}\\,/\\,g^*_{eigenmass}$",
         "The eigen-mass criterion as a stand-in for chaos onset", 1.0),
    ]
    for ax, (col, ylab, title, ref) in zip(axes, specs):
        med = d.pivot_table(index="alpha", columns="rule", values=col, aggfunc="median")
        a = np.array(sorted(med.index))
        yp = np.array([med.loc[x, PUBLISHED] for x in a])
        yn = np.array([med.loc[x, c] for x in a])
        ax.plot(a, yp, "-X", color=PUB, ms=7, lw=1.8, label="published (no threshold)")
        ax.plot(a, yn, "-o", color=BAND, ms=5, lw=1.8, label="resolved sign, thr = 1e-3")
        ax.fill_between(a, yp, yn, color=BAND, alpha=0.09, zorder=0)
        if ref is not None:
            ax.axhline(ref, color=INK3, lw=1.0, ls=(0, (4, 3)), zorder=1)
            ax.annotate("equal", (a[-1], ref), xytext=(4, 4), textcoords="offset points",
                        color=INK2, fontsize=8)
        ax.set_xlabel("α  (tail index; 2 = Gaussian)")
        ax.set_ylabel(ylab)
        ax.set_title(title, loc="left", color=INK)
        ax.legend(loc="best", fontsize=8.5)
    fig.suptitle("Both headline claims shift, and both shift upward", x=0.007, ha="left",
                 color=INK, fontsize=11, y=1.02)
    p = os.path.join(OUT, "claims_shift.png")
    fig.savefig(p, dpi=170, bbox_inches="tight")
    plt.close(fig)
    return p


def main():
    os.makedirs(OUT, exist_ok=True)
    d = pd.read_csv(os.path.join(RES, "crossings.csv"))
    for p in (fig_plateau(d), fig_claims(d)):
        print("wrote", p)


if __name__ == "__main__":
    main()
