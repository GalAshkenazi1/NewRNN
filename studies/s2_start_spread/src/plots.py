#!/usr/bin/env python3
"""Figures for study 2.

Gain is an ordered quantity, so it gets a single-hue light-to-dark ramp rather than categorical
colours; alpha is the x-axis throughout. Usage: python3 plots.py
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(os.path.dirname(HERE), "results")
OUT = os.path.join(RES, "figures")

# one hue, light -> dark, for an ordered variable (the gain)
RAMP = ["#c6dbf2", "#8cbbe6", "#4f94d6", "#2a78d6", "#17508f"]
INK, INK2, INK3 = "#0b0b0b", "#52514e", "#8a8984"
SURFACE, GRID = "#fcfcfb", "#e3e2dd"
ACCENT = "#eb6834"

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": INK3, "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": INK2, "ytick.color": INK2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False,
    "font.size": 9, "axes.titlesize": 10, "legend.frameon": False,
})


def fig_spread(C):
    """THE headline figure: the start-attributable SD of the exponent, against alpha.

    Plots `sd_start` = sqrt(var_total - var_measurement), not the raw spread: the 9 exponents
    would scatter even if the start made no difference, and that floor varies with alpha, so the
    raw number would be biased differently at each point on this x-axis.
    """
    vs = sorted(C.v.unique())
    fig, ax = plt.subplots(figsize=(7.8, 4.4))
    for i, v in enumerate(vs):
        s = C[np.isclose(C.v, v)].groupby("alpha").sd_start.median()
        col = RAMP[min(i, len(RAMP) - 1)]
        lab = f"v = {v:g}" + ("  (control)" if v < 1 else "")
        ax.plot(s.index, s.values, color=col, lw=2.0, marker="o", ms=5, label=lab,
                solid_capstyle="round")
        ax.annotate(f"v={v:g}", (s.index[0], s.values[0]), xytext=(-30, 0),
                    textcoords="offset points", color=col, va="center", fontsize=8)
    ax.set_yscale("symlog", linthresh=1e-5)
    ax.set_xlabel("tail index $\\alpha$   (2 = Gaussian, 1 = heaviest tails)")
    ax.set_ylabel("start-attributable SD of the exponent")
    ax.set_title("How much of the exponent is decided by where the trajectory started?",
                 loc="left", color=INK)
    ax.legend(loc="upper right")
    fig.tight_layout()
    p = os.path.join(OUT, "sd_start_vs_alpha.png")
    fig.savefig(p, dpi=170, bbox_inches="tight")
    plt.close(fig)
    return p


def fig_split(C):
    """The number that decides the anchor: where g*_MLE does not exist."""
    above = C[C.v > 1.0]
    if not len(above):
        return None
    s = above.groupby("alpha").sign_split.mean().mul(100)
    fig, ax = plt.subplots(figsize=(7.4, 4.2))
    ax.bar(np.arange(len(s)), s.values, 0.62, color=ACCENT, edgecolor=SURFACE, linewidth=2)
    for i, v in enumerate(s.values):
        if v > 0:
            ax.annotate(f"{v:.0f}%", (i, v), xytext=(0, 4), textcoords="offset points",
                        ha="center", color=INK2, fontsize=8)
    ax.set_xticks(np.arange(len(s)))
    ax.set_xticklabels([f"{a:g}" for a in s.index])
    ax.set_xlabel("tail index $\\alpha$")
    ax.set_ylabel("% of (network, gain) cells")
    ax.set_title("Cells where some starts give chaos and others give order\n"
                 "— there g*_MLE is not a property of the network", loc="left", color=INK)
    fig.tight_layout()
    p = os.path.join(OUT, "sign_split_vs_alpha.png")
    fig.savefig(p, dpi=170, bbox_inches="tight")
    plt.close(fig)
    return p


def fig_raw(df):
    """Every measured exponent, so the spread is visible rather than summarised."""
    alphas = sorted(df.alpha.unique())
    vs = sorted(df.v.unique())
    ncol = min(len(vs), 5)
    fig, axes = plt.subplots(1, ncol, figsize=(3.3 * ncol, 3.6), squeeze=False, sharey=True)
    for i, v in enumerate(vs[:ncol]):
        ax = axes[0][i]
        s = df[np.isclose(df.v, v)]
        for j, al in enumerate(alphas):
            y = s[s.alpha == al].mle.to_numpy()
            ax.scatter(np.full(len(y), al) + np.random.uniform(-0.015, 0.015, len(y)), y,
                       s=7, color=RAMP[min(i, len(RAMP) - 1)], alpha=0.55, linewidths=0)
        ax.axhline(0, color=INK3, lw=1.0)
        ax.set_title(f"v = {v:g}" + ("  (control)" if v < 1 else ""), loc="left", color=INK)
        ax.set_xlabel("$\\alpha$")
        if i == 0:
            ax.set_ylabel("largest Lyapunov exponent")
    fig.suptitle("Every run: 9 starting states per network, per gain",
                 x=0.006, ha="left", y=1.04, fontsize=11)
    fig.tight_layout()
    p = os.path.join(OUT, "all_runs.png")
    fig.savefig(p, dpi=170, bbox_inches="tight")
    plt.close(fig)
    return p


def main():
    os.makedirs(OUT, exist_ok=True)
    df = pd.read_csv(os.path.join(RES, "runs.csv"))
    made = [fig_raw(df)]
    cs = os.path.join(RES, "cells.csv")
    if os.path.isfile(cs):
        C = pd.read_csv(cs)
        made.append(fig_spread(C))
        sp = fig_split(C)
        if sp:
            made.append(sp)
    print("figures -> " + "\n            ".join(m for m in made if m))


if __name__ == "__main__":
    main()
