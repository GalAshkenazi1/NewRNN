#!/usr/bin/env python3
"""Figures for study 1.

The two arms are distinguished by hue AND line style, and each is directly labelled, so identity
never rests on colour alone. Palette matches the rest of this project's figures.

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
import sys as _sys
def _research_common():
    """research/common/, found by walking up to the Project.toml that marks the repo root.

    Counting `..` is what broke on both previous reorganizations: the hop is different for
    a pipeline stage, an active study and a closed one, and a file that moves one level
    starts importing from somewhere that happens to exist. A marker search cannot drift.
    """
    import os as _os
    p = _os.path.dirname(_os.path.abspath(__file__))
    while p != _os.path.dirname(p):
        if _os.path.isfile(_os.path.join(p, "Project.toml")):
            return _os.path.join(p, "research", "common")
        p = _os.path.dirname(p)
    raise RuntimeError("no Project.toml above %s" % __file__)
_sys.path.insert(0, _research_common())   # see research/common/paths.py
from paths import study as _study   # repo-relative paths; see studies/common/paths.py
RES = os.path.join(os.path.dirname(HERE), "results")
OUT = os.path.join(RES, "figures")

C1, C2 = "#2a78d6", "#eb6834"
INK, INK2, INK3 = "#0b0b0b", "#52514e", "#8a8984"
SURFACE, GRID = "#fcfcfb", "#e3e2dd"
ARM = {"fixed": (C1, "-", "fixed start"), "fresh": (C2, "--", "fresh start per gain")}

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": INK3, "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": INK2, "ytick.color": INK2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False,
    "font.size": 9, "axes.titlesize": 10, "legend.frameon": False,
})


def log_ticks(ax, lo, hi):
    t = [c for c in [0.7, 0.8, 0.9, 1.0, 1.2, 1.5, 2.0, 2.5, 3.0] if lo <= c <= hi]
    ax.xaxis.set_major_locator(FixedLocator(t))
    ax.xaxis.set_minor_locator(FixedLocator([]))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))


def fig_curves(df):
    alphas = sorted(df.alpha.unique())
    ncol = min(3, len(alphas))
    nrow = int(np.ceil(len(alphas) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.2 * ncol, 3.0 * nrow), squeeze=False)
    for ax in axes.flat:
        ax.set_visible(False)
    for i, al in enumerate(alphas):
        ax = axes[i // ncol][i % ncol]
        ax.set_visible(True)
        sa = df[df.alpha == al]
        for arm, (col, ls, lab) in ARM.items():
            s = sa[sa.arm == arm]
            if not len(s):
                continue
            for _, g in s.groupby("realization"):
                g = g.sort_values("v")
                ax.plot(g.v, g.mle, color=col, ls=ls, lw=0.9, alpha=0.35)
            med = s.groupby("gain_index").agg(v=("v", "median"), m=("mle", "median")).sort_values("v")
            ax.plot(med.v, med.m, color=col, ls=ls, lw=2.0, label=lab, solid_capstyle="round")
        ax.axhline(0, color=INK3, lw=1.0)
        ax.axvline(1.0, color=INK3, lw=1.0, alpha=0.8)
        ax.set_xscale("log")
        log_ticks(ax, max(0.65, sa.v.min()), sa.v.max())
        ax.set_title(f"$\\alpha$ = {al:g}", loc="left", color=INK)
        if i % ncol == 0:
            ax.set_ylabel("largest Lyapunov exponent")
        if i // ncol == nrow - 1:
            ax.set_xlabel("$v = g/g^*_{eig}$")
    h, l = axes[0][0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.0))
    fig.suptitle("Same network, same gains — only the initial condition rule differs",
                 x=0.012, ha="left", y=1.045, fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.985])
    p = os.path.join(OUT, "curves_by_alpha.png")
    fig.savefig(p, dpi=170, bbox_inches="tight")
    plt.close(fig)
    return p


def fig_rates(C, q2_path):
    alphas = sorted(C.alpha.unique())
    x = np.arange(len(alphas))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11.6, 4.2))
    for i, arm in enumerate(["fixed", "fresh"]):
        col, _, lab = ARM[arm]
        for ax, field, ttl in ((a1, "bends", "has a downward step"),
                               (a2, "not_mono", "crosses zero more than once")):
            vals = [100 * C[(C.alpha == a) & (C.arm == arm)][field].mean() for a in alphas]
            ax.bar(x + (i - 0.5) * 0.38, vals, 0.34, color=col, label=lab,
                   edgecolor=SURFACE, linewidth=2)
    if os.path.isfile(q2_path):
        u2 = pd.read_csv(q2_path)
        base = u2.groupby("alpha").not_mono.mean().mul(100)
        y = [base.get(a, np.nan) for a in alphas]
        a2.plot(x, y, color=INK2, ls=":", lw=2, marker="s", ms=5, label="Q2 (fresh start, 1350 nets)")
    for ax, ttl in ((a1, "Curves with a downward step"), (a2, "Curves that cross zero twice")):
        ax.set_xticks(x); ax.set_xticklabels([f"{a:g}" for a in alphas])
        ax.set_xlabel("tail index $\\alpha$"); ax.set_ylabel("% of curves")
        ax.set_title(ttl, loc="left", color=INK); ax.legend(loc="upper right")
    fig.suptitle("Does the bend survive holding the initial condition fixed?",
                 x=0.008, ha="left", y=1.03, fontsize=11)
    fig.tight_layout()
    p = os.path.join(OUT, "bend_rate_by_arm.png")
    fig.savefig(p, dpi=170, bbox_inches="tight")
    plt.close(fig)
    return p


def main():
    os.makedirs(OUT, exist_ok=True)
    df = pd.read_csv(os.path.join(RES, "curves.csv"))
    made = [fig_curves(df)]
    cs = os.path.join(RES, "curve_summary.csv")
    if os.path.isfile(cs):
        q2 = _study("q2_critical_gain", "v2",
                                          "results", "q2v2_mle_20261102T120953", "units.csv")
        made.append(fig_rates(pd.read_csv(cs), q2))
    print("figures -> " + "\n            ".join(made))


if __name__ == "__main__":
    main()
