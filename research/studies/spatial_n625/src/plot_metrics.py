#!/usr/bin/env python3
"""Metric comparisons across the five families of the N = 625 corpus.

READ-ONLY on `results/spatial_n625/metrics/`. Figures go to `plots/metrics/`.

    python3 research/studies/spatial_n625/src/plot_metrics.py
    python3 research/studies/spatial_n625/src/plot_metrics.py --group dimension

Every panel is one metric; the two columns are the two drives, never pooled -- an
autonomous network below g*_eig has no activity at all while a driven one does, so mixing
them would average a measurement with a non-measurement. One line per family, coloured as
in the eigenvalue figures, drawn against the NORMALIZED gain u so that families with very
different absolute landmarks (g*_eig runs 0.43 to 0.98 here) are compared at the same point
in their own transition. Thin lines are realizations, the heavy line is their rung-wise
median, and a hollow marker means some realizations had no value at that rung.
"""
import argparse
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sp625 import (FAMILIES, DRIVES, INK, INK2, PLOTS, load, by_family_rung,  # noqa: E402
                   style)

# (metric set, metric, quantity, M, y label, log y?)
GROUPS = {
    "dimension": [
        ("basic",    "pr_cov",    "pr",           625, "D  (covariance PR)",        True),
        ("basic",    "pr_pear",   "pr",           625, "D  (correlation PR)",       True),
        ("svca",     "svca",      "slope",        625, "SVCA spectrum slope",       False),
        ("svca",     "svca",      "n_reliable",   625, "reliable SVCA components",  True),
        ("scaleDep", "corr_dim",  "d_corr_slope", 625, "$D_{corr}$  (r → 0 slope)", False),
        ("scaleDep", "sdpr",      "d_pr_limit",   625, "$D_{PR}(r → 0)$",           True),
    ],
    "entropy": [
        ("entropy", "entropy_all", "rqa_entr",  625, "recurrence entropy",      False),
        ("entropy", "entropy_all", "mpe_mf_1",  625, "multiscale perm. entropy, τ=1", False),
        ("entropy", "entropy_all", "mpe_mf_2",  625, "multiscale perm. entropy, τ=2", False),
        ("entropy", "entropy_all", "n_active",  625, "active neurons",          False),
    ],
}


def panel(ax, rows, drive, ylab, logy):
    any_data = False
    for fam, param, label, col in FAMILIES:
        sel = [r for r in rows if r["family"] == fam and r["drive"] == drive]
        if not sel:
            continue
        # thin per-realization lines
        for real in sorted({r["realization"] for r in sel}):
            rs = sorted([r for r in sel if r["realization"] == real and r["finite"]],
                        key=lambda r: r["rung"])
            if len(rs) > 1:
                ax.plot([r["u"] for r in rs], [r["value"] for r in rs],
                        "-", color=col, lw=0.6, alpha=0.25, zorder=2)
        pts = [p for p in by_family_rung(rows, fam, drive) if np.isfinite(p[1])]
        if not pts:
            continue
        any_data = True
        u = [p[0] for p in pts]; v = [p[1] for p in pts]
        ax.plot(u, v, "-", color=col, lw=1.9, label=label, zorder=5)
        full = [(a, b) for a, b, n, nn in pts if nn == 0]
        part = [(a, b) for a, b, n, nn in pts if nn > 0]
        if full:
            ax.plot([a for a, _ in full], [b for _, b in full], "o", color=col,
                    ms=3.4, mew=0, zorder=6)
        if part:   # hollow = some realizations had no value at this rung
            ax.plot([a for a, _ in part], [b for _, b in part], "o", mfc="white",
                    mec=col, ms=4.4, mew=1.1, zorder=6)
    if logy and any_data:
        ax.set_yscale("log")
    ax.set_ylabel(ylab, fontsize=8)
    style(ax, xlabel=None)
    return any_data


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--group", default="all", choices=["all"] + sorted(GROUPS))
    args = ap.parse_args()
    os.makedirs(PLOTS, exist_ok=True)
    groups = sorted(GROUPS) if args.group == "all" else [args.group]

    for gname in groups:
        specs = GROUPS[gname]
        loaded = []
        for mset, metric, qty, M, ylab, logy in specs:
            rows = load(mset, metric, qty, M=M)
            if rows:
                loaded.append((rows, ylab, logy, qty))
            else:
                print("  (skipped %s/%s: no rows)" % (mset, qty))
        if not loaded:
            print("no data for group %s" % gname); continue

        fig, axes = plt.subplots(len(loaded), 2, figsize=(11.0, 2.5 * len(loaded)),
                                 squeeze=False, sharex=True)
        for i, (rows, ylab, logy, qty) in enumerate(loaded):
            for j, drive in enumerate(DRIVES):
                ok = panel(axes[i][j], rows, drive, ylab if j == 0 else "", logy)
                if i == 0:
                    axes[i][j].set_title(drive, fontsize=10,
                                         color="#0f4a96" if j == 0 else "#f47230")
                if j == 1:
                    axes[i][j].tick_params(labelleft=False)
                    axes[i][j].set_ylabel("")
                    axes[i][j].sharey(axes[i][0])
                if not ok:
                    axes[i][j].text(0.5, 0.5, "no data", transform=axes[i][j].transAxes,
                                    ha="center", color=INK2, fontsize=9)
        for j in range(2):
            axes[-1][j].set_xlabel("normalized gain  u = (g − g*_eig) / (g*_MLE − g*_eig)",
                                   fontsize=8.5)
        axes[0][0].legend(frameon=False, fontsize=7, loc="upper left", ncol=1)
        fig.suptitle("%s metrics across the five families — N = 625, M = 625\n"
                     "blue dashed: u = 0, linear instability.   red dashed: u = 1, chaos "
                     "onset.   hollow marker: some realizations had no value there."
                     % gname.capitalize(), fontsize=10.5)
        fig.tight_layout(rect=(0, 0, 1, 1 - 0.055 * 6 / len(loaded)))
        out = os.path.join(PLOTS, "%s_vs_u.png" % gname)
        fig.savefig(out, dpi=160)
        print("wrote", os.path.normpath(out))


if __name__ == "__main__":
    main()
