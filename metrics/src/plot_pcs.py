#!/usr/bin/env python3
"""Scatter the first three PCs of recorded trajectories.

READ-ONLY on `metrics/results/sweep_1_12/pcs/`, which `metrics/src/pca_project.jl` writes.
No trajectory is opened here and nothing is simulated.

    python3 metrics/src/plot_pcs.py                         # alpha x gain grid, autonomous
    python3 metrics/src/plot_pcs.py --drive driven
    python3 metrics/src/plot_pcs.py --gains 4,10,14 --realization 1

Read the percentage in each panel title before reading the panel. It is the variance the
three PCs actually contain, and it is not a detail: on this corpus it runs from 76% at the
g*_MLE rung, where the attractor really is nearly three-dimensional and the picture is the
thing, down to 1.3% at the most chaotic rung, where the same picture is a shadow of a
D ~ 750 cloud and its roundness means nothing. A collapsed recording has no variance at all
and its panel is left empty rather than drawn as a dot at the origin.

Points are colored by time, so a closed loop reads as a loop and a slow drift reads as a
color gradient across the cloud -- which a monochrome scatter cannot distinguish.
"""
import argparse
import csv
import os
import sys
from collections import defaultdict

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401  (registers the 3d projection)

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "..", "..", "studies", "common"))
from paths import REPO  # noqa: E402

INK, INK2 = "#0b0b0b", "#52514e"
plt.rcParams.update({
    "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 7.5,
    "text.color": INK, "figure.facecolor": "white",
})

DEFAULT_PCS = os.path.join(REPO, "metrics", "results", "sweep_1_12", "pcs")


def load_index(pcs_dir, drive, realization):
    with open(os.path.join(pcs_dir, "pcs_index.csv")) as fh:
        rows = [r for r in csv.DictReader(fh)
                if r["drive"] == drive and int(r["realization"]) == realization]
    if not rows:
        raise SystemExit("no rows for drive=%s realization=%d" % (drive, realization))
    return rows


def panel(ax, pcs_dir, row, show_axes_label):
    z = np.load(os.path.join(pcs_dir, "scores", row["rec_id"] + ".npz"))
    S, explained = z["scores"], z["explained"]
    frac = float(row["pc_var_sum"])
    ax.set_title("%s\ng = %.3f   %.1f%% var" % (row["label"], float(row["g"]), 100 * frac),
                 fontsize=7.5)
    if frac <= 0 or not np.isfinite(S).all() or S.std() == 0:
        ax.text2D(0.5, 0.5, "collapsed", ha="center", va="center",
                  transform=ax.transAxes, color=INK2, fontsize=8)
        ax.set_axis_off()
        return
    t = np.linspace(0, 1, S.shape[1])
    ax.scatter(S[0], S[1], S[2], c=t, cmap="viridis", s=1.1, alpha=0.55, linewidths=0)
    ax.tick_params(labelsize=5.5, pad=0)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.set_major_locator(plt.MaxNLocator(3))
    if show_axes_label:
        ax.set_xlabel("PC1", labelpad=-6)
        ax.set_ylabel("PC2", labelpad=-6)
        ax.set_zlabel("PC3", labelpad=-6)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pcs-dir", default=DEFAULT_PCS)
    ap.add_argument("--drive", default="autonomous", choices=["autonomous", "driven"])
    ap.add_argument("--realization", type=int, default=None,
                    help="default: the lowest realization present for this drive")
    ap.add_argument("--gains", default="1,4,10,14,18",
                    help="comma-separated gain_index values, one column each")
    ap.add_argument("--out", default=None, help="output png (default: <pcs-dir>/figures/)")
    args = ap.parse_args()

    if args.realization is None:
        with open(os.path.join(args.pcs_dir, "pcs_index.csv")) as fh:
            args.realization = min(int(r["realization"]) for r in csv.DictReader(fh)
                                   if r["drive"] == args.drive)
    rows = load_index(args.pcs_dir, args.drive, args.realization)
    gains = [int(g) for g in args.gains.split(",")]
    by = defaultdict(dict)
    for r in rows:
        by[float(r["alpha"])][int(r["gain_index"])] = r
    alphas = sorted(by)

    fig = plt.figure(figsize=(2.5 * len(gains), 2.6 * len(alphas)))
    for i, a in enumerate(alphas):
        for j, gi in enumerate(gains):
            ax = fig.add_subplot(len(alphas), len(gains), i * len(gains) + j + 1,
                                 projection="3d")
            r = by[a].get(gi)
            if r is None:
                ax.set_axis_off()
                continue
            panel(ax, args.pcs_dir, r, show_axes_label=(i == len(alphas) - 1 and j == 0))
            if j == 0:
                ax.text2D(-0.18, 0.5, r"$\alpha$ = %g" % a, transform=ax.transAxes,
                          rotation=90, va="center", fontsize=10)

    fig.suptitle("First three PCs of the trajectory — %s, realization %d, N = 3000"
                 % (args.drive, args.realization), fontsize=11)
    fig.text(0.5, 0.005, "color: time, early to late. the %% in each title is the variance "
                         "these three PCs hold — read it before reading the shape.",
             ha="center", fontsize=7, color=INK2)
    fig.tight_layout(rect=(0.01, 0.02, 1, 0.975))

    out = args.out or os.path.join(args.pcs_dir, "figures",
                                   "pc3_%s_r%02d.png" % (args.drive, args.realization))
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out, dpi=170)
    print("wrote", out)


if __name__ == "__main__":
    main()
