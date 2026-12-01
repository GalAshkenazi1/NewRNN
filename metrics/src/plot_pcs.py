#!/usr/bin/env python3
"""Scatter the first three PCs of recorded trajectories.

READ-ONLY on `metrics/results/sweep_1_12/pcs/`, which `metrics/src/pca_project.jl` writes.
No trajectory is opened here and nothing is simulated.

    python3 metrics/src/plot_pcs.py                         # alpha x gain grid, autonomous
    python3 metrics/src/plot_pcs.py --drive driven
    python3 metrics/src/plot_pcs.py --gains 4,10,14 --rank 2

Realizations are NOT numbered 1..6. They are the Q2 unit numbers that survived its
consistency rules, so alpha=1 carries {2,4,5,6,10,13} and alpha=1.25 carries {3,10,11,12,
13,14}. A single realization id therefore does not exist at every alpha -- `--rank k`
takes the k-th realization PRESENT at each alpha instead, which is what makes the grid
have a row for every alpha. Each row is then a different network, which is fine: the grid
compares shapes across alpha and gain, not one network across conditions.

Read the percentage in each panel title before reading the panel. It is the variance the
three PCs actually contain, and it is not a detail: on this corpus it runs from 76% at the
g*_MLE rung, where the attractor really is nearly three-dimensional and the picture is the
thing, down to 1.3% at the most chaotic rung, where the same picture is a shadow of a
D ~ 750 cloud and its roundness means nothing. A dead recording is left empty rather than drawn: below VAR_FLOOR the trajectory has
decayed to the origin and the "shape" is denormal dust magnified to fill the axes -- the
decaying transient at alpha=1.5, g*_eig renders as a confident curve on a 1e-7 axis and
reports 100% variance, which is true and meaningless.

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

# Below this total variance the recording is dead. The corpus splits cleanly here: the
# 10th percentile of total_var is 1e-27 and the 20th is 1.1, with nothing between, so the
# threshold is not a judgement call. Same value as the metrics' var_tol.
VAR_FLOOR = 1e-8


def load_index(pcs_dir, drive, rank):
    """The `rank`-th realization present at each alpha, one per alpha."""
    with open(os.path.join(pcs_dir, "pcs_index.csv")) as fh:
        rows = [r for r in csv.DictReader(fh) if r["drive"] == drive]
    if not rows:
        raise SystemExit("no rows for drive=%s" % drive)
    by_alpha = defaultdict(set)
    for r in rows:
        by_alpha[float(r["alpha"])].add(int(r["realization"]))
    chosen = {}
    for a, reals in by_alpha.items():
        rs = sorted(reals)
        if rank > len(rs):
            raise SystemExit("alpha %g has only %d realizations; --rank %d is out of range"
                             % (a, len(rs), rank))
        chosen[a] = rs[rank - 1]
    return [r for r in rows if chosen[float(r["alpha"])] == int(r["realization"])], chosen


def panel(ax, pcs_dir, row, show_axes_label):
    frac = float(row["pc_var_sum"])
    total_var = float(row["total_var"])
    dead = total_var < VAR_FLOOR
    ax.set_title("%s   r%02d\ng = %.3f   %s"
                 % (row["label"], int(row["realization"]), float(row["g"]),
                    "dead" if dead else "%.1f%% var" % (100 * frac)), fontsize=7)
    if dead:
        ax.text2D(0.5, 0.5, "dead\nvar %.0e" % total_var, ha="center", va="center",
                  transform=ax.transAxes, color=INK2, fontsize=7)
        ax.set_axis_off()
        return
    z = np.load(os.path.join(pcs_dir, "scores", row["rec_id"] + ".npz"))
    S = z["scores"]
    if frac <= 0 or not np.isfinite(S).all() or S.std() == 0:
        ax.text2D(0.5, 0.5, "no variance", ha="center", va="center",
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
    ap.add_argument("--rank", type=int, default=1,
                    help="use the k-th realization PRESENT at each alpha (ids differ per alpha)")
    ap.add_argument("--gains", default="1,4,10,14,18",
                    help="comma-separated gain_index values, one column each")
    ap.add_argument("--out", default=None, help="output png (default: <pcs-dir>/figures/)")
    args = ap.parse_args()

    rows, chosen = load_index(args.pcs_dir, args.drive, args.rank)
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

    fig.suptitle("First three PCs of the trajectory — %s, N = 3000   (realization rank %d: %s)"
                 % (args.drive, args.rank,
                    ", ".join("α=%g→r%d" % (a, chosen[a]) for a in alphas)), fontsize=10)
    fig.text(0.5, 0.005, "color: time, early to late. the %% in each title is the variance "
                         "these three PCs hold — read it before reading the shape. "
                         "'dead' = decayed to the origin, nothing to draw.",
             ha="center", fontsize=7, color=INK2)
    fig.tight_layout(rect=(0.02, 0.025, 1, 0.955), h_pad=2.2, w_pad=1.2)

    out = args.out or os.path.join(args.pcs_dir, "figures",
                                   "pc3_%s_rank%d.png" % (args.drive, args.rank))
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out, dpi=170)
    print("wrote", out)


if __name__ == "__main__":
    main()
