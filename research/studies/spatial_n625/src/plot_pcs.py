#!/usr/bin/env python3
"""The first three PCs of the trajectory, five families × selected rungs.

READ-ONLY on `results/pcs/spatial_n625/`. Figures go to `plots/metrics/`.

    python3 research/studies/spatial_n625/src/plot_pcs.py
    python3 research/studies/spatial_n625/src/plot_pcs.py --rungs "g*_eig,u = 0.5,g*_MLE,mle x 2.0"

One figure per drive. Rows are families in the shared order and colours; columns are rungs
chosen on the NORMALIZED ladder, so every column is the same point in each family's own
transition even though the raw gains differ by more than a factor of two.

READ THE PERCENTAGE IN EACH TITLE BEFORE READING THE PANEL. It is the variance the three
PCs actually hold. A round blob at 1% is a shadow of a high-dimensional cloud, not a
sphere; the same picture at 70% is the attractor itself. A recording whose state decayed to
the origin is labelled rather than drawn -- its "shape" would be denormal dust magnified to
fill the axes.

Points are coloured by time, so a closed loop reads as a loop and a slow drift reads as a
colour gradient, which a monochrome scatter cannot distinguish.
"""
import argparse
import csv
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sp625 import FAMILIES, INK, INK2, METRICS, PLOTS, index  # noqa: E402

PCS = os.path.join(os.path.dirname(os.path.dirname(METRICS)), "pcs", "spatial_n625")
VAR_FLOOR = 1e-8          # below this the trajectory decayed; there is nothing to draw
DEFAULT_RUNGS = ["g*_eig", "u = 0.25", "g*_MLE", "mle x 1.35", "mle x 2.0"]

plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "text.color": INK,
                     "figure.facecolor": "white"})


def pcs_index():
    with open(os.path.join(PCS, "pcs_index.csv")) as fh:
        return [r for r in csv.DictReader(fh)]


def panel(ax, row, col, label_axes):
    frac = float(row["pc_var_sum"])
    total = float(row["total_var"])
    dead = total < VAR_FLOOR
    ax.set_title("%s\n%s" % (row["label"],
                             "dead  (var %.0e)" % total if dead
                             else "%.1f%% var" % (100 * frac)), fontsize=7.5)
    if dead:
        ax.text2D(0.5, 0.5, "dead", ha="center", va="center", transform=ax.transAxes,
                  color=INK2, fontsize=8)
        ax.set_axis_off()
        return
    S = np.load(os.path.join(PCS, "scores", row["rec_id"] + ".npz"))["scores"]
    if not np.isfinite(S).all() or S.std() == 0:
        ax.text2D(0.5, 0.5, "no variance", ha="center", va="center",
                  transform=ax.transAxes, color=INK2, fontsize=8)
        ax.set_axis_off()
        return
    t = np.linspace(0, 1, S.shape[1])
    ax.scatter(S[0], S[1], S[2], c=t, cmap="viridis", s=0.8, alpha=0.5, lw=0)
    ax.tick_params(labelsize=5, pad=0, colors=INK2)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.set_major_locator(plt.MaxNLocator(3))
    if label_axes:
        ax.set_xlabel("PC1", labelpad=-8, fontsize=6)
        ax.set_ylabel("PC2", labelpad=-8, fontsize=6)
        ax.set_zlabel("PC3", labelpad=-8, fontsize=6)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rungs", default=",".join(DEFAULT_RUNGS))
    ap.add_argument("--rank", type=int, default=1,
                    help="the k-th realization present for each family (ids differ)")
    args = ap.parse_args()
    os.makedirs(PLOTS, exist_ok=True)
    rungs = args.rungs.split(",")
    rows = pcs_index()
    idx = index()

    for drive in ("autonomous", "driven"):
        fig = plt.figure(figsize=(2.55 * len(rungs), 2.7 * len(FAMILIES)))
        chosen = {}
        for i, (fam, param, label, col) in enumerate(FAMILIES):
            mine = [r for r in rows if r["drive"] == drive
                    and idx[r["rec_id"]]["family"] == fam]
            reals = sorted({int(r["realization"]) for r in mine})
            if not reals:
                continue
            real = reals[min(args.rank, len(reals)) - 1]
            chosen[fam] = real
            for j, rung in enumerate(rungs):
                ax = fig.add_subplot(len(FAMILIES), len(rungs),
                                     i * len(rungs) + j + 1, projection="3d")
                hit = [r for r in mine if int(r["realization"]) == real
                       and r["label"] == rung]
                if not hit:
                    ax.set_axis_off()
                    continue
                panel(ax, hit[0], col, label_axes=(i == len(FAMILIES) - 1 and j == 0))
                if j == 0:
                    ax.text2D(-0.22, 0.5, label, transform=ax.transAxes, rotation=90,
                              va="center", ha="center", fontsize=8, color=col)
        fig.suptitle("First three PCs of the trajectory — %s, N = 625\n"
                     "columns are rungs of the normalized ladder; the %% in each title is "
                     "the variance these three PCs hold — read it before the shape"
                     % drive, fontsize=10)
        fig.text(0.5, 0.006, "colour: time, early to late.   realization rank %d: %s"
                 % (args.rank, ", ".join("%s→r%d" % (f, r) for f, r in chosen.items())),
                 ha="center", fontsize=7, color=INK2)
        fig.tight_layout(rect=(0.012, 0.02, 1, 0.945))
        out = os.path.join(PLOTS, "pc3_%s.png" % drive)
        fig.savefig(out, dpi=150)
        print("wrote", os.path.normpath(out))


if __name__ == "__main__":
    main()
