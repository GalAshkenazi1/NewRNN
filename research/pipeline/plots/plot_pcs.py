#!/usr/bin/env python3
"""Scatter the first three PCs of recorded trajectories.

READ-ONLY on `results/levy_n3000/pcs/`, which `research/pipeline/metrics/pca_project.jl` writes.
No trajectory is opened here and nothing is simulated.

    python3 research/pipeline/plots/plot_pcs.py                         # alpha x gain grid, autonomous
    python3 research/pipeline/plots/plot_pcs.py --drive driven
    python3 research/pipeline/plots/plot_pcs.py --gains 4,10,14 --pick rank:2
    python3 research/pipeline/plots/plot_pcs.py --axis family --pcs-dir <dir> --classes <csv>
    python3 research/pipeline/plots/plot_pcs.py --axis quad --pcs-dir <levy> --pcs-dir <families> ...

The SERIES AXIS -- the grid ROWS -- is alpha by default, `family` for the weight-families
corpus, and `quad` for the four paired networks (the two unstructured bases and their
spatial twins) which spans BOTH corpora; see `series_axis.py`. Everything below is written
in terms of alpha because that is the corpus it was written for; read "series" for "alpha"
throughout.

`--pcs-dir` and `--classes` are repeatable, which is what makes `quad` possible: the two
corpora were projected and measured in separate runs, into separate directories, and a
row carries the directory it came from so its scores file can be found.

Realizations are NOT numbered 1..6. They are the Q2 unit numbers that survived its
consistency rules, so alpha=1 carries {2,4,5,6,10,13} and alpha=1.25 carries {3,10,11,12,
13,14}. A single realization id therefore does not exist at every alpha, so each row picks
its own network and the suptitle names which.

WHICH network a row shows is not cosmetic. `--pick rank:1`, the obvious choice, put
alpha=1.5's weakest realization next to alpha=1.25's strongest and made the alpha ordering
look inverted; the medians over all six are monotone. So the default is `median`: per
alpha, the realization whose typical total variance across the plotted rungs is the middle
one. That is the row you want when the question is "what does alpha = 1.5 look like".
Use `rank:k` to go back to a fixed position, or `real:<id>` to pin an exact realization.

`median` also skips any realization that FAILS TO SUSTAIN ACTIVITY anywhere on the 18-rung
ladder -- frozen at any rung, or dead at a rung ABOVE its own g*_eig. Both are atypical
draws that have no business defining the typical case: frozen means one outlier eigenvalue
saturated into a fixed point instead of going chaotic, and dead above the edge means the
network never ignited where it should have. The test spans the whole ladder, not just the
rungs on display, and it is per realization: `g*_eig` is read off that realization's own
row, since the landmark differs between them.

Dead BELOW g*_eig is not a reason to skip -- every autonomous network is dead there -- and
neither is dead exactly AT the g*_eig rung, which is the edge and is allowed to be
marginal. If every realization at an alpha fails somewhere, the one that fails least wins
and the suptitle marks it with a *.

Read the percentage in each panel title before reading the panel. It is the variance the
three PCs actually contain, and it is not a detail: on this corpus it runs from 76% at the
g*_MLE rung, where the attractor really is nearly three-dimensional and the picture is the
thing, down to 1.3% at the most chaotic rung, where the same picture is a shadow of a
D ~ 750 cloud and its roundness means nothing. Two kinds of recording are labelled rather than drawn, and the distinction is the point:
DEAD relaxed to x = 0, FROZEN climbed to a non-zero fixed point and stopped there. Both
have almost no variance, so a centered scatter of either is numerical dust magnified to
fill the axes -- it renders as a confident shape and reports 100% variance, which is true
and meaningless. The classes come from the `state_class` metric when its table is present
(see src/analysis/state_class.jl); without it the script falls back to VAR_FLOOR, which
can only find the dead ones.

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
sys.path.insert(0, _research_common())   # see research/common/paths.py
from paths import REPO  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from series_axis import Axis, add_axis_arg, axis_from_args  # noqa: E402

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

CLASS_NAME = {0: "dead", 1: "frozen", 2: "live"}

# The explained-variance figure is the one number that decides whether a panel means
# anything, so it is set apart from the rest of the caption rather than buried in it.
VAR_RED = "#c0241f"

# Named rung sets. "landmarks" is each landmark with its immediate neighbour on either
# side, which is the narrowest window that shows what the landmark DOES: the rung below,
# the rung itself, the rung above. The two triplets get their own headers because they
# are different events -- the origin losing stability, and the attractor becoming chaotic.
GAIN_SETS = {
    "ladder": ([1, 4, 10, 14, 18], []),
    "landmarks": ([3, 4, 5, 9, 10, 11],
                  [("Stability loss", 0, 3), ("Chaos", 3, 6)]),
}
EIG_LABEL = "g*_eig"   # the rung whose g IS that realization's g*_eig
DEFAULT_CLASSES = os.path.join(REPO, "metrics", "results", "sweep_1_12",
                               "stateClass", "values.csv")
AX = Axis("alpha")          # set by main() from --axis


def load_classes(paths):
    """rec_id -> class_code, unioned over the state_class tables that exist.

    Several, because an axis may span corpora that were measured in separate runs and so
    wrote separate tables; rec_ids are unique across them, so the union is unambiguous.
    A missing file is skipped rather than fatal -- the caller falls back to VAR_FLOOR,
    which still finds the dead recordings, just not the frozen ones."""
    out = {}
    for path in paths:
        if not os.path.exists(path):
            continue
        with open(path) as fh:
            for r in csv.DictReader(fh):
                if r["quantity"] == "class_code":
                    out[r["rec_id"]] = int(float(r["value"]))
    return out


def load_index(pcs_dirs, drive, pick, gains, classes):
    """One realization per alpha, chosen by `pick`.

    Returns (rows, {alpha: realization}, {alphas where every candidate was frozen}).

    Several `pcs_dirs` are read and concatenated, because an axis may span corpora that
    were projected in separate runs. Each row carries the directory it came from in
    `_dir`, so `panel` can find its scores file without the caller tracking which is
    which; the series axis then drops whatever does not belong on it.
    """
    rows = []
    for d in pcs_dirs:
        with open(os.path.join(d, "pcs_index.csv")) as fh:
            for r in csv.DictReader(fh):
                if r["drive"] == drive:
                    r["_dir"] = d
                    rows.append(r)
    if not rows:
        raise SystemExit("no rows for drive=%s" % drive)

    rows = [r for r in rows if AX.key(r) is not None]   # drop the other corpus
    by_alpha = defaultdict(lambda: defaultdict(list))
    for r in rows:
        by_alpha[AX.key(r)][int(r["realization"])].append(r)

    mode, _, arg = pick.partition(":")
    chosen, compromised = {}, set()
    for a, reals in by_alpha.items():
        ids = sorted(reals)
        if mode == "real":
            want = int(arg)
            if want not in reals:
                raise SystemExit("%s has no realization %d (has %s)"
                                 % (AX.label(a), want, ids))
            chosen[a] = want
        elif mode == "rank":
            k = int(arg or 1)
            if k > len(ids):
                raise SystemExit("%s has only %d realizations; rank %d is out of range"
                                 % (AX.label(a), len(ids), k))
            chosen[a] = ids[k - 1]
        elif mode == "median":
            # Rank by TYPICAL size across the WHOLE ladder, not by any single rung (one
            # rung is the lottery that made rank:1 misleading) and not by the displayed
            # rungs either -- otherwise "the typical realization at this alpha" changes
            # when you change which columns you look at, and two figures of the same
            # corpus disagree about which network is representative.
            score, n_bad = {}, {}
            for rid, rs in reals.items():
                v = sorted(float(x["total_var"]) for x in rs)
                score[rid] = v[len(v) // 2] if v else 0.0
                g_eig = next((float(x["g"]) for x in rs if x["label"] == EIG_LABEL), None)
                n_bad[rid] = sum(
                    classes.get(x["rec_id"], 2) == 1                      # frozen anywhere
                    or (classes.get(x["rec_id"], 2) == 0 and g_eig is not None
                        and float(x["g"]) > g_eig)                        # dead above the edge
                    for x in rs)
            clean = [i for i in ids if n_bad[i] == 0]
            pool = clean or sorted(ids, key=lambda i: n_bad[i])[:1]
            chosen[a] = sorted(pool, key=lambda i: score[i])[(len(pool) - 1) // 2]
            if not clean:
                compromised.add(a)
        else:
            raise SystemExit("--pick must be median, rank:k or real:id (got %r)" % pick)
    return ([r for r in rows if chosen[AX.key(r)] == int(r["realization"])],
            chosen, compromised)


def pc_var(row, n_pc):
    """Variance in the first `n_pc` components. pcs_index stores each one separately, so
    a 2-PC figure needs no re-projection -- the third component is simply not summed."""
    return sum(float(row["pc%d_var" % i]) for i in range(1, n_pc + 1))


def panel(ax, row, show_axes_label, classes, n_pc=3):
    # On a 3D axes, `text` takes (x, y, z, s) -- there is no 2-coordinate overload, so the
    # axes-fraction annotations below have to go through text2D. Both are flat labels
    # placed in axes coordinates; neither belongs in the data space.
    text = ax.text2D if n_pc == 3 else ax.text
    frac = pc_var(row, n_pc)
    total_var = float(row["total_var"])
    # The metric table is authoritative; VAR_FLOOR is the fallback and finds only the dead.
    cls = classes.get(row["rec_id"], 0 if total_var < VAR_FLOOR else 2)
    ax.set_title("%s   r%02d\ng = %.3f"
                 % (row["label"], int(row["realization"]), float(row["g"])),
                 fontsize=7.5, pad=16)
    text(0.5, 1.02, CLASS_NAME[cls] if cls != 2 else "%.1f%% var" % (100 * frac),
         transform=ax.transAxes, ha="center", va="bottom", fontsize=9.5,
         fontweight="bold", color=VAR_RED)
    if cls != 2:
        text(0.5, 0.5, "%s\nvar %.0e" % (CLASS_NAME[cls], total_var),
             ha="center", va="center", transform=ax.transAxes,
             color="#8a5a2b" if cls == 1 else INK2, fontsize=7)
        ax.set_axis_off()
        return
    z = np.load(os.path.join(row["_dir"], "scores", row["rec_id"] + ".npz"))
    S = z["scores"][:n_pc]
    if frac <= 0 or not np.isfinite(S).all() or S.std() == 0:
        text(0.5, 0.5, "no variance", ha="center", va="center",
             transform=ax.transAxes, color=INK2, fontsize=8)
        ax.set_axis_off()
        return
    t = np.linspace(0, 1, S.shape[1])
    ax.scatter(*S, c=t, cmap="viridis", s=1.1, alpha=0.55, linewidths=0)
    axs3 = (ax.xaxis, ax.yaxis, ax.zaxis) if n_pc == 3 else (ax.xaxis, ax.yaxis)
    ax.tick_params(labelsize=5.5, pad=0 if n_pc == 3 else 1)
    for axis in axs3:
        axis.set_major_locator(plt.MaxNLocator(3))
    if show_axes_label:
        pad = -6 if n_pc == 3 else 0
        ax.set_xlabel("PC1", labelpad=pad)
        ax.set_ylabel("PC2", labelpad=pad)
        if n_pc == 3:
            ax.set_zlabel("PC3", labelpad=pad)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pcs-dir", action="append", default=None,
                    help="a pcs/ directory; repeat to draw an axis that spans corpora")
    ap.add_argument("--drive", default="autonomous", choices=["autonomous", "driven"])
    ap.add_argument("--pick", default="median",
                    help="which realization per alpha: median (default), rank:k, or real:id")
    ap.add_argument("--classes", action="append", default=None,
                    help="state_class values.csv; repeatable, one per corpus. "
                         "absent = fall back to VAR_FLOOR")
    ap.add_argument("--gains", default="ladder",
                    help="a named set (%s) or comma-separated gain_index values"
                         % ", ".join(GAIN_SETS))
    ap.add_argument("--n-pc", type=int, default=3, choices=[2, 3],
                    help="how many components to show and to sum the variance over")
    ap.add_argument("--out", default=None, help="output png (default: <pcs-dir>/figures/)")
    ap.add_argument("--out-dir", default=None,
                    help="write the default-named png here instead of <pcs-dir>/figures/")
    add_axis_arg(ap)
    args = ap.parse_args()

    global AX
    AX = axis_from_args(args)
    pcs_dirs = args.pcs_dir or [DEFAULT_PCS]
    classes_paths = args.classes or [DEFAULT_CLASSES]

    if args.gains in GAIN_SETS:
        gains, groups = GAIN_SETS[args.gains]
    else:
        gains, groups = [int(g) for g in args.gains.split(",")], []
    classes = load_classes(classes_paths)
    rows, chosen, compromised = load_index(pcs_dirs, args.drive, args.pick,
                                           set(gains), classes)
    by = defaultdict(dict)
    for r in rows:
        by[AX.key(r)][int(r["gain_index"])] = r
    alphas = sorted(by)

    fig = plt.figure(figsize=(2.6 * len(gains), 2.75 * len(alphas) + 0.6))
    # Header and footer as a fixed band of INCHES: the grid grows a row per series, and
    # fractions tuned on the five-alpha figure land on the panels when there are three.
    H = fig.get_figheight()
    ftop = lambda inches: 1.0 - inches / H
    fbot = lambda inches: inches / H
    axes = []
    for i, a in enumerate(alphas):
        row_axes = []
        for j, gi in enumerate(gains):
            ax = fig.add_subplot(len(alphas), len(gains), i * len(gains) + j + 1,
                                 **({"projection": "3d"} if args.n_pc == 3 else {}))
            row_axes.append(ax)
            r = by[a].get(gi)
            if r is None:
                ax.set_axis_off()
                continue
            panel(ax, r, (i == len(alphas) - 1 and j == 0), classes, args.n_pc)
            if j == 0:
                (ax.text2D if args.n_pc == 3 else ax.text)(
                    -0.18, 0.5, AX.label(a), transform=ax.transAxes,
                    rotation=90, va="center",
                    fontsize=11 if AX.kind == "alpha" else 9.5,
                    # A family name is long and sideways; centering it on the row keeps
                    # it from running past the grid. An alpha label is three characters
                    # and is left as it was.
                    **({} if AX.kind == "alpha" else {"ha": "center"}))
        axes.append(row_axes)

    top = ftop(0.78925 if not groups else 1.435)
    fig.text(0.5, ftop(0.21525), "First %s PCs of the trajectory — %s, N = %s"
             % ("two" if args.n_pc == 2 else "three", args.drive.upper(), AX.n_text),
             ha="center", va="top", fontsize=17,
             fontweight="bold", color=INK)
    fig.text(0.5, ftop(0.6027), "pick: %s   (%s)"
             % (args.pick, ", ".join(
                 ("α=%g→r%d%s" % (a, chosen[a], "*" if a in compromised else ""))
                 if AX.kind == "alpha" else
                 ("%s→r%d%s" % (AX.tick(a).replace("\n", " "), chosen[a],
                                "*" if a in compromised else ""))
                 for a in alphas)),
             ha="center", va="top", fontsize=9, color=INK2)
    fig.text(0.5, fbot(0.0574), "color: time, early to late. the bold red %% is the variance these "
                         + ("two" if args.n_pc == 2 else "three") + " PCs hold — read it "
                         "before reading the shape. "
                         "'dead' = relaxed to x=0; 'frozen' = stopped at a non-zero fixed "
                         "point. neither has a shape to draw.",
             ha="center", fontsize=7.5, color=INK2)
    fig.tight_layout(rect=(0.02, fbot(0.3157), 1, top), h_pad=2.6, w_pad=1.2)

    # Group headers go on AFTER tight_layout, because they are positioned from where the
    # columns actually ended up rather than from where the grid was asked to put them.
    for name, c0, c1 in groups:
        xs = [axes[0][c].get_position() for c in range(c0, c1)]
        x0, x1 = min(p.x0 for p in xs), max(p.x1 for p in xs)
        # 0.7462 inches clears the two-line column title and the bold red variance line
        # that sit between the axes top and here; anchoring to p.y1 alone lands on top of
        # them. In inches, not a figure fraction: the same gap is needed whatever the
        # grid's height, and a fraction tuned on five rows lands ON the titles at three.
        y = max(p.y1 for p in xs) + 0.7462 / H
        fig.text((x0 + x1) / 2, y + 0.1148 / H, name, ha="center", va="bottom",
                 fontsize=14, fontweight="bold", color=INK)
        fig.lines.append(plt.Line2D([x0, x1], [y, y], transform=fig.transFigure,
                                    color=INK, linewidth=1.4))

    sub = "%dPC" % args.n_pc   # figures/2PC/ and figures/3PC/, symmetric
    out = args.out or os.path.join(args.out_dir or
                                   os.path.join(pcs_dirs[-1], "figures", sub),
                                   "pc%d_%s_%s_%s.png" % (args.n_pc,
                                      args.drive, args.pick.replace(":", ""),
                                      args.gains if args.gains in GAIN_SETS else "custom"))
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out, dpi=170)
    print("wrote", out)


if __name__ == "__main__":
    main()
