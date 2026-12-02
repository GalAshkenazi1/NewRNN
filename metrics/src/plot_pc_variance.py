#!/usr/bin/env python3
"""How much of a trajectory the first three PCs actually hold, over the whole corpus.

READ-ONLY on `metrics/results/sweep_1_12/pcs/pcs_index.csv`, which `pca_project.jl` writes.
No trajectory is opened and nothing is simulated.

    python3 metrics/src/plot_pc_variance.py              # both figures
    python3 metrics/src/plot_pc_variance.py --only surface

Two figures, both showing EVERY realization rather than a chosen one:

  pc_var_surface.png   one 3D scatter: alpha x gain x explained variance, autonomous and
                       driven in two colours. The shape of the whole corpus in one view.
  pc_var_by_alpha.png  the same numbers read flat, one panel per alpha, with the median
                       across realizations drawn through the cloud and the spread marked.

WHY THE GAIN AXIS IS THE RUNG, NOT g. Each rung is defined relative to a realization's own
landmarks, so the same rung is a different g in every network and "g = 0.4" means nothing
across alphas -- at alpha=1 it is deep chaos and at alpha=2 the network is still dead.
Plotting rung order puts the landmarks at a fixed position in every row, which is the only
way the five alphas can be compared at all. The rung labels carry the meaning; the tick
spacing is ordinal and deliberately not proportional to g.

Explained variance is a FRACTION OF A TOTAL, so a dead recording has no value rather than
a value of zero: nothing is being explained. Those are dropped, and the panel subtitle says
how many went.
"""
import argparse
import csv
import os
import sys
from collections import defaultdict

import numpy as np
import matplotlib


def _pick_backend(interactive, port=8988):
    """Agg for files; a real interactive backend for --show, so the 3D axes can be dragged.

    Backend choice has to happen BEFORE pyplot is imported, which is why it lives here and
    not in main(). Each candidate is checked by importing ITS OWN module rather than by
    calling matplotlib.use(): use() accepts a backend whose dependencies are missing and
    the failure then surfaces much later, at show(), with the figure already built.

    Native windows are preferred, WebAgg is the fallback. WebAgg is still the real
    matplotlib figure with the real toolbar -- it is drawn in a browser tab instead of a
    desktop window, and it needs only tornado, which installs without root.
    """
    import importlib
    if not interactive:
        matplotlib.use("Agg")
        return None

    # An X session can be running while DISPLAY is unset in a non-graphical shell (a
    # Claude Code or ssh terminal, XDG_SESSION_TYPE=tty). The socket is the evidence.
    if not os.environ.get("DISPLAY") and not os.environ.get("WAYLAND_DISPLAY") \
            and os.path.exists("/tmp/.X11-unix/X0"):
        os.environ["DISPLAY"] = ":0"
        print("DISPLAY was unset; using :0 (an X session is running there)")
    have_display = bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))

    candidates = (["GTK4Agg", "QtAgg", "TkAgg"] if have_display else []) + ["WebAgg"]
    for b in candidates:
        try:
            importlib.import_module("matplotlib.backends.backend_" + b.lower())
        except Exception:
            continue
        matplotlib.use(b, force=True)
        if b == "WebAgg":
            matplotlib.rcParams["webagg.port"] = port
            matplotlib.rcParams["webagg.port_retries"] = 25
            matplotlib.rcParams["webagg.open_in_browser"] = have_display
        return b

    print("no usable interactive backend. one of these fixes it:\n"
          "  pip install --user --break-system-packages tornado   (no root, browser tab)\n"
          "  sudo apt install python3-tk                          (native window)")
    matplotlib.use("Agg")
    return None


BACKEND = _pick_backend("--show" in sys.argv)
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401  (registers the 3d projection)

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "..", "..", "studies", "common"))
from paths import REPO  # noqa: E402

INK, INK2, GRID = "#0b0b0b", "#52514e", "#d9d7d2"

# Validated as a categorical pair (scripts/validate_palette.js, light surface): worst
# adjacent CVD separation dE 24.1 under protanopia against a floor of 8, normal-vision
# dE 31.5 against a floor of 15, both above 3:1 on white. Identity is also carried by
# marker shape, so the pair survives greyscale printing.
C_AUTO, C_DRIVEN = "#2b6cb0", "#d97706"
M_AUTO, M_DRIVEN = "o", "^"
DRIVES = (("autonomous", C_AUTO, M_AUTO), ("driven", C_DRIVEN, M_DRIVEN))

plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9.5,
    "text.color": INK, "figure.facecolor": "white", "axes.edgecolor": INK2,
})

DEFAULT_PCS = os.path.join(REPO, "metrics", "results", "sweep_1_12", "pcs")
DEFAULT_CLASSES = os.path.join(REPO, "metrics", "results", "sweep_1_12",
                               "stateClass", "values.csv")
LANDMARKS = ("g*_eig", "g*_MLE")


def load(pcs_dir, classes_path, n_pc=3):
    """Rows with a rung ORDER attached, live recordings only. Returns (rows, order, n_drop)."""
    with open(os.path.join(pcs_dir, "pcs_index.csv")) as fh:
        rows = list(csv.DictReader(fh))

    live = {}
    if os.path.exists(classes_path):
        with open(classes_path) as fh:
            for r in csv.DictReader(fh):
                if r["quantity"] == "class_code":
                    live[r["rec_id"]] = int(float(r["value"])) == 2

    # Rung order is by MEDIAN g over the corpus, not by gain_index: rungs 15-18 were
    # appended to the ladder later and their indices do not follow their gains.
    gs = defaultdict(list)
    for r in rows:
        gs[(int(r["gain_index"]), r["label"])].append(float(r["g"]))
    order = sorted(gs, key=lambda k: np.median(gs[k]))
    rank = {k[0]: i for i, k in enumerate(order)}

    kept, dropped = [], 0
    for r in rows:
        if not live.get(r["rec_id"], float(r["total_var"]) > 1e-8):
            dropped += 1
            continue
        r["rung"] = rank[int(r["gain_index"])]
        r["var"] = 100 * sum(float(r["pc%d_var" % i]) for i in range(1, n_pc + 1))
        r["a"] = float(r["alpha"])
        kept.append(r)
    return kept, [k[1] for k in order], dropped


def rung_ticks(ax, labels, axis="x", every=2):
    """Label the landmark rungs always, and every `every`-th of the rest."""
    show = [i for i, L in enumerate(labels) if L in LANDMARKS or i % every == 0]
    getattr(ax, "set_%sticks" % axis)(show)
    getattr(ax, "set_%sticklabels" % axis)([labels[i] for i in show],
                                           rotation=45, ha="right", fontsize=7)


def _finish(fig, out):
    """Always write the file; the window, when there is one, is opened by main()."""
    fig.savefig(out, dpi=170)
    print("wrote", out)


def fig_surface(rows, labels, n_drop, out, n_pc=3):
    fig = plt.figure(figsize=(13, 10.5))
    ax = fig.add_axes((0.02, 0.055, 0.96, 0.845), projection="3d")
    alphas = sorted({r["a"] for r in rows})

    for drive, color, marker in DRIVES:
        sel = [r for r in rows if r["drive"] == drive]
        # Jitter alpha only, by a fixed offset per drive, so the two clouds sit side by
        # side at each alpha instead of hiding one another. Gain and variance are exact.
        off = -0.035 if drive == "autonomous" else 0.035
        ax.scatter([r["a"] + off for r in sel], [r["rung"] for r in sel],
                   [r["var"] for r in sel], c=color, marker=marker, s=13,
                   alpha=0.62, linewidths=0, depthshade=False, label=drive)

    ax.set_xlabel("α  (tail index)", labelpad=10)
    ax.set_ylabel("gain rung", labelpad=28)
    ax.set_zlabel("variance in %d PCs  (%%)" % n_pc, labelpad=8)
    ax.set_xticks(alphas)
    rung_ticks(ax, labels, "y", every=2)
    ax.set_zlim(0, 100)
    ax.view_init(elev=22, azim=-128)
    ax.legend(loc="upper left", bbox_to_anchor=(0.10, 0.93), frameon=False,
              fontsize=11, markerscale=2.2, handletextpad=0.4)

    fig.text(0.5, 0.977, "Dimensionality of the trajectory across the corpus",
             ha="center", va="top", fontsize=19, fontweight="bold", color=INK)
    fig.text(0.5, 0.942,
             "variance captured by the first %s PCs — all %d live recordings, "
             "every realization, N = 3000" % ("two" if n_pc == 2 else "three", len(rows)),
             ha="center", va="top", fontsize=11, color=INK2)
    fig.text(0.5, 0.038, "high = the state is nearly %d-dimensional;   low = the %d-PC "
                         "picture is a shadow of a high-dimensional cloud" % (n_pc, n_pc),
             ha="center", fontsize=9, color=INK2)
    fig.text(0.5, 0.013, "%d dead or frozen recordings are not shown: explained variance "
                         "is a fraction of a total, and they have no total." % n_drop,
             ha="center", fontsize=8.5, color=INK2)
    _finish(fig, out)


def fig_by_alpha(rows, labels, n_drop, out, n_pc=3):
    alphas = sorted({r["a"] for r in rows})
    fig, axs = plt.subplots(len(alphas), 1, figsize=(11, 3.0 * len(alphas)), sharex=True)
    land = [i for i, L in enumerate(labels) if L in LANDMARKS]

    for ax, a in zip(axs, alphas):
        for x in land:
            ax.axvline(x, color=INK2, linewidth=1.0, linestyle="--", alpha=0.55, zorder=0)
        for drive, color, marker in DRIVES:
            sel = [r for r in rows if r["a"] == a and r["drive"] == drive]
            off = -0.13 if drive == "autonomous" else 0.13
            ax.scatter([r["rung"] + off for r in sel], [r["var"] for r in sel],
                       c=color, marker=marker, s=22, alpha=0.5, linewidths=0, zorder=2)

            by = defaultdict(list)
            for r in sel:
                by[r["rung"]].append(r["var"])
            xs = sorted(by)
            med = np.array([np.median(by[x]) for x in xs])
            lo = np.array([np.percentile(by[x], 25) for x in xs])
            hi = np.array([np.percentile(by[x], 75) for x in xs])
            # The bar is the interquartile range, not a standard deviation: with six
            # realizations and values pinned against 0 and 100 the spread is not symmetric
            # and an sd would claim mass outside the axis.
            ax.vlines([x + off for x in xs], lo, hi, color=color, linewidth=2.0,
                      alpha=0.85, zorder=3)
            ax.plot([x + off for x in xs], med, color=color, linewidth=2.0, marker=marker,
                    markersize=5.5, zorder=4, label=drive)

        ax.set_ylim(-3, 103)
        ax.set_ylabel("variance in %d PCs (%%)" % n_pc)
        ax.grid(axis="y", color=GRID, linewidth=0.7)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.text(0.004, 0.93, "α = %g" % a, transform=ax.transAxes, fontsize=13,
                fontweight="bold", va="top", color=INK)
        if a == alphas[0]:
            # Figure-level, above the axes: inside the first panel it sat on top of the
            # autonomous curve, which is pinned at 100% exactly where a legend wants to go.
            fig.legend(*ax.get_legend_handles_labels(), loc="upper center",
                       bbox_to_anchor=(0.5, 0.952), ncol=2, frameon=False, fontsize=11,
                       markerscale=1.3, columnspacing=2.4, handletextpad=0.6)
            for x in land:
                ax.text(x, 104, labels[x], ha="center", va="bottom", fontsize=9,
                        fontweight="bold", color=INK2)

    rung_ticks(axs[-1], labels, "x", every=1)
    axs[-1].set_xlabel("gain rung  (ordinal: each rung is a different g in every network)")

    fig.text(0.5, 0.982, "Dimensionality against gain, one panel per α",
             ha="center", fontsize=18, fontweight="bold", color=INK)
    fig.text(0.5, 0.963,
             "variance in the first %s PCs — every realization shown, N = 3000"
             % ("two" if n_pc == 2 else "three"),
             ha="center", fontsize=10.5, color=INK2)
    fig.text(0.5, 0.016, "line = median over realizations,  bar = interquartile range,  "
                         "faint marks = the individual realizations.  "
                         "dashed lines mark the two landmarks.",
             ha="center", fontsize=8.5, color=INK2)
    fig.text(0.5, 0.004, "%d dead or frozen recordings are not shown, which is why a rung "
                         "can carry fewer than six points per drive." % n_drop,
             ha="center", fontsize=8.5, color=INK2)
    fig.tight_layout(rect=(0, 0.027, 1, 0.938))
    _finish(fig, out)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pcs-dir", default=DEFAULT_PCS)
    ap.add_argument("--classes", default=DEFAULT_CLASSES)
    ap.add_argument("--only", choices=["surface", "by-alpha"], default=None)
    ap.add_argument("--n-pc", type=int, default=3, choices=[2, 3],
                    help="sum the variance over this many components")
    ap.add_argument("--show", action="store_true",
                    help="also open the figures in a window you can drag to rotate")
    ap.add_argument("--out-dir", default=None)
    args = ap.parse_args()

    rows, labels, n_drop = load(args.pcs_dir, args.classes, args.n_pc)
    out_dir = args.out_dir or os.path.join(args.pcs_dir, "figures",
                                           "%dPC" % args.n_pc)
    os.makedirs(out_dir, exist_ok=True)

    if args.only != "by-alpha":
        fig_surface(rows, labels, n_drop,
                    os.path.join(out_dir, "pc_var_surface.png"), args.n_pc)
    if args.only != "surface":
        fig_by_alpha(rows, labels, n_drop,
                     os.path.join(out_dir, "pc_var_by_alpha.png"), args.n_pc)

    if args.show and BACKEND:
        n = len(plt.get_fignums())
        if BACKEND == "WebAgg":
            print("\nserving %d figure(s) at http://127.0.0.1:%d/  — open it, then drag to "
                  "rotate and scroll to zoom.\nCtrl-C here when you are done."
                  % (n, matplotlib.rcParams["webagg.port"]))
        else:
            print("\nopening %d window(s) via %s — drag to rotate, scroll to zoom, close "
                  "them to exit" % (n, BACKEND))
        plt.show()


if __name__ == "__main__":
    main()
