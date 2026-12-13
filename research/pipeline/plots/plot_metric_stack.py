#!/usr/bin/env python3
"""PR, entropy and scale-dependent PR against gain — one figure per series, axes locked.

READ-ONLY on the metric sets under `results/metrics/levy_n3000/`.

    python3 research/pipeline/plots/plot_metric_stack.py
    python3 research/pipeline/plots/plot_metric_stack.py --sdpr-M 256
    python3 research/pipeline/plots/plot_metric_stack.py --axis family \
        --values <fullN>/values.csv --values <scaleDep>/values.csv --out-dir <dir>

The SERIES AXIS is alpha by default and `family` for the weight-families corpus; see
`series_axis.py`. `--values` says where to look for the three metrics when they do not
sit in the sweep's covPR/entropy/scaleDep subdirectories -- each panel takes its metric
from whichever of the given files carries it.

The point of stacking them is to see whether they turn at the SAME gain. Each one answers
"how many dimensions" in a different way -- PR from the covariance spectrum, permutation
entropy from the ordinal patterns in time, sdPR from the local geometry at one radius --
and they do not have to agree. Where they do, the feature is a property of the dynamics
rather than of the estimator.

THE AXES ARE IDENTICAL ACROSS THE FIVE FIGURES, by construction: limits are computed once
over the whole corpus and applied to every alpha. Flipping between the files is then a
real comparison, which it is not when each panel is autoscaled -- autoscaling makes every
alpha look the same shape, which is precisely the thing being tested.

x is the gain RUNG, ordinal, not g: each rung is defined against a realization's own
landmarks, so one rung is a different g in every network and the landmarks would smear.
See plot_pc_variance.py for the same argument at more length.

THE sdPR SCALAR is D_PR at the smallest measured radius, which is the quantity Recanatesi
et al. identify with the correlation dimension (Eq. 2.3, D_corr = D_PR(r -> 0)). It is NOT
at M = 3000: the scale-dependent metrics were run at M = 64/256/1024 because they cost a
distance pass per centre, so this panel is a subsample where the other two are the full
population. The panel title says so.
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

INK, INK2, GRID = "#0b0b0b", "#52514e", "#dddbd6"
C_AUTO, C_DRIVEN = "#2b6cb0", "#d97706"      # validated pair; see plot_pc_variance.py
M_AUTO, M_DRIVEN = "o", "^"
DRIVES = (("autonomous", C_AUTO, M_AUTO), ("driven", C_DRIVEN, M_DRIVEN))
plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9.5,
                     "text.color": INK, "figure.facecolor": "white",
                     "axes.edgecolor": INK2})

ROOT = os.path.join(REPO, "metrics", "results", "sweep_1_12")
AX = Axis("alpha")          # set by main() from --axis
NUMWORD = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six"}
LANDMARKS = ("g*_eig", "g*_MLE")
R_FLOOR = 1e-6      # below this the sdPR radius range is numerical dust


def read_quantity(paths, metric, quantity, M, extra_ok=None):
    """-> {(drive, series, gain_index, realization): value}, finite values only.

    `paths` is one path or several: the sweep keeps each metric in its own directory while
    the weight-families run keeps five in one values.csv, so the caller names the files and
    the metric filter below picks out the rows it wants.
    """
    out, keep = {}, {}
    for path in ([paths] if isinstance(paths, str) else paths):
      with open(path) as fh:
        for r in csv.DictReader(fh):
            if r["metric"] != metric or int(float(r["M"])) != M:
                continue
            a = AX.key(r)
            if a is None:                   # the other corpus; see series_axis.Axis.key
                continue
            key = (r["drive"], a, int(r["gain_index"]), int(r["realization"]))
            if extra_ok is not None and r["quantity"] in extra_ok:
                keep.setdefault(key, {})[r["quantity"]] = float(r["value"])
            if r["quantity"] != quantity:
                continue
            v = float(r["value"])
            if np.isfinite(v):
                out[key] = v
    if extra_ok is not None:
        # sdPR only: drop the cells whose radius range is floating-point dust. The metric's
        # own collapse test (diam^2 <= 0) misses them because the diameter is not zero.
        out = {k: v for k, v in out.items()
               if keep.get(k, {}).get("r_max", 0.0) > R_FLOOR
               and keep.get(k, {}).get("collapsed", 1.0) < 0.5}
    return out


def rung_order():
    """Rungs sorted by median g, with their labels. gain_index does not follow gain.

    Only this axis's corpus counts: the two have different landmarks, so pooling their g
    values could order the rungs as neither corpus actually has them.
    """
    gs = defaultdict(list)
    with open(os.path.join(REPO, "data", "index.csv")) as fh:
        for r in csv.DictReader(fh):
            if AX.key(r) is None:
                continue
            gs[(int(r["gain_index"]), r["label"])].append(float(r["g"]))
    order = sorted(gs, key=lambda k: np.median(gs[k]))
    return {k[0]: i for i, k in enumerate(order)}, [k[1] for k in order]


def panel(ax, vals, rank, a, logy):
    """Scatter every realization, plus the median and IQR per rung, for both drives."""
    for drive, color, marker in DRIVES:
        by = defaultdict(list)
        for (d, alpha, gi, _), v in vals.items():
            if d == drive and alpha == a:
                by[rank[gi]].append(v)
        if not by:
            continue
        off = -0.13 if drive == "autonomous" else 0.13
        for x, vs in by.items():
            ax.scatter([x + off] * len(vs), vs, c=color, marker=marker, s=20,
                       alpha=0.45, linewidths=0, zorder=2)
        xs = sorted(by)
        med = [np.median(by[x]) for x in xs]
        lo = [np.percentile(by[x], 25) for x in xs]
        hi = [np.percentile(by[x], 75) for x in xs]
        ax.vlines([x + off for x in xs], lo, hi, color=color, linewidth=2.0,
                  alpha=0.85, zorder=3)
        ax.plot([x + off for x in xs], med, color=color, linewidth=2.0, marker=marker,
                markersize=5.5, zorder=4, label=drive)
    if logy:
        ax.set_yscale("log")
    ax.grid(axis="y", color=GRID, linewidth=0.7)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def limits(vals, logy):
    """Global limits over every alpha, so the five figures can be flipped between."""
    v = np.array([x for x in vals.values() if np.isfinite(x)])
    if logy:
        v = v[v > 0]
        return (v.min() * 0.6, v.max() * 1.7)
    pad = 0.06 * (v.max() - v.min())
    return (v.min() - pad, v.max() + pad)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=ROOT)
    ap.add_argument("--M", type=int, default=3000, help="M for PR and entropy")
    ap.add_argument("--sdpr-M", type=int, default=1024, help="M for the sdPR panel")
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--values", action="append", default=None,
                    help="a values.csv to read all three metrics from; repeatable. "
                         "default: <root>/{covPR,entropy,scaleDep}/values.csv")
    add_axis_arg(ap)
    args = ap.parse_args()

    global AX
    AX = axis_from_args(args)
    rank, labels = rung_order()
    land = [i for i, L in enumerate(labels) if L in LANDMARKS]

    src = args.values or [os.path.join(args.root, d, "values.csv")
                          for d in ("covPR", "entropy", "scaleDep")]
    panels = [
        ("D  (covariance PR)",
         read_quantity(src, "pr_cov", "pr", args.M),
         True,  "participation ratio of the covariance spectrum, M = %d" % args.M),
        ("permutation entropy",
         read_quantity(src, "entropy_all", "mpe_mf_1", args.M),
         False, "refined-composite MPE at scale 1, normalised to [0,1], M = %d" % args.M),
        (r"$D_{PR}(r_{min})$",
         read_quantity(src, "sdpr", "d_pr_1", args.sdpr_M,
                       extra_ok={"r_max", "collapsed"}),
         True,  "scale-dependent PR at the smallest measured radius, M = %d"
                % args.sdpr_M),
    ]
    lims = [limits(v, logy) for _, v, logy, _ in panels]
    alphas = sorted({k[1] for _, v, _, _ in panels for k in v})

    out_dir = args.out_dir or os.path.join(args.root, "combined")
    os.makedirs(out_dir, exist_ok=True)

    for a in alphas:
        fig, axs = plt.subplots(len(panels), 1, figsize=(11, 3.25 * len(panels)),
                                sharex=True)
        for ax, (ylab, vals, logy, sub), lim in zip(axs, panels, lims):
            for x in land:
                ax.axvline(x, color=INK2, linewidth=1.0, linestyle="--", alpha=0.55,
                           zorder=0)
            panel(ax, vals, rank, a, logy)
            ax.set_ylim(*lim)
            ax.set_xlim(-0.7, len(labels) - 0.3)
            ax.set_ylabel(ylab)
            ax.set_title(sub, fontsize=9, color=INK2, loc="left", pad=4)
        axs[0].legend(loc="upper left", bbox_to_anchor=(0.0, 0.97), frameon=False,
                      fontsize=9.5, ncol=2)
        # Landmark names ride above the top axes in AXES coordinates, so they clear the
        # panel title (left-aligned) and the figure subtitle rather than landing on them.
        for x in land:
            axs[0].text((x + 0.7) / (len(labels) - 0.3 + 0.7), 1.11, labels[x],
                        transform=axs[0].transAxes, ha="center", va="bottom",
                        fontsize=9.5, fontweight="bold", color=INK2)

        axs[-1].set_xticks(range(len(labels)))
        axs[-1].set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
        axs[-1].set_xlabel("gain rung  (ordinal: each rung is a different g in every "
                           "network)")

        fig.text(0.5, 0.992, "Three dimensionality measures against gain — %s"
                 % AX.label(a).replace("\n", " "),
                 ha="center", va="top", fontsize=18, fontweight="bold", color=INK)
        fig.text(0.5, 0.967, "N = %d, every realization shown.  axes are identical "
                             "across all %s %s figures."
                 % (AX.N(), NUMWORD.get(len(alphas), len(alphas)), AX.word),
                 ha="center", va="top", fontsize=10, color=INK2)
        fig.text(0.5, 0.004, "line = median over realizations, bar = interquartile range.  "
                             "dashed lines mark the two landmarks.  dead, frozen and "
                             "dust cells are absent, so a rung can carry fewer than six "
                             "points.", ha="center", fontsize=8.5, color=INK2)
        fig.tight_layout(rect=(0, 0.016, 1, 0.915))
        out = os.path.join(out_dir, "stack_%s.png" % AX.slug(a))
        fig.savefig(out, dpi=170)
        plt.close(fig)
        print("wrote", out)


if __name__ == "__main__":
    main()
