#!/usr/bin/env python3
"""The scale-dependent metrics: D_PR(r) and D_corr(r) against the radius they were measured at.

READ-ONLY on `results/metrics/levy_n3000/scaleDep/values.csv`.

    python3 research/pipeline/plots/plot_scale_dep.py results/metrics/levy_n3000/scaleDep
    python3 research/pipeline/plots/plot_scale_dep.py <set> --metric corr_dim
    python3 research/pipeline/plots/plot_scale_dep.py <set> --axis family --out-dir <dir>

The SERIES AXIS -- the panel ROWS -- is alpha by default and `family` for the
weight-families corpus; see `series_axis.py`.

These cannot be drawn like the scalar metrics, and the reason is the whole point of them:
each one returns a CURVE over radius, not a number. A row of the table is D at one radius,
and the radii are stored implicitly -- `r_min` and `r_max` per recording plus a count, with
the grid log-spaced between them:

    r_k = r_min * (r_max / r_min) ** ((k - 1) / (n_r - 1))

THE RADII ARE NOT SHARED BETWEEN RECORDINGS. r_min and r_max are properties of the point
cloud -- the largest nearest-neighbour distance and the diameter -- so two realizations of
the same (series, gain) are measured at different radii and the k-th column of one is not
comparable to the k-th column of the other. Medians across realizations are therefore taken
after interpolating every curve onto a common log-radius grid, over the range all of them
actually cover. Outside that overlap nothing is drawn rather than extrapolated.

DUST IS DROPPED. A recording that decayed leaves a cloud whose diameter is ~1e-143, and the
sdPR collapse test (`diam^2 <= 0`) does not catch it because the diameter is not exactly
zero. Those curves are real numbers computed over floating-point noise. Anything with
r_max < R_FLOOR goes, and the footer says how many.

THE VIEW IS SCOPED TO THE MEDIANS, and that is not cosmetic. A periodic orbit revisits its
own points, so its largest nearest-neighbour distance -- which is what r_min_sdpr is -- is
near zero, and its curve grows a long flat left tail where every ball holds nothing but
near-duplicates of its own centre. Letting those tails set the axis stretched the radius
range over ten decades and squeezed every informative curve into the last one. Each panel
is therefore limited to the span its MEDIAN curves cover; the thin per-realization lines
are still drawn, and still run off the edge where they do.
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
plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
                     "text.color": INK, "figure.facecolor": "white",
                     "axes.edgecolor": INK2})

# Below this diameter the point cloud is numerical dust, not a trajectory. Same reasoning
# as VAR_FLOOR elsewhere: the corpus has nothing between 1e-100 and 1e-3.
R_FLOOR = 1e-6

AX = Axis("alpha")          # set by main() from --axis

SPEC = {
    "sdpr":     dict(value="d_pr", n_r=16, ylab="$D_{PR}(r)$  (scale-dependent PR)"),
    "corr_dim": dict(value="d_corr", n_r=32, ylab="$D_{corr}(r)$  (correlation dimension)"),
}

# The six rungs around the two landmarks, as in the PC landmark grid: each landmark with
# its immediate neighbour either side. More than six curves per panel is unreadable.
RUNGS = [3, 4, 5, 9, 10, 11]
# Sequential, light to dark, one hue per landmark group: the rungs are ORDERED, so a
# categorical palette would be the wrong job (dataviz: sequential = magnitude/order).
RUNG_COLOR = {3: "#9ecae1", 4: "#4292c6", 5: "#08519c",
              9: "#fdbe85", 10: "#e6550d", 11: "#a63603"}


def load(set_dir, metric):
    """-> rows keyed (drive, series, M, gain_index) -> list of (r_array, D_array)."""
    spec = SPEC[metric]
    cells = defaultdict(dict)
    meta = {}
    with open(os.path.join(set_dir, "values.csv")) as fh:
        for r in csv.DictReader(fh):
            if r["metric"] != metric:
                continue
            a = AX.key(r)
            if a is None:               # the other corpus; see series_axis.Axis.key
                continue
            key = (r["rec_id"], int(float(r["M"])))
            cells[key][r["quantity"]] = float(r["value"])
            meta[key] = (r["drive"], a, int(r["gain_index"]),
                         r["label"], int(r["realization"]))

    out, n_dust, n_collapsed = defaultdict(list), 0, 0
    for key, d in cells.items():
        if d.get("collapsed", 0) > 0.5:
            n_collapsed += 1
            continue
        r_min, r_max = d.get("r_min", 0.0), d.get("r_max", 0.0)
        if not (r_max > R_FLOOR and r_min > 0 and r_max > r_min):
            n_dust += 1
            continue
        n_r = spec["n_r"]
        rr = r_min * (r_max / r_min) ** (np.arange(n_r) / (n_r - 1))
        DD = np.array([d.get("%s_%d" % (spec["value"], k + 1), np.nan) for k in range(n_r)])
        ok = np.isfinite(DD)
        if ok.sum() < 3:
            n_dust += 1
            continue
        drive, alpha, gi, label, _ = meta[key]
        out[(drive, alpha, key[1], gi)].append((rr[ok], DD[ok], label))
    return out, n_collapsed, n_dust


def median_curve(curves, n_grid=40):
    """Median over realizations on a shared log-r grid, over the range ALL of them cover.

    Interpolating is what makes the median meaningful at all: the stored radii differ
    between realizations, so column k of one curve is not column k of another.
    """
    lo = max(c[0][0] for c in curves)
    hi = min(c[0][-1] for c in curves)
    if not (hi > lo):
        return None, None
    grid = np.exp(np.linspace(np.log(lo), np.log(hi), n_grid))
    stack = np.array([np.interp(np.log(grid), np.log(r), D) for r, D, _ in curves])
    return grid, np.median(stack, axis=0)


def figure(data, metric, drive, out, n_collapsed, n_dust):
    spec = SPEC[metric]
    alphas = sorted({k[1] for k in data if k[0] == drive})
    Ms = sorted({k[2] for k in data if k[0] == drive})
    if not alphas:
        return
    fig, axs = plt.subplots(len(alphas), len(Ms), figsize=(4.0 * len(Ms), 2.7 * len(alphas)),
                            sharex=False, sharey=True, squeeze=False)

    label_of = {}
    med_y = []
    for i, a in enumerate(alphas):
        for j, M in enumerate(Ms):
            ax = axs[i][j]
            xs = []
            for gi in RUNGS:
                curves = data.get((drive, a, M, gi), [])
                if not curves:
                    continue
                label_of[gi] = curves[0][2]
                for r, D, _ in curves:
                    ax.plot(r, D, color=RUNG_COLOR[gi], alpha=0.22, linewidth=0.8, zorder=1)
                g, m = median_curve(curves)
                if g is not None:
                    ax.plot(g, m, color=RUNG_COLOR[gi], linewidth=2.1, zorder=3,
                            label=curves[0][2])
                    xs += [g[0], g[-1]]
                    med_y.append(m)
            if xs:
                lo, hi = min(xs), max(xs)
                pad = (hi / lo) ** 0.04 if hi > lo else 1.2
                ax.set_xlim(lo / pad, hi * pad)
            ax.set_xscale("log")
            ax.grid(color=GRID, linewidth=0.6)
            ax.set_axisbelow(True)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            if i == 0:
                ax.set_title("M = %d" % M, fontsize=11, fontweight="bold")
            if j == 0:
                ax.set_ylabel(spec["ylab"])
                ax.text(0.02, 0.93, AX.label(a), transform=ax.transAxes,
                        fontsize=12 if AX.kind == "alpha" else 10,
                        fontweight="bold", va="top")
            if i == len(alphas) - 1:
                ax.set_xlabel("radius  r")

    # Log y. D_PR runs from ~1 on a limit cycle to several hundred in the driven
    # sub-threshold cloud, so on a linear axis every curve below alpha=2 is a flat line on
    # the floor -- which hides the shape, and the shape is the entire content of a
    # scale-dependent measure.
    if med_y:
        allm = np.concatenate(med_y)
        allm = allm[np.isfinite(allm) & (allm > 0)]
        axs[0][0].set_yscale("log")                    # shared: sharey=True
        axs[0][0].set_ylim(max(np.percentile(allm, 0.5) * 0.7, 1e-2),
                           np.percentile(allm, 99.5) * 1.5)

    # The header is a fixed band of INCHES, not a fixed fraction of the figure. The
    # figure grows a row per series, so fractions tuned on the five-alpha figure put the
    # title, the subtitle and the legend on top of one another on a three-family one.
    H = fig.get_figheight()
    top = lambda inches: 1.0 - inches / H
    bot = lambda inches: inches / H

    handles = [plt.Line2D([], [], color=RUNG_COLOR[gi], linewidth=2.1,
                          label=label_of.get(gi, str(gi))) for gi in RUNGS if gi in label_of]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, top(0.7425)),
               ncol=len(handles), frameon=False, fontsize=10, columnspacing=1.8)

    fig.text(0.5, top(0.243), "%s — %s, N = %d"
             % (spec["ylab"].split("  ")[-1].strip("()"), drive.upper(), AX.N()),
             ha="center", va="top", fontsize=17, fontweight="bold", color=INK)
    fig.text(0.5, top(0.567), "thick = median over realizations on a shared log-r grid, "
                              "thin = the individual realizations",
             ha="center", va="top", fontsize=9.5, color=INK2)
    fig.text(0.5, bot(0.054), "columns are the subsample size M; the radius axis is absolute "
                         "and is NOT shared between recordings — r_min and r_max are "
                         "properties of each point cloud.   %d collapsed and %d dust cells "
                         "dropped." % (n_collapsed, n_dust),
             ha="center", fontsize=8.5, color=INK2)
    fig.tight_layout(rect=(0, bot(0.216), 1, top(1.0125)))
    fig.savefig(out, dpi=170)
    print("wrote", out)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("set_dir", nargs="?",
                    default=os.path.join(REPO, "results/metrics/levy_n3000/scaleDep"))
    ap.add_argument("--metric", choices=sorted(SPEC) + ["both"], default="both")
    ap.add_argument("--out-dir", default=None,
                    help="write here instead of <set>/figures/")
    add_axis_arg(ap)
    args = ap.parse_args()

    global AX
    AX = axis_from_args(args)
    out_dir = args.out_dir or os.path.join(args.set_dir, "figures")
    os.makedirs(out_dir, exist_ok=True)
    for metric in (sorted(SPEC) if args.metric == "both" else [args.metric]):
        data, n_coll, n_dust = load(args.set_dir, metric)
        print("%s: %d (drive,%s,M,rung) cells, %d collapsed, %d dust"
              % (metric, len(data), AX.kind, n_coll, n_dust))
        for drive in ("autonomous", "driven"):
            figure(data, metric, drive, os.path.join(out_dir, "%s_%s.png" % (metric, drive)),
                   n_coll, n_dust)


if __name__ == "__main__":
    main()
