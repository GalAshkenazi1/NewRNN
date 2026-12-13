#!/usr/bin/env python3
"""Four figures from a PR metric set.

    d_vs_g_per_alpha.png        D against gain, one panel per alpha, both landmarks marked
    d_vs_alpha_at_gmle.png      D against alpha at the g*_MLE rung
    d_vs_alpha_at_geig.png      D against alpha at the g*_eig rung
    nan_table_alpha_x_gain.png  alpha x rung, each cell = how many recordings returned NaN
    summary.csv                 the numbers behind all four

READ-ONLY. Every number comes from `<set>/values.csv` plus `results/<corpus>/data/index.csv`; nothing is
simulated and no trajectory is opened.

    python3 research/pipeline/plots/plot_pr.py results/levy_n3000/metrics/covPR [--metric pr_cov] [--M 3000]
    python3 research/pipeline/plots/plot_pr.py <set> --axis family --out-dir <dir>

Figures land in `<set>/figures/`, or in `--out-dir`.

The SERIES AXIS is alpha by default and `family` for the weight-families corpus; see
`series_axis.py`. Everything else -- the bands, the rungs, the NaN table -- is the same
figure either way, which is the point: the two corpora are meant to be read side by side.

Why the index join
------------------
`values.csv` carries the selector columns it needs for plotting (alpha, gain_index, g, drive)
but NOT the two landmarks, because those describe the *network*, not the measurement.
`results/<corpus>/data/index.csv` has them per recording, so the join is on `rec_id`.

Why the landmarks are drawn as bands, not lines
-----------------------------------------------
g*_eig and g*_MLE are measured per realization and differ between them -- at alpha = 1 the
spread is large. A single dashed line at the median would claim a precision the data does not
have, so each landmark is drawn as a shaded min..max band with the median as the line inside
it. Where the band is wide, "D at g*_MLE" is a different x for every realization, and the
per-realization curves are the honest reading.

Collapsed rungs
---------------
Below g*_eig an autonomous network relaxes to x = 0, PR is undefined, and the metric writes
NaN with collapsed = 1. Those points are dropped here rather than plotted as zero: they are
missing by construction, not low-dimensional.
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
from paths import DATA  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from series_axis import Axis, add_axis_arg, axis_from_args  # noqa: E402

# ---- style (matches studies/s6_dm_hyperbola) ----
INK = "#0b0b0b"
INK2 = "#52514e"
GRID = "#e4e3df"
DRIVE_COLOR = {"autonomous": "#184f95", "driven": "#eb6834"}
EIG_COLOR = "#52514e"
MLE_COLOR = "#a32b2a"

plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 9.5, "axes.labelsize": 9,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "text.color": INK, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "figure.facecolor": "white",
})

MLE_RUNG_LABEL = "g*_MLE"       # the rung whose gain IS the landmark (gain_index 10)
EIG_RUNG_LABEL = "g*_eig"       # likewise (gain_index 4)

# Set by main() from --axis. Module-level for the same reason as YLABEL: five figure
# functions need it and threading it through five signatures buys nothing.
AX = Axis("alpha")


def log(*a):
    print(*a, flush=True)


def load(set_dir, metric, M, quantity):
    """Rows of (alpha, realization, gain_index, g, drive, v) joined with the two landmarks.

    `quantity` is the column of the metric to plot. Every metric in the registry emits
    several, and which one is THE number is a property of the metric, not of this script:
    pr_cov emits `pr`, svca emits `slope`, entropy emits one per timescale.
    """
    idx = {}
    with open(os.path.join(DATA, "index.csv")) as fh:
        for r in csv.DictReader(fh):
            idx[r["rec_id"]] = (float(r["g_star_eig"]), float(r["g_star_mle"]))

    rows, n_collapsed, n_missing_idx = [], 0, 0
    collapsed = {}
    with open(os.path.join(set_dir, "values.csv")) as fh:
        for r in csv.DictReader(fh):
            if r["metric"] != metric or int(float(r["M"])) != M:
                continue
            if r["quantity"] == "collapsed":
                collapsed[r["rec_id"]] = float(r["value"]) > 0.5
            if r["quantity"] != quantity:
                continue
            if r["rec_id"] not in idx:
                n_missing_idx += 1
                continue
            # None = this row belongs to the other corpus (see series_axis.Axis.key).
            a = AX.key(r)
            if a is None:
                continue
            v = float(r["value"])
            g_eig, g_mle = idx[r["rec_id"]]
            rows.append(dict(rec_id=r["rec_id"], alpha=a,
                             realization=int(r["realization"]),
                             gain_index=int(r["gain_index"]), g=float(r["g"]),
                             label=r["label"], drive=r["drive"], v=v,
                             g_eig=g_eig, g_mle=g_mle))
    # NaN rows are KEPT, flagged. The D(.) figures drop them; the NaN table counts them, and
    # it can only count them because they were not thrown away on the way in.
    for r in rows:
        r["finite"] = bool(np.isfinite(r["v"]))
        r["collapsed"] = collapsed.get(r["rec_id"], False)
        if not r["finite"]:
            n_collapsed += 1
    if n_missing_idx:
        log("WARNING: %d value rows had no index entry and were dropped" % n_missing_idx)
    log("loaded %d %s values at M = %d (%d of them NaN)"
    % (len(rows), quantity, M, n_collapsed))
    # a NaN that the metric did not flag as collapsed would be a different problem
    unflagged = [r["rec_id"] for r in rows if not r["finite"] and not r["collapsed"]]
    if unflagged:
        log("WARNING: %d NaN values were NOT flagged collapsed, e.g. %s"
            % (len(unflagged), unflagged[0]))
    return rows


# What the y axis says. Set by main() from --ylabel, so every figure agrees without
# threading the string through five signatures.
YLABEL = "D  (participation ratio)"
QUANTITY = "pr"

DEFAULT_YLABEL = {
    "pr": "D  (participation ratio)",
    "slope": "SVCA spectrum slope",
    "r2": "SVCA power-law fit  R²",
    "n_reliable": "reliable SVCA components",
    "rqa_entr": "recurrence entropy",
    "n_active": "active neurons",
}


def _band(ax, lo, hi, med, color, label):
    """A landmark as min..max shading with the median inside it."""
    if hi > lo:
        ax.axvspan(lo, hi, color=color, alpha=0.10, lw=0, zorder=0)
    ax.axvline(med, color=color, ls="--", lw=1.1, zorder=1, label=label)


def fig_d_of_g(rows, out_dir, metric, M):
    """One panel per series: PR against gain, every realization drawn, both landmarks marked."""
    rows = [r for r in rows if r["finite"]]
    alphas = sorted({r["alpha"] for r in rows})
    drives = sorted({r["drive"] for r in rows})
    fig, axes = plt.subplots(1, len(alphas), figsize=(3.05 * len(alphas), 3.9),
                             sharey=True)
    axes = np.atleast_1d(axes)

    for ax, a in zip(axes, alphas):
        sub = [r for r in rows if r["alpha"] == a]
        for drive in drives:
            dsub = [r for r in sub if r["drive"] == drive]
            color = DRIVE_COLOR.get(drive, INK2)
            by_real = defaultdict(list)
            for r in dsub:
                by_real[r["realization"]].append(r)
            for real, rr in sorted(by_real.items()):
                rr.sort(key=lambda r: r["g"])
                ax.plot([r["g"] for r in rr], [r["v"] for r in rr],
                        color=color, lw=0.7, alpha=0.38, zorder=2)
            # median curve, taken rung by rung: the rungs are the same construction in every
            # realization, their raw g values are not, so both axes take the median.
            by_rung = defaultdict(list)
            for r in dsub:
                by_rung[r["gain_index"]].append(r)
            pts = sorted((np.median([r["g"] for r in v]), np.median([r["v"] for r in v]))
                         for v in by_rung.values())
            if pts:
                ax.plot([p[0] for p in pts], [p[1] for p in pts], color=color, lw=1.9,
                        marker="o", ms=3.0, zorder=3,
                        label="%s (median of %d)" % (drive, len(by_real)))

        eig = np.array([r["g_eig"] for r in sub])
        mle = np.array([r["g_mle"] for r in sub])
        if eig.size:
            _band(ax, eig.min(), eig.max(), float(np.median(eig)), EIG_COLOR, "g*_eig")
            _band(ax, mle.min(), mle.max(), float(np.median(mle)), MLE_COLOR, "g*_MLE")
        ax.set_yscale("log")
        ax.set_title(AX.label(a).replace("\n", " "))
        ax.set_xlabel("gain  g")
    axes[0].set_ylabel("%s, M = %d" % (YLABEL, M))
    # Figure-level, under the title: inside the first panel it covered the curves, and
    # which corner is free depends on the metric -- PR climbs to the right, entropy
    # saturates along the top, so no fixed `loc` is safe across all of them.
    handles, labels_ = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels_, loc="upper center", bbox_to_anchor=(0.5, 0.945),
               ncol=len(handles), frameon=False, fontsize=8.5, columnspacing=2.0)
    fig.suptitle("%s against the gain ladder, N = %d, %s (%s)"
             % (YLABEL, AX.N(), metric, QUANTITY), y=0.99, fontsize=10.5)
    fig.text(0.5, 0.005,
             "thin lines: one realization each. shaded bands: min..max of the landmark across "
             "realizations. autonomous rungs below g*_eig collapse to x = 0 and are absent.",
             ha="center", fontsize=7, color=INK2)
    fig.tight_layout(rect=(0, 0.035, 1, 0.885))
    path = os.path.join(out_dir, "d_vs_g_per_%s.png" % AX.kind)
    fig.savefig(path, dpi=190)
    plt.close(fig)
    log("wrote", path)


def fig_d_of_alpha(rows, out_dir, metric, M, rung_label, fname):
    """PR at one named rung against the series axis, one line per drive."""
    sel = [r for r in rows if r["label"] == rung_label and r["finite"]]
    n_nan = sum(1 for r in rows if r["label"] == rung_label and not r["finite"])
    if not sel:
        log("WARNING: no finite PR at rung %r -- figure skipped" % rung_label)
        return
    alphas = sorted({r["alpha"] for r in sel})
    drives = sorted({r["drive"] for r in sel})

    fig, ax = plt.subplots(figsize=(5.0, 3.6))
    for drive in drives:
        color = DRIVE_COLOR.get(drive, INK2)
        med, lo, hi, xs = [], [], [], []
        for a in alphas:
            v = np.array([r["v"] for r in sel if r["drive"] == drive and r["alpha"] == a])
            if not v.size:
                continue
            xs.append(a)
            med.append(np.median(v))
            lo.append(v.min())
            hi.append(v.max())
            ax.plot(np.full(v.shape, a), v, ls="none", marker="o", ms=3.0,
                    color=color, alpha=0.40, zorder=2)
        if xs:
            ax.fill_between(xs, lo, hi, color=color, alpha=0.12, lw=0, zorder=1)
            ax.plot(xs, med, color=color, lw=1.9, marker="s", ms=4.5, zorder=3,
                    label="%s (median)" % drive)
    # log y: the autonomous values sit near 1 at both landmark rungs while the driven ones
    # reach the hundreds, and on a linear axis the autonomous curve is a flat line on the
    # floor -- which hides that it is flat in alpha, the thing the figure is for.
    allv = np.array([r["v"] for r in sel])
    if allv.max() / max(allv.min(), 1e-12) > 20:
        ax.set_yscale("log")
    ax.set_xlabel(AX.name)
    ax.set_ylabel("%s, M = %d" % (YLABEL, M))
    ax.set_title("%s at the %s rung, N = %d, %s (%s)"
             % (YLABEL, rung_label, AX.N(), metric, QUANTITY))
    ax.set_xticks(alphas)
    if AX.kind != "alpha":      # alpha ticks are already its own numbers; leave them be
        ax.set_xticklabels([AX.tick(a) for a in alphas], fontsize=8)
    ax.legend(fontsize=7.5)
    note = ("dots: one realization each. band: min..max over realizations.\n"
            "%s is measured per network, so each dot sits at its own gain." % rung_label)
    if n_nan:
        note += ("\n%d of %d recordings at this rung collapsed and are absent."
                 % (n_nan, n_nan + len(sel)))
    fig.text(0.5, 0.012, note, ha="center", va="bottom", fontsize=7, color=INK2)
    fig.tight_layout(rect=(0, 0.11 + (0.035 if n_nan else 0.0), 1, 1))
    path = os.path.join(out_dir, fname)
    fig.savefig(path, dpi=190)
    plt.close(fig)
    log("wrote", path)


def fig_nan_table(rows, out_dir, metric, M):
    """alpha x gain rung, one panel per drive, each cell = how many recordings returned NaN.

    This is the map of where the measurement has no answer, which is a property of the
    dynamics and not a defect: below g*_eig an autonomous network sits at x = 0 and PR is
    undefined. The cells to look at are the ones ABOVE g*_eig.
    """
    drives = sorted({r["drive"] for r in rows})
    alphas = sorted({r["alpha"] for r in rows})
    # rungs ordered by their median gain, so the vertical axis reads as the ladder does;
    # gain_index order would put the four appended rungs (15-18) out of place.
    g_of = defaultdict(list)
    lab_of = {}
    for r in rows:
        g_of[r["gain_index"]].append(r["g"])
        lab_of[r["gain_index"]] = r["label"]
    rungs = sorted(g_of, key=lambda gi: np.median(g_of[gi]))

    n_total = np.zeros((len(rungs), len(alphas)))
    counts = {}
    for drive in drives:
        C = np.zeros((len(rungs), len(alphas)))
        for i, gi in enumerate(rungs):
            for j, a in enumerate(alphas):
                cell = [r for r in rows if r["drive"] == drive
                        and r["gain_index"] == gi and r["alpha"] == a]
                C[i, j] = sum(1 for r in cell if not r["finite"])
                if drive == drives[0]:
                    n_total[i, j] = len(cell)
        counts[drive] = C
    vmax = max(1.0, max(C.max() for C in counts.values()))

    fig, axes = plt.subplots(1, len(drives), figsize=(3.6 * len(drives), 6.0), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, drive in zip(axes, drives):
        C = counts[drive]
        im = ax.imshow(C, cmap="Reds", vmin=0, vmax=vmax, aspect="auto",
                       origin="lower", interpolation="nearest")
        for i in range(C.shape[0]):
            for j in range(C.shape[1]):
                n = int(C[i, j])
                ax.text(j, i, str(n), ha="center", va="center", fontsize=7.5,
                        color="white" if C[i, j] > 0.6 * vmax else INK)
        ax.set_xticks(range(len(alphas)))
        ax.set_xticklabels([AX.tick(a) for a in alphas],
                           fontsize=7.5 if AX.kind == "family" else None)
        ax.set_xlabel(AX.short)
        ax.set_title("%s  (%d NaN of %d)" % (drive, int(C.sum()), int(n_total.sum())))
        ax.grid(False)
    axes[0].set_yticks(range(len(rungs)))
    axes[0].set_yticklabels(["%2d  %s" % (gi, lab_of[gi]) for gi in rungs], fontsize=7.5)
    axes[0].set_ylabel("gain rung  (index and label, ordered by median g)")
    fig.colorbar(im, ax=axes.tolist(), label="recordings with %s = NaN (of 6)" % QUANTITY,
                 fraction=0.035, pad=0.02)
    fig.suptitle("Where %s has no value: collapsed recordings per (%s, rung), N = %d, %s"
                 % (QUANTITY, AX.kind, AX.N(), metric), fontsize=10.5)
    fig.text(0.5, 0.012,
             "6 realizations per cell. NaN means mean per-neuron variance < 1e-8 -- the "
             "network is at the fixed point, not low-dimensional.",
             ha="center", va="bottom", fontsize=7, color=INK2)
    path = os.path.join(out_dir, "nan_table_%s_x_gain.png" % AX.kind)
    fig.savefig(path, dpi=190, bbox_inches="tight")
    plt.close(fig)
    log("wrote", path)


def write_summary(rows, out_dir, metric, M):
    """The numbers behind the two figures, so a plot never has to be read off by eye."""
    path = os.path.join(out_dir, "summary.csv")
    by = defaultdict(list)
    for r in rows:
        by[(r["drive"], r["alpha"], r["gain_index"], r["label"])].append(r)
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["drive", AX.kind, "gain_index", "label", "n", "n_nan", "g_median",
                    "g_star_eig_median", "g_star_mle_median",
                    "pr_median", "pr_min", "pr_max"])
        for k in sorted(by, key=lambda k: (k[0], k[1], k[2])):
            v = by[k]
            fin = [r for r in v if r["finite"]]
            vv = np.array([r["v"] for r in fin]) if fin else np.array([np.nan])
            # The series key is numeric so that sorting and the axes work (see
            # series_axis); on the family axis it is a position, not a measurement, so
            # the table writes the family's name instead of the code that stood for it.
            key = list(k)
            if AX.kind != "alpha":
                key[1] = AX.slug(k[1])
            w.writerow(key + [len(fin), len(v) - len(fin),
                                  "%.6f" % np.median([r["g"] for r in v]),
                                  "%.6f" % np.median([r["g_eig"] for r in v]),
                                  "%.6f" % np.median([r["g_mle"] for r in v]),
                                  "%.4f" % np.median(vv), "%.4f" % vv.min(),
                                  "%.4f" % vv.max()])
    log("wrote", path)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("set_dir", help="a metric set directory holding values.csv")
    ap.add_argument("--metric", default="pr_cov")
    ap.add_argument("--quantity", default="pr",
                    help="which emitted column of the metric to plot (default: pr)")
    ap.add_argument("--ylabel", default=None,
                    help="y-axis name (default: derived from --quantity)")
    ap.add_argument("--out-name", default=None,
                    help="subdirectory of figures/ to write into (default: figures/)")
    ap.add_argument("--out-dir", default=None,
                    help="write here instead of <set>/figures/<out-name>")
    add_axis_arg(ap)
    ap.add_argument("--M", type=int, default=None,
                    help="which M to plot (default: the largest present)")
    args = ap.parse_args()

    set_dir = os.path.abspath(args.set_dir)
    vals = os.path.join(set_dir, "values.csv")
    if not os.path.isfile(vals):
        raise SystemExit("no values.csv in %s" % set_dir)

    if args.M is None:
        Ms = set()
        with open(vals) as fh:
            for r in csv.DictReader(fh):
                if r["metric"] == args.metric and r["quantity"] == args.quantity:
                    Ms.add(int(float(r["M"])))
        if not Ms:
            raise SystemExit("metric %r with quantity %r is not in %s"
                             % (args.metric, args.quantity, vals))
        args.M = max(Ms)
        log("M not given; using the largest present: %d" % args.M)

    global YLABEL, QUANTITY, AX
    AX = axis_from_args(args)
    QUANTITY = args.quantity
    YLABEL = args.ylabel or DEFAULT_YLABEL.get(args.quantity, args.quantity)

    out_dir = args.out_dir or os.path.join(set_dir, "figures", args.out_name or "")
    os.makedirs(out_dir, exist_ok=True)

    rows = load(set_dir, args.metric, args.M, args.quantity)
    if not rows:
        raise SystemExit("nothing to plot")
    fig_d_of_g(rows, out_dir, args.metric, args.M)
    fig_d_of_alpha(rows, out_dir, args.metric, args.M,
                   MLE_RUNG_LABEL, "d_vs_%s_at_gmle.png" % AX.kind)
    fig_d_of_alpha(rows, out_dir, args.metric, args.M,
                   EIG_RUNG_LABEL, "d_vs_%s_at_geig.png" % AX.kind)
    fig_nan_table(rows, out_dir, args.metric, args.M)
    write_summary(rows, out_dir, args.metric, args.M)


if __name__ == "__main__":
    main()
