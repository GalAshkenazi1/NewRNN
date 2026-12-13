#!/usr/bin/env python3
"""The correlation dimension as ONE number, against gain, at M = 1024.

READ-ONLY on a scaleDep metric set's `values.csv`.

    python3 research/pipeline/plots/plot_corr_slope.py results/metrics/levy_n3000/scaleDep
    python3 research/pipeline/plots/plot_corr_slope.py <set> --m 256 --axis family

`d_corr_slope` is the log-log slope of C(r) over the lowest radii that hold enough pairs
and have not started to saturate -- the r -> 0 limit of D_corr(r), which is the correlation
dimension proper. It is plotted WITH its fit quality because the two are not separable: a
slope from a window that was not straight is a number, not a dimension.

Each panel therefore carries an r² box, and any point whose own fit fell below R2_WARN is
drawn hollow in red instead of filled. A panel whose box reports a low median r² is one
whose curve should not be read, however smooth the curve looks.

One row per alpha, one column per drive. Thin lines are realizations -- each at its OWN
gains, because the ladder is built from each realization's own landmarks -- and the heavy
line is the rung-wise median across them, placed at the median gain of that rung.
"""
import argparse
import collections
import csv
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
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
from series_axis import axis_from_args  # noqa: E402

INK, INK2, GRID = "#0b0b0b", "#52514e", "#dcdcd8"
WARN = "#d6336c"
DRIVE_COLOR = {"autonomous": "#0f4a96", "driven": "#f47230"}
R2_WARN = 0.90
plt.rcParams.update({"font.size": 8.5, "axes.titlesize": 9, "axes.labelsize": 8.5,
                     "text.color": INK, "figure.facecolor": "white",
                     "axes.edgecolor": INK2, "axes.linewidth": 0.7})

# Two estimators of the SAME quantity -- D(r -> 0) -- reported with different evidence.
# corr_dim fits a slope, so its evidence is how straight the fit was. sdpr reads the limit
# off a curve that is already a dimension, so its evidence is whether that curve was FLAT:
# a high r2 with a large drift is a cleanly sloped curve, i.e. no limit at all.
SPEC = {
    "corr_dim": dict(value="d_corr_slope", qual="d_corr_slope_r2", n="d_corr_slope_n",
                     r_lo="d_corr_slope_r_lo", r_hi="d_corr_slope_r_hi",
                     ylabel="$D_{corr}$ = d log C(r) / d log r\nfitted at the smallest r",
                     n_r=8, fname="corr_dim_slope", what="SLOPE of log C(r) vs log r, "
                     "least-squares over the 8 smallest usable radii",
                     qual_name="r²", warn=lambda q: not (q >= 0.90),
                     warn_text="r² < 0.90"),
    "sdpr": dict(value="d_pr_limit", qual="d_pr_limit_drift", n="d_pr_limit_n",
                 r_lo="d_pr_limit_r_lo", r_hi="d_pr_limit_r_hi",
                 ylabel="$D_{PR}(r\\to 0)$\nvalue at smallest r, not a slope",
                 n_r=6, fname="sdpr_limit", what="VALUE of $D_{PR}(r)$ extrapolated to the "
                 "smallest usable radius -- no slope is taken, $D_{PR}$ is already a "
                 "dimension at each r",
                 qual_name="|drift|", warn=lambda q: not (abs(q) <= 0.25),
                 warn_text="|drift| > 0.25"),
}


def load(set_dir, M, AX, metric, sp):
    """One record per (recording, M): the slope and everything needed to judge it."""
    land = {}
    with open(os.path.join(DATA, "index.csv")) as fh:
        for r in csv.DictReader(fh):
            land[r["rec_id"]] = (float(r["g_star_eig"]), float(r["g_star_mle"]))

    cells = collections.defaultdict(dict)
    meta = {}
    with open(os.path.join(set_dir, "values.csv")) as fh:
        for r in csv.DictReader(fh):
            if r["metric"] != metric or int(float(r["M"])) != M:
                continue
            if r["quantity"] not in (sp["value"], sp["qual"], sp["n"],
                                     sp["r_lo"], sp["r_hi"]):
                continue
            k = (r["rec_id"], r["repeat"])
            cells[k][r["quantity"]] = float(r["value"])
            meta[k] = r

    rows = []
    for k, q in cells.items():
        r = meta[k]
        a = AX.key(r)
        if a is None or r["rec_id"] not in land:
            continue
        g_eig, g_mle = land[r["rec_id"]]
        rows.append(dict(series=a, realization=int(r["realization"]),
                         gain_index=int(r["gain_index"]), g=float(r["g"]),
                         label=r["label"], drive=r["drive"],
                         slope=q.get(sp["value"], np.nan),
                         r2=q.get(sp["qual"], np.nan),
                         r_lo=q.get(sp["r_lo"], np.nan),
                         r_hi=q.get(sp["r_hi"], np.nan),
                         n_fit=q.get(sp["n"], np.nan),
                         g_eig=g_eig, g_mle=g_mle))
    n_fin = sum(np.isfinite(r["slope"]) for r in rows)
    print("loaded %d cells at M = %d; %d have a slope, %d had no usable window"
          % (len(rows), M, n_fin, len(rows) - n_fin), flush=True)
    return rows


def band(ax, vals, color, label):
    """A landmark as min..max shading with the median dashed inside it."""
    if not vals:
        return
    lo, hi, med = min(vals), max(vals), float(np.median(vals))
    if hi > lo:
        ax.axvspan(lo, hi, color=color, alpha=0.11, lw=0, zorder=0)
    ax.axvline(med, color=color, lw=1.0, ls="--", alpha=0.85, zorder=1, label=label)


def panel(ax, rows, drive, AX, series, sp):
    sel = [r for r in rows if r["drive"] == drive]
    col = DRIVE_COLOR.get(drive, INK)
    band(ax, [r["g_eig"] for r in sel], "#2d7dd2", "g*_eig")
    band(ax, [r["g_mle"] for r in sel], "#c1121f", "g*_MLE")

    by_real = collections.defaultdict(list)
    for r in sel:
        by_real[r["realization"]].append(r)
    for real, rs in sorted(by_real.items()):
        rs = [r for r in sorted(rs, key=lambda r: r["g"]) if np.isfinite(r["slope"])]
        if not rs:
            continue
        ax.plot([r["g"] for r in rs], [r["slope"] for r in rs], "-", color=col,
                lw=0.7, alpha=0.40, zorder=2)
        good = [r for r in rs if np.isfinite(r["r2"]) and not sp["warn"](r["r2"])]
        bad = [r for r in rs if not (np.isfinite(r["r2"]) and not sp["warn"](r["r2"]))]
        ax.plot([r["g"] for r in good], [r["slope"] for r in good], "o", color=col,
                ms=2.4, alpha=0.55, mew=0, zorder=3)
        ax.plot([r["g"] for r in bad], [r["slope"] for r in bad], "o", mfc="none",
                mec=WARN, ms=4.2, mew=0.9, zorder=4)

    # rung-wise median, at the median gain of the rung
    by_rung = collections.defaultdict(list)
    for r in sel:
        by_rung[r["gain_index"]].append(r)
    pts = []
    for gi, rs in by_rung.items():
        v = [r["slope"] for r in rs if np.isfinite(r["slope"])]
        if v:
            pts.append((float(np.median([r["g"] for r in rs])), float(np.median(v)), len(v)))
    pts.sort()
    if pts:
        ax.plot([p[0] for p in pts], [p[1] for p in pts], "-", color=col, lw=2.0,
                zorder=5, label="median of %d" % max(p[2] for p in pts))
        ax.plot([p[0] for p in pts], [p[1] for p in pts], "o", color="white",
                mec=col, mew=1.3, ms=4.2, zorder=6)

    # the r2 box: the number that says whether the curve may be read at all
    r2 = np.array([r["r2"] for r in sel if np.isfinite(r["slope"]) and np.isfinite(r["r2"])])
    n_fit = np.array([r["n_fit"] for r in sel if np.isfinite(r["slope"])])
    n_nan = sum(1 for r in sel if not np.isfinite(r["slope"]))
    # the fit-quality line goes in the TITLE, not in the axes: every placement inside the
    # frame collided with the data in at least one panel, and this box must never be the
    # thing the reader has to move their eye around.
    stats = ""
    if r2.size:
        flagged = round(100 * np.mean([sp["warn"](v) for v in r2]))
        stats = ("%s: med %.3f · worst %.3f · flagged %d%% · %.1f/%d radii · no window %d/%d"
                 % (sp["qual_name"], np.median(np.abs(r2)), np.abs(r2).max() if
                    sp["qual_name"].startswith("|") else r2.min(),
                    flagged, np.mean(n_fit), sp["n_r"], n_nan, len(sel)))
    ax.set_xscale("log")
    ax.grid(True, color=GRID, lw=0.5, alpha=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(labelsize=7, colors=INK2)
    return stats


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("set_dir")
    ap.add_argument("--m", type=int, default=1024)
    ap.add_argument("--metric", default="corr_dim", choices=sorted(SPEC))
    ap.add_argument("--axis", default="alpha")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    AX = axis_from_args(args)
    sp = SPEC[args.metric]
    rows = load(args.set_dir, args.m, AX, args.metric, sp)
    if not rows:
        raise SystemExit("no %s rows at M = %d in %s" % (args.metric, args.m, args.set_dir))

    series = sorted({r["series"] for r in rows})
    drives = [d for d in ("autonomous", "driven") if any(r["drive"] == d for r in rows)]

    fig, axes = plt.subplots(len(series), len(drives),
                             figsize=(5.3 * len(drives), 2.5 * len(series)),
                             squeeze=False, sharex="col")
    for i, s in enumerate(series):
        srows = [r for r in rows if r["series"] == s]
        for j, d in enumerate(drives):
            ax = axes[i][j]
            stats = panel(ax, srows, d, AX, s, sp)
            if i == 0:
                ax.set_title("%s\n%s" % (d, stats), fontsize=7,
                             color=DRIVE_COLOR[d], linespacing=1.6)
            else:
                ax.set_title(stats, fontsize=7, color=INK2)
            if j == 0:
                ax.set_ylabel("%s\n%s" % (AX.label(s), sp["ylabel"]), fontsize=8)
            if i == len(series) - 1:
                ax.set_xlabel("gain  g")
            if i == 0 and j == 0:
                ax.legend(frameon=False, fontsize=6.6, loc="upper left", ncol=2)

    fig.suptitle("$D(r\\to 0)$ against gain  —  %s,  M = %d\n"
                 "y = %s\n"
                 "thin: each realization at its OWN gains.  heavy: rung-wise median.  "
                 "hollow red: %s for that point"
                 % (args.metric, args.m, sp["what"], sp["warn_text"]), fontsize=9.5)
    fig.tight_layout(rect=(0, 0, 1, 0.925 if len(series) > 3 else 0.84), h_pad=1.9)
    out = args.out or os.path.join(args.set_dir, "figures",
                                   "%s_vs_g_M%d.png" % (sp["fname"], args.m))
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out, dpi=165)
    print("wrote", out)


if __name__ == "__main__":
    main()
