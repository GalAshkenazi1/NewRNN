#!/usr/bin/env python3
"""g*_MLE / g*_eig across weight families — the question the landmark stage exists to answer.

READ-ONLY on `results/families_n3025/landmarks/<family>/q2v3_*/` and the alpha-stable
reference run.

    python3 research/studies/weight_families/src/compare_landmarks.py
    python3 research/studies/weight_families/src/compare_landmarks.py --levy-run <dir>

THE RATIO, NOT THE GAP, and that is forced. The families have no common absolute scale: a
log-normal W and an alpha-stable W are not expressible in the same weight units, and
`make_gaussian_sampler` is already a factor sqrt(2) off the alpha-stable sampler at alpha=2
(q2.jl:19-22). But both landmarks scale as 1/c under W0 -> c*W0, so their RATIO is
scale-invariant and is the only cross-family comparison that means anything. The absolute
g*_eig and g*_MLE are printed in the table for completeness, never plotted against each other.

EACH FAMILY HAS ITS OWN x-AXIS -- alpha, sigma, or the mixing weight c -- so this is small
multiples, not one crowded panel. The parameters are not commensurable and putting them on a
shared axis would invent a correspondence that does not exist. What IS shared is y, so the
panels can be read against each other, and the Gaussian control is drawn in every panel as the
"no tails, no structure" baseline.
"""
import argparse
import csv
import glob
import json
import os
import sys
from collections import defaultdict

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
RESULTS = os.path.join(REPO, "studies", "weight_families", "results")
LEVY_GLOB = os.path.join(REPO, "studies", "q2_critical_gain", "v3",
                         "results_N3000", "q2v3_*")

INK, INK2, GRID = "#0b0b0b", "#52514e", "#dddbd6"
ACCENT, CONTROL = "#2b6cb0", "#d97706"     # validated pair: CVD dE 24.1, normal dE 31.5
plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9.5,
                     "text.color": INK, "figure.facecolor": "white",
                     "axes.edgecolor": INK2})

PARAM_LABEL = {"alpha": r"stability index  $\alpha$",
               "sigma": r"log-normal tail  $\sigma$",
               "c":     "spatial share of mean-square  $c$",
               "none":  ""}
TITLE = {"levy": "alpha-stable", "gauss": "Gaussian",
         "lognormal": "signed log-normal",
         "gauss_plus_spatial": "Gaussian + spatial",
         "lognormal_plus_spatial": "log-normal + spatial"}
ORDER = ["levy", "lognormal", "gauss_plus_spatial", "lognormal_plus_spatial"]


def read_units(run_dir):
    """-> list of kept rows. Excluded units are dropped: an excluded unit has no resolved
    onset, so its `ratio` is not a measurement of anything."""
    path = os.path.join(run_dir, "units.csv")
    if not os.path.isfile(path):
        return []
    out = []
    with open(path) as fh:
        for r in csv.DictReader(fh):
            if str(r.get("excluded", "")).strip().lower() in ("true", "1"):
                continue
            try:
                ratio = float(r["ratio"])
            except (KeyError, ValueError):
                continue
            if not np.isfinite(ratio):
                continue
            out.append({"param": float(r["alpha"]), "ratio": ratio,
                        "g_eig": float(r["g_star_eig"]), "g_mle": float(r["g_star_mle"]),
                        "realization": int(r["realization"])})
    return out


def n_excluded(run_dir):
    path = os.path.join(run_dir, "units.csv")
    if not os.path.isfile(path):
        return 0, 0
    tot = exc = 0
    with open(path) as fh:
        for r in csv.DictReader(fh):
            tot += 1
            if str(r.get("excluded", "")).strip().lower() in ("true", "1"):
                exc += 1
    return exc, tot


def discover(levy_run=None):
    """-> {family: (param_name, rows, (n_excluded, n_total))}"""
    fams = {}
    for d in sorted(glob.glob(os.path.join(RESULTS, "*", "q2v3_*"))):
        fj = os.path.join(d, "family.json")
        if not os.path.isfile(fj):
            continue
        meta = json.load(open(fj))
        rows = read_units(d)
        if rows:
            fams[meta["family"]] = (meta.get("param_name", "?"), rows, n_excluded(d))
    runs = sorted(glob.glob(levy_run or LEVY_GLOB))
    if runs:
        rows = read_units(runs[-1])
        if rows:
            fams["levy"] = ("alpha", rows, n_excluded(runs[-1]))
    return fams


def by_param(rows, key="ratio"):
    d = defaultdict(list)
    for r in rows:
        d[r["param"]].append(r[key])
    return {p: np.array(v) for p, v in sorted(d.items())}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--levy-run", default=None)
    ap.add_argument("--out", default=os.path.join(RESULTS, "ratio_by_family.png"))
    ap.add_argument("--csv", default=os.path.join(RESULTS, "ratio_by_family.csv"))
    args = ap.parse_args()

    fams = discover(args.levy_run)
    if not fams:
        sys.exit("no landmark runs found under %s" % RESULTS)

    # ---- the table, which is also the accessible view of the figure --------------------
    hdr = "%-24s %-8s %8s %7s %9s %9s %7s %s" % (
        "family", "param", "value", "n", "g*_eig", "g*_MLE", "ratio", "IQR")
    print(hdr); print("-" * len(hdr))
    recs = []
    for fam in list(ORDER) + [f for f in fams if f not in ORDER]:
        if fam not in fams:
            continue
        pname, rows, (exc, tot) = fams[fam]
        ratios, eigs, mles = by_param(rows), by_param(rows, "g_eig"), by_param(rows, "g_mle")
        for p in ratios:
            v = ratios[p]
            q1, q3 = np.percentile(v, [25, 75])
            print("%-24s %-8s %8.4g %7d %9.4g %9.4g %7.3f  %.3f-%.3f" % (
                fam, pname, p, len(v), np.median(eigs[p]), np.median(mles[p]),
                np.median(v), q1, q3))
            recs.append(dict(family=fam, param_name=pname, param=p, n=len(v),
                             g_star_eig=np.median(eigs[p]), g_star_mle=np.median(mles[p]),
                             ratio_median=np.median(v), ratio_q1=q1, ratio_q3=q3,
                             n_excluded=exc, n_total=tot))
        if exc:
            print("%-24s   (%d of %d units excluded — no resolved onset)" % ("", exc, tot))
    with open(args.csv, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(recs[0].keys()))
        w.writeheader(); w.writerows(recs)
    print("\nwrote", args.csv)

    # ---- the figure --------------------------------------------------------------------
    gauss_med = None
    if "gauss" in fams:
        gauss_med = float(np.median([r["ratio"] for r in fams["gauss"][1]]))

    panels = [f for f in ORDER if f in fams]
    if not panels:
        print("nothing to plot"); return
    # Floor the width at the title's length: with one family a 4-inch figure clips both the
    # title and the footer, and that only shows up when you render it.
    width = max(11.0, 3.5 * len(panels) + 0.5)
    fig, axs = plt.subplots(1, len(panels), figsize=(width, 4.6),
                            sharey=True, squeeze=False)
    axs = axs[0]
    allv = [r["ratio"] for f in panels for r in fams[f][1]]
    if gauss_med is not None:
        allv.append(gauss_med)
    lo, hi = min(allv), max(allv)
    pad = 0.08 * (hi - lo) if hi > lo else 0.5

    for ax, fam in zip(axs, panels):
        pname, rows, (exc, tot) = fams[fam]
        r = by_param(rows)
        xs = sorted(r)
        # every realization, so the spread is visible and the median is not mistaken for a
        # measurement of one network
        for x in xs:
            ax.scatter([x] * len(r[x]), r[x], s=22, c=ACCENT, alpha=0.40,
                       linewidths=0, zorder=2)
        med = [np.median(r[x]) for x in xs]
        q1 = [np.percentile(r[x], 25) for x in xs]
        q3 = [np.percentile(r[x], 75) for x in xs]
        ax.vlines(xs, q1, q3, color=ACCENT, linewidth=2.0, alpha=0.85, zorder=3)
        ax.plot(xs, med, color=ACCENT, linewidth=2.0, marker="o", markersize=6.5,
                markeredgecolor="white", markeredgewidth=1.0, zorder=4,
                label="median over realizations")
        if gauss_med is not None:
            ax.axhline(gauss_med, color=CONTROL, linewidth=2.0, linestyle="--",
                       zorder=1, label="Gaussian control")
        ax.set_title(TITLE.get(fam, fam), fontsize=11, fontweight="bold")
        ax.set_xlabel(PARAM_LABEL.get(pname, pname))
        ax.grid(axis="y", color=GRID, linewidth=0.7)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        if exc:
            ax.text(0.02, 0.02, "%d/%d excluded" % (exc, tot), transform=ax.transAxes,
                    fontsize=8, color=INK2, va="bottom")
    axs[0].set_ylabel(r"$g^*_{MLE}\, /\, g^*_{eig}$")
    # A single wide-window realization (the alpha=1 corpus reaches 8.4 against a median of
    # 2.0) flattens every other family onto the floor of a linear axis. The ratio is a
    # multiplicative quantity anyway -- "twice as far above the edge" is the reading -- so a
    # log axis is the honest one whenever the spread is wide.
    use_log = hi / max(lo, 1e-9) > 5
    if use_log:
        axs[0].set_yscale("log")
        axs[0].set_ylim(lo / 1.25, hi * 1.25)
        for ax in axs:
            ax.yaxis.set_major_formatter(
                matplotlib.ticker.FuncFormatter(lambda v, _: ("%g" % v)))
    else:
        axs[0].set_ylim(lo - pad, hi + pad)

    h, l = axs[0].get_legend_handles_labels()
    # One series needs no legend box -- the panel title already names it.
    if len(h) >= 2:
        fig.legend(h, l, loc="upper center", bbox_to_anchor=(0.5, 0.93), ncol=len(h),
                   frameon=False, fontsize=9.5, columnspacing=2.0)
    fig.text(0.5, 0.988, "How far chaos onset sits above the linear instability",
             ha="center", va="top", fontsize=17, fontweight="bold", color=INK)
    fig.text(0.5, 0.945, "the ratio is scale-invariant, which is what makes these families "
                         "comparable at all",
             ha="center", va="top", fontsize=10, color=INK2)
    fig.text(0.5, 0.012, "dots = individual realizations, bar = interquartile range.  "
                         "excluded units (no resolved onset) are not plotted.",
             ha="center", fontsize=8.5, color=INK2)
    fig.tight_layout(rect=(0, 0.05, 1, 0.885))
    fig.savefig(args.out, dpi=170)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
