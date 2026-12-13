#!/usr/bin/env python3
"""Replot the conj/a1-a2 gain-axis figures on a real numeric x: v = g / g*_eig.

WHY. The existing gain-axis figures plot against the ladder RUNG -- an ordinal index labelled
`eig x 0.7`, `g*_MLE`, `mle x 1.35`. plots.jl:93-100 explains the reason: raw g differs ~4x across
alpha and the interpolation coordinate u up to 50x across realizations, so the rung was the only x
every realization shared. That was correct at the time. What it costs is now measurable:

    rung         v = g/g*_eig across the 8 realizations
    eig x 0.7    0.700 -> 0.700      (fixed: defined off g*_eig)
    g*_eig       1.000 -> 1.000      (fixed)
    g*_MLE       1.006 -> 25.176     (!!)
    mle x 1.7    1.710 -> 42.799     (!!)

Every rung at or below g*_eig is a fixed multiple of g*_eig and so sits at one v. Every rung above
it is defined off g*_MLE -- the anchor that turned out not to be a property of the network -- and
those rungs mix points from 1x to 25x the critical gain into a single marker. The old figures are
not wrong, but above g*_eig they average together networks that are nowhere near each other.

WHAT THIS DOES INSTEAD. x = v = g / g*_eig, per realization, from each unit's own g*_eig. Since
every realization now sits at its own x, the aggregate cannot come from summary.csv; each panel
draws one faint line per realization plus a bold median interpolated onto a common log-v grid. The
realization spread is then visible rather than hidden a second time.

The vertical markers are g*_mass(p)/g*_eig -- the gain at which p% of the eigenvalues have crossed
the unit circle. That is the "stretch scale", and unlike g*_MLE it is exact: one eigenvalue solve,
no simulation, no starting state.

THE LAST FIGURE IS THE ONE THAT MATTERS. Rescaling v by the stretch, (v-1)/(stretch-1), would make
different alpha comparable -- but the stretch is itself strongly alpha-dependent, so normalising by
it divides out part of the effect being measured. Both versions are drawn side by side, and whether
the curves collapse is reported as a RESULT rather than assumed by the choice of axis.

Usage: python3 replot_xticks.py [--metric pr_cov_sb] [--p 0.01]
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FuncFormatter
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(os.path.dirname(HERE), "figures")
CONJ = os.path.abspath(os.path.join(HERE, "..", ".."))
Q2 = ("/home/gal-ashkenazi/code/RNN Research/NewRNN/research-new/q2_critical_gain/v2/"
      "results/q2v2_mle_20261102T120953")

C1, C2, C3 = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, INK3 = "#0b0b0b", "#52514e", "#8a8984"
SURFACE, GRID = "#fcfcfb", "#e3e2dd"
plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": INK3, "axes.labelcolor": INK, "axes.titlecolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False,
    "font.size": 9, "axes.titlesize": 10.5, "legend.frameon": False,
    "lines.linewidth": 2, "figure.dpi": 150,
})

MLABEL = {"pr_cov_sb": "PR (covariance, split-block)", "pr_pear_sb": "PR (correlation, split-block)",
          "pr_cov": "PR (covariance, naive)", "pr_pear": "PR (correlation, naive)",
          "svca_ev_n": "SVCA components for 90% var", "svca_slope": "SVCA log-log slope"}


def nice_log_x(ax, lo, hi, n=5, lim=True):
    """Plain, non-colliding ticks on a log axis that spans less than a decade.

    Under a decade there are no decade ticks, so matplotlib labels the MINOR ones and they run
    into each other ("1.3 x 10^0 1.4 x 10^0 ...").

    `lim` also CLAMPS the axis to [lo, hi]. Without it matplotlib keeps autoscaling to the full
    data range while the ticks describe only part of it, so the curves bunch up against the left
    spine and most of the panel is blank -- which is exactly what happened here, because three
    alpha = 1 realizations run out to v = 42.8.
    """
    if not (np.isfinite(lo) and np.isfinite(hi)) or lo <= 0 or hi <= lo:
        return
    t = np.unique(np.round(np.exp(np.linspace(np.log(lo), np.log(hi), n)), 2))
    ax.xaxis.set_major_locator(FixedLocator(t))
    ax.xaxis.set_minor_locator(FixedLocator([]))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    if lim:
        ax.set_xlim(lo / 1.03, hi * 1.03)


def vlim(sub, col="v", pad=1.18):
    """The x-range worth showing: out to where half the realizations still have data.

    The gains were PLACED using the g*_MLE ladder, so when g*_MLE was badly misplaced that
    realization's rungs land far out in v -- 97.4% of all points sit at v <= 2.3, and the tail
    beyond it belongs to three alpha = 1 realizations (one reaching 42.8). Scaling the axis to
    those wastes the panel. The per-realization median of the maximum is a robust stopping point:
    past it the bold median curve cannot be drawn anyway, since fewer than half the realizations
    have coverage.
    """
    mx = sub.groupby(["alpha", "realization"])[col].max()
    hi = min(float(np.median(mx)) * pad, float(sub[col].max()))
    if "stretch" in sub.columns and col == "v":      # keep the dotted marker on screen
        hi = max(hi, float(sub.stretch.median()) * 1.08)
    return float(sub[col].min()), hi


def note_clipped(ax, sa, hi, col="v", y=0.955):
    """Say so on the panel when realizations continue past the right edge.

    `y` moves it clear of whatever else occupies the corner -- the faceted panels have a free
    top-right, the single-alpha figures put their legend there.
    """
    mx = sa.groupby("realization")[col].max()
    n = int((mx > hi * 1.03).sum())
    if n:
        top = mx.max()
        ax.text(0.985, y,
                f"{n} real. continue to v = {top:.0f}" if top >= 10 else
                f"{n} real. continue to v = {top:.1f}",
                transform=ax.transAxes, fontsize=6.8, color=INK3, ha="right", va="top")


def save(fig, name, sub=""):
    d = os.path.join(OUT, sub) if sub else OUT
    os.makedirs(d, exist_ok=True)
    p = os.path.join(d, name)
    fig.savefig(p, bbox_inches="tight")
    plt.close(fig)
    return p


def load(p_mass):
    pr = pd.read_csv(os.path.join(CONJ, "per_realization.csv"))
    u = pd.read_csv(os.path.join(Q2, "units.csv"))
    n0 = len(pr)
    m = pr.merge(u[["alpha", "realization", "g_star_eig", "g_star_eigenmass", "g_star_mle"]],
                 on=["alpha", "realization"], how="left")
    assert len(m) == n0, "join changed the row count"
    assert m.g_star_eig.notna().all(), "some (alpha, realization) had no Q2 landmark"
    m["v"] = m.g / m.g_star_eig
    m["stretch"] = m.g_star_eigenmass / m.g_star_eig          # at Q2's p = 1%
    # verification #5: the landmark rung must land exactly on v = 1
    s = m[m.label == "g*_eig"]
    assert np.allclose(s.v, 1.0, atol=1e-12), "g*_eig rung is not at v = 1"
    return m


# How the 8 realizations are combined into the bold curve. Set once from --agg in main().
#
# It is a real choice, not a formatting detail: at a given gain the realizations differ by up to
# 37x, so the mean sits up to 2.2x above the median (alpha = 1.95 at the dip, where one realization
# is 20x the others). The three options answer different questions:
#
#   median   the typical network. Unmoved by one extreme realization.
#   mean     the arithmetic average. On a log axis a single large realization dominates it, which
#            is informative if you care about the ensemble total and misleading if you want "what
#            a network does".
#   geomean  the average of log D, exponentiated. The mean that matches a log y-axis, and the same
#            quantity the task-3 variance split is built on.
AGG = "median"
AGG_LABEL = {"median": "median", "mean": "mean", "geomean": "geometric mean"}


def _combine(A):
    """Collapse the per-realization rows of A into one curve, per AGG."""
    with np.errstate(all="ignore"):
        if AGG == "mean":
            return np.nanmean(A, axis=0)
        if AGG == "geomean":
            return np.exp(np.nanmean(np.log(np.where(A > 0, A, np.nan)), axis=0))
        return np.nanmedian(A, axis=0)


def agg_curve(sub, metric, n_grid=60, xcol="v"):
    """Combine realizations on a common log-x grid, only where >=4 of them have coverage.

    `xcol` is explicit rather than renamed into place: the collapse figure carries both `v` and the
    rescaled `w`, and renaming one to the other's name leaves two columns called `v`, after which
    `sub.v` silently returns a DataFrame instead of a Series.
    """
    # Use the MEDIAN of the per-realization endpoints, not their intersection: realizations reach
    # very different gains (v runs to 1.8 for one network and 42 for another), so intersecting
    # throws away most of the measured range. Coverage is still enforced per grid point below.
    rmin = sub.groupby("realization")[xcol].min()
    rmax = sub.groupby("realization")[xcol].max()
    lo = float(np.median(rmin)) if len(rmin) else np.nan
    hi = float(np.median(rmax)) if len(rmax) else np.nan
    lo = max(lo, float(sub[xcol].min()))
    hi = min(hi, float(sub[xcol].max()))
    if not (np.isfinite(lo) and np.isfinite(hi)) or hi <= lo:
        return None, None
    grid = np.exp(np.linspace(np.log(lo), np.log(hi), n_grid))
    cols = []
    for _, s in sub.groupby("realization"):
        s = s.sort_values(xcol)
        ok = s[metric].notna()
        if ok.sum() < 2:
            continue
        cols.append(np.interp(grid, s[xcol][ok], s[metric][ok], left=np.nan, right=np.nan))
    if len(cols) < 4:
        return None, None
    A = np.vstack(cols)
    y = _combine(A)
    y[np.sum(np.isfinite(A), axis=0) < 4] = np.nan
    return grid, y


def mark(ax, sub):
    ax.axvline(1.0, color=INK3, lw=1.2, ls="-")
    st = float(sub.stretch.median())
    ax.axvline(st, color=INK3, lw=1.0, ls=":")
    return st


# ---------------------------------------------------------------------------------------------
def fig_why(m):
    """The justification: how far apart the realizations are at each rung."""
    ref = m[["gain_index", "label"]].drop_duplicates().sort_values("gain_index")
    fig, ax = plt.subplots(figsize=(8.4, 4.2))
    for _, r in ref.iterrows():
        s = m[m.gain_index == r.gain_index].v
        y = r.gain_index
        ax.plot([s.min(), s.max()], [y, y], color=C1, lw=3, solid_capstyle="round", alpha=.75)
        ax.plot([s.median()], [y], "o", color=C2, ms=6, mec=SURFACE, mew=1.2, zorder=3)
    ax.axvline(1.0, color=INK3, lw=1.2)
    ax.set_xscale("log")
    ax.set_yticks(ref.gain_index); ax.set_yticklabels(ref.label)
    ax.invert_yaxis()
    ax.set_xlabel(r"$v = g\,/\,g^*_{eig}$   (log scale)")
    ax.set_title("Each ladder rung, in real gain units\n"
                 "bar = range over the 8 realizations, dot = median", loc="left", fontsize=10.5)
    ax.text(0.99, 1.012, "rungs at or below $g^*_{eig}$ sit at one $v$ (no bar); "
            "those above are defined off $g^*_{MLE}$",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=8, color=INK2)
    fig.tight_layout()
    return save(fig, "why_the_rung_axis_hides_this.png")


def fig_dg_M(m, metric, M):
    """D vs v at fixed M, faceted by alpha (8 alphas cannot be 8 categorical colours)."""
    sub = m[(m.M == M) & m[metric].notna()]
    if not len(sub):
        return None
    alphas = sorted(sub.alpha.unique())
    nc = 4; nr = int(np.ceil(len(alphas) / nc))
    fig, axes = plt.subplots(nr, nc, figsize=(3.3 * nc, 2.8 * nr), squeeze=False,
                             sharex=True, sharey=True)
    for k, a in enumerate(alphas):
        ax = axes[k // nc][k % nc]
        sa = sub[sub.alpha == a]
        for _, s in sa.groupby("realization"):
            s = s.sort_values("v")
            ax.plot(s.v, s[metric], "-", color=C1, lw=0.9, alpha=0.30)
        g, med = agg_curve(sa, metric)
        if g is not None:
            ax.plot(g, med, "-", color=C1, lw=2.6, zorder=3)
        mark(ax, sa)
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_title(rf"$\alpha$ = {a:g}", loc="left", fontsize=9.5)
        if k // nc == nr - 1:
            ax.set_xlabel(r"$v = g/g^*_{eig}$")
        if k % nc == 0:
            ax.set_ylabel(MLABEL.get(metric, metric))
    for k in range(len(alphas), nr * nc):
        axes[k // nc][k % nc].axis("off")
    # sharex=True, so ticks are set ONCE from the global range -- a per-panel call would be
    # overwritten by the last panel and the labels would crowd at the right edge. The range is
    # shared on purpose: the whole point of faceting by alpha is that the panels are comparable,
    # so a per-panel range would defeat it.
    lo, hi = vlim(sub)
    for k, a in enumerate(alphas):
        ax = axes[k // nc][k % nc]
        nice_log_x(ax, lo, hi, 4)
        note_clipped(ax, sub[sub.alpha == a], hi)
    fig.tight_layout()
    fig.suptitle(f"D vs gain at M = {M}, on $g/g^*_{{eig}}$\n"
                 "faint = one realization, bold = " + AGG_LABEL[AGG] + "; solid line $g^*_{eig}$, "
                 "dotted $g^*_{mass}(1\\%)$",
                 y=1.0 + 0.10 / (2.8 * nr), x=0.004, ha="left", va="bottom", fontsize=11)
    return save(fig, f"dg_M_{metric}_M{M}.png", "dg_M")


def fig_dgM_a(m, metric, a, max_m=6):
    """D vs v at one alpha, one curve per M. M is ordinal -> one-hue ramp, capped at 6 steps."""
    sub = m[(m.alpha == a) & m[metric].notna()]
    if not len(sub):
        return None
    all_M = sorted(sub.M.unique())
    Ms = [all_M[i] for i in np.linspace(0, len(all_M) - 1, min(max_m, len(all_M))).astype(int)]
    cmap = plt.get_cmap("Blues")
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    drawn = []
    for i, M in enumerate(Ms):
        c = cmap(0.30 + 0.62 * i / max(len(Ms) - 1, 1))
        g, med = agg_curve(sub[sub.M == M], metric)
        if g is None:
            continue
        drawn.append(g)
        ax.plot(g, med, "-", color=c, lw=2.2, label=f"M = {M}")
    st = mark(ax, sub)
    ax.set_xscale("log"); ax.set_yscale("log")
    # Medians only -> fit the axis to the curves, but never cut off the stretch marker.
    lo = min(g.min() for g in drawn) if drawn else sub.v.min()
    hi = max(g.max() for g in drawn) if drawn else sub.v.max()
    nice_log_x(ax, lo, max(hi, st * 1.05), 5)
    note_clipped(ax, sub, hi, y=0.035)
    ax.set_xlabel(r"$v = g\,/\,g^*_{eig}$"); ax.set_ylabel(MLABEL.get(metric, metric))
    ax.set_title(rf"D vs gain at $\alpha$ = {a:g}  ({AGG_LABEL[AGG]} over 8 realizations)" "\n"
                 rf"solid $g^*_{{eig}}$, dotted $g^*_{{mass}}(1\%)$ = {st:.2f}",
                 loc="left", fontsize=10.5)
    ax.legend(fontsize=8.5, labelcolor=INK2, loc="upper right", ncol=2)
    if len(Ms) < len(all_M):
        # int() because these come out of pandas as np.int64, whose repr is "np.int64(8)"
        ax.text(0.01, 0.02,
                "M shown: " + ", ".join(str(int(x)) for x in Ms) +
                "\nall M measured: " + ", ".join(str(int(x)) for x in all_M),
                transform=ax.transAxes, fontsize=7, color=INK2, va="bottom")
    fig.tight_layout()
    return save(fig, f"dgM_a_{metric}_a{str(a).replace('.','p')}.png", "dgM_a")


def fig_collapse(m, metric, M):
    """The result, not an assumption: do the alphas collapse when rescaled by the stretch?"""
    # v > 1 strictly: at v = 1 the rescaled coordinate w is exactly 0, and a log grid cannot
    # start there -- that is why this panel was empty on the first run.
    sub = m[(m.M == M) & m[metric].notna() & (m.v > 1.0 + 1e-9)].copy()
    if not len(sub):
        return None
    sub["w"] = (sub.v - 1.0) / (sub.stretch - 1.0)
    alphas = sorted(sub.alpha.unique())
    cmap = plt.get_cmap("Blues")
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.4))
    for ax, xcol, lab in ((axes[0], "v", r"$v = g/g^*_{eig}$"),
                          (axes[1], "w", r"$(v-1)\,/\,(\mathrm{stretch}-1)$")):
        drawn = []
        for i, a in enumerate(alphas):
            g, med = agg_curve(sub[sub.alpha == a], metric, xcol=xcol)
            if g is None:
                continue
            drawn.append(g)
            ax.plot(g, med, "-", lw=2.2,
                    color=cmap(0.28 + 0.64 * i / max(len(alphas) - 1, 1)),
                    label=rf"$\alpha$ = {a:g}")
        ax.set_xscale("log"); ax.set_yscale("log")
        # Only medians are drawn here, so fit the axis to the CURVES rather than to the raw
        # points -- otherwise the panel keeps room for data that was never plotted.
        if drawn:
            nice_log_x(ax, min(g.min() for g in drawn), max(g.max() for g in drawn), 5)
        ax.set_xlabel(lab); ax.set_ylabel(MLABEL.get(metric, metric))
    axes[0].set_title("A. plain — nothing divided out", loc="left")
    axes[1].set_title("B. rescaled by each network's stretch scale", loc="left")
    axes[1].legend(fontsize=8, labelcolor=INK2, loc="center left",
                   bbox_to_anchor=(1.01, 0.5), ncol=1)
    fig.tight_layout()
    fig.suptitle(f"Does the α-dependence survive rescaling by the spectral stretch?  (M = {M})\n"
                 "If B collapses and A does not, the α-effect IS the spread of the spectral edge.",
                 y=1.0 + 0.10 / 4.4, x=0.004, ha="left", va="bottom", fontsize=11)
    return save(fig, f"stretch_collapse_{metric}_M{M}.png")


def main():
    global AGG, OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("--metric", default="pr_cov_sb")
    ap.add_argument("--agg", default="median", choices=["median", "mean", "geomean"],
                    help="how to combine the 8 realizations into the bold curve")
    args = ap.parse_args()
    AGG = args.agg
    # Each aggregator writes its own tree, so the versions sit side by side for comparison
    # instead of overwriting each other.
    if AGG != "median":
        OUT = OUT + "_" + AGG
    m = load(0.01)
    metric = args.metric
    assert metric in m.columns, f"{metric} not in per_realization.csv"

    print(f"rows {len(m)} | alphas {sorted(m.alpha.unique())} | "
          f"M {sorted(m.M.unique())} | metric {metric}")
    made = [fig_why(m)]
    for M in (8, 64, 512, 2000):
        p = fig_dg_M(m, metric, M)
        p and made.append(p)
    for a in sorted(m.alpha.unique()):
        p = fig_dgM_a(m, metric, a)
        p and made.append(p)
    p = fig_collapse(m, metric, 2000)
    p and made.append(p)

    # the table behind fig_why, as a csv for the writeup
    ref = (m.groupby(["gain_index", "label"]).v.agg(["min", "median", "max"]).reset_index()
           .sort_values("gain_index"))
    ref["max_over_min"] = ref["max"] / ref["min"]
    tp = os.path.join(os.path.dirname(HERE), "v_spread_by_rung.csv")
    ref.to_csv(tp, index=False)
    print(f"\n{len(made)} figures:")
    for p in made:
        print("  ", p)
    print("  ", tp)


if __name__ == "__main__":
    main()
