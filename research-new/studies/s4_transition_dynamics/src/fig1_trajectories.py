#!/usr/bin/env python3
"""Figure 1 — normalized MLE trajectories, and their departure from the analytic branch.

Two rows of nine panels, one column per alpha.

TOP ROW      lambda against g~ = g/g*_eig, with the analytic branch ln(g~) drawn as a dashed
             reference. Below the linear instability every network in the run sits ON that branch
             to 4.6e-4 (verified in common.verify): the trajectory has relaxed to the origin, where
             tanh'(0) = 1 makes the tangent dynamics exactly W, so lambda = ln(g*rho) = ln(g~)
             regardless of alpha, realization or tail. The whole alpha-dependence of chaos onset
             is what happens to this curve AFTER it leaves that branch at g~ = 1.

BOTTOM ROW   the same data as lambda - ln(g~). Zero means "still on the branch". This is the row
             that carries information: the top row's vertical range is dominated by a universal
             curve that is identical in all nine panels, so differences between panels there are
             hard to see even though they are the point of the figure.

The shaded vertical span is the MEDIAN transition window [g_minus, g_plus]/g*_eig -- about 15% wide
for Gaussian weights, a hairline at alpha=1. That contrast between a long marginal plateau and an
abrupt crossing is the figure's subject.

Excluded units are drawn underneath in grey and take no part in any median or ribbon. They are
21% of the run and strongly alpha-dependent, so showing them is how a reader can tell whether
exclusion removed a biased slice -- but they are excluded precisely because their onset is not a
single number, so they must not enter a statistic.

Usage: python3 fig1_trajectories.py
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FixedFormatter, FixedLocator, NullFormatter, NullLocator

from common import (EXCL, INK, INK2, INK3, LADDER, ONSET, SURFACE, THEORY,
                    alpha_colors, load_curve, load_ladder, load_units, savefig_all, use_style)

XLIM = (0.55, 2.9)


def _curves(units):
    out = {}
    for r in units.itertuples():
        out[(r.alpha, r.realization)] = load_curve(r.alpha, r.realization, r.g_star_eig)
    return out


def main():
    use_style()
    u = load_units()
    thr = float(u.mle_threshold.iloc[0])
    alphas = sorted(u.alpha.unique())
    col = alpha_colors(alphas)
    kept, excl = u[~u.excluded], u[u.excluded]
    ck, ce = _curves(kept), _curves(excl)

    # Medians and quartiles are taken from `probe_mles` DIRECTLY -- the eight ladder exponents as
    # measured -- not interpolated off the full curve. The ladder is the common g~ grid, so these
    # are across-unit statistics at identical abscissae, with no interpolation anywhere.
    lad = {a: np.array([load_ladder(r.alpha, r.realization)
                        for r in kept[kept.alpha == a].itertuples()]) for a in alphas}

    fig, axes = plt.subplots(2, len(alphas), figsize=(2.05 * len(alphas), 6.6),
                             sharex=True, sharey="row")
    lnL = np.log(LADDER)

    for j, a in enumerate(alphas):
        sub = kept[kept.alpha == a]
        sube = excl[excl.alpha == a]
        c = col[a]
        M = lad[a]
        med = np.median(M, axis=0)
        q1, q3 = np.percentile(M, 25, axis=0), np.percentile(M, 75, axis=0)
        win = (sub.gt_minus.median(), sub.gt_plus.median())

        for row, resid in ((0, False), (1, True)):
            ax = axes[row, j]
            off = lnL if resid else 0.0

            ax.axvspan(win[0], win[1], color=ONSET, alpha=0.16, lw=0, zorder=0)
            # The span alone is not enough. At alpha=1 the window is 0.06% of g*, which is about
            # two pixels wide here, so the panel that most needs to show "onset is far out and the
            # crossing is abrupt" would show nothing at all. A line at the median onset is always
            # visible, whatever the window width.
            ax.axvline(win[1], color=ONSET, lw=1.2, alpha=0.9, zorder=2)
            ax.axvline(1.0, color=INK3, lw=0.9, ls=(0, (4, 3)), zorder=1)
            if not resid:
                ax.axhline(0.0, color=INK3, lw=0.9, ls=(0, (4, 3)), zorder=1)
                ax.plot(np.linspace(*XLIM, 200), np.log(np.linspace(*XLIM, 200)),
                        ls=(0, (5, 2)), color=THEORY, lw=1.3, zorder=5)
                # Only on the raw row. On the residual row the unresolved condition is still
                # |lambda| <= thr, NOT |lambda - ln(g~)| <= thr, so a band drawn around the
                # residual's zero would mark the wrong set of points.
                ax.axhspan(-thr, thr, color=INK3, alpha=0.22, lw=0, zorder=1)

            for r in sube.itertuples():
                g, m, _ = ce[(r.alpha, r.realization)]
                ax.plot(g, m - (np.log(g) if resid else 0.0), "-", color=EXCL, lw=0.7,
                        alpha=0.30, zorder=2)
            for r in sub.itertuples():
                g, m, _ = ck[(r.alpha, r.realization)]
                ax.plot(g, m - (np.log(g) if resid else 0.0), "-", color=c, lw=0.7,
                        alpha=0.12, zorder=3)

            ax.fill_between(LADDER, q1 - off, q3 - off, color=c, alpha=0.38, lw=0, zorder=4)
            ax.plot(LADDER, med - off, "-o", color=c, ms=3.4, lw=1.7, zorder=6,
                    mec=SURFACE, mew=0.6)

            ax.set_xscale("log")
            ax.set_xlim(*XLIM)
            # A log axis keeps its own minor ticks AND a scientific-notation formatter, so
            # set_xticklabels alone leaves "1.5  2x10^0  2.6" overlapping into one smear. Both the
            # minor locator and the minor formatter have to be cleared explicitly.
            ax.xaxis.set_major_locator(FixedLocator([0.6, 1.0, 1.5, 2.6]))
            ax.xaxis.set_major_formatter(FixedFormatter(["0.6", "1", "1.5", "2.6"]))
            ax.xaxis.set_minor_locator(NullLocator())
            ax.xaxis.set_minor_formatter(NullFormatter())
            if row == 0:
                ax.set_title(f"α = {a:g}   onset {win[1]:.2f}\n"
                             f"{len(sub)} kept · {len(sube)} excl.",
                             loc="left", color=INK, fontsize=9)
            else:
                ax.set_xlabel("g̃ = g / g*_eig")
            if j == 0:
                ax.set_ylabel("λ" if row == 0 else "λ − ln(g̃)")

    axes[0, 0].set_ylim(-0.75, 0.32)
    axes[1, 0].set_ylim(-1.35, 0.12)

    # One legend for the whole figure, built by hand so the proxies describe what the marks MEAN
    # rather than which call drew them.
    h = [plt.Line2D([], [], color=THEORY, ls=(0, (5, 2)), lw=1.4),
         plt.Line2D([], [], color=col[alphas[-1]], lw=1.7, marker="o", ms=3.4),
         matplotlib.patches.Patch(color=col[alphas[-1]], alpha=0.38),
         plt.Line2D([], [], color=EXCL, lw=1.0),
         matplotlib.patches.Patch(color=ONSET, alpha=0.16),
         matplotlib.patches.Patch(color=INK3, alpha=0.22)]
    h.insert(4, plt.Line2D([], [], color=ONSET, lw=1.3))
    lab = ["analytic branch  λ = ln(g̃)", "median over kept units (at the 8 common ladder gains)",
           "interquartile range", "excluded units (not in any statistic)",
           "median onset  g₊ / g*_eig", "median window  [g₋, g₊] / g*_eig",
           f"unresolved, |λ| ≤ {thr:g}  (raw row only)"]
    fig.legend(h, lab, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.055), fontsize=8.5)
    fig.suptitle("How λ approaches zero: every network sits on ln(g̃) until the linear instability, "
                 "then leaves it differently depending on α",
                 x=0.005, ha="left", color=INK, fontsize=11.5, y=1.105)
    fig.tight_layout()

    for f in savefig_all(fig, "transition_trajectories"):
        print("wrote", f)
    plt.close(fig)


if __name__ == "__main__":
    main()
