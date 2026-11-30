#!/usr/bin/env python3
"""Figure 2 — where the crossing is, and how sharp it is. Plus the two quotable CSVs.

Three panels.

A   dlambda/dg~ against g~, one curve per alpha, median with a 25-75 band across kept units.
    Computed as CHORD SLOPES ON THE LADDER GRID and nothing else. v3's eight probe gains are
    probe_factors * g*_eig, so in g~ they are identically 0.6, 0.8, 0.95, 1.05, 1.2, 1.5, 2.0, 2.6
    for every network: every unit therefore contributes a difference over the SAME well-separated
    interval (all >= 0.100 in ln g~), and no unit can produce a spike. Differentiating the full
    bisection grid instead would be indefensible -- it clusters probes around each unit's own
    transition, 378 of 1350 units have an adjacent pair closer than 2e-3 in ln g~, and against
    lambda noise of 1e-4..1e-3 that manufactures slopes of order 60, the size of the real alpha=1
    result. The fault is the spacing of the abscissa, so no smoother repairs it.

B1  median onset g~ = g_plus/g*_eig per alpha, with bootstrap 95% CI and the [g_minus, g_plus]
    window drawn as a vertical range -- the MACROSCOPIC offset.

B2  median slope at the onset crossing per alpha on a log axis -- the MICROSCOPIC sharpness. This
    comes from units.csv's `slope_local` (the chord across the resolved bracket) with no
    differentiation at all, in both natural abscissae.

    B2 carries a caveat in the figure itself, because the alpha=1 number is not a derivative. At
    alpha=1 the bracket is TOLERANCE-LIMITED: median width 0.056% of g*_MLE against a stopping
    floor of 0.055%, with 52 of 85 kept units flagged. The chord is taken across an interval
    narrower than the run resolved, so the slope is a LOWER BOUND on sharpness. Alphas whose kept
    units are mostly tolerance-limited are drawn as open markers; the fully resolved ones (no unit
    tolerance-limited, alpha >= 1.9) are filled.

Usage: python3 fig2_derivatives.py
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FixedFormatter, FixedLocator, NullFormatter, NullLocator

from common import (FIGDIRS, INK, INK2, INK3, LADDER, ONSET, RESULTS, SURFACE, THEORY,
                    alpha_colors, boot_ci, chord_slopes, load_units, ladder_matrix, savefig_all,
                    use_style)

# An alpha is drawn "resolved" when no kept unit at that alpha hit the stopping tolerance.
TOL_SRC = "tolerance_limited"


def build(u):
    """Per-unit and per-alpha tables. Returns (per_unit, per_alpha, slopes_by_alpha, mids)."""
    kept = u[~u.excluded].copy()
    rows, mids = [], None
    for a in sorted(kept.alpha.unique()):
        sub = kept[kept.alpha == a]
        L = ladder_matrix(sub)
        S, mids = chord_slopes(L)                       # dlambda/dln(g~), (n, 7)
        for i, r in enumerate(sub.itertuples()):
            rows.append(dict(
                alpha=a, realization=int(r.realization),
                gt_minus=r.gt_minus, gt_plus=r.gt_plus,
                band_frac_of_gstar=r.band_frac_of_gstar,
                slope_local=r.slope_local,
                dl_dlng_onset=r.dl_dlng, dl_dgt_onset=r.dl_dgt,
                interval_source=r.interval_source,
                **{f"chord_{LADDER[k]:g}_to_{LADDER[k+1]:g}": S[i, k] for k in range(7)},
            ))
    per_unit = pd.DataFrame(rows)

    out = []
    for a in sorted(kept.alpha.unique()):
        s = per_unit[per_unit.alpha == a]
        k = kept[kept.alpha == a]
        d = dict(alpha=a, n_kept=len(s),
                 n_tolerance_limited=int((k.interval_source == TOL_SRC).sum()))
        for name, v in (("onset_gt", s.gt_plus), ("gt_minus", s.gt_minus),
                        ("band_pct_of_gstar", 100 * s.band_frac_of_gstar),
                        ("dl_dlng_onset", s.dl_dlng_onset),
                        ("dl_dgt_onset", s.dl_dgt_onset)):
            m, lo, hi = boot_ci(v)
            d[f"{name}_median"], d[f"{name}_ci_lo"], d[f"{name}_ci_hi"] = m, lo, hi
        for k7 in range(7):
            c = f"chord_{LADDER[k7]:g}_to_{LADDER[k7+1]:g}"
            d[c + "_median"] = float(np.median(s[c]))
        out.append(d)
    return per_unit, pd.DataFrame(out), mids


def panel_a(ax, per_unit, mids, alphas, col):
    # IQR bands for REPRESENTATIVE alphas only. Nine translucent bands over the same seven
    # abscissae overlap into an unreadable wash in which no individual range can be traced; the
    # median lines are thin enough that all nine can stay.
    band_for = [a for a in (1.0, 1.25, 1.5, 1.75, 2.0) if a in alphas]
    for a in alphas:
        s = per_unit[per_unit.alpha == a]
        C = s[[f"chord_{LADDER[k]:g}_to_{LADDER[k+1]:g}" for k in range(7)]].to_numpy()
        # dlambda/dg~ = (dlambda/dln g~) / g~, evaluated at each interval's geometric centre --
        # the right centre for a ratio abscissa.
        D = C / mids[None, :]
        if a in band_for:
            ax.fill_between(mids, np.percentile(D, 25, axis=0), np.percentile(D, 75, axis=0),
                            color=col[a], alpha=0.17, lw=0, zorder=1)
        ax.plot(mids, np.median(D, axis=0), "-o", color=col[a], ms=3.4, lw=1.5,
                label=f"α={a:g}" + ("  (IQR)" if a in band_for else ""),
                mec=SURFACE, mew=0.6, zorder=3)
    ax.axvline(1.0, color=INK3, lw=0.9, ls=(0, (4, 3)))
    ax.axhline(0.0, color=INK3, lw=0.9, ls=(0, (4, 3)))
    # Below the instability lambda = ln(g~) exactly, so dlambda/dg~ = 1/g~ identically -- the first
    # two ladder intervals land on this line for every alpha, which is the derivative-side
    # confirmation of the analytic branch in Figure 1.
    ax.plot(mids, 1 / mids, ls=(0, (5, 2)), color=THEORY, lw=1.2, zorder=2)
    # Placed out on the dashed line at high g~, where the panel is empty. At the left end, where
    # the line starts, it ran straight into the legend.
    ax.annotate("analytic branch:  dλ/dg̃ = 1/g̃", (mids[5], 1 / mids[5]), xytext=(-8, 9),
                textcoords="offset points", color=THEORY, fontsize=8, ha="right")
    ax.set_xscale("log")
    ax.xaxis.set_major_locator(FixedLocator([0.7, 1.0, 1.5, 2.3]))
    ax.xaxis.set_major_formatter(FixedFormatter(["0.7", "1", "1.5", "2.3"]))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel("g̃ = g / g*_eig   (geometric centre of each ladder interval)")
    ax.set_ylabel("dλ / dg̃")
    ax.set_title("A.  Derivative profile, from ladder chords\n"
                 "median and IQR over kept units", loc="left", color=INK)
    ax.legend(ncol=2, fontsize=7.2, loc="upper right", columnspacing=1.0, handlelength=1.6)


def panel_b1(ax, pa, col):
    x = np.arange(len(pa))
    for i, r in enumerate(pa.itertuples()):
        ax.plot([i, i], [r.gt_minus_median, r.onset_gt_median], "-", color=col[r.alpha],
                lw=7, alpha=0.30, solid_capstyle="butt")
    ax.errorbar(x, pa.onset_gt_median,
                yerr=[pa.onset_gt_median - pa.onset_gt_ci_lo,
                      pa.onset_gt_ci_hi - pa.onset_gt_median],
                fmt="o", ms=5, color=ONSET, ecolor=INK2, elinewidth=1.1, capsize=2.5,
                label="onset  g₊ / g*_eig  (95% CI)")
    ax.axhline(1.0, color=INK3, lw=0.9, ls=(0, (4, 3)))
    ax.annotate("g*_eig", (len(pa) - 0.5, 1.0), xytext=(2, 4), textcoords="offset points",
                color=INK2, fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{a:g}" for a in pa.alpha])
    ax.set_xlabel("α")
    ax.set_ylabel("g / g*_eig")
    ax.set_title("B1.  Macroscopic offset\nshaded bar = median transition window [g₋, g₊]",
                 loc="left", color=INK)
    ax.legend(fontsize=8, loc="upper right")


def panel_b2(ax, pa):
    x = np.arange(len(pa))
    resolved = pa.n_tolerance_limited.to_numpy() == 0
    for name, c, lab in (("dl_dlng_onset", ONSET, "dλ / d ln g"),
                         ("dl_dgt_onset", THEORY, "dλ / dg̃")):
        m = pa[f"{name}_median"].to_numpy()
        lo = pa[f"{name}_ci_lo"].to_numpy()
        hi = pa[f"{name}_ci_hi"].to_numpy()
        ax.plot(x, m, "-", color=c, lw=1.5, alpha=0.8, zorder=2)
        ax.errorbar(x, m, yerr=[m - lo, hi - m], fmt="none", ecolor=c, elinewidth=1.1,
                    capsize=2.5, zorder=3)
        # Filled = every kept unit's bracket was threshold-limited, so the chord is a real
        # derivative. Open = some units stopped at the tolerance floor, so the chord spans an
        # interval narrower than the run resolved and the value is a LOWER BOUND on sharpness.
        ax.plot(x[resolved], m[resolved], "o", color=c, ms=6, mec=SURFACE, mew=0.7, zorder=4,
                label=f"{lab} — fully resolved")
        ax.plot(x[~resolved], m[~resolved], "o", mfc=SURFACE, mec=c, mew=1.5, ms=6.5, zorder=4,
                label=f"{lab} — tolerance-limited (lower bound)")
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{a:g}" for a in pa.alpha])
    ax.set_xlabel("α")
    ax.set_ylabel("slope at the onset crossing   (log)")
    ax.set_title("B2.  Microscopic sharpness\nfrom the resolved bracket, not differentiated",
                 loc="left", color=INK)
    ax.legend(fontsize=7.2, loc="upper right")
    for i, r in enumerate(pa.itertuples()):
        if r.n_tolerance_limited:
            ax.annotate(f"{r.n_tolerance_limited}/{r.n_kept}", (i, r.dl_dlng_onset_median),
                        xytext=(0, 11), textcoords="offset points", ha="center",
                        fontsize=6.5, color=INK2)


def main():
    use_style()
    os.makedirs(RESULTS, exist_ok=True)
    u = load_units()
    per_unit, pa, mids = build(u)
    alphas = sorted(pa.alpha)
    col = alpha_colors(alphas)

    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.8))
    panel_a(axes[0], per_unit, mids, alphas, col)
    panel_b1(axes[1], pa, col)
    panel_b2(axes[2], pa)
    fig.suptitle("Where the crossing is, and how sharp it is: a roughly constant offset in gain, "
                 "and a 670× spread in sharpness",
                 x=0.005, ha="left", color=INK, fontsize=12, y=1.04)
    fig.tight_layout()
    for f in savefig_all(fig, "crossing_derivatives"):
        print("wrote", f)
    plt.close(fig)

    # dict.fromkeys dedupes while keeping order: RESULTS is already the parent of one FIGDIR
    # entry but not the same path, and on a rerun the list must not write the same file twice.
    for d in dict.fromkeys([RESULTS] + FIGDIRS):
        os.makedirs(d, exist_ok=True)
        pa.to_csv(os.path.join(d, "crossing_derivatives_by_alpha.csv"), index=False)
        per_unit.to_csv(os.path.join(d, "crossing_slopes_per_unit.csv"), index=False)
        print(f"wrote both CSVs to {d}")

    s1 = pa.loc[pa.alpha == 1.0, "dl_dlng_onset_median"].iloc[0]
    s2 = pa.loc[pa.alpha == 2.0, "dl_dlng_onset_median"].iloc[0]
    print(f"\nonset slope dλ/dln g: α=1 {s1:.3f}, α=2 {s2:.4f}, ratio {s1 / s2:.1f}×")
    print(pa[["alpha", "n_kept", "n_tolerance_limited", "onset_gt_median",
              "band_pct_of_gstar_median", "dl_dlng_onset_median"]].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
