#!/usr/bin/env python3
"""Four figures on the gain transition. No new simulation -- everything is read off finished runs.

    python3 make_figures.py

FIGURES

  fig1_mle_vs_gain_all_alphas   lambda(g) for all 15 alphas on one axis, RAW gain.
  fig2_mle_per_alpha            one panel per alpha, lambda(g) with g*_eig and g*_MLE marked.
  fig3_dPR_dlng_all_alphas      dD/dln(g~) for 8 alphas, D = naive covariance PR at M = 2000.
  fig4_gstar_vs_alpha           g*_eig and g*_MLE per alpha, their difference and their ratio.

SOURCES

  Figures 1, 2, 4   Q2 v3 combined run. 2250 units, 15 alphas, 1572 kept after exclusions.
                    lambda is sampled on the LADDER: 8 gains at fixed multiples of each unit's own
                    g*_eig (0.6 ... 2.6). Those multiples are identical for every unit, so the
                    ladder is a common grid in g~ = g/g*_eig -- but NOT in raw g, which is the axis
                    asked for here. See the note on x-scatter below.

  Figure 3          Q1 v1 conj/a1-a2. 8 alphas x 8 realizations x 14 gain rungs, driven sweep
                    (sigma = 0.01). Chosen over the sweeps/ run, which has the same rungs but only
                    4 alphas.

TWO THINGS THE FIGURES ARE HONEST ABOUT, BOTH FORCED BY THE DATA

  RAW GAIN SPREADS THE LADDER. g*_eig = 1/rho(W0) varies between realizations, and for heavy tails
  it varies a lot: its coefficient of variation across units is 37% at alpha = 1 and 0.67% at
  alpha = 2. On a g~ axis every unit sits on the same 8 abscissae; on a RAW g axis they do not. So
  each ladder marker here carries a horizontal 25-75 bar, and it is wide at low alpha by
  construction, not by noise. The median is still the right summary -- it is just a summary of a
  genuinely spread population rather than of a common grid.

  THE Q1 RUNG GRID IS NOT UNIFORMLY SAFE TO DIFFERENTIATE. Rungs 5 and 6 sit at u = 0.05 and 0.10
  of the way from g*_eig to g*_MLE, which at alpha >= 1.5 is only ~0.008 apart in ln(g~). PR falls
  by an order of magnitude across them, so those chords reach ~1e4 while the chaotic-branch chords
  are O(1e2). s4 refused to differentiate a grid this dense because there the numerator was NOISE;
  here the collapse is real signal and the narrow denominator is the whole problem. Nothing is
  dropped -- figure 3 uses a symmetric-log y axis so both scales read, and marks which chords came
  from denominators below s4's MIN_DLNG = 0.01 guard.
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
OUT = os.path.join(HERE, "out")

Q2 = os.path.join(ROOT, "research-new/q2_critical_gain/v3/results_combined/q2v3_combined_20261125")
Q1 = os.path.join(ROOT, "research-new/q1_dimensionality/v1/results/conj/a1-a2")

# v3's bisect_probe_factors. In g~ these ARE the ladder, identically for every unit.
LADDER = np.array([0.6, 0.8, 0.95, 1.05, 1.2, 1.5, 2.0, 2.6])
MIN_DLNG = 0.01       # s4's guard; here it only FLAGS a chord, it does not delete one
BOOT_N, BOOT_SEED = 2000, 20261123

# --- design tokens, carried over from studies/s4_transition_dynamics/src/common.py -------------
INK, INK2, INK3 = "#0b0b0b", "#52514e", "#8a8984"
SURFACE, GRID = "#fcfcfb", "#e3e2dd"
FAINT = "#b9b7b1"
THEORY = "#2a78d6"     # the analytic ln(g~) branch
ONSET = "#eb6834"      # g*_MLE
EIGC = "#2a78d6"       # g*_eig

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": INK3, "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": INK2, "ytick.color": INK2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False,
    "font.size": 9, "axes.titlesize": 9.5, "legend.frameon": False,
    "pdf.fonttype": 42,          # real text in the vector output, not outlines
})


def alpha_colors(alphas):
    """alpha is ORDERED, so it maps to a perceptually uniform ramp (dark = heavy tails), never to
    categorical hues."""
    cm = matplotlib.colormaps["viridis"]
    a = sorted(alphas)
    return {x: cm(0.06 + 0.86 * i / max(1, len(a) - 1)) for i, x in enumerate(a)}


def save(fig, stem):
    os.makedirs(OUT, exist_ok=True)
    paths = []
    for ext in ("png", "pdf"):
        p = os.path.join(OUT, f"{stem}.{ext}")
        fig.savefig(p, dpi=200 if ext == "png" else None, bbox_inches="tight")
        paths.append(p)
    plt.close(fig)
    print("  wrote", "  ".join(os.path.basename(p) for p in paths))
    return paths


def boot_ci(v, n=BOOT_N, seed=BOOT_SEED, q=(2.5, 97.5), stat=np.median):
    """Percentile bootstrap CI of `stat`. Seeded, so the same data always gives the same figure."""
    v = np.asarray([x for x in np.asarray(v, float) if np.isfinite(x)])
    if v.size == 0:
        return np.nan, np.nan, np.nan
    rng = np.random.default_rng(seed)
    b = stat(rng.choice(v, size=(n, v.size), replace=True), axis=1)
    return float(stat(v)), float(np.percentile(b, q[0])), float(np.percentile(b, q[1]))


# ===== Q2: lambda(g) =============================================================================
def probe_path(alpha, r):
    """Julia writes floats as "1.0"/"1.375"; python's %g would write "1" and miss the file."""
    p = os.path.join(Q2, "probes", f"probe_a{float(alpha)!s}_r{int(r)}.npz")
    return p if os.path.exists(p) else os.path.join(Q2, "probes", f"probe_a{alpha:g}_r{int(r)}.npz")


def load_q2():
    """Kept units, plus the (n_units, 8) ladder arrays of RAW gain and of lambda.

    Rows of both matrices are aligned with the returned frame, and columns are in ascending gain
    order -- which is ladder order, since probe_gains = LADDER * g*_eig with g*_eig > 0.
    """
    u = pd.read_csv(os.path.join(Q2, "units.csv"))
    u["excluded"] = u.excluded.astype(bool)
    u = u[~u.excluded].reset_index(drop=True)

    G = np.empty((len(u), len(LADDER)))
    L = np.empty((len(u), len(LADDER)))
    for i, rec in enumerate(u.itertuples()):
        z = np.load(probe_path(rec.alpha, rec.realization))
        g = np.asarray(z["probe_gains"], float)
        o = np.argsort(g)                       # ascending gain == ladder order
        G[i], L[i] = g[o], np.asarray(z["probe_mles"], float)[o]

    # The ladder is a common grid in g~ by construction. Assert it, because every statement in
    # these figures about "the same 8 multiples for every unit" depends on it.
    gt = G / u.g_star_eig.to_numpy()[:, None]
    worst = float(np.abs(gt - LADDER).max() / LADDER.max())
    assert worst < 1e-6, f"probe gains are not LADDER * g*_eig (worst rel dev {worst:.2e})"
    return u, G, L


def per_alpha_ladder(u, G, L):
    """Median ladder curve per alpha in RAW gain, with 25-75 spread on both axes."""
    out = {}
    for a in sorted(u.alpha.unique()):
        k = (u.alpha == a).to_numpy()
        g, l = G[k], L[k]
        out[a] = dict(
            n=int(k.sum()),
            x=np.median(g, axis=0), xlo=np.percentile(g, 25, axis=0), xhi=np.percentile(g, 75, axis=0),
            y=np.nanmedian(l, axis=0), ylo=np.nanpercentile(l, 25, axis=0),
            yhi=np.nanpercentile(l, 75, axis=0),
        )
    return out


def fig1(u, G, L):
    """lambda(g) for every alpha on one raw-gain axis."""
    curves = per_alpha_ladder(u, G, L)
    cols = alpha_colors(curves)
    fig, ax = plt.subplots(figsize=(7.4, 4.8))

    ax.axhline(0, color=INK3, lw=0.9, zorder=1)
    for a, c in curves.items():
        col = cols[a]
        # Horizontal bars are the 25-75 spread of RAW gain at a fixed ladder rung -- i.e. the
        # spread of g*_eig itself. Wide at low alpha by construction. See the module docstring.
        ax.errorbar(c["x"], c["y"],
                    xerr=[c["x"] - c["xlo"], c["xhi"] - c["x"]],
                    color=col, lw=0, elinewidth=0.7, alpha=0.45, capsize=0, zorder=2)
        ax.fill_between(c["x"], c["ylo"], c["yhi"], color=col, alpha=0.13, lw=0, zorder=2)
        ax.plot(c["x"], c["y"], "-o", color=col, lw=1.4, ms=3.0, zorder=3,
                label=rf"$\alpha$ = {a:g}  (n={c['n']})")

    ax.set_xlabel("gain $g$")
    ax.set_ylabel(r"maximal Lyapunov exponent  $\lambda$")
    ax.set_title(r"$\lambda(g)$ by tail index — Q2 v3, median over kept units, 25–75 band",
                 loc="left")
    ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), fontsize=7.2,
              handlelength=1.4, labelspacing=0.32)
    ax.text(0.0, -0.165,
            "Markers sit at the 8 ladder gains (0.6 … 2.6 × each unit's own $g^*_{eig}$). Horizontal bars are the 25–75 spread of raw gain\n"
            "at a fixed rung — that is the spread of $g^*_{eig}$ across realizations (CV 37% at α=1, 0.7% at α=2), not measurement noise.",
            transform=ax.transAxes, fontsize=7, color=INK2, va="top")
    return save(fig, "fig1_mle_vs_gain_all_alphas")


def fig2(u, G, L):
    """One panel per alpha: every unit's lambda(g) in raw gain, with both critical gains marked."""
    alphas = sorted(u.alpha.unique())
    cols = alpha_colors(alphas)
    nc, nr = 4, 4
    fig, axes = plt.subplots(nr, nc, figsize=(13.0, 10.4), sharex=True, sharey=True)
    axes = axes.ravel()

    # A COMMON y window across panels, so the alpha progression can be read across the grid rather
    # than only within a panel. It clips the deep tail at the top ladder rung: at g~ = 2.6 some
    # units re-stabilize hard (lambda down to -1.85), and letting that set the limits would squash
    # every median curve into a sliver. Counted and stated in the legend panel rather than hidden.
    YLIM = (-0.72, 0.32)
    n_clipped = int((np.nanmin(L, axis=1) < YLIM[0]).sum())

    # A COMMON x window, FIXED to [0, 1], so a gain reads at the same place in every panel and the
    # rightward march of the transition with alpha is a property of the GRID rather than of 15
    # separate rescalings.
    #
    # [0, 1] frames the TRANSITION, not the full ladder. Both critical gains fall inside it at
    # every alpha -- the largest are g*_eig = 0.69 and g*_MLE = 0.82 at alpha = 2 -- so the whole
    # crossing stays visible everywhere, and the heavy-tail panels are no longer squeezed into a
    # fifth of their width by the alpha = 2 ladder. The price is the high-gain end: the top rungs
    # run out to 2.6 x g*_eig, which is past g = 1 for most alphas, so those points are off-screen
    # rather than absent. Counted here and stated in the legend panel.
    XLIM = (0.0, 1.0)
    vis = {a: int((np.median(G[(u.alpha == a).to_numpy()], axis=0) <= XLIM[1]).sum())
           for a in alphas}
    print("  rungs inside x <= 1 per alpha: "
          + ", ".join(f"{a:g}:{v}/{len(LADDER)}" for a, v in vis.items()))

    for j, a in enumerate(alphas):
        ax = axes[j]
        k = (u.alpha == a).to_numpy()
        g, l, sub = G[k], L[k], u[k]
        col = cols[a]

        # Every kept unit, faint. On a raw-gain axis these do NOT share abscissae, so the spray is
        # the g*_eig spread made visible rather than a band around a common curve.
        for i in range(g.shape[0]):
            ax.plot(g[i], l[i], "-", color=FAINT, lw=0.4, alpha=0.5, zorder=1)

        xm = np.median(g, axis=0)
        ym = np.nanmedian(l, axis=0)
        ge, gm = float(sub.g_star_eig.median()), float(sub.g_star_mle.median())

        # The analytic sub-threshold branch, drawn with this alpha's MEDIAN g*_eig. Below the
        # instability tanh'(0) = 1, the tangent map is exactly W, so lambda = ln(g/g*_eig) for
        # every network regardless of alpha (s4, max deviation 4.6e-4). Drawn UNDER the median as a
        # thick halo: where the two agree the halo is visible around the dark line, and the alpha
        # at which the median lifts off the halo is exactly the onset.
        xx = np.linspace(xm[0], ge, 60)
        ax.plot(xx, np.log(xx / ge), "-", color=THEORY, lw=3.2, alpha=0.38, zorder=3,
                solid_capstyle="butt")

        ax.fill_between(xm, np.nanpercentile(l, 25, axis=0), np.nanpercentile(l, 75, axis=0),
                        color=col, alpha=0.18, lw=0, zorder=2)
        ax.plot(xm, ym, "-o", color=col, lw=1.6, ms=3.4, zorder=4)

        _, ge_lo, ge_hi = boot_ci(sub.g_star_eig)
        _, gm_lo, gm_hi = boot_ci(sub.g_star_mle)
        ax.axvspan(ge_lo, ge_hi, color=EIGC, alpha=0.16, lw=0, zorder=0)
        ax.axvspan(gm_lo, gm_hi, color=ONSET, alpha=0.16, lw=0, zorder=0)
        ax.axvline(ge, color=EIGC, lw=1.2, ls="--", zorder=5)
        ax.axvline(gm, color=ONSET, lw=1.2, ls="-", zorder=5)
        ax.axhline(0, color=INK3, lw=0.8, zorder=1)

        ax.set_ylim(*YLIM)
        ax.set_xlim(*XLIM)
        ax.set_title(rf"$\alpha$ = {a:g}   (n = {int(k.sum())})", loc="left", fontsize=9)
        ax.tick_params(labelsize=7.5)
        if j % nc == 0:
            ax.set_ylabel(r"$\lambda$", fontsize=8.5)
        if j >= len(alphas) - nc:
            # The 4th column's lowest live panel is alpha = 1.85, since the 16th slot is the
            # legend. sharex would hide its tick labels as an interior row, so put them back.
            ax.set_xlabel("gain $g$", fontsize=8.5)
            ax.tick_params(labelbottom=True, labelsize=7.5)

    # The spare 16th slot carries the legend, so no panel has to give up space for it.
    lg = axes[len(alphas)]
    lg.axis("off")
    lg.legend(handles=[
        Line2D([], [], color=INK3, marker="o", lw=1.6, ms=3.4, label=r"median $\lambda(g)$ (25–75 band)"),
        Line2D([], [], color=FAINT, lw=0.6, label="individual kept units"),
        Line2D([], [], color=EIGC, lw=1.2, ls="--", label=r"$g^*_{eig}$  median, 95% CI band"),
        Line2D([], [], color=ONSET, lw=1.2, label=r"$g^*_{MLE}$  median, 95% CI band"),
        Line2D([], [], color=THEORY, lw=3.2, alpha=0.38, label=r"theory  $\lambda=\ln(g/g^*_{eig})$"),
    ], loc="upper center", fontsize=8.4, handlelength=2.0, labelspacing=0.62)
    lg.text(0.5, 0.17,
            f"Shared axes: $g\\in$ [{XLIM[0]:g}, {XLIM[1]:g}], $\\lambda\\in$ [{YLIM[0]:g}, {YLIM[1]:g}]. Both critical\n"
            "gains lie inside at every α, so the crossing is always visible.\n"
            f"Rungs out to 2.6 × $g^*_{{eig}}$ run past $g$ = 1 and are off-screen\n"
            f"for α ≥ {min(a for a, v in vis.items() if v < len(LADDER)):g} ({min(vis.values())} of {len(LADDER)} rungs shown at α = 2). {n_clipped} of {len(u)} units\n"
            "also dip below the y window at the top rung.",
            transform=lg.transAxes, ha="center", va="center", fontsize=7.2, color=INK2)

    for ax in axes[len(alphas) + 1:]:
        ax.axis("off")

    fig.suptitle(r"$\lambda(g)$ per tail index, raw gain, with both critical gains — Q2 v3",
                 x=0.09, y=0.995, ha="left", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.985))
    return save(fig, "fig2_mle_per_alpha")


def load_theory():
    """g*_theory(N = 2000, alpha), Xie et al. 2025 Eq. (7), as written by gstar_theory.jl.

    Returned indexed by alpha so it can be aligned to whatever alphas the run actually has. Absent
    file is not fatal: the figure then simply omits the theory curve and says so.
    """
    p = os.path.join(OUT, "gstar_theory_N2000.csv")
    if not os.path.exists(p):
        print(f"  NOTE: {os.path.basename(p)} missing — run gstar_theory.jl; omitting theory curve")
        return None
    return pd.read_csv(p).set_index("alpha")


def fig4(u, th=None):
    """g*_eig and g*_MLE per alpha: the two gains, their difference, and their ratio."""
    alphas = sorted(u.alpha.unique())
    rows = []
    for a in alphas:
        s = u[u.alpha == a]
        d = dict(alpha=a, n=len(s))
        for name, v in (("eig", s.g_star_eig), ("mle", s.g_star_mle),
                        ("delta", s.g_star_mle - s.g_star_eig),
                        ("ratio", s.g_star_mle / s.g_star_eig)):
            d[name], d[name + "_lo"], d[name + "_hi"] = boot_ci(v)
        if th is not None and a in th.index:
            d["g_theory"] = float(th.loc[a, "g_theory"])
            d["theory_minus_eig"] = d["g_theory"] - d["eig"]
            d["theory_over_eig"] = d["g_theory"] / d["eig"]
        rows.append(d)
    t = pd.DataFrame(rows)
    t.to_csv(os.path.join(OUT, "fig4_gstar_by_alpha.csv"), index=False)

    fig, axes = plt.subplots(1, 3, figsize=(13.0, 4.1))
    a = t.alpha.to_numpy()

    ax = axes[0]
    ax.fill_between(a, t.eig, t.mle, color=ONSET, alpha=0.13, lw=0,
                    label=r"gap $g^*_{MLE}-g^*_{eig}$")
    for key, col, lab in (("eig", EIGC, r"$g^*_{eig}=1/\rho(W_0)$"),
                          ("mle", ONSET, r"$g^*_{MLE}$  ($\lambda=0$)")):
        ax.fill_between(a, t[key + "_lo"], t[key + "_hi"], color=col, alpha=0.25, lw=0)
        ax.plot(a, t[key], "-o", color=col, lw=1.6, ms=4, label=lab)
    if "g_theory" in t:
        # Xie et al. Eq. (7) at this N. It is the ANNEALED linear-instability gain, so the curve it
        # should be read against is g*_eig, not g*_MLE. Monte Carlo error is ~2e-4, far thinner
        # than the line, so no band is drawn. Black keeps it from reading as a third measurement.
        ax.plot(a, t.g_theory, "--s", color=INK, lw=1.4, ms=3.4, zorder=5,
                label=r"$g^*_{theory}$  (Xie 2025 Eq. 7, $N$ = 2000)")
    ax.set_xlabel(r"tail index $\alpha$"); ax.set_ylabel("critical gain")
    ax.set_title("A   both critical gains, against finite-$N$ theory", loc="left")
    ax.legend(fontsize=7.6, loc="upper left")

    ax = axes[1]
    ax.fill_between(a, t.delta_lo, t.delta_hi, color=INK2, alpha=0.2, lw=0)
    ax.plot(a, t.delta, "-o", color=INK, lw=1.6, ms=4)
    ax.axhline(float(t.delta.median()), color=FAINT, lw=1.0, ls="--")
    ax.text(0.97, 0.06, f"median over α: {t.delta.median():.3f}", transform=ax.transAxes,
            ha="right", fontsize=8, color=INK2)
    ax.set_ylim(0, max(0.2, float(t.delta_hi.max()) * 1.25))
    ax.set_xlabel(r"tail index $\alpha$")
    ax.set_ylabel(r"$g^*_{MLE}-g^*_{eig}$")
    ax.set_title("B   difference — a gain offset, roughly α-independent", loc="left")

    ax = axes[2]
    ax.fill_between(a, t.ratio_lo, t.ratio_hi, color=INK2, alpha=0.2, lw=0)
    ax.plot(a, t.ratio, "-o", color=INK, lw=1.6, ms=4)
    ax.axhline(1.0, color=INK3, lw=0.9)
    ax.set_xlabel(r"tail index $\alpha$")
    ax.set_ylabel(r"$g^*_{MLE}\,/\,g^*_{eig}$")
    ax.set_title("C   ratio — spreads because $g^*_{eig}$ shrinks, not because the gap grows",
                 loc="left")

    fig.suptitle("Where the two critical gains sit, per tail index — Q2 v3, median and 95% bootstrap CI",
                 x=0.045, y=1.03, ha="left", fontsize=11)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.text(0.045, 0.075,
             r"$g^*_{theory}=\exp(-\langle\Xi_{N,\alpha}\rangle)$, $\Xi_{N,\alpha}=\alpha^{-1}\ln(N^{-1}\sum_j|z_j|^\alpha)$ with $z_j\sim L_\alpha(1)$ — Xie, Mihalas & Kuśmierz (NeurIPS 2025) Eq. (7), evaluated at $N$ = 2000 by Monte Carlo (gstar_theory.jl)." "\n"
             r"It is an ANNEALED prediction — the critical width of the Kesten process obtained by linearizing the weights-redrawn-each-step dynamics about $x=0$ — so it predicts the linear instability, i.e. $g^*_{eig}$, not $g^*_{MLE}$." "\n"
             r"Their Appendix J notes it underestimates the mean quenched transition, which is what these runs measure.",
             fontsize=7.2, color=INK2, va="top", ha="left")
    return save(fig, "fig4_gstar_vs_alpha")


# ===== Q1: dD/dln(g~) ============================================================================
def load_q1(M=2000):
    """Per-realization PR at one M, with g~ recovered from the rung convention.

    conj/a1-a2 ships no units.csv, but the rung ladder pins both critical gains: rung 4 is g*_eig
    (u = 0) and rung 10 is g*_MLE (u = 1), so each realization's own g*_eig is just its g at
    rung 4. Asserted below rather than assumed.
    """
    d = pd.read_csv(os.path.join(Q1, "per_realization.csv"))
    d = d[d.M == M].copy()

    r4 = d[d.gain_index == 4]
    assert (r4.u.abs() < 1e-12).all(), "rung 4 is not u = 0, so it is not g*_eig"
    assert (d[d.gain_index == 10].u.sub(1).abs() < 1e-12).all(), "rung 10 is not u = 1"
    geig = r4.set_index(["alpha", "realization"]).g.rename("g_eig")

    d = d.join(geig, on=["alpha", "realization"])
    d["gtil"] = d.g / d.g_eig
    return d.sort_values(["alpha", "realization", "gain_index"])


def chords(d):
    """Per-realization chord slopes dPR/dln(g~) on consecutive rungs.

    Chord k spans rungs k and k+1 and is placed at the GEOMETRIC centre of the interval, the right
    centre for a ratio abscissa. Nothing is dropped; `narrow` flags the chords whose denominator is
    below s4's MIN_DLNG guard so the figure can mark them.
    """
    rows = []
    for (a, r), s in d.groupby(["alpha", "realization"], sort=True):
        x = np.log(s["gtil"].to_numpy())
        y = s.pr_cov.to_numpy()
        dx = np.diff(x)
        rows.append(pd.DataFrame(dict(
            alpha=a, realization=r, k=np.arange(len(dx)),
            mid=np.sqrt(s["gtil"].to_numpy()[:-1] * s["gtil"].to_numpy()[1:]),
            dlng=dx, slope=np.diff(y) / dx,
            lab=[f"{p}→{q}" for p, q in zip(s.label.to_numpy()[:-1], s.label.to_numpy()[1:])],
        )))
    return pd.concat(rows, ignore_index=True)


def fig3(d, c):
    """dD/dln(g~) for every alpha, symlog y so the collapse and the expansion both read."""
    alphas = sorted(c.alpha.unique())
    cols = alpha_colors(alphas)
    fig, (ax, bx) = plt.subplots(2, 1, figsize=(8.6, 8.0), height_ratios=[1.35, 1],
                                 sharex=True)

    # --- top: D itself, so the derivative below is readable as the slope of something -----------
    for a in alphas:
        s = d[d.alpha == a].groupby("gain_index").agg(x=("gtil", "median"), y=("pr_cov", "median"))
        ax.plot(s.x, s.y, "-o", color=cols[a], lw=1.4, ms=3.0, label=rf"$\alpha$ = {a:g}")
    ax.set_yscale("log")
    ax.axvline(1.0, color=EIGC, lw=1.0, ls="--")
    ax.set_ylabel("$D$  =  cov PR at $M$ = 2000")
    ax.set_title("A   dimensionality against normalized gain — median over 8 realizations", loc="left")
    ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), fontsize=7.6, handlelength=1.4)

    # --- bottom: the derivative ----------------------------------------------------------------
    # No 25-75 band here. Eight of them overlap into a single wash that hides the medians and reads
    # as structure that is not there; the per-realization spread is reported in the caption and in
    # fig3_chord_spread_by_alpha.csv instead.
    for a in alphas:
        s = c[c.alpha == a]
        g = s.groupby("k").agg(x=("mid", "median"), y=("slope", "median"),
                               dlng=("dlng", "median"))
        bx.plot(g.x, g.y, "-o", color=cols[a], lw=1.5, ms=3.2, zorder=3)
        narrow = g[g.dlng < MIN_DLNG]
        bx.plot(narrow.x, narrow.y, "o", mfc="none", mec=INK, mew=1.1, ms=8.0, zorder=5)

    bx.axhline(0, color=INK3, lw=0.9)
    bx.axvline(1.0, color=EIGC, lw=1.0, ls="--")
    bx.set_yscale("symlog", linthresh=10)
    bx.set_xlabel(r"$\tilde{g}=g/g^*_{eig}$   (chord placed at the geometric centre of its interval)")
    bx.set_ylabel(r"$dD\,/\,d\ln \tilde{g}$")
    bx.set_title("B   sharpness — chord slopes on the rung ladder, median over realizations", loc="left")

    fig.suptitle("Sharpness of the dimensionality transition — Q1 v1 conj/a1-a2, driven, naive covariance PR",
                 x=0.045, y=1.0, ha="left", fontsize=11)
    fig.tight_layout(rect=(0, 0.115, 1, 1))
    fig.text(0.045, 0.085,
             "A    $D$ is U-shaped because the sweep is DRIVEN (σ = 0.01): below the instability the network relaxes and the recording is essentially the\n"
             "       full-dimensional input, so PR ≈ N = 2000. The rise after the minimum is the transition to high dimension. Dashed line is $\\tilde{g}$ = 1.",
             fontsize=7.4, color=INK2, va="top", ha="left")
    fig.text(0.045, 0.045,
             f"B    Symlog y, linear within ±10. Ringed markers are chords whose denominator is below MIN_DLNG = {MIN_DLNG} in ln($\\tilde{{g}}$): the rungs at u = 0.05 and\n"
             "       u = 0.10 are only ~0.008 apart, so those slopes are inflated by a narrow interval, not by a sharper transition. Compare across α away from them.\n"
             "       Medians over 8 realizations; per-realization scatter is large near the minimum and is tabulated in fig3_chord_spread_by_alpha.csv.",
             fontsize=7.4, color=INK2, va="top", ha="left")
    return save(fig, "fig3_dPR_dlng_all_alphas")


# ===== main ======================================================================================
if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)

    print("Q2 v3 ladder ...")
    u, G, L = load_q2()
    print(f"  {len(u)} kept units, {u.alpha.nunique()} alphas")
    fig1(u, G, L)
    fig2(u, G, L)
    fig4(u, load_theory())

    print("Q1 conj/a1-a2 ...")
    d = load_q1()
    c = chords(d)
    print(f"  {d.alpha.nunique()} alphas x {d.realization.nunique()} realizations, "
          f"{len(c)} chords, {int((c.dlng < MIN_DLNG).sum())} below MIN_DLNG")
    fig3(d, c)

    # The quotable table behind figure 3's positive lobe: peak rise rate per alpha, taken over the
    # chords at or above the D minimum so the drive-dominated collapse cannot win the maximum, and
    # excluding the narrow-denominator chords so a 0.008-wide interval cannot win it either.
    rows = []
    for a in sorted(c.alpha.unique()):
        s = c[(c.alpha == a) & (c.mid >= 1.1) & (c.dlng >= MIN_DLNG)]
        g = s.groupby("k").agg(mid=("mid", "median"), slope=("slope", "median"))
        if len(g):
            i = g.slope.idxmax()
            v = s[s.k == i].slope
            rows.append(dict(alpha=a, peak_dD_dlng=g.slope[i], at_gtil=g.mid[i],
                             peak_q25=float(np.percentile(v, 25)),
                             peak_q75=float(np.percentile(v, 75)), n=len(v)))
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "fig3_peak_slope_by_alpha.csv"), index=False)

    # The per-realization scatter the caption points at, chord by chord.
    sp = (c.groupby(["alpha", "k"])
            .agg(gtil=("mid", "median"), dlng=("dlng", "median"), n=("slope", "size"),
                 slope_median=("slope", "median"),
                 slope_q25=("slope", lambda v: np.percentile(v, 25)),
                 slope_q75=("slope", lambda v: np.percentile(v, 75)),
                 slope_min=("slope", "min"), slope_max=("slope", "max"))
            .reset_index())
    sp["narrow"] = sp.dlng < MIN_DLNG
    sp.to_csv(os.path.join(OUT, "fig3_chord_spread_by_alpha.csv"), index=False)
    print("  wrote fig3_peak_slope_by_alpha.csv  fig3_chord_spread_by_alpha.csv")
    print("\nall figures in", OUT)
