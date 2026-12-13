#!/usr/bin/env python3
"""Shared loading, checks and style for study 4.

READ-ONLY on the q2v3 run. Nothing here simulates anything; every number comes from `units.csv` and
the per-unit probe files the sweep already wrote.

Two properties of that data drive the whole design, and both are asserted in `verify()` rather than
assumed:

1. THE LADDER IS A COMMON GRID. v3's 8 probe gains are `probe_factors * g*_eig`, so in units of
   g~ = g/g*_eig they are exactly 0.6, 0.8, 0.95, 1.05, 1.2, 1.5, 2.0, 2.6 for EVERY network at
   EVERY alpha. That shared, well-separated abscissa is what makes a safe derivative possible.

2. THE BISECTION GRID IS NOT SAFE TO DIFFERENTIATE. Bisection clusters its probes around each
   unit's own transition: the smallest adjacent gap in ln(g~) has p0 = 1.6e-5 and 378 of 1350 units
   have their closest pair under 2e-3. Against lambda noise of 1e-4..1e-3 a difference across
   dln g = 1.6e-5 yields a spurious slope of order 60 -- the same size as the real alpha=1 result.
   No smoother fixes this, because the problem is the spacing of the abscissa, not the noise model.
   So derivatives are taken on the ladder grid (property 1) and nowhere else.

Usage: imported by fig1_trajectories.py and fig2_derivatives.py; `python3 common.py` runs the
checks alone.
"""
import os
import sys

import matplotlib
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
STUDY = os.path.dirname(HERE)
import sys as _sys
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
_sys.path.insert(0, _research_common())   # see research/common/paths.py
from paths import study as _study, REPO   # repo-relative paths; see studies/common/paths.py
RUN = _study("q2_critical_gain", "v3", "results",
                   "q2v3_20261118T162235")
RESULTS = os.path.join(STUDY, "results")
LOGS = os.path.join(STUDY, "logs")

# Figures are written to BOTH places, and a rerun refreshes both.
#   - the run directory, which is where the task asked for them and where they sit beside the data
#     they describe;
#   - the study's own results/figures/, because s1, s2 and s3 all keep theirs there and that is
#     where anyone familiar with this project looks first. Writing only to the run directory left
#     the expected location empty, which reads as "the figures were never made".
# Both paths fall under the `studies/**/results/` gitignore rule, exactly as s1-s3's do, so
# neither shows up in git status. That is the project's existing convention, not an oversight.
FIGDIR = os.path.join(RUN, "figures_transition_dynamics")
FIGDIRS = [FIGDIR, os.path.join(RESULTS, "figures")]


def savefig_all(fig, stem):
    """Write `stem`.png and `stem`.pdf into every figure directory; return the paths."""
    out = []
    for d in FIGDIRS:
        os.makedirs(d, exist_ok=True)
        for ext in ("png", "pdf"):
            f = os.path.join(d, f"{stem}.{ext}")
            fig.savefig(f, dpi=200 if ext == "png" else None, bbox_inches="tight")
            out.append(f)
    return out

# v3's `bisect_probe_factors`. In g~ these ARE the ladder, identically for every unit.
LADDER = np.array([0.6, 0.8, 0.95, 1.05, 1.2, 1.5, 2.0, 2.6])

# Any chord interval narrower than this in ln(g~) is rejected rather than differentiated. The
# ladder's narrowest interval is ln(1.05/0.95) = 0.100, so this never fires on ladder data -- it is
# a guard against a future run with a denser ladder silently reintroducing the spike problem.
MIN_DLNG = 0.01

BOOT_N = 2000
BOOT_SEED = 20261123

INK, INK2, INK3 = "#0b0b0b", "#52514e", "#8a8984"
SURFACE, GRID = "#fcfcfb", "#e3e2dd"
EXCL = "#b9b7b1"          # excluded units: present, but never competing for attention
THEORY = "#2a78d6"        # the analytic ln(g~) branch
ONSET = "#eb6834"

STYLE = {
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": INK3, "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": INK2, "ytick.color": INK2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False,
    "font.size": 9, "axes.titlesize": 9.5, "legend.frameon": False,
    "pdf.fonttype": 42,          # real text in the vector output, not outlines
}


def use_style():
    matplotlib.rcParams.update(STYLE)


def alpha_colors(alphas):
    """alpha is an ORDERED quantity, so it maps to a perceptually uniform ramp (dark = heavy tails)
    rather than to categorical hues."""
    cm = matplotlib.colormaps["viridis"]
    a = sorted(alphas)
    return {x: cm(0.06 + 0.86 * i / max(1, len(a) - 1)) for i, x in enumerate(a)}


# ---------------------------------------------------------------------------------------
def load_units():
    u = pd.read_csv(os.path.join(RUN, "units.csv"))
    u["excluded"] = u.excluded.astype(bool)
    u["exclusion_reason"] = u.exclusion_reason.fillna("")
    u["gt_minus"] = u.g_minus / u.g_star_eig
    u["gt_plus"] = u.g_plus / u.g_star_eig
    # Two readings of the same `slope_local` (the chord across the resolved bracket), in the two
    # natural abscissae. dlambda/dln(g) is dimensionless; dlambda/dg~ is per unit of g*_eig.
    u["dl_dlng"] = u.slope_local * u.g_star_mle
    u["dl_dgt"] = u.slope_local * u.g_star_eig
    return u


def probe_path(alpha, r):
    """Julia writes floats as "1.0"/"1.25"; python's %g would write "1" and miss the file."""
    p = os.path.join(RUN, "probes", f"probe_a{float(alpha)!s}_r{int(r)}.npz")
    return p if os.path.exists(p) else os.path.join(RUN, "probes", f"probe_a{alpha:g}_r{int(r)}.npz")


def load_curve(alpha, r, g_eig):
    """One unit's measured lambda(g~), as an actual curve.

    `all_variant >= 1` rows are the START-SPLIT RETESTS: the same gain re-measured from a different
    starting state. They are not points on a curve -- they put two different lambda at one g, which
    makes any derivative undefined and draws a vertical jump that reads as a discontinuity in g.
    Dropping them leaves no duplicate gains at all (asserted in verify()), so nothing needs
    averaging afterwards.
    """
    z = np.load(probe_path(alpha, r))
    g = np.asarray(z["all_gains"], dtype=float)
    m = np.asarray(z["all_mles"], dtype=float)
    se = np.asarray(z.get("all_se_boot", np.full_like(g, np.nan)), dtype=float)
    var = np.asarray(z["all_variant"]) if "all_variant" in z else np.zeros_like(g, dtype=int)
    keep = np.asarray(var) == 0
    g, m, se = g[keep], m[keep], se[keep]
    o = np.argsort(g)
    return g[o] / g_eig, m[o], se[o]


def load_ladder(alpha, r):
    """The 8 ladder exponents, in ladder order. Already on the common g~ grid by construction."""
    z = np.load(probe_path(alpha, r))
    o = np.argsort(z["probe_gains"])
    return np.asarray(z["probe_mles"], dtype=float)[o]


def ladder_matrix(units):
    """(n_units, 8) of ladder exponents, rows aligned with `units`."""
    return np.array([load_ladder(r.alpha, r.realization) for r in units.itertuples()])


# ---------------------------------------------------------------------------------------
def chord_slopes(L):
    """Per-unit chord slopes dlambda/dln(g~) on the 7 consecutive ladder intervals.

    Every unit shares the same denominators, all >= 0.100 in ln(g~), so no unit can contribute a
    spike -- which is the entire reason the derivative is computed here and not on the bisection
    grid. Returns (slopes, midpoints) with midpoints at each interval's GEOMETRIC centre, the
    right centre for a ratio axis.
    """
    x = np.log(LADDER)
    d = np.diff(x)
    if d.min() < MIN_DLNG:
        raise ValueError(f"ladder interval {d.min():.3e} < MIN_DLNG={MIN_DLNG}: "
                         "this grid is too dense to differentiate safely")
    return np.diff(L, axis=1) / d, np.sqrt(LADDER[:-1] * LADDER[1:])


def boot_ci(v, n=BOOT_N, seed=BOOT_SEED, q=(2.5, 97.5), stat=np.median):
    """Percentile bootstrap CI of `stat`. Seeded, so the same data always gives the same figure."""
    v = np.asarray([x for x in v if np.isfinite(x)], dtype=float)
    if v.size == 0:
        return np.nan, np.nan, np.nan
    if v.size == 1:
        return float(v[0]), float(v[0]), float(v[0])
    rng = np.random.default_rng(seed)
    bs = stat(rng.choice(v, size=(n, v.size), replace=True), axis=1)
    return float(stat(v)), float(np.percentile(bs, q[0])), float(np.percentile(bs, q[1]))


# ---------------------------------------------------------------------------------------
def verify(units, out=sys.stdout):
    """Every check printed before any figure is drawn. Returns True if all pass.

    Checks 2 and 5 are the ones that matter: 2 is the assumption the derivative method rests on,
    and 5 ties this study's numbers to the ones already written into FINDINGS.md.
    """
    p = lambda *a: print(*a, file=out)
    ok = []

    p("=" * 88)
    p("STUDY 4 — verification")
    p("=" * 88)
    p(f"run: {os.path.relpath(RUN, REPO)}")

    # --- 6. coverage ---------------------------------------------------------------------
    missing = [(r.alpha, r.realization) for r in units.itertuples()
               if not os.path.exists(probe_path(r.alpha, r.realization))]
    kept = units[~units.excluded]
    c6 = not missing and len(units) == 1350
    ok.append(c6)
    p(f"\n6. COVERAGE: {len(units)} units, {len(units) - len(missing)} probe files, "
      f"{len(kept)} kept ({len(units) - len(kept)} excluded)   -> {'PASS' if c6 else 'FAIL'}")
    p("   kept per α: " + ", ".join(f"{a:g}:{n}" for a, n in
                                    kept.groupby('alpha').size().items()))

    # --- 2. the common ladder grid -------------------------------------------------------
    # RELATIVE tolerance, and 1e-10 rather than machine epsilon, for a documented reason: v3 keys
    # its measurement store on `round(g, sigdigits=12)` (q2.jl `gkey`), so the gains saved to the
    # probe files carry that rounding. The deviation is therefore ~5e-12 RELATIVE, uniformly across
    # all eight columns -- e.g. a saved gain of exactly 1.02575959713, twelve significant digits.
    # That is 5e-12 of a ladder spacing of 0.1, i.e. eleven orders of magnitude below anything the
    # chord slopes can notice. Asserting 1e-12 ABSOLUTE would fail on arithmetic, not on data.
    worst_grid = 0.0
    for r in units.itertuples():
        z = np.load(probe_path(r.alpha, r.realization))
        gt = np.sort(np.asarray(z["probe_gains"], dtype=float)) / r.g_star_eig
        worst_grid = max(worst_grid, float((np.abs(gt - LADDER) / LADDER).max()))
    c2 = worst_grid < 1e-10
    ok.append(c2)
    p(f"\n2. COMMON LADDER GRID: worst RELATIVE |probe_gains/g*_eig − ladder| over 1350 units "
      f"= {worst_grid:.3e}   (want < 1e-10)   -> {'PASS' if c2 else 'FAIL'}")
    p("   the derivative method is only valid while this holds; a denser ladder invalidates it.")
    p("   the ~5e-12 floor is v3's gkey() rounding gains to 12 significant digits, not a data flaw")

    # --- 1. the theory branch ------------------------------------------------------------
    L = ladder_matrix(units)
    dev = np.abs(L - np.log(LADDER)[None, :])
    below = dev[:, :3].max()
    at105 = dev[:, 3].max()
    c1 = below < 1e-3 and at105 > 0.1
    ok.append(c1)
    p(f"\n1. ANALYTIC BRANCH λ = ln(g̃) BELOW THE INSTABILITY (all {len(units)} units)")
    for j, gt in enumerate(LADDER):
        p(f"   g̃={gt:<5g} ln(g̃)={np.log(gt):+.6f}   measured λ "
          f"{L[:, j].min():+.6f} … {L[:, j].max():+.6f}   max|dev| {dev[:, j].max():.3e}")
    p(f"   below g̃=1: max|dev| {below:.3e} (want < 1e-3);  at g̃=1.05: {at105:.3e} (want > 0.1)"
      f"   -> {'PASS' if c1 else 'FAIL'}")

    # --- 3. dedup ------------------------------------------------------------------------
    n_retest, n_nonmono = 0, 0
    for r in units.itertuples():
        z = np.load(probe_path(r.alpha, r.realization))
        var = np.asarray(z["all_variant"])
        n_retest += int((var != 0).sum())
        g = np.sort(np.asarray(z["all_gains"], dtype=float)[var == 0])
        if g.size > 1 and np.diff(g).min() <= 0:
            n_nonmono += 1
    c3 = n_nonmono == 0
    ok.append(c3)
    p(f"\n3. DEDUP: dropped {n_retest} retest rows (all_variant ≥ 1); "
      f"units with a duplicate or unsorted gain afterwards: {n_nonmono}"
      f"   -> {'PASS' if c3 else 'FAIL'}")

    # --- 4. derivative guard -------------------------------------------------------------
    dmin = float(np.diff(np.log(LADDER)).min())
    c4 = dmin >= MIN_DLNG
    ok.append(c4)
    p(f"\n4. DERIVATIVE GUARD: narrowest ladder interval = {dmin:.4f} in ln(g̃), "
      f"floor = {MIN_DLNG}   -> {'PASS' if c4 else 'FAIL'}")

    # --- 5. consistency with FINDINGS.md -------------------------------------------------
    s1 = kept.loc[kept.alpha == 1.0, "dl_dlng"].median()
    s2 = kept.loc[kept.alpha == 2.0, "dl_dlng"].median()
    c5 = abs(s1 - 40.2) < 0.5 and abs(s2 - 0.060) < 0.002
    ok.append(c5)
    p(f"\n5. CONSISTENCY WITH FINDINGS.md: median dλ/dln g at onset = {s1:.3f} (α=1, want 40.2±0.5)"
      f" and {s2:.4f} (α=2, want 0.060±0.002); ratio {s1 / s2:.1f}× (reported ~700×)"
      f"   -> {'PASS' if c5 else 'FAIL'}")

    allok = all(ok)
    p("\n" + "=" * 88)
    p(("ALL CHECKS PASSED" if allok else "SOME CHECKS FAILED") + f"  ({sum(ok)}/{len(ok)})")
    p("=" * 88)
    return allok


if __name__ == "__main__":
    use_style()
    sys.exit(0 if verify(load_units()) else 1)
