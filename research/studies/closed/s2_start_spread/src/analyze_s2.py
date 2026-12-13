#!/usr/bin/env python3
"""Read out study 2: how does alpha affect the spread of the MLE across initial conditions?

WHY THIS NUMBER DECIDES WHETHER g*_MLE CAN ANCHOR THE LADDER. `g*_MLE` is found by bisecting on the
sign of the exponent. That only makes sense if the exponent at a given gain is a property of the
NETWORK. If it depends on where the trajectory started, there is no single value to bisect towards,
and the anchor is not well defined for that network.

THREE STATEMENTS, IN INCREASING ORDER OF HOW DIRECTLY THEY ANSWER THAT:

  1. the spread of the exponent across starts, in absolute units;
  2. the same divided by the measurement's own error bar -- so "large" means large compared with
     what the measurement can resolve, not merely non-zero;
  3. the fraction of (network, gain) cells where the starts DISAGREE ON THE SIGN -- chaotic from
     some starting states, orderly from others. Where that happens, g*_MLE does not exist for that
     network at that gain, and no amount of extra bisection will find it.

THE CONTROL IS WHAT MAKES A POSITIVE RESULT BELIEVABLE. At v = 0.90 the network is below
criticality: every trajectory decays to the same fixed point, so every starting state must give the
same exponent, and that exponent is exactly log(0.90). If the spread is not ~0 there, the spread
everywhere else is the measurement rather than the networks, and nothing below means anything.

Usage: python3 analyze_s2.py [--z 3.0]
"""
import argparse
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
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
from paths import study as _study   # repo-relative paths; see studies/common/paths.py
RES = os.path.join(os.path.dirname(HERE), "results")
Q2 = _study("q2_critical_gain", "v2",
                                  "results", "q2v2_mle_20261102T120953", "units.csv")

# See analyze_s1.py: below criticality the trajectory collapses onto one fixed point, every block
# returns the identical value and the bootstrap SE reaches ~1e-13. A sign call against an error bar
# that small is meaningless, so |lambda| must also clear an absolute floor. 1e-4 is far below both
# the spreads of interest (~0.07) and the error bars near criticality (~5e-4).
FLOOR = 1e-4


def detect_threshold(n, q=0.95):
    """How big must var_total/var_meas be before the start demonstrably mattered?

    Under the null that every start gives the same true exponent, the n measured values differ
    only by their own error, so (n-1)*var_total/var_meas follows a chi-squared with n-1 degrees of
    freedom. The q-quantile of that, divided by (n-1), is the ratio a cell must exceed before
    "the start mattered here" is a claim rather than an impression. For n = 9, q = 0.95 it is 1.94.
    """
    from scipy import stats
    return float(stats.chi2.ppf(q, n - 1) / (n - 1))


def cell_stats(s, z):
    """One (network, gain) cell: the variance of the exponent across the starting states.

    THE RAW VARIANCE IS NOT THE ANSWER. Each of the 9 exponents is itself measured with error, so
    even if the start made no difference at all the 9 values would still scatter, with variance
    about `mean(se^2)`. Reporting the raw variance would therefore credit the starting state with
    the estimator's own noise -- and because the error bars themselves depend on alpha and gain,
    that bias is not even constant across the table being compared.

    So the variance is split:

        var_total  observed variance of the 9 exponents
        var_meas   mean(se^2), what the measurement alone would produce
        var_start  var_total - var_meas, clipped at 0 -- the part attributable to the start

    `var_start` is the quantity this study exists to report. `sd_start` is its square root, in the
    same units as the exponent, which is the readable form.
    """
    m = s.mle.to_numpy()
    se = s.se_boot.to_numpy()
    ok = np.isfinite(se)
    med_se = float(np.median(se[ok])) if ok.any() else np.nan

    var_tot = float(m.var(ddof=1)) if len(m) > 1 else np.nan
    var_meas = float(np.mean(se[ok] ** 2)) if ok.any() else np.nan
    var_start = max(var_tot - var_meas, 0.0) if np.isfinite(var_tot) and np.isfinite(var_meas) else np.nan

    thr = np.maximum(z * se, FLOOR)
    sgn = np.where(m > thr, 1, np.where(m < -thr, -1, 0))
    n_ch, n_or = int((sgn == 1).sum()), int((sgn == -1).sum())

    # which axis of the start carries it: direction, or amplitude?
    by_dir = s.groupby("dir").mle.mean()
    by_scale = s.groupby("scale").mle.mean()

    return dict(
        n=len(m),
        var_total=var_tot, var_meas=var_meas, var_start=var_start,
        sd_total=np.sqrt(var_tot) if np.isfinite(var_tot) else np.nan,
        sd_start=np.sqrt(var_start) if np.isfinite(var_start) else np.nan,
        # "is the start-attributable part even distinguishable from the estimator?"
        var_ratio=var_tot / var_meas if np.isfinite(var_meas) and var_meas > 0 else np.nan,
        spread=float(m.max() - m.min()),          # intuitive, but sample-size dependent
        med_se=med_se,
        mle_med=float(np.median(m)), mle_min=float(m.min()), mle_max=float(m.max()),
        n_chaotic=n_ch, n_orderly=n_or, n_unresolved=int((sgn == 0).sum()),
        sign_split=bool(n_ch > 0 and n_or > 0),
        detected=bool(np.isfinite(var_tot) and np.isfinite(var_meas) and var_meas > 0
                      and var_tot / var_meas > detect_threshold(len(m))),
        range_dir=float(by_dir.max() - by_dir.min()) if len(by_dir) > 1 else np.nan,
        range_scale=float(by_scale.max() - by_scale.min()) if len(by_scale) > 1 else np.nan,
        sat_max=float(s.sat_frac.max()),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--z", type=float, default=3.0)
    Z = ap.parse_args().z

    path = os.path.join(RES, "runs.csv")
    if not os.path.isfile(path):
        raise SystemExit(f"missing {path} -- run run_s2.jl first")
    df = pd.read_csv(path)

    recs = []
    for (al, r, vi), s in df.groupby(["alpha", "realization", "v_index"]):
        d = cell_stats(s, Z)
        d.update(alpha=al, realization=r, v_index=vi, v=float(s.v.iloc[0]))
        recs.append(d)
    C = pd.DataFrame(recs)
    vs = sorted(C.v.unique())
    ctrl = min(vs)

    print("=" * 104)
    print("STUDY 2   HOW DOES ALPHA AFFECT THE SPREAD OF THE MLE ACROSS INITIAL CONDITIONS?")
    print("=" * 104)
    print(f"\n{len(df)} runs | {df.groupby(['alpha','realization']).ngroups} networks | "
          f"v = {vs} | {df.dir.nunique()} directions x {df.scale.nunique()} amplitudes "
          f"= {C.n.max()} starts | acc_T {sorted(df.acc_T.unique())} | autonomous")

    # ---- 0. checks ----------------------------------------------------------------------------
    print("\n" + "-" * 104)
    print("0. CHECKS")
    rho = (df.rho - df.rho_q2).abs().max()
    print(f"\n   networks are Q2's: max |rho - rho_q2| = {rho:.2e}  "
          f"-> {'PASS' if rho < 1e-10 else 'FAIL'}")
    sub = df[df.v < 1.0]
    if len(sub):
        gap = (sub.mle - np.log(sub.v)).abs().max()
        print(f"   below criticality the exponent must equal log(v) exactly: "
              f"max |diff| = {gap:.2e}  -> {'PASS' if gap < 1e-3 else 'FAIL'}")

    # ---- 1. the control ------------------------------------------------------------------------
    print("\n" + "-" * 104)
    print(f"1. THE CONTROL -- at v = {ctrl:g} every starting state must give the same answer")
    c = C[np.isclose(C.v, ctrl)]
    print(f"\n   median spread across {C.n.max()} starts : {c.spread.median():.3e}")
    print(f"   largest spread over all {len(c)} networks: {c.spread.max():.3e}")
    print(f"   cells where the starts disagree on sign : {int(c.sign_split.sum())}")
    ok = c.spread.max() < 1e-3 and c.sign_split.sum() == 0
    print(f"   -> {'PASS' if ok else 'FAIL'}")
    if not ok:
        print("\n   *** CONTROL FAILED -- everything below is the measurement, not the networks ***")

    # Can the control calibrate the false-positive rate of the detection test in section 2?
    # Only partly, and it is worth being explicit about why. Below criticality the trajectory
    # collapses onto the same fixed point from every start, so every block of the accumulation
    # returns the identical value: var_total is not merely small, it is exactly 0, and so is the
    # measurement variance. The control therefore proves the pipeline reports zero when the true
    # answer is zero -- but it contains no measurement noise, so it cannot exercise the case the
    # detection test is actually about (noise present, start effect absent).
    thr0 = detect_threshold(int(C.n.median()))
    print(f"\n   detection-test false positives here: {int(c.detected.sum())}/{len(c)} "
          f"control cells, against a threshold ({thr0:.2f}) that assumes 5%.")
    print("   This confirms the null case but does NOT calibrate the test: below criticality")
    print("   var_total is exactly 0, so there is no estimator noise for a false positive to")
    print("   come from. The nearest real null is alpha = 2 above criticality -- if '% detected'")
    print("   there is well above 5%, se_boot is biased low and the detection rates are too")
    print("   generous. sd_start does not depend on that threshold and is the robust number.")

    # ---- 2. THE ANSWER ------------------------------------------------------------------------
    print("\n" + "-" * 104)
    print("2. THE ANSWER -- HOW DOES ALPHA AFFECT THE VARIANCE OF THE MLE ACROSS STARTS?")
    print("   sd_start = sqrt(var_total - var_measurement), in the same units as the exponent.")
    print("   Subtracting the measurement variance matters: the 9 exponents would scatter even if")
    print("   the start made no difference, and the error bars themselves depend on alpha, so the")
    print("   raw variance would be biased differently in each row of this table.")

    print(f"\n   sd_start (start-attributable SD of the exponent), median over networks:")
    print(f"\n{'alpha':>6} " + " ".join(f"{'v=' + format(v, 'g'):>12}" for v in vs) +
          f" {'above crit':>12}")
    for al, s in C.groupby("alpha"):
        ab = s[s.v > 1.0].sd_start.median()
        print(f"{al:>6} " + " ".join(
            f"{s[np.isclose(s.v, v)].sd_start.median():>12.5f}" if len(s[np.isclose(s.v, v)])
            else f"{'--':>12}" for v in vs) + f" {ab:>12.5f}")

    print(f"\n   Summarised above criticality. `var_start` is clipped at zero, so its median is")
    print(f"   exactly 0 whenever most cells show no detectable effect -- which is itself the")
    print(f"   finding at high alpha, but makes a median-of-medians ratio meaningless. So the")
    print(f"   per-alpha summary uses the mean, and the detection rate is reported separately.")
    above = C[C.v > 1.0]
    thr = detect_threshold(int(C.n.median()))
    ref = above[above.alpha == above.alpha.max()].sd_start.mean()
    print(f"\n{'alpha':>6} {'mean sd_start':>14} {'median':>9} {'worst':>9} "
          f"{'x alpha=2':>11} {'var_tot/var_meas':>17} {'% detected':>11} {'cells':>6}")
    for al, s2 in above.groupby("alpha"):
        mu = s2.sd_start.mean()
        rat = (f"{mu/ref:>11.1f}" if np.isfinite(ref) and ref > 0 else f"{'n/a':>11}")
        print(f"{al:>6} {mu:>14.5f} {s2.sd_start.median():>9.5f} {s2.sd_start.max():>9.5f} "
              f"{rat} {s2.var_ratio.median():>17.2f} {100*s2.detected.mean():>10.0f}% {len(s2):>6}")
    print(f"\n   '% detected' = cells where var_total/var_meas exceeds {thr:.2f}, the 95% point of")
    print(f"   the chi-squared null in which every start gives the same true exponent. Below that")
    print(f"   threshold the scatter is consistent with the estimator alone.")

    # the trend, stated as a number
    if above.alpha.nunique() >= 3:
        from scipy import stats
        g = above.groupby("alpha").sd_start.mean()
        dg = above.groupby("alpha").detected.mean().mul(100)
        rho_s, p = stats.spearmanr(g.index, g.values)
        rho_d, pd_ = stats.spearmanr(dg.index, dg.values)
        lo, hi = g.index.min(), g.index.max()
        print(f"\n   TREND  Spearman(alpha, mean sd_start)  : rho = {rho_s:+.3f}, p = {p:.4f}")
        print(f"          Spearman(alpha, % detected)      : rho = {rho_d:+.3f}, p = {pd_:.4f}")
        if g.loc[hi] > 0:
            print(f"          mean sd_start at alpha={lo:g}: {g.loc[lo]:.5f}   "
                  f"at alpha={hi:g}: {g.loc[hi]:.5f}   ratio: {g.loc[lo]/g.loc[hi]:.1f}x")
        else:
            print(f"          mean sd_start at alpha={lo:g}: {g.loc[lo]:.5f}   "
                  f"at alpha={hi:g}: {g.loc[hi]:.5f}  (no ratio: the Gaussian end is at zero)")
        print("          Negative rho = heavier tails give a more start-dependent exponent,")
        print("          which is what would make g*_MLE unreliable at low alpha.")

    # per-network scatter, so the medians above are not over-read
    print(f"\n   spread of sd_start ACROSS networks at each alpha (above criticality),")
    print(f"   so the medians above are not mistaken for tight numbers:")
    print(f"\n{'alpha':>6} {'min':>11} {'median':>11} {'max':>11}")
    for al, s in above.groupby("alpha"):
        print(f"{al:>6} {s.sd_start.min():>11.5f} {s.sd_start.median():>11.5f} "
              f"{s.sd_start.max():>11.5f}")

    # ---- 3. the limiting case -------------------------------------------------------------------
    print("\n" + "-" * 104)
    print("3. THE LIMITING CASE -- WHERE THE VARIANCE IS SO LARGE THAT g*_MLE STOPS EXISTING")
    print("   When the spread is wide enough that some starts give a chaotic answer and others an")
    print("   orderly one at the SAME network and gain, there is no crossing for a bisection to")
    print("   find. This is the extreme end of the variance reported above, not a separate effect.")
    print(f"\n{'alpha':>6} {'cells':>6} {'split':>7} {'% split':>9} {'median sd_start':>17} "
          f"{'worst spread':>14}")
    for al, s in above.groupby("alpha"):
        print(f"{al:>6} {len(s):>6} {int(s.sign_split.sum()):>7} "
              f"{100*s.sign_split.mean():>8.0f}% {s.sd_start.median():>17.5f} "
              f"{s.spread.max():>14.5f}")
    print(f"\n   pooled above criticality: {int(above.sign_split.sum())}/{len(above)} cells "
          f"({100*above.sign_split.mean():.0f}%)")

    # ---- 4. which part of the start matters ------------------------------------------------------
    print("\n" + "-" * 104)
    print("4. IS IT THE DIRECTION OF THE START, OR ITS SIZE?")
    print("   Amplitude is on the axis because a saturated attractor may only be reachable from a")
    print("   large start -- varying direction alone at a small amplitude would never find it.")
    print(f"\n{'alpha':>6} {'range across directions':>24} {'range across amplitudes':>25} "
          f"{'max saturated frac':>19}")
    for al, s in above.groupby("alpha"):
        print(f"{al:>6} {s.range_dir.median():>24.5f} {s.range_scale.median():>25.5f} "
              f"{s.sat_max.max():>19.4f}")

    # ---- 5. what this says about the reported g*_MLE --------------------------------------------
    print("\n" + "-" * 104)
    print("5. THE REPORTED g*_MLE, IN THIS LIGHT")
    u2 = pd.read_csv(Q2)
    u2["v_mle"] = u2.g_star_mle / u2.g_star_eig
    print(f"\n{'alpha':>6} {'Q2 median g*_MLE/g*_eig':>25} {'% cells split above crit':>26}")
    for al in sorted(C.alpha.unique()):
        q = u2[np.isclose(u2.alpha, al)].v_mle.median()
        sp = 100 * above[above.alpha == al].sign_split.mean()
        print(f"{al:>6} {q:>25.3f} {sp:>25.0f}%")
    print("\n   Where the split fraction is high, the reported g*_MLE for those networks is one")
    print("   draw from a distribution, not a measurement of the network.")

    out = os.path.join(RES, "cells.csv")
    C.to_csv(out, index=False)
    print(f"\nper-cell summary -> {out}")

    pl = os.path.join(HERE, "plots.py")
    if os.path.isfile(pl):
        import subprocess
        r = subprocess.run(["python3", pl], capture_output=True, text=True)
        print(r.stdout.strip() or r.stderr.strip()[-2000:])


if __name__ == "__main__":
    main()
