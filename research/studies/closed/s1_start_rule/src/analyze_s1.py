#!/usr/bin/env python3
"""Read out study 1: did moving the initial condition along the gain axis create the double crossing?

THE COMPARISON IS PAIRED. The same network, the same gains, measured twice, differing in exactly
one thing: whether the starting state was held fixed across the curve or re-drawn at every gain.
So any difference between the two arms is the start rule, and nothing else.

TWO WAYS A CURVE CAN "BEND BACK", AND THEY ARE NOT THE SAME CLAIM:

  downward step   the exponent falls from one gain to the next, by more than the two points'
                  own error bars. This is the direct symptom and does not require a zero crossing.
  sign change     the exponent crosses zero more than once. This is what actually breaks
                  `find_g_mle`, because bisection assumes a single crossing.

Both are reported, because a curve can wobble without re-crossing zero, and only the second one
breaks the anchor.

NOISE MUST NOT BE ABLE TO MANUFACTURE EITHER. A step counts only when it exceeds Z times the
combined error of the two points it joins, sqrt(se_i^2 + se_j^2). A point counts as chaotic or
orderly only at Z times its own error. The dips in question are 0.05-0.2 deep against error bars
near 5e-4, so this threshold is nowhere near binding on a real effect.

Usage: python3 analyze_s1.py [--z 3.0]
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


# An absolute floor, alongside the error-bar test.
#
# Deep below criticality every trajectory collapses onto the same fixed point, so every block of
# the accumulation returns exactly log(v) and the bootstrap SE comes out at ~1e-13 -- the error bar
# is real, it is just that the measurement there is perfect. Against an error bar that small, a
# drop of 1e-11 counts as "many times the error" and would be reported as the curve bending back.
#
# So a step must ALSO clear FLOOR in absolute terms. 1e-4 sits far below the dips this study is
# about (0.05-0.2) and far below the error bars near criticality (~5e-4), so it never suppresses a
# real effect -- it only stops a degenerate error bar from manufacturing one.
FLOOR = 1e-4


def curve_stats(s, z):
    """Everything derived from one (network, arm) curve."""
    s = s.sort_values("v")
    v, m, se = s.v.to_numpy(), s.mle.to_numpy(), s.se_boot.to_numpy()

    # resolved downward steps: the fall must beat the combined error of the two points AND FLOOR
    d = np.diff(m)
    comb = np.sqrt(se[:-1] ** 2 + se[1:] ** 2)
    down = (d < -z * comb) & (d < -FLOOR)
    deepest = float(-d[down].min()) if down.any() else 0.0

    # resolved sign sequence -> zero crossings. Same floor: calling an exponent of 1e-9 "chaotic"
    # is not a statement about the dynamics, however small the error bar on it happens to be.
    thr = np.maximum(z * se, FLOOR)
    sgn = np.where(m > thr, 1, np.where(m < -thr, -1, 0))
    keep = sgn != 0
    ss, vv = sgn[keep], v[keep]
    ncross = int((np.diff(ss) != 0).sum()) if len(ss) > 1 else 0

    # where a bisection would put g*_MLE: the FIRST upward zero crossing (what find_g_mle takes)
    vstar = np.nan
    for i in range(len(ss) - 1):
        if ss[i] < 0 < ss[i + 1]:
            a, b = vv[i], vv[i + 1]
            ia, ib = int(np.argmin(abs(v - a))), int(np.argmin(abs(v - b)))
            ma, mb = m[ia], m[ib]
            t = 0.5 if mb == ma else -ma / (mb - ma)
            vstar = float(np.exp(np.log(a) + t * (np.log(b) - np.log(a))))
            break

    return dict(n=len(v), n_down=int(down.sum()), deepest_drop=deepest,
                n_sign_changes=ncross, not_mono=ncross > 1, bends=bool(down.any()),
                v_star=vstar, crossed=bool(np.isfinite(vstar)),
                se_med=float(np.median(se)), n_unresolved=int((sgn == 0).sum()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--z", type=float, default=3.0)
    a = ap.parse_args()
    Z = a.z

    path = os.path.join(RES, "curves.csv")
    if not os.path.isfile(path):
        raise SystemExit(f"missing {path} -- run run_s1.jl first")
    df = pd.read_csv(path)

    recs = []
    for (al, r, arm), s in df.groupby(["alpha", "realization", "arm"]):
        d = curve_stats(s, Z)
        d.update(alpha=al, realization=r, arm=arm)
        recs.append(d)
    C = pd.DataFrame(recs)

    print("=" * 104)
    print("STUDY 1   DID MOVING THE INITIAL CONDITION ALONG THE GAIN AXIS CREATE THE DOUBLE CROSSING?")
    print("=" * 104)
    print(f"\n{len(df)} runs | {df.groupby(['alpha','realization']).ngroups} networks | "
          f"{C.n.min()}-{C.n.max()} gains per curve | v = {df.v.min():.2f}..{df.v.max():.2f} | "
          f"acc_T {sorted(df.acc_T.unique())} | autonomous | resolved at {Z} x error")

    # ---- 0. checks ----------------------------------------------------------------------------
    print("\n" + "-" * 104)
    print("0. CHECKS")
    rho = (df.rho - df.rho_q2).abs().max()
    print(f"\n   networks are Q2's: max |rho - rho_q2| = {rho:.2e}  "
          f"-> {'PASS' if rho < 1e-10 else 'FAIL'}")
    lo = df[df.v < 0.75]
    if len(lo):
        gap = (lo.mle - np.log(lo.v)).abs().max()
        print(f"   deep subcritical equals log(v): max |diff| = {gap:.2e} over {len(lo)} points  "
              f"-> {'PASS' if gap < 1e-3 else 'FAIL'}")
    nf = df[df.arm == "fixed"].groupby(["alpha", "realization"]).start_seed.nunique()
    nv = df[df.arm == "fresh"].groupby(["alpha", "realization"]).start_seed.nunique()
    print(f"   'fixed' arm uses 1 start per curve : {'PASS' if (nf == 1).all() else 'FAIL'} "
          f"(max distinct = {nf.max()})")
    print(f"   'fresh' arm uses a new start per gain: "
          f"{'PASS' if (nv == C.n.max()).all() else 'FAIL'} (min distinct = {nv.min()})")

    # ---- 1. the answer -------------------------------------------------------------------------
    print("\n" + "-" * 104)
    print("1. THE ANSWER -- do the curves bend back?")
    print("   'bends'      = has at least one downward step bigger than its own error bars")
    print("   'non-mono'   = crosses zero more than once (this is what breaks find_g_mle)")
    u2 = pd.read_csv(Q2)
    base = u2.groupby("alpha").not_mono.mean().mul(100)

    print(f"\n{'':>6} {'':>5} | {'FIXED start':>28} | {'FRESH start per gain':>28} | {'Q2':>7}")
    print(f"{'alpha':>6} {'nets':>5} | {'bends  non-mono  med drops':>28} | "
          f"{'bends  non-mono  med drops':>28} | {'non-mono':>7}")
    for al in sorted(C.alpha.unique()):
        cells = []
        for arm in ["fixed", "fresh"]:
            x = C[(C.alpha == al) & (C.arm == arm)]
            cells.append(f"{100*x.bends.mean():>5.0f}% {100*x.not_mono.mean():>8.0f}% "
                         f"{x.n_down.median():>11.1f}" if len(x) else f"{'--':>28}")
        print(f"{al:>6} {len(C[(C.alpha==al)&(C.arm=='fixed')]):>5} | {cells[0]} | {cells[1]} | "
              f"{base.get(al, float('nan')):>6.0f}%")

    F, V = C[C.arm == "fixed"], C[C.arm == "fresh"]
    print(f"\n   pooled over all {C.alpha.nunique()} alphas:")
    print(f"     FIXED start : bends {100*F.bends.mean():>5.0f}%   "
          f"non-monotone {100*F.not_mono.mean():>5.0f}%   ({int(F.not_mono.sum())}/{len(F)})")
    print(f"     FRESH start : bends {100*V.bends.mean():>5.0f}%   "
          f"non-monotone {100*V.not_mono.mean():>5.0f}%   ({int(V.not_mono.sum())}/{len(V)})")
    print(f"     Q2 bisection (fresh start per probe, 1350 nets): "
          f"non-monotone {100*u2.not_mono.mean():>5.0f}%")

    # paired
    k = ["alpha", "realization"]
    j = F.set_index(k).join(V.set_index(k), lsuffix="_f", rsuffix="_v", how="inner")
    print(f"\n   paired, same network measured both ways ({len(j)} networks):")
    print(f"     bends with FRESH only (the artifact)      : "
          f"{int((j.bends_v & ~j.bends_f).sum())}")
    print(f"     bends with FIXED only                     : "
          f"{int((j.bends_f & ~j.bends_v).sum())}")
    print(f"     bends both ways (real, not the start rule): "
          f"{int((j.bends_f & j.bends_v).sum())}")
    print(f"     bends neither way                         : "
          f"{int((~j.bends_f & ~j.bends_v).sum())}")

    print("\n   HOW TO READ THIS. If FRESH bends at roughly Q2's rate while FIXED stays flat, the")
    print("   double crossing was the moving initial condition: a measurement artifact, fixed by")
    print("   seeding the start in q2.jl, and not a property of heavy-tailed networks. If FIXED")
    print("   bends too, the bend is real and the start rule was not the cause.")

    # ---- 2. how big are the drops --------------------------------------------------------------
    print("\n" + "-" * 104)
    print("2. HOW BIG ARE THE DOWNWARD STEPS?   (deepest single drop on the curve)")
    print(f"\n{'alpha':>6} {'fixed':>10} {'fresh':>10} {'fresh/fixed':>13} {'typical error bar':>19}")
    for al in sorted(C.alpha.unique()):
        f = C[(C.alpha == al) & (C.arm == "fixed")].deepest_drop
        v = C[(C.alpha == al) & (C.arm == "fresh")].deepest_drop
        se = C[C.alpha == al].se_med.median()
        rat = v.median() / f.median() if f.median() > 0 else np.inf
        print(f"{al:>6} {f.median():>10.4f} {v.median():>10.4f} {rat:>13.1f} {se:>19.2e}")
    print("\n   For reference the dips on the old curves were ~0.083 deep at alpha=1.")

    # ---- 3. what it does to the anchor ----------------------------------------------------------
    print("\n" + "-" * 104)
    print("3. WHAT THIS DOES TO g*_MLE ITSELF")
    print("   v* = where the exponent first crosses zero, i.e. what a bisection would return.")
    print(f"\n{'alpha':>6} {'v* fixed':>10} {'v* fresh':>10} {'|diff|':>9} {'Q2 g*_MLE/g*_eig':>18}")
    for al in sorted(C.alpha.unique()):
        f = C[(C.alpha == al) & (C.arm == "fixed") & C.crossed].v_star
        v = C[(C.alpha == al) & (C.arm == "fresh") & C.crossed].v_star
        q = (u2[np.isclose(u2.alpha, al)].g_star_mle /
             u2[np.isclose(u2.alpha, al)].g_star_eig).median()
        dd = abs(f.median() - v.median()) if len(f) and len(v) else np.nan
        print(f"{al:>6} {f.median() if len(f) else float('nan'):>10.3f} "
              f"{v.median() if len(v) else float('nan'):>10.3f} {dd:>9.3f} {q:>18.3f}")

    out = os.path.join(RES, "curve_summary.csv")
    C.to_csv(out, index=False)
    print(f"\nper-curve summary -> {out}")

    pl = os.path.join(HERE, "plots.py")
    if os.path.isfile(pl):
        import subprocess
        r = subprocess.run(["python3", pl], capture_output=True, text=True)
        print(r.stdout.strip() or r.stderr.strip()[-2000:])


if __name__ == "__main__":
    main()
