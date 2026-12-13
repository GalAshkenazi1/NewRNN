#!/usr/bin/env python3
"""Read out study 3: does the reported chaos onset survive a resolved-sign test?

NO NEW SIMULATION. Everything here is read off the probe curves Q2 already wrote to disk
(`<run>/probes/probe_a<alpha>_r<r>.npz`, saved for every unit) plus `units.csv`.

THE QUESTION. `find_g_mle` (q2.jl:262-280) walks the probe ladder and takes the FIRST adjacent
pair whose measured exponents go from <=0 to >0. It uses the raw sign and nothing else. Near
`g*_eig` the true exponent is ~0, so its measured sign is set by convergence noise, and a single
spurious flip there is recorded as chaos onset even when the exponent is decisively negative at
much larger gains. This study asks what the reported onset becomes once a probe is required to
clear a threshold before its sign is allowed to count.

THREE-WAY SIGNS, NOT TWO. Each probe becomes

    chaotic    mle >  thr
    orderly    mle < -thr
    UNRESOLVED |mle| <= thr      -- gets no vote on where the crossing is

That third class is the whole point. The published rule has no unresolved class: every probe gets
a sign, including ones whose exponent is 1e-6, and that is what manufactures the early crossings.

A LADDER OF THRESHOLDS, NOT ONE. The headline is only worth anything if it does not depend on a
tuned knob, so the same reanalysis is run at 1e-4, 3e-4, 1e-3, 3e-3 and 1e-2 -- a hundredfold
range. If the answer is flat across that range and only the published rule (thr = 0) sits apart,
the published number is the outlier, not one of several defensible choices.

`2*mle_se` is carried alongside for reference ONLY. `mle_se` is the spread of the running
cumulative estimate over the final half of accumulation (q2.jl:203-214) -- a convergence proxy,
not a sampling error, as its own docstring says. It collapses to ~1e-10 on a fixed point. It is
shown because it is what the algorithm actually compared against, not because it is trustworthy.

WHAT THIS STUDY CANNOT DO. The proper error bar (`se_boot`, the moving-block bootstrap used in
studies 1 and 2) needs the per-block means, and Q2 saved only the cumulative summary. So the
se_boot-vs-constant comparison is NOT possible from disk and needs re-simulation. This study is
the free half: it establishes the direction and rough size of the correction so that the compute
can be spent once, with the answer already known.

AND THE RESOLUTION LIMIT. A crossing recovered here is interpolated inside one bracket of an
8-point ladder, not bisected. The published `g_star_mle` IS bisected. So every comparison below
is made at bracket resolution on BOTH sides -- the thr=0 column is recomputed the same coarse way
rather than read from units.csv -- and check 2 confirms that recomputation reproduces the
published value. Absolute numbers here are bracket-coarse; the differences between columns are
not, because they share the ladder.

Usage: python3 analyze_s3.py [--run <run_dir_name>]
"""
import argparse
import glob
import os
import re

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
Q2V2 = _study("q2_critical_gain", "v2", "results")
DEFAULT_RUN = "q2v2_mle_20261102T120953"

# The thresholds, in units of the Lyapunov exponent itself.
#
# 1e-4 is the floor studies 1 and 2 use alongside their error-bar test, and it is deliberately the
# SMALLEST rung here rather than the recommended one: it is a backstop against a degenerate error
# bar, not a resolution claim. The measured bootstrap error near the crossing in study 1 runs
# 8e-5 (alpha=2) to 3.7e-4 (alpha=1) with a tail to 1.2e-2, so a defensible constant sits around
# 1e-3, and the rungs on either side of it are there to show the answer does not hinge on that.
CONSTANTS = [1e-4, 3e-4, 1e-3, 3e-3, 1e-2]

PUBLISHED = "thr=0 (published)"


def load_units(run_dir):
    u = pd.read_csv(os.path.join(run_dir, "units.csv"))
    return u.rename(columns={"realization": "r"})


def read_probes(run_dir):
    """Every saved probe curve, sorted by gain. One row per unit."""
    out = []
    pat = re.compile(r"probe_a([\d.]+)_r(\d+)\.npz$")
    for f in sorted(glob.glob(os.path.join(run_dir, "probes", "*.npz"))):
        m = pat.search(os.path.basename(f))
        if not m:
            continue
        z = np.load(f)
        g, mle, se = z["probe_gains"], z["probe_mles"], z["probe_ses"]
        o = np.argsort(g)
        out.append(dict(alpha=float(m.group(1)), r=int(m.group(2)),
                        g=g[o], mle=mle[o], se=se[o]))
    return out


def first_resolved_crossing(g, mle, thr):
    """Gain of the first upward zero crossing among probes that clear `thr`.

    Returns (gain, n_sign_changes, n_unresolved, has_resolved_positive).

    The crossing is interpolated linearly in mle between the two bracketing probes, on a LOG gain
    axis -- the ladder is geometric, so log is the spacing the probes were actually placed on.
    `thr` may be a scalar or a per-probe array (used for the 2*mle_se reference column).
    """
    thr = np.broadcast_to(np.asarray(thr, dtype=float), mle.shape)
    sgn = np.where(mle > thr, 1, np.where(mle < -thr, -1, 0))
    keep = sgn != 0
    ss, gg = sgn[keep], g[keep]
    n_unres = int((~keep).sum())
    n_cross = int((np.diff(ss) != 0).sum()) if len(ss) > 1 else 0
    has_pos = bool((ss == 1).any())

    for i in range(len(ss) - 1):
        if ss[i] < 0 < ss[i + 1]:
            a, b = gg[i], gg[i + 1]
            ia, ib = int(np.argmin(abs(g - a))), int(np.argmin(abs(g - b)))
            ma, mb = mle[ia], mle[ib]
            t = 0.5 if mb == ma else -ma / (mb - ma)
            t = float(np.clip(t, 0.0, 1.0))
            return float(np.exp(np.log(a) + t * (np.log(b) - np.log(a)))), n_cross, n_unres, has_pos
    return np.nan, n_cross, n_unres, has_pos


def build(run_dir):
    """One row per (unit, rule): where that rule puts chaos onset."""
    units = load_units(run_dir)
    key = units.set_index(["alpha", "r"])
    rows = []
    for p in read_probes(run_dir):
        k = (p["alpha"], p["r"])
        if k not in key.index:
            continue
        u = key.loc[k]
        rules = [(PUBLISHED, 0.0), ("2*mle_se (ref)", 2 * p["se"])]
        rules += [(f"thr={c:g}", c) for c in CONSTANTS]
        for name, thr in rules:
            gx, nc, nu, hp = first_resolved_crossing(p["g"], p["mle"], thr)
            rows.append(dict(
                alpha=p["alpha"], r=p["r"], rule=name,
                g_cross=gx, n_sign_changes=nc, n_unresolved=nu,
                has_resolved_positive=hp,
                g_star_eig=float(u.g_star_eig),
                g_star_eigenmass=float(u.g_star_eigenmass),
                g_star_mle_published=float(u.g_star_mle),
                top_probe=float(p["g"].max()),
            ))
    d = pd.DataFrame(rows)
    d["ratio_eig"] = d.g_cross / d.g_star_eig
    d["ratio_mass"] = d.g_cross / d.g_star_eigenmass
    # A unit with no resolved positive anywhere on the ladder has its onset ABOVE the top probe.
    # That is informative censoring, not a missing value, and it is counted rather than imputed.
    d["censored_above"] = d.g_cross.isna() & ~d.has_resolved_positive
    return d


def rule_order():
    return [PUBLISHED] + [f"thr={c:g}" for c in CONSTANTS] + ["2*mle_se (ref)"]


def pivot(d, col, agg="median"):
    t = d.pivot_table(index="alpha", columns="rule", values=col, aggfunc=agg)
    return t[[c for c in rule_order() if c in t.columns]]


def rule(ch="-", n=104):
    print(ch * n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=DEFAULT_RUN)
    a = ap.parse_args()
    run_dir = os.path.join(Q2V2, a.run)

    d = build(run_dir)
    os.makedirs(RES, exist_ok=True)
    d.to_csv(os.path.join(RES, "crossings.csv"), index=False)

    pub = d[d.rule == PUBLISHED]
    n_units = len(pub)

    print("=" * 104)
    print("STUDY 3   DOES THE REPORTED CHAOS ONSET SURVIVE A RESOLVED-SIGN TEST?")
    print("=" * 104)
    print()
    print(f"{n_units} units | {d.alpha.nunique()} alpha x {pub.groupby('alpha').size().max()} "
          f"realizations | 8-point probe ladder | run {a.run}")
    print("NO NEW SIMULATION -- read from saved probe curves and units.csv")
    print()

    rule()
    print("0. CHECKS")
    print()
    u = load_units(run_dir)
    print(f"   units.csv rows                          : {len(u)}")
    print(f"   probe curves found on disk              : {n_units}")
    print(f"   every unit has a probe curve            : "
          f"{'PASS' if len(u) == n_units else 'FAIL'}")

    # The reanalysis must reproduce the published rule before its OTHER columns mean anything.
    # Published g_star_mle is bisected; ours is bracket-interpolated. So the test is containment:
    # the published value must lie inside the bracket our thr=0 pass selected.
    m = pub.dropna(subset=["g_cross"]).copy()
    bracket_lo = m.g_cross * 0.0
    ok = []
    for p in read_probes(run_dir):
        row = pub[(pub.alpha == p["alpha"]) & (pub.r == p["r"])]
        if row.empty or not np.isfinite(row.g_cross.iloc[0]):
            continue
        gp = float(row.g_star_mle_published.iloc[0])
        if not np.isfinite(gp):
            continue
        sgn = np.sign(p["mle"])
        idx = [i for i in range(len(p["g"]) - 1) if p["mle"][i] <= 0 < p["mle"][i + 1]]
        if not idx:
            continue
        i = idx[0]
        ok.append(p["g"][i] - 1e-12 <= gp <= p["g"][i + 1] + 1e-12)
    frac = float(np.mean(ok)) if ok else float("nan")
    print(f"   published g*_MLE falls inside the bracket our thr=0 pass picks: "
          f"{100*frac:.1f}% of {len(ok)}  -> {'PASS' if frac > 0.98 else 'CHECK'}")
    print("     (confirms this reanalysis reproduces find_g_mle's own choice, so the other")
    print("      columns differ because of the threshold and not because of the reimplementation)")
    print()

    rule()
    print("1. THE ANSWER -- WHERE CHAOS ONSET LANDS, AS THE THRESHOLD IS RAISED")
    print()
    print("   median g*_MLE / g*_eig, over realizations. The published column is recomputed at")
    print("   bracket resolution so that every column is coarse in the same way.")
    print()
    t = pivot(d, "ratio_eig")
    print(t.to_string(float_format=lambda x: f"{x:.3f}"))
    print()
    print("   same, as a ratio to the published column -- how far the number moves:")
    print()
    rt = t.div(t[PUBLISHED], axis=0)
    print(rt.to_string(float_format=lambda x: f"{x:.3f}"))
    print()
    print("   READ THIS ACROSS A ROW. If the constant columns agree with each other over a")
    print("   hundredfold range of thresholds and only the published column sits apart, then the")
    print("   published value is the outlier and the correction is not a tuned knob.")
    print()

    rule()
    print("2. HOW MANY UNITS ACTUALLY MOVE")
    print()
    base = pub.set_index(["alpha", "r"]).g_cross
    print(f"{'rule':>16} {'units moved':>12} {'% moved':>9} {'median shift':>13} "
          f"{'censored':>9} {'>1 crossing':>12}")
    for rn in rule_order():
        if rn == PUBLISHED:
            continue
        x = d[d.rule == rn].set_index(["alpha", "r"])
        j = pd.concat([base.rename("b"), x.g_cross.rename("n")], axis=1).dropna()
        moved = (j.n - j.b).abs() > 1e-9
        shift = (j.n / j.b)[moved]
        print(f"{rn:>16} {int(moved.sum()):>12} {100*moved.mean():>8.0f}% "
              f"{shift.median():>12.3f}x {int(x.censored_above.sum()):>9} "
              f"{int((x.n_sign_changes > 1).sum()):>12}")
    print()
    print("   'censored' = no probe anywhere on the ladder is resolved-positive, so onset is")
    print("   above the top probe. Those units are EXCLUDED from the medians above rather than")
    print("   imputed, which biases those medians DOWNWARD -- the true correction is at least as")
    print("   large as reported, never smaller.")
    print()

    rule()
    print("3. WHAT THIS DOES TO THE TWO HEADLINE CLAIMS")
    print()
    print("   (a) g*_MLE / g*_eig -- 'chaos starts well above the eigenvalue criterion'")
    print()
    c = "thr=0.001"
    sub = t[[PUBLISHED, c]].copy()
    sub.columns = ["published", "thr=1e-3"]
    sub["change"] = sub["thr=1e-3"] - sub["published"]
    print(sub.to_string(float_format=lambda x: f"{x:+.3f}"))
    print()
    print("   (b) g*_MLE / g*_eigenmass -- 'the eigen-mass criterion essentially IS chaos onset'")
    print("       (this claim is the one that depends on the ratio sitting near 1.0)")
    print()
    tm = pivot(d, "ratio_mass")[[PUBLISHED, c]].copy()
    tm.columns = ["published", "thr=1e-3"]
    tm["change"] = tm["thr=1e-3"] - tm["published"]
    print(tm.to_string(float_format=lambda x: f"{x:+.3f}"))
    print()

    rule()
    print("4. LIMITS OF THIS STUDY -- READ BEFORE QUOTING ANY NUMBER ABOVE")
    print()
    print("   * BRACKET RESOLUTION, NOT BISECTED. Every crossing here is interpolated inside one")
    print("     bracket of an 8-point geometric ladder. The published value is bisected to 0.1%.")
    print("     Check 0 shows the two agree on WHICH bracket, so the column-to-column differences")
    print("     are real; the absolute values are coarse and must be re-bisected before quoting.")
    print()
    print("   * THE PROPER ERROR BAR IS NOT AVAILABLE HERE. se_boot (moving-block bootstrap over")
    print("     per-block means, studies 1 and 2) needs the per-block data, and Q2 saved only the")
    print("     cumulative summary. So this study CANNOT compare se_boot against a constant --")
    print("     that comparison needs re-simulation. What it does establish is the direction and")
    print("     rough size of the correction, so the compute is spent once.")
    print()
    print("   * mle_se IS NOT AN ERROR BAR. The '2*mle_se' column is the algorithm's own noise")
    print("     floor made visible, not a recommendation. It is the spread of a RUNNING cumulative")
    print("     average, which shrinks with run length whether or not the estimate is good, and")
    print("     collapses to ~1e-10 on a fixed point.")
    print()
    print(f"per-unit crossings -> {os.path.join(RES, 'crossings.csv')}")
    print(f"summary tables     -> {os.path.join(RES, 'summary_by_rule.csv')}")

    out = t.copy()
    out.columns = [f"ratio_eig::{c_}" for c_ in out.columns]
    tm2 = pivot(d, "ratio_mass")
    tm2.columns = [f"ratio_mass::{c_}" for c_ in tm2.columns]
    g2 = pivot(d, "g_cross")
    g2.columns = [f"g_cross::{c_}" for c_ in g2.columns]
    pd.concat([g2, out, tm2], axis=1).to_csv(os.path.join(RES, "summary_by_rule.csv"))


if __name__ == "__main__":
    main()
