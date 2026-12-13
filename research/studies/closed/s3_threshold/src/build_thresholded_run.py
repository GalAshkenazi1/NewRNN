#!/usr/bin/env python3
"""Build a Q2-v2 run directory whose `g*_MLE` uses the resolved-sign rule, so that Q2's own
plotting code regenerates all of its figures under the correction.

NO NEW SIMULATION. The new run directory holds a rewritten `units.csv` and SYMLINKS back to the
original run's `probes/`, `eigen_curve.csv` and spectra. Only the crossing rule changes; every
network, every probe and every measured exponent is the one Q2 already produced.

WHY NOT JUST SET `noise_tol` IN THE EXISTING CODE. `crossings()` (analysis.jl:56-70) already takes
a `noise_tol`, but it requires BOTH probes of an adjacent pair to clear the tolerance before that
pair can count as a crossing. Near criticality the probe that sits between the last resolved
negative and the first resolved positive is precisely the one that is unresolved, so the pair test
fails on both sides of it and the whole unit returns NaN. Measured at thr=1e-3 on this run:

    adjacent-pair rule (existing noise_tol) :  405 of 1350 units keep a crossing   -- 945 LOST
    drop-unresolved rule (used here)        : 1338 of 1350 units keep a crossing   --  12 lost

So the existing knob does not implement this correction; turning it up censors the dataset instead
of correcting it. An unresolved probe must abstain, not veto.

The crossings themselves are read from study 3's `crossings.csv` rather than recomputed, so there
is exactly one implementation of the rule in this project.

Usage: python3 build_thresholded_run.py [--thr 1e-3]
"""
import argparse
import json
import os
import shutil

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
SRC_RUN = "q2v2_mle_20261102T120953"

# Carried over from the source run untouched: these describe the NETWORK, not the crossing rule.
FROM_SOURCE = ["alpha", "realization", "seed", "rho_W0",
               "g_star_eig", "g_star_eigenmass", "eigenmass_p"]

LINK = ["probes", "eigen_curve.csv", "spectra"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--thr", type=float, default=1e-3)
    ap.add_argument("--src", default=SRC_RUN)
    a = ap.parse_args()

    tag = f"{a.thr:g}".replace("-", "").replace(".", "p")
    dst_name = f"{a.src}_thr{tag}"
    src_dir = os.path.join(Q2V2, a.src)
    dst_dir = os.path.join(Q2V2, dst_name)
    os.makedirs(dst_dir, exist_ok=True)

    cross = pd.read_csv(os.path.join(RES, "crossings.csv"))
    want = f"thr={a.thr:g}"
    if want not in set(cross.rule):
        raise SystemExit(f"rule {want!r} not in crossings.csv; run analyze_s3.py first "
                         f"(have: {sorted(set(cross.rule))})")
    c = cross[cross.rule == want].rename(columns={"r": "realization"})

    u = pd.read_csv(os.path.join(src_dir, "units.csv"))
    m = u[FROM_SOURCE].merge(
        c[["alpha", "realization", "g_cross", "n_sign_changes", "n_unresolved",
           "censored_above"]],
        on=["alpha", "realization"], how="left", validate="one_to_one")

    m["g_star_mle"] = m.g_cross
    m["delta"] = m.g_star_mle - m.g_star_eig
    m["ratio"] = m.g_star_mle / m.g_star_eig
    m["delta_mass"] = m.g_star_mle - m.g_star_eigenmass
    m["ratio_mass"] = m.g_star_mle / m.g_star_eigenmass
    # not_mono under the resolved rule: more than one sign change among probes that count.
    m["not_mono"] = m.n_sign_changes > 1
    m["mle_threshold"] = a.thr
    m = m.drop(columns=["g_cross"]).sort_values(["alpha", "realization"])
    m.to_csv(os.path.join(dst_dir, "units.csv"), index=False)

    for name in LINK:
        s, d = os.path.join(src_dir, name), os.path.join(dst_dir, name)
        if os.path.exists(s) and not os.path.lexists(d):
            os.symlink(os.path.relpath(s, dst_dir), d)

    cfg_p = os.path.join(src_dir, "config.json")
    if os.path.exists(cfg_p):
        cfg = json.load(open(cfg_p))
        cfg["derived_from"] = a.src
        cfg["mle_crossing_rule"] = {
            "kind": "first resolved upward crossing",
            "threshold": a.thr,
            "unresolved_probes": "abstain (dropped), they do not veto an adjacent pair",
            "note": ("No re-simulation. g_star_mle replaced using study 3's crossings.csv; "
                     "probes/, eigen_curve.csv and spectra are symlinks to the source run. "
                     "Values are BRACKET-interpolated on the 8-point ladder, not bisected -- "
                     "see studies/s3_threshold/README.md."),
        }
        json.dump(cfg, open(os.path.join(dst_dir, "config.json"), "w"), indent=1)

    n_ok = int(m.g_star_mle.notna().sum())
    print(f"wrote {dst_dir}")
    print(f"  units: {len(m)}   with a crossing: {n_ok}   censored: {len(m)-n_ok}")
    print(f"  not_mono under the resolved rule: {int(m.not_mono.sum())} "
          f"(published run: {int(pd.read_csv(os.path.join(src_dir,'units.csv')).not_mono.sum())})")
    print(f"  median ratio by alpha:")
    print(m.groupby('alpha').ratio.median().to_string(float_format=lambda x: f"{x:.3f}"))
    print()
    print("next: julia --project=. -e 'include(\"studies/q2_critical_gain/v2/src/plots.jl\"); "
          f"generate_run_figures(\"{os.path.relpath(dst_dir)}\")'")


if __name__ == "__main__":
    main()
