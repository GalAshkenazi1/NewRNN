"""The eight series the comparison figures are built from, and how they are coloured.

Every figure in build_comparison.py draws the same eight: the five alpha-stable tail
widths already on disk, and the three new weight families. They share one 18-rung gain
ladder with identical labels, so a rung means the same thing in every series.

Colour. Alpha is an ORDERED parameter, so the five Levy series take a single-hue
sequential ramp; the three new families are unordered, so they take categorical hues.
Both were checked with the dataviz skill's validator rather than by eye:

  node validate_palette.js "#257de0,#f47230,#00b894,#d6336c" --mode light --pairs all
      -> ALL CHECKS PASS (worst CVD dE 9.9, worst normal-vision dE 16.9)
  validateOrdinal(["#84b9f3","#519ced","#257de0","#1b64be","#0f4a96"])
      -> ok: lightness monotone, all adjacent dL >= 0.06, single hue (spread 6 deg)

The ramp runs light -> dark with INCREASING tail heaviness, so alpha = 2 (the Gaussian
limit, no heavy tail) is palest and alpha = 1 darkest. Validating the eight together as
one categorical set fails by construction -- adjacent ramp steps are meant to be close --
which is why the ramp is checked as an ordinal scale instead.

The validator's contrast WARN obliges a non-colour route to the same numbers; every
figure here is accompanied by a CSV of the values it plots.
"""

import numpy as np
import pandas as pd

# key, family, alpha, legend label, colour
SERIES = [
    ("levy_2p00", "levy", 2.00, "α-stable  α = 2",    "#84b9f3"),
    ("levy_1p75", "levy", 1.75, "α-stable  α = 1.75", "#519ced"),
    ("levy_1p50", "levy", 1.50, "α-stable  α = 1.5",  "#257de0"),
    ("levy_1p25", "levy", 1.25, "α-stable  α = 1.25", "#1b64be"),
    ("levy_1p00", "levy", 1.00, "α-stable  α = 1",    "#0f4a96"),
    ("lognormal", "lognormal", None, "signed log-normal", "#f47230"),
    ("gauss_spatial", "gauss_plus_spatial", None, "Gaussian + spatial", "#00b894"),
    ("lognormal_spatial", "lognormal_plus_spatial", None, "log-normal + spatial", "#d6336c"),
]
KEYS   = [s[0] for s in SERIES]
LABEL  = {s[0]: s[3] for s in SERIES}
COLOR  = {s[0]: s[4] for s in SERIES}
NEW_KEYS = ["lognormal", "gauss_spatial", "lognormal_spatial"]

# The ladder in gain order. `gain_index` is NOT this order -- rungs 11-18 were appended
# as the ladder was extended, so index 15 is "mle x 1.1" and sits between 11 and 12.
# Ordering by this list is what makes the x axis monotone.
LADDER = ["eig x 0.7", "eig x 0.85", "eig x 0.95", "g*_eig",
          "u = 0.05", "u = 0.1", "u = 0.25", "u = 0.5", "u = 0.75", "g*_MLE",
          "mle x 1.05", "mle x 1.1", "mle x 1.15", "mle x 1.25",
          "mle x 1.35", "mle x 1.5", "mle x 1.7", "mle x 2.0"]
RUNG = {lab: i for i, lab in enumerate(LADDER)}
I_EIG, I_MLE = RUNG["g*_eig"], RUNG["g*_MLE"]
# Rungs at or above chaos onset, where g/g*_MLE is exactly equal across all eight.
MLE_RUNGS = [1.0, 1.05, 1.1, 1.15, 1.25, 1.35, 1.5, 1.7, 2.0]


def tag_series(df):
    """Label each row with its series key and ladder position; drop anything else."""
    key = pd.Series(pd.NA, index=df.index, dtype=object)
    alpha = pd.to_numeric(df["alpha"], errors="coerce")
    for k, fam, a, _, _ in SERIES:
        m = df["family"] == fam
        if a is not None:
            m = m & np.isclose(alpha.fillna(-99.0), a)
        key[m] = k
    out = df.copy()
    out["series"] = key
    out["rung"] = out["label"].map(RUNG)
    return out[out["series"].notna() & out["rung"].notna()]


def snap_mle(x):
    """Snap g/g*_MLE onto its exact rung; float noise otherwise splits one rung into six."""
    x = np.asarray(x, dtype=float)
    r = np.array(MLE_RUNGS)
    out = x.copy()
    near = np.abs(x[:, None] - r[None, :]).argmin(axis=1)
    close = np.abs(x - r[near]) < 0.01
    out[close] = r[near][close]
    return out
