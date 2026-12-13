"""Shared loading + styling for the weight-families report.

The metric tables (`values.csv`) deliberately carry no `family` column -- adding one
would have meant appending wider rows under the narrower header the existing Levy runs
already wrote, which silently misaligns the file. Family is recovered by joining on
`rec_id` against `results/<corpus>/data/index.csv`, which is the authoritative record.
"""

import os
import numpy as np
import pandas as pd

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
INDEX = os.path.join(REPO, "data", "index.csv")
WF = os.path.join(REPO, "metrics", "results", "weight_families")
LEVY = os.path.join(REPO, "metrics", "results", "sweep_1_12")

# ---------------------------------------------------------------- palette
# Validated with the dataviz skill's validate_palette.js:
#   node validate_palette.js "#257de0,#f47230,#00b894" --mode light --pairs all
#   -> ALL CHECKS PASS (worst all-pairs CVD dE 12.6, normal-vision dE 23.0)
# The contrast WARN for orange/aqua on white obliges direct labels or a table view;
# this report ships both.
BLUE = "#257de0"     # categorical slot 1 -- the family under test
ORANGE = "#f47230"   # categorical slot 2 -- the Gaussian control reference
AQUA = "#00b894"     # categorical slot 3
INK = "#191919"
INK2 = "#666666"
GRID = "#e4e4e4"

# Sequential blue ramp (one hue, light -> dark) for the ordered Levy alpha series.
BLUE_RAMP = ["#84b9f3", "#519ced", "#257de0", "#1b64be", "#0f4a96"]

# Display names. The parameter each family is swept on differs, so it is named here
# rather than assumed to be "alpha".
FAMILY_LABEL = {
    "levy": "\u03b1-stable",
    "gauss": "Gaussian",
    "lognormal": "signed log-normal",
    "gauss_plus_spatial": "Gaussian + spatial",
    "lognormal_plus_spatial": "log-normal + spatial",
}
PARAM_NAME = {
    "levy": "alpha",
    "gauss": "none",
    "lognormal": "sigma",
    "gauss_plus_spatial": "c",
    "lognormal_plus_spatial": "c",
}
# The three new families, in the order they are discussed throughout the report.
NEW_FAMILIES = ["lognormal", "gauss_plus_spatial", "lognormal_plus_spatial"]


def apply_style():
    import matplotlib as mpl
    mpl.rcParams.update({
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.edgecolor": INK2,
        "axes.linewidth": 0.8,
        "axes.labelcolor": INK,
        "axes.titlecolor": INK,
        "text.color": INK,
        "xtick.color": INK2,
        "ytick.color": INK2,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "axes.labelsize": 9,
        "axes.titlesize": 10,
        "legend.fontsize": 8,
        "legend.frameon": False,
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "lines.linewidth": 2.0,
        "font.family": "DejaVu Sans",
        "pdf.fonttype": 42,
    })


def load_index():
    """results/<corpus>/data/index.csv with the derived columns the report needs."""
    df = pd.read_csv(INDEX)
    # `u` is the cross-family gain coordinate: u = (g - g*_eig) / (g*_MLE - g*_eig),
    # so u = 0 is the linear instability and u = 1 is chaos onset for EVERY family.
    # Absolute g is not comparable across families; u is.
    df["u"] = pd.to_numeric(df["u"], errors="coerce")
    for c in ("g", "g_star_eig", "g_star_mle", "alpha", "family_param"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["ratio"] = df["g_star_mle"] / df["g_star_eig"]
    return df


def load_values(path, metrics=None):
    if not os.path.exists(path):
        return None
    v = pd.read_csv(path)
    if metrics is not None:
        v = v[v["metric"].isin(metrics)]
    return v


def joined(values, index=None, quantity=None, metric=None):
    """Join a metric table to the index on rec_id, recovering family and u."""
    if values is None:
        return None
    idx = load_index() if index is None else index
    v = values
    if metric is not None:
        v = v[v["metric"] == metric]
    if quantity is not None:
        v = v[v["quantity"] == quantity]
    keep = ["rec_id", "family", "family_param", "u", "g", "g_star_eig", "g_star_mle",
            "ratio", "alpha", "realization", "gain_index", "label", "drive", "N"]
    out = v.merge(idx[keep], on="rec_id", how="left", suffixes=("", "_idx"))
    out["value"] = pd.to_numeric(out["value"], errors="coerce")
    return out


def median_iqr(df, by, col="value"):
    """Median with an interquartile band, dropping non-finite values."""
    d = df[np.isfinite(df[col])]
    g = d.groupby(by)[col]
    out = g.agg(med="median", q1=lambda s: s.quantile(0.25),
                q3=lambda s: s.quantile(0.75), n="size").reset_index()
    return out.sort_values(by)


def family_series(df, family, param=None):
    d = df[df["family"] == family]
    if param is not None:
        d = d[np.isclose(d["family_param"], param)]
    return d
