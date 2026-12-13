#!/usr/bin/env python3
"""Shared vocabulary for the N = 625 spatial corpus: families, colours, and the join.

Every figure in this study needs the same three things, and getting any of them subtly
different between scripts is how two figures of the same data stop agreeing:

- the five families in ONE display order, with ONE colour each, matching the eigenvalue
  figures so a family is the same colour wherever it appears;
- the join from a metric row to its recording's gain rung, which lives in the index and
  not in values.csv;
- the NORMALIZED gain axis `u`, which is what makes the families comparable at all.

WHY u AND NOT g. Each family has its own landmarks -- g*_eig runs 0.43 (multiplicative) to
0.98 (Gaussian) -- so the same raw gain means something different in each, and a shared g
axis would compare networks at unrelated points in their own transitions. `u` is defined by

    u = (g - g*_eig) / (g*_MLE - g*_eig)

so u = 0 is linear instability, u = 1 is chaos onset, and the interval between them is the
transition window in every family. It is stored per recording in index.csv.
"""
import csv
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))

def _research_common():
    """research/common/, found by walking up to the Project.toml that marks the repo root."""
    import os as _os
    p = _os.path.dirname(_os.path.abspath(__file__))
    while p != _os.path.dirname(p):
        if _os.path.isfile(_os.path.join(p, "Project.toml")):
            return _os.path.join(p, "research", "common")
        p = _os.path.dirname(p)
    raise RuntimeError("no Project.toml above %s" % __file__)


sys.path.insert(0, _research_common())
from paths import RESULTS, data as _data, metrics as _metrics, plots as _plots  # noqa: E402

CORPUS  = "spatial_n625"
DATA    = _data(CORPUS)
METRICS = _metrics(CORPUS)
PLOTS   = _plots(CORPUS, "metrics")

INK, INK2, GRID = "#0b0b0b", "#52514e", "#dcdcd8"

# (family, param, label, colour) -- the colours are the eigenvalue figures' colours
FAMILIES = [
    ("gauss",              0.0,   "Gaussian (control)",           "#84b9f3"),
    ("gauss_plus_spatial", 0.032, "Gaussian + spatial  c=0.032",  "#00b894"),
    ("dog_spatial",        0.032, "DoG spatial  c=0.032",         "#d6336c"),
    ("sparse_dale",        2.0,   "sparse Dale  $\\lambda$=2",    "#f47230"),
    ("mult_spatial",       1.0,   "multiplicative  $\\lambda$=1", "#0f4a96"),
]
DRIVES = ["autonomous", "driven"]

# The gain ladder in gain order. `gain_index` is NOT this order -- rungs 15-18 were appended
# as the ladder was extended, so index 15 is "mle x 1.1" and belongs between 11 and 12.
LADDER = ["eig x 0.7", "eig x 0.85", "eig x 0.95", "g*_eig",
          "u = 0.05", "u = 0.1", "u = 0.25", "u = 0.5", "u = 0.75", "g*_MLE",
          "mle x 1.05", "mle x 1.1", "mle x 1.15", "mle x 1.25",
          "mle x 1.35", "mle x 1.5", "mle x 1.7", "mle x 2.0"]
RUNG_ORDER = {lab: i for i, lab in enumerate(LADDER)}

_INDEX = None


def index():
    """rec_id -> the index row, loaded once."""
    global _INDEX
    if _INDEX is None:
        with open(os.path.join(DATA, "index.csv")) as fh:
            _INDEX = {r["rec_id"]: r for r in csv.DictReader(fh)}
    return _INDEX


def load(metric_set, metric, quantity, M=None):
    """Rows of one (metric, quantity), joined with the index and carrying `u`.

    Returns dicts with: family, param, drive, realization, label, u, rung (ladder
    position), M, value. NaN values are KEPT and flagged `finite` -- a figure that drops
    them silently cannot distinguish "collapsed" from "never computed".
    """
    path = os.path.join(METRICS, metric_set, "values.csv")
    if not os.path.isfile(path):
        return []
    idx, out = index(), []
    with open(path) as fh:
        for r in csv.DictReader(fh):
            if r["metric"] != metric or r["quantity"] != quantity:
                continue
            if M is not None and int(float(r["M"])) != M:
                continue
            ix = idx.get(r["rec_id"])
            if ix is None or ix["label"] not in RUNG_ORDER:
                continue
            v = float(r["value"])
            out.append(dict(rec_id=r["rec_id"], family=ix["family"],
                            param=float(ix["family_param"]), drive=ix["drive"],
                            realization=int(ix["realization"]), label=ix["label"],
                            u=float(ix["u"]), rung=RUNG_ORDER[ix["label"]],
                            M=int(float(r["M"])), value=v, finite=np.isfinite(v)))
    return out


def by_family_rung(rows, family, drive):
    """Median over realizations at each rung, in ladder order: (u, median, n, n_nan)."""
    sel = [r for r in rows if r["family"] == family and r["drive"] == drive]
    pts = []
    for rung in sorted({r["rung"] for r in sel}):
        at = [r for r in sel if r["rung"] == rung]
        good = [r["value"] for r in at if r["finite"]]
        pts.append((float(np.median([r["u"] for r in at])),
                    float(np.median(good)) if good else np.nan,
                    len(good), len(at) - len(good)))
    return pts


def style(ax, xlabel="normalized gain  u = (g − g*_eig) / (g*_MLE − g*_eig)"):
    """Landmarks at u = 0 and u = 1, plus the house grid."""
    ax.axvline(0.0, color="#2d7dd2", lw=1.0, ls="--", alpha=0.8, zorder=1)
    ax.axvline(1.0, color="#c1121f", lw=1.0, ls="--", alpha=0.8, zorder=1)
    ax.grid(True, color=GRID, lw=0.5, alpha=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(labelsize=7, colors=INK2)
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=8)
