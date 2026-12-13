#!/usr/bin/env python3
"""The explanatory figure: Q2's own MLE curves, with the threshold drawn on them.

Every other figure in this study reports what the rule DOES. This one shows the rule itself, on
real probe curves, so the correction can be checked by eye rather than taken on trust.

Each panel is one unit's measured exponent against gain. The shaded band is +/- the threshold: a
probe inside it is UNRESOLVED and abstains -- it is drawn hollow, and it neither votes for a
crossing nor blocks one. Two vertical lines mark where chaos onset is placed by the published rule
(first raw sign change) and by the resolved rule.

The panels are chosen to show the three cases that matter, not the prettiest ones:
  - a unit whose onset moves a long way because the published rule caught a hollow point;
  - a unit Q2 flagged as a periodic window that is monotone once hollow points abstain;
  - a unit that stays genuinely windowed under the rule -- the correction does not erase these.

Usage: python3 plot_curves.py [--thr 1e-3]
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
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
OUT = os.path.join(RES, "figures")
Q2V2 = _study("q2_critical_gain", "v2", "results")
RUN = "q2v2_mle_20261102T120953"

INK, INK2, INK3 = "#0b0b0b", "#52514e", "#8a8984"
SURFACE, GRID = "#fcfcfb", "#e3e2dd"
PUB, NEW, HOLLOW = "#eb6834", "#2a78d6", "#8a8984"

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": INK3, "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": INK2, "ytick.color": INK2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False,
    "font.size": 9, "axes.titlesize": 9.5, "legend.frameon": False,
})

PANELS = [
    (1.0, 10, "onset moves 2.4x\nthe published crossing was a hollow point"),
    (1.25, 97, "onset moves 2.3x\nsame cause, lighter tail"),
    (1.0, 32, "Q2 flagged a periodic window here\nmonotone once hollow points abstain"),
    (1.0, 36, "genuinely windowed\nthe rule does not erase this one"),
]


def probe(alpha, r):
    # Files are named with Julia's float formatting ("1.0", "1.25"), which keeps a decimal point;
    # python's %g would write "1" and miss the file.
    z = np.load(os.path.join(Q2V2, RUN, "probes", f"probe_a{float(alpha)!s}_r{r}.npz"))
    o = np.argsort(z["probe_gains"])
    return z["probe_gains"][o], z["probe_mles"][o]


def crossing(g, m, thr):
    s = np.where(m > thr, 1, np.where(m < -thr, -1, 0))
    k = s != 0
    ss, gg = s[k], g[k]
    for i in range(len(ss) - 1):
        if ss[i] < 0 < ss[i + 1]:
            a, b = gg[i], gg[i + 1]
            ia, ib = int(np.argmin(abs(g - a))), int(np.argmin(abs(g - b)))
            ma, mb = m[ia], m[ib]
            t = 0.5 if mb == ma else float(np.clip(-ma / (mb - ma), 0, 1))
            return float(np.exp(np.log(a) + t * (np.log(b) - np.log(a))))
    return np.nan


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--thr", type=float, default=1e-3)
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)

    fig, axes = plt.subplots(2, 2, figsize=(10.6, 7.0))
    for ax, (al, r, note) in zip(axes.ravel(), PANELS):
        g, m = probe(al, r)
        res = np.abs(m) > a.thr
        gp, gn = crossing(g, m, 0.0), crossing(g, m, a.thr)

        ax.axhspan(-a.thr, a.thr, color=INK3, alpha=0.13, zorder=0, lw=0)
        ax.axhline(0, color=INK3, lw=0.9, ls=(0, (4, 3)), zorder=1)
        ax.plot(g, m, "-", color=INK2, lw=1.3, zorder=2, alpha=0.85)
        ax.plot(g[res], m[res], "o", color=INK, ms=5.5, zorder=4,
                label="resolved — counts")
        ax.plot(g[~res], m[~res], "o", mfc=SURFACE, mec=HOLLOW, mew=1.5, ms=7, zorder=4,
                label="unresolved — abstains")
        for x, c, lab in ((gp, PUB, "published"), (gn, NEW, "resolved rule")):
            if np.isfinite(x):
                ax.axvline(x, color=c, lw=1.8, zorder=3, alpha=0.9, label=lab)

        ax.set_xscale("log")
        ax.set_title(f"α = {al:g},  realization {r}\n{note}", loc="left", color=INK)
        ax.set_xlabel("gain  g")
        ax.set_ylabel("largest Lyapunov exponent")
        # The band is ~1/80th of the curve's range, so on a linear axis the whole decision region
        # collapses to the thickness of the zero line. A symmetric-log axis is linear inside
        # +/-3*thr and logarithmic outside it, which shows the band at a usable size AND keeps the
        # full excursion of the curve on screen. The linear window is pinned to the threshold so
        # the band always occupies the same third of it, in every panel.
        ax.set_yscale("symlog", linthresh=3 * a.thr, linscale=1.1)
        ax.set_ylim(-0.6, 0.6)
        ax.set_yticks([-0.1, -0.01, -a.thr, 0, a.thr, 0.01, 0.1])
        ax.set_yticklabels(["−0.1", "−0.01", f"−{a.thr:g}", "0", f"{a.thr:g}", "0.01", "0.1"])

    h, l = axes[0, 0].get_legend_handles_labels()
    seen, hh, ll = set(), [], []
    for a_, b_ in zip(h, l):
        if b_ not in seen:
            seen.add(b_); hh.append(a_); ll.append(b_)
    fig.legend(hh, ll, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.045), fontsize=9)
    fig.suptitle(f"The rule, drawn on Q2's own probe curves   (shaded band = ±{a.thr:g})",
                 x=0.007, ha="left", color=INK, fontsize=11.5, y=1.095)
    fig.tight_layout()
    p = os.path.join(OUT, "mle_curves_with_threshold.png")
    fig.savefig(p, dpi=170, bbox_inches="tight")
    plt.close(fig)
    print("wrote", p)


if __name__ == "__main__":
    main()
