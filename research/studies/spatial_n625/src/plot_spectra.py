#!/usr/bin/env python3
"""Eigenvalues of W0 for the five families of the N = 625 spatial corpus.

READ-ONLY on `results/landmarks/spatial_n625/eigenvalues/`, which `eigenvalues.jl` writes.
Figures go to `results/plots/spatial_n625/eigenvalues/`.

    python3 research/studies/spatial_n625/src/plot_spectra.py

Three figures:

  spectra_raw.png            eigenvalues as they are, one panel per family, own axes
  spectra_normalized.png     every spectrum / its own rho, with BOTH landmark circles
  spectra_realizations.png   all six draws per family overlaid, with the distribution of
                             Re(lambda) underneath each one

WHY THE NORMALIZED ONE IS THE ONE TO READ. These families have no common absolute scale --
g/sqrt(N) is chosen so rho stays O(1), not because the number means anything -- so raw radii
are not comparable and only ratios are. Dividing by rho fixes the axis AND puts both
landmarks in the picture: at gain g the spectrum is g x W0's, so its radius is g*rho; at
g = g*_eig = 1/rho that radius is exactly 1 (the solid circle, linear instability), and at
g = g*_MLE it is g*_MLE/g*_eig (the dashed circle, chaos onset). The annulus between them is
the landmark ratio, drawn to scale.

THE OUTER CIRCLE IS NOT PART OF THE SPECTRUM. Nothing is plotted on it. It marks where that
network's leading eigenvalue would sit once the gain reaches chaos onset.

READ THE HOLLOWNESS NUMBER. `frac < rho/2` is the share of eigenvalues inside half the
radius; the circular law gives 0.25. A large value means rho is set by a handful of modes
and describes almost none of the network -- in which case g*_eig = 1/rho, and therefore the
landmark ratio, is a statement about those few modes rather than about the network.
"""
import csv
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def _research_common():
    """research/common/, found by walking up to the Project.toml that marks the repo root."""
    import os as _os
    p = _os.path.dirname(_os.path.abspath(__file__))
    while p != _os.path.dirname(p):
        if _os.path.isfile(_os.path.join(p, "Project.toml")):
            return _os.path.join(p, "research", "common")
        p = _os.path.dirname(p)
    raise RuntimeError("no Project.toml above %s" % __file__)


HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _research_common())
from paths import RESULTS as _RESULTS  # noqa: E402
EIG = os.path.join(_RESULTS, "landmarks", "spatial_n625", "eigenvalues")
PLOTS = os.path.join(_RESULTS, "plots", "spatial_n625", "eigenvalues")

INK, INK2, GRID = "#0b0b0b", "#52514e", "#dcdcd8"
plt.rcParams.update({"font.size": 8.5, "axes.titlesize": 9, "axes.labelsize": 8,
                     "text.color": INK, "figure.facecolor": "white",
                     "axes.edgecolor": INK2, "axes.linewidth": 0.7})

# display order and house colours (research/studies/weight_families/report/cmpseries.py)
FAMILIES = [
    ("gauss",              0.0,   "Gaussian  (control)",          "#84b9f3"),
    ("gauss_plus_spatial", 0.032, "Gaussian + spatial  c=0.032",  "#00b894"),
    ("dog_spatial",        0.032, "DoG spatial  c=0.032",         "#d6336c"),
    ("sparse_dale",        2.0,   "sparse Dale  $\\lambda$=2",    "#f47230"),
    ("mult_spatial",       1.0,   "multiplicative  $\\lambda$=1", "#0f4a96"),
]


def load():
    with open(os.path.join(EIG, "spectra_index.csv")) as fh:
        rows = [r for r in csv.DictReader(fh)]
    for r in rows:
        for k in ("param", "rho", "im_frac", "gap", "frac_half", "ratio"):
            r[k] = float(r[k])
        r["realization"] = int(r["realization"])
    return rows


def ev_of(key):
    return np.load(os.path.join(EIG, key + ".npz"))["ev"].astype(np.float64)


def median_row(rows, fam, param):
    sel = [r for r in rows if r["family"] == fam and abs(r["param"] - param) < 1e-9]
    sel.sort(key=lambda r: r["rho"])
    return sel[len(sel) // 2], sel          # the median-rho draw, and all of them


def circle(ax, r, **kw):
    th = np.linspace(0, 2 * np.pi, 400)
    ax.plot(r * np.cos(th), r * np.sin(th), **kw)


def fig_raw(rows):
    fig, axes = plt.subplots(1, len(FAMILIES), figsize=(3.0 * len(FAMILIES), 3.5))
    for ax, (fam, p, label, col) in zip(axes, FAMILIES):
        r, _ = median_row(rows, fam, p)
        ev = ev_of(r["key"])
        ax.scatter(ev[:, 0], ev[:, 1], s=2.2, color=col, alpha=0.55, lw=0)
        ax.axhline(0, color=GRID, lw=0.6, zorder=0)
        ax.axvline(0, color=GRID, lw=0.6, zorder=0)
        ax.set_aspect("equal")
        ax.set_title("%s\n$\\rho$ = %.3f" % (label, r["rho"]), fontsize=8.5, color=col)
        ax.set_xlabel("Re $\\lambda$")
        ax.tick_params(labelsize=7, colors=INK2)
    axes[0].set_ylabel("Im $\\lambda$")
    fig.suptitle("Eigenvalues of W₀ — N = 625, 25×25 torus, median-ρ realization  "
                 "(own axes per panel: the families have no common scale)", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.90))
    out = os.path.join(PLOTS, "spectra_raw.png")
    fig.savefig(out, dpi=165); print("wrote", os.path.normpath(out))


def fig_normalized(rows):
    fig, axes = plt.subplots(1, len(FAMILIES), figsize=(3.0 * len(FAMILIES), 4.4))
    for ax, (fam, p, label, col) in zip(axes, FAMILIES):
        r, _all = median_row(rows, fam, p)
        ev = ev_of(r["key"]) / r["rho"]
        ratio = r["ratio"]
        ax.scatter(ev[:, 0], ev[:, 1], s=2.2, color=col, alpha=0.55, lw=0)
        circle(ax, 1.0, color=INK, lw=1.0)                       # linear instability
        circle(ax, ratio, color="#c1121f", lw=1.0, ls="--")      # chaos onset
        circle(ax, 0.5, color=INK2, lw=0.7, ls=":")              # half radius
        lim = 1.06 * max(1.0, ratio)
        ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_aspect("equal")
        # the DRAWN realization's own ratio, with the family median beside it: the two
        # differ a lot where the draws spread, and reading the circle as "the family's"
        # would be wrong
        med = float(np.median([x["ratio"] for x in _all]))
        ax.set_title("%s\nratio = %.2f (median %.2f)   %.0f%% inside ½ρ"
                     % (label, ratio, med, 100 * r["frac_half"]), fontsize=8.2, color=col)
        ax.set_xlabel("Re $\\lambda$ / $\\rho$")
        ax.tick_params(labelsize=7, colors=INK2)
        ax.grid(True, color=GRID, lw=0.5, alpha=0.5); ax.set_axisbelow(True)
    axes[0].set_ylabel("Im $\\lambda$ / $\\rho$")
    fig.suptitle("Eigenvalues ÷ ρ, with both landmarks to scale — N = 625\n"
                 "solid: ρ (linear instability, g = g*_eig).   dashed red: chaos onset "
                 "(g = g*_MLE).   dotted: ½ρ, where the circular law puts 25%",
                 fontsize=10)
    fig.text(0.5, 0.045, "axes differ per panel so each annulus is visible — compare the "
                         "ANNULUS WIDTH, not the panel size.", ha="center", fontsize=7.5,
             color=INK2)
    fig.text(0.5, 0.013, "Nothing is plotted on the dashed circle: it marks where the "
                         "leading eigenvalue would sit once the gain reaches chaos onset. "
                         "A high '% inside ½ρ' means ρ is set by a few modes, so the ratio "
                         "describes those modes and not the network.",
             ha="center", fontsize=7.5, color=INK2)
    fig.tight_layout(rect=(0, 0.085, 1, 0.88))
    out = os.path.join(PLOTS, "spectra_normalized.png")
    fig.savefig(out, dpi=165); print("wrote", os.path.normpath(out))


def fig_realizations(rows):
    """Spectrum and the marginal distribution of Re(lambda), one column per family.

    The scatter says where the eigenvalues are; the histogram under it says how they are
    distributed along the real axis, which is where these families differ most and where a
    scatter is hardest to read -- overlapping points hide density.

    The reference curve is the circular law's own marginal. For eigenvalues uniform on the
    unit disc, the density of the real part is (2/pi)*sqrt(1 - x^2) -- a semicircle. Any
    departure from it is the family leaving the universality class, and it is visible here
    as a tall narrow spike (the bulk collapsed toward the origin) rather than as a number.
    """
    # The bottom row shares a LINEAR y axis: on a linear scale the panels are only
    # comparable if they share it, and the whole point of the row is to compare peak
    # heights against the same semicircle.
    fig, axes = plt.subplots(2, len(FAMILIES), figsize=(3.0 * len(FAMILIES), 6.4),
                             gridspec_kw=dict(height_ratios=[1.35, 1], hspace=0.30))
    for a in axes[1][1:]:
        a.sharey(axes[1][0])
    x = np.linspace(-1, 1, 400)
    semicircle = (2 / np.pi) * np.sqrt(np.clip(1 - x ** 2, 0, None))

    for k, (fam, p, label, col) in enumerate(FAMILIES):
        _, sel = median_row(rows, fam, p)
        re_all = []
        ax = axes[0][k]
        for r in sel:
            ev = ev_of(r["key"]) / r["rho"]
            ax.scatter(ev[:, 0], ev[:, 1], s=1.1, color=col, alpha=0.30, lw=0)
            re_all.append(ev[:, 0])
        re_all = np.concatenate(re_all)
        circle(ax, 1.0, color=INK, lw=0.9)
        circle(ax, 0.5, color=INK2, lw=0.7, ls=":")
        ax.set_xlim(-1.12, 1.12); ax.set_ylim(-1.12, 1.12); ax.set_aspect("equal")
        rhos = [r["rho"] for r in sel]
        ax.set_title("%s\n%d draws, ρ = %.3f–%.3f" % (label, len(sel), min(rhos), max(rhos)),
                     fontsize=8.5, color=col)
        ax.tick_params(labelsize=7, colors=INK2)
        ax.grid(True, color=GRID, lw=0.5, alpha=0.5); ax.set_axisbelow(True)

        # --- the marginal of Re(lambda), against the circular law's semicircle
        ax = axes[1][k]
        ax.hist(re_all, bins=np.linspace(-1.05, 1.05, 90), density=True,
                color=col, alpha=0.80, lw=0)
        ax.plot(x, semicircle, color=INK, lw=1.2, ls="--",
                label="circular law" if k == 0 else None)
        ax.axvline(0, color=INK2, lw=0.6, ls=":")
        ax.set_xlim(-1.08, 1.08)
        ax.set_xlabel("Re $\\lambda$ / $\\rho$")
        # one number that says the same thing the shape does
        ax.text(0.5, 0.97, "peak %.1f× the circular law"
                % (np.histogram(re_all, bins=np.linspace(-1.05, 1.05, 90),
                                density=True)[0].max() / semicircle.max()),
                transform=ax.transAxes, ha="center", va="top", fontsize=7, color=INK2)
        ax.tick_params(labelsize=7, colors=INK2)
        ax.grid(True, color=GRID, lw=0.5, alpha=0.5); ax.set_axisbelow(True)
        if k == 0:
            ax.legend(frameon=False, fontsize=7, loc="upper right", bbox_to_anchor=(1.0, 0.88))
        else:
            ax.tick_params(labelleft=False)

    axes[0][0].set_ylabel("Im $\\lambda$ / $\\rho$")
    axes[1][0].set_ylabel("density of Re $\\lambda$")
    fig.suptitle("Spectrum and the distribution of Re λ — N = 625, six realizations pooled\n"
                 "dashed: the circular law's own marginal, (2/π)√(1−x²). A tall narrow "
                 "spike is the bulk collapsed toward the origin.", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.925))
    out = os.path.join(PLOTS, "spectra_realizations.png")
    fig.savefig(out, dpi=165); print("wrote", os.path.normpath(out))


def main():
    os.makedirs(PLOTS, exist_ok=True)
    rows = load()
    fig_raw(rows)
    fig_normalized(rows)
    fig_realizations(rows)
    print("\n%-30s %8s %9s %10s %9s" % ("family", "rho", "ratio", "<rho/2", "|Im|/rho"))
    for fam, p, label, _ in FAMILIES:
        r, sel = median_row(rows, fam, p)
        print("%-30s %8.3f %9.3f %9.0f%% %9.3f"
              % (label.replace("$\\lambda$", "lambda"), r["rho"], r["ratio"],
                 100 * np.median([x["frac_half"] for x in sel]), r["im_frac"]))


if __name__ == "__main__":
    main()
