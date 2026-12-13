#!/usr/bin/env python3
"""The spectrum of W0 in the complex plane, for all eight weight families.

READ-ONLY on `results/landmarks/families_n3025/eigenvalues/`, which
`research/studies/weight_families/src/eigenvalues.jl` writes. Nothing is simulated here.

    python3 research/studies/weight_families/report/plot_spectra.py

Three figures:

  spectra_raw.png            eigenvalues as they are, one panel per family, own axes
  spectra_normalized.png     every spectrum divided by its own rho, shared axes
  spectra_realizations.png   all six realizations per family, in rho units

WHY THERE IS A NORMALIZED VERSION AND WHY IT IS THE ONE TO READ. The families have no
common absolute scale -- `g/sqrt(N)` is chosen so rho stays O(1), not because the value
means anything (src/weight_families.jl). Raw radii therefore span 1.0 to 35 and a shared
axis is unreadable, while separate axes silently rescale each panel and make every
spectrum look the same size. Dividing by rho fixes both: the unit circle becomes the
LINEAR INSTABILITY in every panel, because instability is exactly `g * rho = 1`.

That also puts the chaos onset in the same picture. At gain g the spectrum is g times
W0's, so its radius is `g * rho`; at `g = g*_eig = 1/rho` the radius is 1, and at
`g = g*_MLE` it is `g*_MLE / g*_eig` -- the landmark ratio. The second circle in each
panel is drawn at that radius, so the annulus between the two circles is how far past
linear instability the network has to be pushed before it is chaotic.

THE OUTER CIRCLE IS NOT A SPECTRUM. Nothing is plotted on it; it marks where this
network's leading eigenvalue would sit at the chaos onset. The eigenvalues shown are
always W0's, at unit gain.
"""
import os
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cmpseries import SERIES, COLOR, LABEL  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.normpath(os.path.join(HERE, "..", "results", "eigenvalues"))
OUT = os.path.normpath(os.path.join(HERE, "..", "..", "..",
                                    "metrics", "results", "spectra"))

INK, INK2, GRID = "#0b0b0b", "#52514e", "#dddbd6"
EIG_C, MLE_C = "#52514e", "#a32b2a"     # the two landmark colours used corpus-wide
plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
                     "text.color": INK, "figure.facecolor": "white",
                     "axes.edgecolor": INK2})

# key -> (family, param) as the npz tags spell them
TAG = {s[0]: (s[1], s[2] if s[2] is not None else None) for s in SERIES}
KEYS = [s[0] for s in SERIES]


def load():
    """-> (index DataFrame tagged with the series key, {tag: complex eigenvalues})."""
    idx = pd.read_csv(os.path.join(RES, "spectra_index.csv"))
    key = pd.Series(pd.NA, index=idx.index, dtype=object)
    for k, fam, a, _, _ in [(s[0], s[1], s[2], None, None) for s in SERIES]:
        m = idx["family"] == fam
        if a is not None:
            m &= np.isclose(pd.to_numeric(idx["alpha"], errors="coerce"), a)
        key[m] = k
    idx["key"] = key
    idx = idx[idx["key"].notna()].copy()
    idx["ratio"] = idx["g_star_mle"] / idx["g_star_eig"]
    ev = {}
    for t in idx["tag"]:
        z = np.load(os.path.join(RES, "spectra", t + ".npz"))
        ev[t] = z["re"] + 1j * z["im"]
    return idx, ev


def median_rho_row(idx, k):
    """The realization whose rho is the middle one, per series.

    Not the largest and not the first: at alpha = 1 the six rho run 4.3 to 35, so "the
    spectrum of alpha = 1" is a different picture depending on which draw you take. The
    median is the one a reader should carry away; spectra_realizations.png shows the rest.
    """
    s = idx[idx["key"] == k].sort_values("rho")
    return s.iloc[(len(s) - 1) // 2]


def circle(ax, r, color, ls, lw, label=None, z=4):
    t = np.linspace(0, 2 * np.pi, 721)
    ax.plot(r * np.cos(t), r * np.sin(t), color=color, ls=ls, lw=lw, zorder=z,
            label=label)


def scatter(ax, z, color, s=2.2, alpha=0.45):
    ax.scatter(z.real, z.imag, s=s, c=color, alpha=alpha, linewidths=0, zorder=3)


def note(ax, text):
    """The panel's numbers, INSIDE the axes at the top left.

    Not below the axes: text placed in axes coordinates outside the frame is invisible to
    `tight_layout`, so it rode onto the next row's titles. The corner is free by
    construction here -- the spectra are discs and these panels are square -- so the
    numbers sit in space nothing else wants.
    """
    ax.text(0.02, 0.985, text, transform=ax.transAxes, ha="left", va="top",
            fontsize=7.8, color=INK2, zorder=6)


def finish(ax):
    ax.set_aspect("equal")
    ax.axhline(0, color=GRID, lw=0.7, zorder=0)
    ax.axvline(0, color=GRID, lw=0.7, zorder=0)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def grid(nrow=2, ncol=4, size=3.1, extra_top=1.35, extra_bot=0.85):
    fig, axs = plt.subplots(nrow, ncol, figsize=(size * ncol,
                                                 size * nrow + extra_top + extra_bot))
    H = fig.get_figheight()
    return fig, axs.ravel(), (lambda i: 1 - i / H), (lambda i: i / H)


# --------------------------------------------------------------------------- raw
def fig_raw(idx, ev, out):
    fig, axs, top, bot = grid()
    shown = [median_rho_row(idx, k) for k in KEYS]
    for ax, k, r in zip(axs, KEYS, shown):
        z = ev[r["tag"]]
        scatter(ax, z, COLOR[k])
        circle(ax, r["rho"], EIG_C, "--", 1.2)
        finish(ax)
        lim = r["rho"] * 1.18
        ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim)
        ax.set_title(LABEL[k], fontsize=9.5, color=INK, pad=5)
        note(ax, "$\\rho$ = %.3f\nN = %d,  r%02d" % (r["rho"], r["N"], r["realization"]))
    for ax in axs[len(KEYS):]:
        ax.set_axis_off()
    axs[0].set_ylabel("Im")
    for ax in axs[4:]:
        ax.set_xlabel("Re")

    fig.text(0.5, top(0.30), "The spectrum of $W_0$ — every weight family",
             ha="center", va="top", fontsize=18, fontweight="bold", color=INK)
    fig.text(0.5, top(0.62),
             "eigenvalues of the unit-gain weight matrix, in the complex plane.  "
             "dashed circle: the spectral radius $\\rho$.",
             ha="center", va="top", fontsize=10.5, color=INK2)
    # The span is read off the panels actually drawn, not written into the sentence: a
    # hard-coded range silently goes stale the first time the corpus changes.
    lo, hi = min(r["rho"] for r in shown), max(r["rho"] for r in shown)
    fig.text(0.5, top(0.88),
             "EACH PANEL HAS ITS OWN AXES — these radii span %.2f to %.2f and the families "
             "have no common scale.  Compare shapes here, not sizes; "
             "spectra_normalized.png is the comparable view." % (lo, hi),
             ha="center", va="top", fontsize=9, color=MLE_C)
    fig.text(0.5, bot(0.13),
             "one realization per family, the one whose $\\rho$ is the median of its six.\n"
             "$g^*_{eig} = 1/\\rho$, so a larger radius means the network goes unstable at "
             "a smaller gain.",
             ha="center", fontsize=8.5, color=INK2, linespacing=1.5)
    fig.tight_layout(rect=(0, bot(0.42), 1, top(1.05)), h_pad=2.4, w_pad=1.4)
    fig.savefig(out, dpi=170)
    plt.close(fig)
    print("wrote", out)


# -------------------------------------------------------------------- normalized
def fig_normalized(idx, ev, out):
    fig, axs, top, bot = grid()
    rmax = max(median_rho_row(idx, k)["ratio"] for k in KEYS) * 1.12
    for ax, k in zip(axs, KEYS):
        r = median_rho_row(idx, k)
        z = ev[r["tag"]] / r["rho"]            # radius 1 == linear instability
        scatter(ax, z, COLOR[k])
        circle(ax, 1.0, EIG_C, "-", 1.3)
        # The outer circle is THIS network's ratio, not the family's -- it has to be, or it
        # would not be where this spectrum's leading eigenvalue actually goes. The family
        # median is printed beside it because the two can differ a lot: the log-normal +
        # spatial draw shown here is 2.00 against a median of 1.68.
        circle(ax, r["ratio"], MLE_C, "--", 1.4)
        finish(ax)
        ax.set_xlim(-rmax, rmax); ax.set_ylim(-rmax, rmax)
        ax.set_title(LABEL[k], fontsize=9.5, color=INK, pad=5)
        med = idx[idx["key"] == k]["ratio"].median()
        note(ax, "$g^*_{MLE}/g^*_{eig}$ = %.2f   (med %.2f)\n$\\rho$ = %.2f"
             % (r["ratio"], med, r["rho"]))
    for ax in axs[len(KEYS):]:
        ax.set_axis_off()
    axs[0].set_ylabel(r"Im  $(\lambda/\rho)$")
    for ax in axs[4:]:
        ax.set_xlabel(r"Re  $(\lambda/\rho)$")

    h = [plt.Line2D([], [], color=EIG_C, ls="-", lw=1.3,
                    label=r"$|\lambda| = 1$ : linear instability  ($g = g^*_{eig}$)"),
         plt.Line2D([], [], color=MLE_C, ls="--", lw=1.4,
                    label=r"$|\lambda| = g^*_{MLE}/g^*_{eig}$ : chaos onset")]
    fig.legend(handles=h, loc="upper center", bbox_to_anchor=(0.5, top(0.95)), ncol=2,
               frameon=False, fontsize=10, columnspacing=2.6)

    fig.text(0.5, top(0.30), "The same spectra in units of their own radius",
             ha="center", va="top", fontsize=18, fontweight="bold", color=INK)
    fig.text(0.5, top(0.62),
             "$\\lambda/\\rho$, so every panel shares an axis and the unit circle means "
             "the same thing in all eight",
             ha="center", va="top", fontsize=10.5, color=INK2)
    fig.text(0.5, bot(0.13),
             "the annulus between the circles is how far past linear instability the gain "
             "must go before the dynamics are chaotic.\nnothing is plotted on the outer "
             "circle: it marks where this network's leading eigenvalue would sit at "
             "$g^*_{MLE}$.  'med' is the family's median ratio over its six draws.",
             ha="center", fontsize=8.5, color=INK2, linespacing=1.5)
    fig.tight_layout(rect=(0, bot(0.42), 1, top(1.25)), h_pad=2.4, w_pad=1.4)
    fig.savefig(out, dpi=170)
    plt.close(fig)
    print("wrote", out)


# ------------------------------------------------------------------ realizations
def fig_realizations(idx, ev, out):
    """All six draws per family, to show how much the spectrum is a property of the draw."""
    fig, axs, top, bot = grid()
    for ax, k in zip(axs, KEYS):
        sub = idx[idx["key"] == k].sort_values("rho")
        rhos = sub["rho"].to_numpy()
        for _, r in sub.iterrows():
            scatter(ax, ev[r["tag"]] / r["rho"], COLOR[k], s=1.3, alpha=0.22)
        circle(ax, 1.0, EIG_C, "-", 1.1)
        finish(ax)
        ax.set_xlim(-1.25, 1.25); ax.set_ylim(-1.25, 1.25)
        ax.set_title(LABEL[k], fontsize=9.5, color=INK, pad=5)
        note(ax, "$\\rho$ = %.2f – %.2f\nspread ×%.1f"
             % (rhos.min(), rhos.max(), rhos.max() / rhos.min()))
    for ax in axs[len(KEYS):]:
        ax.set_axis_off()
    axs[0].set_ylabel(r"Im  $(\lambda/\rho)$")
    for ax in axs[4:]:
        ax.set_xlabel(r"Re  $(\lambda/\rho)$")

    fig.text(0.5, top(0.30), "All six realizations, each in units of its own radius",
             ha="center", va="top", fontsize=18, fontweight="bold", color=INK)
    fig.text(0.5, top(0.62),
             "the SHAPE is a property of the weight law; the SIZE is a property of the draw",
             ha="center", va="top", fontsize=10.5, color=INK2)
    fig.text(0.5, bot(0.13),
             "the range in each panel is the spread of the raw $\\rho$ across six draws.\n"
             "each spectrum is divided by its OWN $\\rho$, so all six are pinned to the "
             "unit circle and only the bulk shape can differ.",
             ha="center", fontsize=8.5, color=INK2, linespacing=1.5)
    fig.tight_layout(rect=(0, bot(0.42), 1, top(1.05)), h_pad=2.4, w_pad=1.4)
    fig.savefig(out, dpi=170)
    plt.close(fig)
    print("wrote", out)


def main():
    os.makedirs(OUT, exist_ok=True)
    idx, ev = load()
    idx.to_csv(os.path.join(OUT, "spectra_summary.csv"), index=False)
    fig_raw(idx, ev, os.path.join(OUT, "spectra_raw.png"))
    fig_normalized(idx, ev, os.path.join(OUT, "spectra_normalized.png"))
    fig_realizations(idx, ev, os.path.join(OUT, "spectra_realizations.png"))


if __name__ == "__main__":
    main()
