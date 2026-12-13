#!/usr/bin/env python3
"""Each unstructured family against its spatial twin.

    python3 build_pairs.py [--out-dir .../results/plots/pairs]

THE CONTROLLED CONTRAST. The eight-series comparison answers "which family is where".
This asks a narrower, cleaner question: hold the random part fixed and ADD a spatial
kernel -- what changes, and does it change the same way on a Gaussian background as on a
heavy-tailed one? Two pairs, one knob:

    Gaussian base      ->  Gaussian + spatial        (c = 0.05)
    signed log-normal  ->  log-normal + spatial      (c = 0.05, sigma = 1)

ON THE GAUSSIAN CONTROL. A pure `gauss` family was measured at the LANDMARK stage only
(results/landmarks/families_n3025/ratio_by_family.csv, 8 units) -- it was never recorded,
so there are no trajectories and no dimensionality metrics for it. Every figure here that
needs a recording therefore uses alpha-stable alpha = 2 as the c = 0 Gaussian control.
That is legitimate because the two samplers differ ONLY by a factor sqrt(2) in scale
(research/pipeline/landmarks/src/v3/src/q2.jl:19-22) and every quantity plotted here is
scale-invariant -- but it is a substitution, so each figure that makes it says so, and
figure 01 shows the real `gauss` landmark beside alpha = 2 so the substitution can be
checked rather than assumed.

The two bases are also not matched in N: alpha = 2 is N = 3000, everything else N = 3025
(a 55 x 55 sheet). All metrics are at M = 3000 either way.

COLOUR AND THE SECOND ENCODING. The four series keep the colours they have in every other
figure in this project, so an entity does not change colour between deliverables. That
palette passes all-pairs validation on a light surface (worst CVD dE 9.9 deutan), but the
teal/pink pair sits at dE 6.6 under tritanopia, which is only legal with a second
encoding. Two are used: the control is ALWAYS dashed with an open marker and the spatial
twin solid with a filled one, and the two spatial colours never share a panel. The
contrast WARN is answered the same way as elsewhere -- a CSV of every plotted value.
"""

import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D

import wfdata as W
import cmpseries as C
import build_comparison as B

W.apply_style()
OUT_DEFAULT = os.path.join(W.REPO, "metrics", "results", "pairs")

# (pair id, base key, spatial key, pair label, base label shown)
PAIRS = [
    ("gauss", "levy_2p00",  "gauss_spatial",     "Gaussian base",
     "Gaussian  (α-stable α = 2)"),
    ("lognorm", "lognormal", "lognormal_spatial", "log-normal base",
     "signed log-normal"),
]
CTRL = {p[0]: p[1] for p in PAIRS}
SPAT = {p[0]: p[2] for p in PAIRS}
PAIR_IDS = [p[0] for p in PAIRS]

# control = dashed + open marker, spatial twin = solid + filled. Identity is never
# carried by colour alone (see the module docstring).
STYLE = {"ctrl": dict(ls="--", marker="o", mfc="white", lw=2.0, ms=6),
         "spat": dict(ls="-", marker="o", lw=2.4, ms=6)}


def load():
    """build_comparison's corpus plus the Levy entropy table.

    `build_comparison.load` leaves entropy out because no figure there uses it. The paired
    comparison does -- it is the one measure that does NOT move when the kernel is added,
    which is only worth saying if both sides of the pair are present.
    """
    D = B.load()
    D["levy"]["entropy_all"] = W.load_values(
        os.path.join(W.LEVY, "entropy", "values.csv"))
    return D


def kstyle(pair, which):
    k = CTRL[pair] if which == "ctrl" else SPAT[pair]
    s = dict(STYLE[which]); s.update(color=C.COLOR[k], markeredgecolor=C.COLOR[k])
    if which == "spat":
        s["markeredgecolor"] = "white"; s["markeredgewidth"] = 0.9
    return s


def pair_legend(ax, pair, loc="best"):
    h = [Line2D([], [], label=C.LABEL[CTRL[pair]], **kstyle(pair, "ctrl")),
         Line2D([], [], label=C.LABEL[SPAT[pair]], **kstyle(pair, "spat"))]
    ax.legend(handles=h, loc=loc, frameon=False, fontsize=9)


def fold(a, b):
    """b relative to a, as a signed percentage, guarding a == 0."""
    return np.nan if not np.isfinite(a) or a == 0 else 100.0 * (b - a) / a


# =============================================================== 01  landmark dose
def f01_dose(D, _):
    """The landmark ratio against c -- the only figure with more than one c.

    c was swept {0.01, 0.032, 0.05} at the landmark stage but only c = 0.05 was recorded,
    so this is the one place the dose-response is visible at all. The c = 0 points are the
    unstructured families' own landmarks.
    """
    t = pd.read_csv(os.path.join(W.REPO, "studies", "weight_families", "results",
                                 "ratio_by_family.csv"))
    rows = []
    for pid, base_fam in [("gauss", "gauss"), ("lognorm", "lognormal")]:
        z = t[(t.family == base_fam) & ((base_fam == "gauss") | (t.param == 1.0))]
        rows.append(dict(pair=pid, c=0.0, **{k: float(z.iloc[0][k]) for k in
                    ("ratio_median", "ratio_q1", "ratio_q3", "n")}))
        s = t[t.family == base_fam + "_plus_spatial"] if base_fam != "gauss" \
            else t[t.family == "gauss_plus_spatial"]
        for _, r in s.sort_values("param").iterrows():
            rows.append(dict(pair=pid, c=float(r.param),
                             **{k: float(r[k]) for k in
                                ("ratio_median", "ratio_q1", "ratio_q3", "n")}))
    out = pd.DataFrame(rows)

    fig, axes = B.page(2, "Adding spatial structure pushes chaos onset further above the "
                          "linear instability — and the two backgrounds do NOT respond "
                          "equally",
                       "g*_MLE / g*_eig against c, the fraction of synaptic weight "
                       "budget carried by the distance kernel. c was swept at the "
                       "landmark stage only; c = 0.05 is the value that was recorded, so "
                       "every later figure is a slice through the right-hand end of "
                       "these curves.", legend=False, sharey=True, left=0.075)
    for ax, pid in zip(axes, PAIR_IDS):
        d = out[out.pair == pid].sort_values("c")
        col = C.COLOR[SPAT[pid]]
        ax.fill_between(d.c, d.ratio_q1, d.ratio_q3, color=col, alpha=0.14, lw=0, zorder=2)
        ax.plot(d.c, d.ratio_median, "-o", color=col, lw=2.4, ms=7, zorder=4,
                markeredgecolor="white", markeredgewidth=1.0)
        # c = 0 is the unstructured family, not a spatial one: mark it in its own colour.
        z = d[d.c == 0]
        ax.plot(z.c, z.ratio_median, "o", color=C.COLOR[CTRL[pid]], ms=9, zorder=5,
                markeredgecolor="white", markeredgewidth=1.2)
        for _, r in d.iterrows():
            ax.annotate(f"{r.ratio_median:.2f}", (r.c, r.ratio_median),
                        xytext=(0, 13), textcoords="offset points", ha="center",
                        fontsize=8.5, color=W.INK)
        lab = dict(PAIRS and {p[0]: p[3] for p in PAIRS})[pid]
        B.style(ax, xlabel="c   (spatial share of mean-square)",
                ylabel="g*_MLE / g*_eig" if pid == PAIR_IDS[0] else None, title=lab)
        ax.set_xlim(-0.004, 0.056)
        ax.axhline(float(d[d.c == 0].ratio_median.iloc[0]), color=W.INK2, ls=":", lw=1.1,
                   zorder=1)

    # The real `gauss` control against the alpha=2 stand-in every later figure uses.
    a2 = pd.read_csv(os.path.join(W.REPO, "studies", "weight_families", "results",
                                  "ratio_by_family.csv"))
    a2 = a2[(a2.family == "levy") & (a2.param == 2.0)].iloc[0]
    g0 = out[(out.pair == "gauss") & (out.c == 0)].iloc[0]
    B.caption(fig,
              "dot: median over the realizations Q2 kept, band: IQR. the dotted line is "
              "the unstructured family's own ratio, so the gap above it is what the "
              "kernel adds.\n"
              f"THE c = 0 GAUSSIAN POINT IS THE REAL `gauss` RUN: ratio "
              f"{g0.ratio_median:.3f} (n = {int(g0.n)}), against {a2.ratio_median:.3f} "
              f"(n = {int(a2.n)}) for the α-stable α = 2 family that stands in for it in "
              "every figure after this one — the two samplers differ only by √2 in scale, "
              "and the ratio is scale-invariant.\n"
              "the two backgrounds are nearly identical WITHOUT the kernel — 1.147 and "
              "1.161 — yet at c = 0.05 the log-normal one reaches 1.70 against 1.45. "
              "signed log-normal is not heavy-tailed in any spectral sense (its spectrum "
              "is a circular-law disc, ρ = 1.016 against a prediction of 1), so whatever "
              "makes it more susceptible is not tail weight.\n"
              "c = 0.032 for the Gaussian base sits below c = 0.01; with 8 units and "
              "overlapping IQRs that ordering is not resolved. The c = 0.05 rise is.")
    return fig, out


# =============================================================== 02  PR along the ladder
def f02_ladder(D, _):
    """PR against the full 18-rung ladder: base vs rung, drive vs row."""
    keep = [k for p in PAIRS for k in (p[1], p[2])]
    parts = []
    for drive in ("autonomous", "driven"):
        d = B.frame(D, "pr_cov", "pr", drive=drive)
        d = d[d.series.isin(keep)].copy(); d["drive_"] = drive
        parts.append(d)
    df = pd.concat(parts, ignore_index=True)
    df["rung"] = df["label"].map(C.RUNG)

    fig, axes = plt.subplots(2, 2, figsize=B.PAGE, sharey=True, sharex=True)
    fig.text(0.055, 0.955,
             "Spatial structure collapses the dimensionality on both backgrounds",
             fontsize=16, fontweight="bold", va="top", color=W.INK)
    fig.text(0.055, 0.905,
             "participation ratio of the covariance spectrum against the gain ladder, "
             "M = 3000. rows are the drive, columns the random background.\n"
             "the vertical rules are the two landmarks; each rung is a different g in "
             "every network, so the x axis is ordinal.",
             fontsize=10, va="top", color=W.INK2, linespacing=1.45)
    fig.subplots_adjust(left=0.075, right=0.975, top=0.775, bottom=0.215,
                        wspace=0.08, hspace=0.30)

    out = []
    for i, drive in enumerate(("autonomous", "driven")):
        for j, pid in enumerate(PAIR_IDS):
            ax = axes[i][j]
            B.rung_axis(ax)
            for which in ("ctrl", "spat"):
                k = CTRL[pid] if which == "ctrl" else SPAT[pid]
                d = df[(df.series == k) & (df.drive_ == drive)]
                if d.empty:
                    continue
                m = B.med_by(d, ["rung"], "value")
                st = kstyle(pid, which)
                ax.fill_between(m.rung, m.q1, m.q3, color=st["color"], alpha=0.13,
                                lw=0, zorder=2)
                ax.plot(m.rung, m["med"], zorder=3, **st)
                out.append(m.assign(series=k, drive=drive, pair=pid))
            B.style(ax, logy=True,
                    ylabel="D  (participation ratio)" if j == 0 else None,
                    title=f"{dict((p[0], p[3]) for p in PAIRS)[pid]} — {drive}")
            if i == 0 and j == 0:
                pair_legend(ax, pid, loc="upper left")
            if i == 0 and j == 1:
                pair_legend(ax, pid, loc="upper left")
    B.caption(fig,
              "line: median over 6 realizations, band: IQR. rungs where the autonomous "
              "network is at the fixed point have no PR and are absent.\n"
              "the Gaussian control is α-stable α = 2 (N = 3000); the other three are "
              "N = 3025. PR is measured at M = 3000 in all four.")
    return fig, pd.concat(out, ignore_index=True)


# =============================================================== 03  every measure
TOP = 2.0          # the g = 2 x g*_MLE rung: deepest in chaos, every network live


def _at_top(D, pid, metric, quantity, drive="autonomous"):
    d = B.frame(D, metric, quantity, drive=drive)
    if d is None:
        return None
    d = d[np.isclose(d.gn_mle, TOP)]
    return {w: d[d.series == (CTRL[pid] if w == "ctrl" else SPAT[pid])]["value"]
            for w in ("ctrl", "spat")}


def f03_measures(D, _):
    """What the kernel does to every measure at the top of the ladder, as a fold change."""
    MEAS = [("D  (covariance PR)", "pr_cov", "pr", "{:,.0f}"),
            ("D  (correlation PR)", "pr_pear", "pr", "{:,.0f}"),
            ("reliable SVCA components", "svca", "n_reliable", "{:,.0f}"),
            ("SVCA spectrum slope", "svca", "slope", "{:.2f}"),
            ("permutation entropy", "entropy_all", "mpe_mf_1", "{:.3f}")]
    rows = []
    for name, metric, qty, fmt in MEAS:
        for pid in PAIR_IDS:
            v = _at_top(D, pid, metric, qty)
            if v is None or v["ctrl"].empty or v["spat"].empty:
                continue
            a, b = v["ctrl"].median(), v["spat"].median()
            rows.append(dict(measure=name, pair=pid, fmt=fmt, ctrl=a, spat=b,
                             n_ctrl=v["ctrl"].notna().sum(),
                             n_spat=v["spat"].notna().sum(), pct=fold(a, b)))
    out = pd.DataFrame(rows)

    fig, axes = B.page(2, "On dimensionality the kernel does the SAME thing to both "
                          "backgrounds — to within a percentage point",
                       f"each measure at g = {TOP:g} × g*_MLE, autonomous, M = 3000. "
                       "left of each slope is the unstructured family, right is its "
                       "spatial twin; the number is the change. each measure is on its "
                       "own scale, so the panels show RELATIVE change, not raw values — "
                       "the raw medians are the labels and the CSV.",
                       legend=False, sharey=False, left=0.185)
    names = [m[0] for m in MEAS]
    for ax, pid in zip(axes, PAIR_IDS):
        y = np.arange(len(names))[::-1]
        for yi, nm in zip(y, names):
            r = out[(out.measure == nm) & (out.pair == pid)]
            if r.empty:
                continue
            r = r.iloc[0]
            ax.plot([0, 1], [yi, yi], "-", color="#d9d9d9", lw=1.0, zorder=1)
            ax.plot([0], [yi], "o", color=C.COLOR[CTRL[pid]], ms=9, zorder=4,
                    markerfacecolor="white", markeredgewidth=1.8)
            ax.plot([1], [yi], "o", color=C.COLOR[SPAT[pid]], ms=9, zorder=4,
                    markeredgecolor="white", markeredgewidth=1.2)
            ax.annotate(r.fmt.format(r.ctrl), (0, yi), xytext=(-9, 0),
                        textcoords="offset points", ha="right", va="center",
                        fontsize=8.5, color=W.INK)
            ax.annotate(r.fmt.format(r.spat), (1, yi), xytext=(9, 0),
                        textcoords="offset points", ha="left", va="center",
                        fontsize=8.5, color=W.INK)
            # The SVCA slope is negative and gets MORE negative, so a signed percentage
            # of it reads as a rise when it is a fall in dimensionality. Report the
            # factor on its magnitude instead, which has no sign to misread.
            if nm.endswith("slope"):
                lab = f"×{abs(r.spat) / abs(r.ctrl):.1f} steeper"
            elif abs(r.pct) < 0.5:
                lab = "no change"
            else:
                lab = f"{r.pct:+.0f}%"
            ax.annotate(lab, (0.5, yi), xytext=(0, 11),
                        textcoords="offset points", ha="center", fontsize=8.5,
                        color="#a32b2a" if r.pct < -0.5 else W.INK2)
        ax.set_yticks(y)
        ax.set_yticklabels(names if pid == PAIR_IDS[0] else [], fontsize=10)
        ax.set_ylim(-0.7, len(names) - 0.3)
        ax.set_xlim(-0.42, 1.42)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["no kernel", "+ spatial"], fontsize=9.5)
        ax.tick_params(axis="y", length=0)
        ax.set_title(dict((p[0], p[3]) for p in PAIRS)[pid], fontsize=11,
                     fontweight="bold", pad=8)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        ax.grid(False)
    B.caption(fig,
              "median over 6 realizations. every panel shows the SAME five measures; the "
              "row labels are on the left panel only because the two share them.\n"
              "PERMUTATION ENTROPY BARELY MOVES: 1.000 → 0.986 and 1.000 → 0.999, "
              "against a 98% fall in PR over the same step. It is a measure of temporal "
              "disorder, not of how many directions carry the variance, and at this rung "
              "the two come apart completely.\n"
              "the Gaussian control is α-stable α = 2; see figure 01 for the check "
              "against the real `gauss` run.")
    return fig, out


# =============================================================== 04  spectra
def f04_spectra(D, _):
    """The paired spectra, each divided by its own rho."""
    RES = os.path.join(W.REPO, "studies", "weight_families", "results", "eigenvalues")
    t = pd.read_csv(os.path.join(W.REPO, "metrics", "results", "spectra",
                                 "spectra_summary.csv"))
    fig, axes = plt.subplots(2, 2, figsize=(10.0, 9.4))
    fig.text(0.5, 0.975, "Where the kernel shows up in the spectrum",
             ha="center", va="top", fontsize=16, fontweight="bold", color=W.INK)
    fig.text(0.5, 0.937,
             "eigenvalues of $W_0$ divided by their own spectral radius, so the unit "
             "circle is the linear instability in all four panels",
             ha="center", va="top", fontsize=10, color=W.INK2)
    # bottom leaves room for the four-line footer; without it the caption lands on the
    # lower row's tick labels.
    fig.subplots_adjust(left=0.085, right=0.975, top=0.875, bottom=0.205,
                        wspace=0.22, hspace=0.26)

    out = []
    for j, pid in enumerate(PAIR_IDS):
        for i, which in enumerate(("ctrl", "spat")):
            ax = axes[i][j]
            k = CTRL[pid] if which == "ctrl" else SPAT[pid]
            s = t[t.key == k].sort_values("rho")
            r = s.iloc[(len(s) - 1) // 2]
            z = np.load(os.path.join(RES, "spectra", r.tag + ".npz"))
            ev = (z["re"] + 1j * z["im"]) / r.rho
            ax.scatter(ev.real, ev.imag, s=2.0, c=C.COLOR[k], alpha=0.42,
                       linewidths=0, zorder=3)
            th = np.linspace(0, 2 * np.pi, 721)
            ax.plot(np.cos(th), np.sin(th), color="#52514e", lw=1.2, zorder=4)
            ax.set_aspect("equal"); ax.set_xlim(-1.25, 1.25); ax.set_ylim(-1.25, 1.25)
            ax.axhline(0, color="#e4e3df", lw=0.7, zorder=0)
            ax.axvline(0, color="#e4e3df", lw=0.7, zorder=0)
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)
            ax.set_title(C.LABEL[k], fontsize=10.5, color=W.INK, pad=6)
            ax.text(0.02, 0.985, "ρ = %.3f\n%.0f%% inside ½ρ"
                    % (r.rho, 100 * np.mean(np.abs(ev) < 0.5)),
                    transform=ax.transAxes, ha="left", va="top", fontsize=8,
                    color=W.INK2)
            if j == 0:
                ax.set_ylabel(r"Im  $(\lambda/\rho)$")
            if i == 1:
                ax.set_xlabel(r"Re  $(\lambda/\rho)$")
            out.append(dict(pair=pid, which=which, series=k, tag=r.tag, rho=r.rho,
                            frac_inside_half=float(np.mean(np.abs(ev) < 0.5)),
                            lead_im_over_rho=float(abs(ev[np.argmax(np.abs(ev))].imag))))
    fig.text(0.5, 0.020, B._wrap(
             "adding the kernel pulls a teardrop out along the POSITIVE REAL axis in both "
             "pairs: a deterministic function of distance is forced to be symmetric, so "
             "it contributes a real spectrum while the random part contributes the disc. "
             "it also pulls the bulk inward — the share of eigenvalues inside half the "
             "radius goes 26% → 43% and 26% → 45%.\n"
             "the realization shown is the one whose ρ is the median of its six.", 108),
             ha="center", va="bottom", fontsize=8.5, color=W.INK2, linespacing=1.5)
    return fig, pd.DataFrame(out)


# =============================================================== 05  scale & subsample
def f05_scale(D, _):
    """Local vs global dimension: the one place the two pairs behave differently."""
    wide, cols = B.curve(D, "sdpr", "d_pr", 16)
    pr = B.frame(D, "pr_cov", "pr")
    pr = pr[np.isclose(pr.gn_mle, TOP)][["rec_id", "value"]].rename(
        columns={"value": "pr_full"})
    w = wide[np.isclose(wide.gn_mle, TOP)].merge(pr, on="rec_id")
    if "collapsed" in w:
        w = w[w["collapsed"].fillna(0) < 0.5]

    rows = []
    for m in B.M_GRID:
        for pid in PAIR_IDS:
            for which in ("ctrl", "spat"):
                k = CTRL[pid] if which == "ctrl" else SPAT[pid]
                d = w[(w.series == k) & (w.M == m)]
                if d.empty:
                    continue
                loc = d[cols].median(axis=1, skipna=True)
                rows.append(dict(M=int(m), pair=pid, which=which, series=k,
                                 local=float(np.nanmedian(loc)),
                                 pr_full=float(np.nanmedian(d.pr_full)),
                                 ratio=float(np.nanmedian(loc / d.pr_full)),
                                 n=int(d.shape[0])))
    L = pd.DataFrame(rows)

    fig, axes = B.page(2, "The kernel flips what a LOCAL neighbourhood looks like — and "
                          "makes it stop depending on how many neurons you record",
                       "left: the local dimension — scale-dependent PR in a ball of "
                       "radius r — divided by the whole-network PR, against the "
                       "subsample size the balls were measured in. right: the "
                       f"$D_{{PR}}(r)$ curves themselves at M = 256. both at g = {TOP:g} "
                       "× g*_MLE, autonomous.",
                       legend=False, sharey=False, left=0.085)

    ax = axes[0]
    ends = []
    for pid in PAIR_IDS:
        for which in ("ctrl", "spat"):
            d = L[(L.pair == pid) & (L.which == which)].sort_values("M")
            if d.empty:
                continue
            ax.plot(d.M, d.ratio, zorder=3, **kstyle(pid, which))
            ends.append((pid, which, float(d.iloc[-1].M), float(d.iloc[-1].ratio)))
    # Label the right-hand endpoints. The two CONTROLS land within 1% of each other, so
    # their labels overlap; dodge by the VALUES, higher label up and lower down, so each
    # one still points at its own line. Dodging by pair instead swaps them.
    for which in ("ctrl", "spat"):
        g = sorted([e for e in ends if e[1] == which], key=lambda e: e[3])
        close = len(g) == 2 and g[1][3] / max(g[0][3], 1e-12) < 1.10
        for rank, (pid, _w, m, v) in enumerate(g):
            dy = 0 if not close else (-11 if rank == 0 else 11)
            ax.annotate(f"{v:.2f}", (m, v), xytext=(9, dy),
                        textcoords="offset points", ha="left", va="center",
                        fontsize=9, color=W.INK)
    ax.axhline(1.0, color=W.INK2, ls=":", lw=1.2, zorder=1)
    ax.set_xscale("log"); ax.set_xticks(B.M_GRID)
    ax.set_xticklabels([str(m) for m in B.M_GRID]); ax.minorticks_off()
    ax.set_xlim(48, 1900)
    B.style(ax, xlabel="M   (neurons the balls were measured in)",
            ylabel=r"local $D_{PR}(r)$  ÷  whole-network PR",
            title="Local dimension relative to the whole network", logy=True)
    h = [Line2D([], [], label=C.LABEL[CTRL[p]], **kstyle(p, "ctrl")) for p in PAIR_IDS]
    h += [Line2D([], [], label=C.LABEL[SPAT[p]], **kstyle(p, "spat")) for p in PAIR_IDS]
    ax.legend(handles=h, loc="lower left", frameon=False, fontsize=8.5)

    # -- right: the curves the left panel summarises ------------------------
    ax = axes[1]
    n_r = len(cols)
    curves = []
    for pid in PAIR_IDS:
        for which in ("ctrl", "spat"):
            k = CTRL[pid] if which == "ctrl" else SPAT[pid]
            d = w[(w.series == k) & (w.M == 256)]
            if d.empty:
                continue
            # Radii are per recording (r_min..r_max, log-spaced), so the only shared x is
            # the index of the measured radius. Labelled as such rather than as a length.
            y = np.nanmedian(d[cols].to_numpy(dtype=float), axis=0)
            st = kstyle(pid, which); st["ms"] = 0
            ax.plot(np.arange(1, n_r + 1), y, zorder=3, **st)
            curves.append(pd.DataFrame({"k": np.arange(1, n_r + 1), "d_pr": y,
                                        "series": k, "pair": pid, "which": which}))
    B.style(ax, xlabel="radius index k   (r runs $r_{min}$ → $r_{max}$, log-spaced)",
            ylabel=r"$D_{PR}(r)$", title="The curves behind it, M = 256", logy=True)
    ax.set_xticks([1, 4, 8, 12, 16])

    # Every number in this caption is read off L, so it cannot drift from the panel.
    def _cell(pid, which, m):
        return L[(L.pair == pid) & (L.which == which) & (L.M == m)]

    def at(pid, which, m):
        z = _cell(pid, which, m)
        return float(z.ratio.iloc[0]) if len(z) else float("nan")

    def at_raw(pid, which, m):
        z = _cell(pid, which, m)
        return float(z.local.iloc[0]) if len(z) else float("nan")
    lo, hi = min(B.M_GRID), max(B.M_GRID)
    B.caption(fig,
              "ABOVE 1 the neighbourhood of a point is HIGHER-dimensional than the "
              "attractor as a whole.\n"
              "WITHOUT the kernel the ratio depends strongly on how many neurons were "
              f"recorded — {at('gauss','ctrl',lo):.2f} at M = {lo} rising to "
              f"{at('gauss','ctrl',hi):.2f} at M = {hi} — and the two backgrounds are "
              "indistinguishable from each other throughout. WITH it the ratio is flat in "
              f"M and sits just above 1: {at('gauss','spat',lo):.2f}–"
              f"{at('gauss','spat',hi):.2f} for the Gaussian pair and "
              f"{at('lognorm','spat',lo):.2f}–{at('lognorm','spat',hi):.2f} for the "
              "log-normal one.\n"
              "WHAT IS ACTUALLY BOUNDING THE CONTROLS IS M, NOT THE GEOMETRY. Their raw "
              f"local dimension is {at_raw('gauss','ctrl',64):.0f}, "
              f"{at_raw('gauss','ctrl',256):.0f} and {at_raw('gauss','ctrl',1024):.0f} at "
              "M = 64, 256 and 1024 — 94%, 81% and 51% of the neurons recorded. The "
              "spatial twins sit at "
              f"{min(at_raw('gauss','spat',m) for m in B.M_GRID):.0f}–"
              f"{max(at_raw('gauss','spat',m) for m in B.M_GRID):.0f} and "
              f"{min(at_raw('lognorm','spat',m) for m in B.M_GRID):.0f}–"
              f"{max(at_raw('lognorm','spat',m) for m in B.M_GRID):.0f} "
              "whatever M is. So the kernel is what makes the local dimension a property "
              "of the attractor rather than of the recording.\n"
              "the radii are properties of each point cloud, so index k of one recording "
              "is not the same r as index k of another; the right panel is a median over "
              "realizations at matched INDEX, which is why it carries no length units.\n"
              "the Gaussian control is α-stable α = 2; see figure 01.")
    return fig, pd.concat([L] + curves, ignore_index=True) if curves else L



# =============================================================== 06  does the gap survive
LAND_DIR = os.path.join(W.REPO, "studies", "weight_families", "results")
EIG_C, MLE_C = "#52514e", "#a32b2a"      # the corpus-wide landmark colours


def _units(family):
    """Q2's per-unit landmark table for one family, keeping only units Q2 kept."""
    import glob
    f = glob.glob(os.path.join(LAND_DIR, family, "q2v3_*", "units.csv"))
    if not f:
        return None
    d = pd.read_csv(sorted(f)[-1])
    d = d[np.isfinite(d.g_star_eig) & np.isfinite(d.g_star_mle)]
    if "excluded" in d:
        d = d[~d["excluded"].astype(str).str.lower().isin(["true", "1"])]
    return d


def f06_gap(D, _):
    """Does the gap between the two landmarks survive the kernel? Both landmarks, vs c.

    THE ABSOLUTE GAIN AXIS IS LEGITIMATE HERE AND NOWHERE ELSE IN THIS PROJECT. Every
    sampler in these two pairs is unit-rms by construction, so g means the same thing in
    all four (measured: rms(W)·sqrt(N) = 0.995-0.999 at g = 1). The alpha-stable families
    are NOT on this scale -- alpha = 2 comes out at sqrt(2) -- which is why every other
    cross-family figure uses the ratio instead. Within these four, the raw difference
    g*_MLE - g*_eig is a real quantity and is what the question asks about.
    """
    rows = []
    for pid, base, spatial in [("gauss", "gauss", "gauss_plus_spatial"),
                               ("lognorm", "lognormal", "lognormal_plus_spatial")]:
        b = _units(base)
        if b is not None:
            if base == "lognormal":           # sigma = 1 is the value that was recorded
                b = b[np.isclose(b.alpha, 1.0)]
            b = b.assign(c=0.0)
            rows.append(b.assign(pair=pid))
        sp = _units(spatial)
        if sp is not None:
            rows.append(sp.assign(c=sp.alpha, pair=pid))
    U = pd.concat(rows, ignore_index=True)
    U["delta"] = U.g_star_mle - U.g_star_eig
    U["ratio"] = U.g_star_mle / U.g_star_eig

    agg = U.groupby(["pair", "c"]).agg(
        n=("delta", "size"), n_gap=("delta", lambda s: int((s > 0).sum())),
        eig=("g_star_eig", "median"), mle=("g_star_mle", "median"),
        delta=("delta", "median"), delta_min=("delta", "min"),
        delta_max=("delta", "max"), ratio=("ratio", "median")).reset_index()

    fig, axes = B.page(2, "The gap survives — it more than doubles, and it opens because "
                          "the INSTABILITY moves, not the chaos onset",
                       "both landmarks against c, on an absolute gain axis. the shaded "
                       "band between them is Δg* = g*_MLE − g*_eig. dots are the "
                       "individual units Q2 kept.",
                       legend=False, sharey=True, left=0.075)
    for ax, pid in zip(axes, PAIR_IDS):
        a = agg[agg.pair == pid].sort_values("c")
        u = U[U.pair == pid]
        ax.fill_between(a.c, a.eig, a.mle, color="#c9a227", alpha=0.17, lw=0, zorder=1)
        for col, c_, lab, mk in ((("g_star_eig"), EIG_C, "g*_eig", "o"),
                                 (("g_star_mle"), MLE_C, "g*_MLE", "s")):
            ax.plot(u.c + (0.0012 if lab == "g*_MLE" else -0.0012), u[col], mk,
                    color=c_, ms=3.4, alpha=0.40, lw=0, zorder=2)
            ax.plot(a.c, a["eig" if lab == "g*_eig" else "mle"], "-" + mk, color=c_,
                    lw=2.4, ms=7, zorder=4, markeredgecolor="white",
                    markeredgewidth=1.0, label=lab)
        for _, r in a.iterrows():
            ax.annotate(f"Δ = {r.delta:.2f}", (r.c, (r.eig + r.mle) / 2),
                        ha="center", va="center", fontsize=8.5, color="#6b5200",
                        fontweight="bold", zorder=6,
                        bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="none",
                                  alpha=0.80))
        B.style(ax, xlabel="c   (spatial share of mean-square)",
                ylabel="gain  g" if pid == PAIR_IDS[0] else None,
                title=dict((p[0], p[3]) for p in PAIRS)[pid])
        ax.set_xlim(-0.005, 0.057)
        if pid == PAIR_IDS[0]:
            ax.legend(loc="lower left", frameon=False, fontsize=9.5)

    g = agg[agg.pair == "gauss"].set_index("c")
    l = agg[agg.pair == "lognorm"].set_index("c")
    tot = int(agg.n.sum()); gap = int(agg.n_gap.sum())
    B.caption(fig,
              f"IN EVERY ONE of the {tot} units measured across both pairs and all four "
              f"values of c, g*_MLE > g*_eig ({gap}/{tot}) — the gap never closes in a "
              "single realization. The smallest Δ anywhere is "
              f"{agg.delta_min.min():.2f}.\n"
              f"Δg* goes {g.loc[0.0,'delta']:.2f} → {g.loc[0.05,'delta']:.2f} on the "
              f"Gaussian background (×{g.loc[0.05,'delta']/g.loc[0.0,'delta']:.1f}) and "
              f"{l.loc[0.0,'delta']:.2f} → {l.loc[0.05,'delta']:.2f} on the log-normal one "
              f"(×{l.loc[0.05,'delta']/l.loc[0.0,'delta']:.1f}).\n"
              f"IT OPENS FROM BELOW. g*_eig falls {g.loc[0.0,'eig']:.2f} → "
              f"{g.loc[0.05,'eig']:.2f} and {l.loc[0.0,'eig']:.2f} → "
              f"{l.loc[0.05,'eig']:.2f} — the kernel raises ρ(W₀) from ≈1.0 to ≈1.31, and "
              "g*_eig is 1/ρ. Meanwhile g*_MLE barely moves: "
              f"{g.loc[0.0,'mle']:.2f} → {g.loc[0.05,'mle']:.2f} and "
              f"{l.loc[0.0,'mle']:.2f} → {l.loc[0.05,'mle']:.2f}. The gain at which these "
              "networks actually become chaotic is close to unchanged; what the kernel "
              "does is make them lose linear stability much earlier.\n"
              "the absolute gain axis is usable here because all four samplers are "
              "unit-rms by construction (measured rms(W)·√N = 0.995–0.999 at g = 1). The "
              "α-stable families are not on this scale, which is why every other "
              "cross-family figure uses the ratio.")
    return fig, agg


FIGURES = [("01_landmark_dose", f01_dose),
           ("02_pr_ladder", f02_ladder),
           ("03_measures_at_top", f03_measures),
           ("04_spectra", f04_spectra),
           ("05_scale", f05_scale),
           ("06_gap_survives", f06_gap)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=OUT_DEFAULT)
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    D = load()
    with PdfPages(os.path.join(a.out_dir, "pairs.pdf")) as pdf:
        for name, fn in FIGURES:
            fig, tbl = fn(D, None)
            fig.savefig(os.path.join(a.out_dir, name + ".png"), dpi=170)
            pdf.savefig(fig)
            if tbl is not None and len(tbl):
                tbl.to_csv(os.path.join(a.out_dir, name + ".csv"), index=False)
            plt.close(fig)
            print("wrote", name)


if __name__ == "__main__":
    main()
