#!/usr/bin/env python3
"""Every report figure, redrawn across all five alpha-stable tail widths AND the three
new weight families.

    python3 build_comparison.py [--out-dir .../metrics/results/comparison]

Writes one PNG per figure, a combined PDF, and -- because the palette's contrast check
obliges a non-colour route to the same numbers -- a CSV of the values behind each figure.
"""

import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages

import wfdata as W
import cmpseries as C

W.apply_style()
PAGE = (12.0, 7.5)
OUT_DEFAULT = os.path.join(W.REPO, "metrics", "results", "comparison")


# ----------------------------------------------------------------- data
def load():
    idx = W.load_index()
    return {
        "idx": idx,
        "new_full": W.load_values(os.path.join(W.WF, "fullN", "values.csv")),
        "new_sd": W.load_values(os.path.join(W.WF, "scaleDep", "values.csv")),
        "levy": {
            "pr_cov": W.load_values(os.path.join(W.LEVY, "covPR", "values.csv")),
            "pr_pear": W.load_values(os.path.join(W.LEVY, "corrPR", "values.csv")),
            "state_class": W.load_values(os.path.join(W.LEVY, "stateClass", "values.csv")),
            "svca": W.load_values(os.path.join(W.LEVY, "svca", "values.csv")),
        },
        "levy_sd": W.load_values(os.path.join(W.LEVY, "scaleDep", "values.csv")),
    }


def frame(D, metric, quantity, drive="autonomous"):
    """One (metric, quantity) across both corpora, tagged with series and ladder rung."""
    parts = []
    for src in (D["new_full"], D["levy"].get(metric)):
        j = W.joined(src, D["idx"], metric=metric, quantity=quantity)
        if j is not None and len(j):
            parts.append(j)
    if not parts:
        return None
    df = pd.concat(parts, ignore_index=True)
    df = df[df["drive"] == drive]
    df = C.tag_series(df)
    df["gn_mle"] = C.snap_mle(df["g"] / df["g_star_mle"])
    return df


_SD_KEEP = ["rec_id", "family", "alpha", "u", "g", "g_star_eig", "g_star_mle",
            "realization", "label", "drive", "N"]


def curve(D, metric, prefix, nmax, drive="autonomous"):
    """A scaleDep curve as one row per (rec_id, M), its points as columns.

    These metrics store `d_pr_1..16` / `d_corr_1..32` plus r_min, r_max and n_points_*
    in the same `quantity` column. Pivoting first is what keeps a median over
    realizations from silently mixing a dimension with a point count.
    """
    parts = [v[v["metric"] == metric] for v in (D["new_sd"], D["levy_sd"])
             if v is not None and len(v[v["metric"] == metric])]
    if not parts:
        return None, []
    s = pd.concat(parts, ignore_index=True)
    wide = s.pivot_table(index=["rec_id", "M"], columns="quantity",
                         values="value").reset_index()
    wide = wide.merge(D["idx"][_SD_KEEP], on="rec_id", how="left")
    wide = wide[wide["drive"] == drive]
    wide = C.tag_series(wide)
    wide["gn_mle"] = C.snap_mle(wide["g"] / wide["g_star_mle"])
    cols = [f"{prefix}_{k}" for k in range(1, nmax + 1) if f"{prefix}_{k}" in wide.columns]
    return wide, cols


# ----------------------------------------------------------------- page furniture
def _wrap(text, width=120):
    import textwrap
    return "\n".join(textwrap.fill(p, width) if p.strip() else ""
                     for p in text.split("\n"))


def page(n=1, title="", subtitle="", legend=True, sharey=True, left=0.075):
    """Title / subtitle / n panels, with a column reserved on the right for the legend."""
    fig, axes = plt.subplots(1, n, figsize=PAGE, sharey=sharey)
    axes = np.atleast_1d(axes)
    right = 0.775 if legend else 0.975
    wt = _wrap(title, 86)
    fig.text(0.055, 0.955, wt, fontsize=16, fontweight="bold", va="top", color=W.INK)
    sub_y = 0.955 - 0.040 * (wt.count("\n") + 1) - 0.020
    ws = _wrap(subtitle, 104 if legend else 128)
    fig.text(0.055, sub_y, ws, fontsize=10, va="top", color=W.INK2, linespacing=1.45)
    top = sub_y - 0.032 * (ws.count("\n") + 1) - 0.035
    fig.subplots_adjust(left=left, right=right, top=min(0.80, max(0.58, top)),
                        bottom=0.20, wspace=0.09 if sharey else 0.24)
    return fig, axes


def legend_right(fig, keys=None):
    """One legend for the whole figure, in series order, outside the axes."""
    from matplotlib.lines import Line2D
    keys = keys or C.KEYS
    h = [Line2D([], [], color=C.COLOR[k], lw=2.6) for k in keys]
    fig.legend(h, [C.LABEL[k] for k in keys], loc="upper left",
               bbox_to_anchor=(0.795, 0.80), frameon=False, fontsize=9,
               handlelength=1.8, labelspacing=0.75)


def caption(fig, text):
    wrapped = _wrap(text, 138)
    n = wrapped.count("\n") + 1
    fig.subplots_adjust(bottom=max(0.21, 0.100 + 0.021 * n))
    fig.text(0.055, 0.026, wrapped, fontsize=8.5, color=W.INK2, va="bottom",
             linespacing=1.5)


def style(ax, xlabel=None, ylabel=None, title=None, logy=False):
    if logy:
        ax.set_yscale("log")
    if xlabel:
        ax.set_xlabel(xlabel)
    if ylabel:
        ax.set_ylabel(ylabel)
    if title:
        ax.set_title(title, fontsize=11, fontweight="bold", pad=8)
    ax.grid(True, zorder=0)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def rung_axis(ax):
    """Full 18-rung ladder as the x axis, with the two landmarks ruled."""
    ax.axvline(C.I_EIG, color="#cfcfcf", lw=1.2, zorder=1)
    ax.axvline(C.I_MLE, color="#cfcfcf", lw=1.2, zorder=1)
    show = [0, C.I_EIG, 6, C.I_MLE, 13, 17]
    ax.set_xticks(show)
    ax.set_xticklabels([C.LADDER[i] for i in show], fontsize=8, rotation=30, ha="right")
    ax.set_xlim(-0.5, 17.5)


def mle_axis(ax):
    ax.set_xscale("log")
    t = [1.0, 1.1, 1.25, 1.5, 2.0]
    ax.set_xticks(t)
    ax.set_xticklabels([f"{v:g}" for v in t], fontsize=8)
    ax.minorticks_off()


def med_by(df, by, col="value"):
    d = df[np.isfinite(df[col])]
    g = d.groupby(by)[col]
    return g.agg(med="median", q1=lambda s: s.quantile(.25),
                 q3=lambda s: s.quantile(.75), n="size").reset_index().sort_values(by)


def ranked(ax, t, col="med", fmt="{:,.1f}", pad=11):
    """Horizontal ranked chart: a dot at the median, a bar over the IQR, value labelled."""
    y = np.arange(len(t))[::-1]
    for yi, r in zip(y, t.itertuples()):
        c = C.COLOR[r.series]
        ax.plot([r.q1, r.q3], [yi, yi], "-", color=c, lw=4.0, alpha=0.30,
                solid_capstyle="round", zorder=2)
        ax.plot([getattr(r, col)], [yi], "o", color=c, ms=9, zorder=4,
                markeredgecolor="white", markeredgewidth=1.2)
        ax.annotate(fmt.format(getattr(r, col)), (getattr(r, col), yi),
                    xytext=(0, pad), textcoords="offset points", ha="center",
                    fontsize=8.5, color=W.INK)
    ax.set_yticks(y)
    ax.set_yticklabels([C.LABEL[s] for s in t.series], fontsize=10)
    ax.set_ylim(-0.7, len(t) - 0.3)
    ax.tick_params(axis="y", length=0)
    ax.grid(True, axis="x", zorder=0)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)


def order_series(t):
    """Put a per-series table back into SERIES order, so colour tracks the entity."""
    t = t.set_index("series").reindex([k for k in C.KEYS if k in set(t.series)])
    return t.reset_index()


def lines(ax, df, x, y="value", keys=None, marker="-o", ms=5, band=False):
    """One line per series, median over realizations, drawn in SERIES order.

    `band` draws each series' interquartile range. With eight series those bands overlap
    into mud wherever the realizations disagree -- which is the point: that is exactly
    where the ordering between series is not resolved, and a clean set of lines there
    would claim a precision six realizations do not support.
    """
    out = []
    for k in (keys or C.KEYS):
        d = df[df.series == k]
        if d.empty:
            continue
        m = med_by(d, [x], y)
        if band:
            ax.fill_between(m[x], m["q1"], m["q3"], color=C.COLOR[k], alpha=0.13,
                            lw=0, zorder=2)
        ax.plot(m[x], m["med"], marker, color=C.COLOR[k], ms=ms, lw=2.0, zorder=3,
                markeredgecolor="white", markeredgewidth=0.9)
        m = m.assign(series=k)
        out.append(m)
    return pd.concat(out, ignore_index=True) if out else None


# ----------------------------------------------------------------- figures
def f01_landmarks(D):
    idx = C.tag_series(D["idx"])
    d = idx[idx.drive == "autonomous"].drop_duplicates(["series", "realization"]).copy()
    d["ratio"] = pd.to_numeric(d.g_star_mle) / pd.to_numeric(d.g_star_eig)
    t = order_series(med_by(d, ["series"], "ratio"))
    fig, axes = page(1, "How far chaos onset sits above the linear instability",
                     "g*_MLE / g*_eig, per series. The ratio is scale-invariant, which is the "
                     "only reason these eight can be compared at all — they share no "
                     "absolute gain scale. Dot is the median over realizations, bar the IQR.",
                     legend=False, left=0.185)
    ax = axes[0]
    ranked(ax, t, fmt="{:.2f}")
    ax.axvline(1.0, color=W.INK2, ls=":", lw=1.4, zorder=1)
    ax.annotate("1.0 = onset coincides with\nthe linear instability", (1.0, -0.55),
                xytext=(6, 0), textcoords="offset points", fontsize=8, color=W.INK2)
    style(ax, xlabel="g*$_{MLE}$ / g*$_{eig}$")
    caption(fig, "Every series needs more gain than the linear instability predicts "
                 "before the largest Lyapunov exponent turns positive. On THIS measure "
                 "the tail is the strong axis, and it runs the other way from the "
                 "dimensionality result: the alpha-stable sweep spans 1.19 to 1.96, while "
                 "the two spatial families (1.44 and 1.68) land inside that range rather "
                 "than beyond it, and signed log-normal sits at the Gaussian end at 1.16. "
                 "So the two connectivity axes dissociate — heavy tails move "
                 "where chaos starts, spatial structure moves how high-dimensional it is "
                 "once started. Note the wide IQRs below alpha = 1.75: realizations "
                 "disagree substantially about this ratio. Computed over the 6 recorded "
                 "realizations; the landmark stage measured 8 per cell, in "
                 "studies/weight_families/results/ratio_by_family.csv.")
    return fig, t


def f02_pr_above(D):
    df = frame(D, "pr_cov", "pr")
    d = df[df.gn_mle >= 0.99]
    fig, axes = page(1, "Dimensionality above chaos onset — covariance PR",
                     "Participation ratio of the covariance over N = 3000 neurons, against "
                     "gain normalised by each series' own chaos onset. On these nine rungs "
                     "g / g*_MLE is EXACTLY equal across all eight series, which is what "
                     "makes one shared x axis legitimate.")
    ax = axes[0]
    t = lines(ax, d, "gn_mle", band=True)
    mle_axis(ax)
    style(ax, xlabel="g / g*$_{MLE}$", ylabel="covariance PR", logy=True)
    legend_right(fig)
    caption(fig, "Shaded bands are interquartile ranges over 6 realizations. By the top of "
                 "the ladder the five alpha-stable series are cleanly ordered and "
                 "separated, dimensionality falling monotonically as the tail gets "
                 "heavier. Near onset they are NOT: the bands overlap almost completely "
                 "and the median lines cross, so the apparent ordering there is within "
                 "realization scatter and should not be read. The two robust statements "
                 "are that the log-normal family tracks alpha = 2 — finite "
                 "variance puts it in the Gaussian universality class however heavy its "
                 "tail looks — and that both spatial families sit below the "
                 "entire fan at every rung.")
    return fig, t


def f03_pr_below(D):
    df = frame(D, "pr_cov", "pr")
    d = df[(df.rung >= C.I_EIG) & (df.rung <= C.I_MLE)]
    fig, axes = page(1, "Dimensionality between the two landmarks",
                     "The same measurement on the rungs from the linear instability "
                     "(u = 0) to chaos onset (u = 1). On this stretch u is exactly equal "
                     "across series; above onset it is not, which is why the two halves of "
                     "the ladder need different x axes.")
    ax = axes[0]
    d = d.copy()
    d["u_r"] = d.groupby("rung").u.transform("median")
    t = lines(ax, d, "u_r")
    style(ax, xlabel="u   (0 = g*$_{eig}$,  1 = g*$_{MLE}$)", ylabel="covariance PR",
          logy=True)
    legend_right(fig)
    caption(fig, "This stretch is not dead — 82 % of realizations are "
                 "classified live between the two landmarks — but it is where "
                 "the families differ most in whether they settle. Half the log-normal + "
                 "spatial realizations and a third of the Gaussian + spatial ones are "
                 "FROZEN here (against 0-19 % for the alpha-stable set), so their PR is "
                 "measured on a fixed pattern rather than on ongoing activity. Below the "
                 "linear instability, not plotted, every realization of every series is "
                 "dead. Read this panel as the approach to onset, not as a dimensionality "
                 "comparison.")
    return fig, t


def f04_pr_top(D):
    df = frame(D, "pr_cov", "pr")
    d = df[np.isclose(df.gn_mle, 2.0)]
    t = order_series(med_by(d, ["series"]))
    fig, axes = page(1, "The headline comparison: covariance PR at g = 2 g*_MLE",
                     "Every series at the same distance above its own chaos onset, so the "
                     "comparison is between networks equally far into the chaotic regime. "
                     "Dot is the median over 6 realizations, bar the IQR.",
                     legend=False, left=0.185)
    ax = axes[0]
    ranked(ax, t, fmt="{:,.0f}")
    ax.set_xscale("log")
    style(ax, xlabel="covariance PR  (log scale)")
    g2 = float(t[t.series == "levy_2p00"]["med"].iloc[0])
    gs = float(t[t.series == "gauss_spatial"]["med"].iloc[0])
    g1 = float(t[t.series == "levy_1p00"]["med"].iloc[0])
    caption(fig, f"The whole alpha-stable tail sweep spans {g2/g1:.1f}x, from {g2:,.0f} at "
                 f"alpha = 2 down to {g1:,.0f} at alpha = 1. Putting 5 % of the synaptic "
                 f"weight budget into a distance kernel instead gives {gs:,.0f} — a "
                 f"{g2/gs:.0f}x collapse. A little spatial structure does far more to the "
                 f"dimensionality of the attractor than the entire tail axis does.")
    return fig, t


def f05_cov_corr(D):
    a = frame(D, "pr_cov", "pr")
    b = frame(D, "pr_pear", "pr")
    if a is None or b is None:
        return None, None
    m = a.merge(b[["rec_id", "value"]], on="rec_id", suffixes=("", "_pear"))
    m = m[(m.gn_mle >= 0.99) & np.isfinite(m.value) & np.isfinite(m.value_pear)
          & (m.value_pear > 0)].copy()
    m["ratio"] = m.value / m.value_pear
    fig, axes = page(1, "Is the collapse shared structure, or a handful of loud neurons?",
                     "Covariance PR divided by correlation PR. The correlation matrix "
                     "normalises every neuron to unit variance, so this ratio isolates how "
                     "unevenly variance is spread ACROSS NEURONS. A ratio of 1 means "
                     "perfectly even; lower means a few neurons dominate.")
    ax = axes[0]
    t = lines(ax, m, "gn_mle", "ratio", band=True)
    ax.axhline(1.0, color=W.INK2, ls=":", lw=1.4, zorder=1)
    mle_axis(ax)
    style(ax, xlabel="g / g*$_{MLE}$", ylabel="covariance PR / correlation PR")
    legend_right(fig)
    caption(fig, "Read this at the top rung, where the dimensionality comparison is "
                 "made. There the high-PR series sit at 1.00 (alpha = 2, 1.75, 1.5 and "
                 "signed log-normal) and every low-PR series at 0.92-0.96, so uneven "
                 "neuron variance accounts for at most 8 % anywhere. The decisive "
                 "comparison is alpha = 1 against the spatial families: they have the "
                 "SAME ratio, 0.92 against 0.93, and yet PRs of 62 and 13. Neuron-level "
                 "unevenness is therefore not what separates them — it cannot "
                 "explain a 5x gap between those two, let alone the 60x gap to alpha = 2. "
                 "The collapse is genuine correlation between neurons. Near onset the "
                 "ratio dips to ~0.74 for everything and the bands swamp the differences; "
                 "nothing should be read from that end.")
    return fig, t


def f06_state(D):
    df = frame(D, "state_class", "class_code")
    if df is None:
        return None, None
    d = df[np.isfinite(df.value)].copy()
    d["live"] = (d.value >= 2).astype(float)
    d["frozen"] = (d.value == 1).astype(float)
    fig, axes = page(2, "Where the networks are alive along the gain ladder",
                     "Fraction of the 6 realizations classified live (activity that neither "
                     "decays to zero nor settles to a fixed pattern) and frozen, at each of "
                     "the 18 rungs. Grey rules mark the linear instability and chaos onset.",
                     sharey=True)
    rows = []
    for col, ax, ttl in (("live", axes[0], "Fraction live"),
                         ("frozen", axes[1], "Fraction frozen")):
        for k in C.KEYS:
            dd = d[d.series == k]
            if dd.empty:
                continue
            m = dd.groupby("rung")[col].mean().reset_index().sort_values("rung")
            ax.plot(m.rung, m[col], "-o", color=C.COLOR[k], ms=4.5, lw=2.0, zorder=3,
                    markeredgecolor="white", markeredgewidth=0.8)
            rows.append(m.assign(series=k, quantity=col).rename(columns={col: "value"}))
        rung_axis(ax)
        ax.set_ylim(-0.05, 1.08)
        style(ax, title=ttl)
    axes[0].set_ylabel("fraction of realizations")
    legend_right(fig)
    caption(fig, "Below the linear instability every realization of every series is dead "
                 "— 0 of 6, all eight, all three rungs — and above "
                 "chaos onset essentially all are live. The ladder's whole job is the "
                 "stretch between, and that is where the eight separate: between the "
                 "landmarks the spatial families are frozen 50 % (log-normal + spatial) "
                 "and 36 % (Gaussian + spatial) of the time, against 0 % for signed "
                 "log-normal and 0-19 % across the alpha-stable set. At the top rung all "
                 "6 of 6 realizations of all eight series are live, so the headline "
                 "comparison is between genuinely chaotic networks.")
    return fig, pd.concat(rows, ignore_index=True)


def f07_driven(D):
    dr = frame(D, "pr_cov", "pr", drive="driven")
    au = frame(D, "pr_cov", "pr", drive="autonomous")
    if dr is None or au is None:
        return None, None
    fig, axes = page(2, "What the driven half shows that the autonomous half cannot",
                     "Covariance PR under weak white-noise drive (sigma = 0.01), beside the "
                     "same networks left to run on their own. Below the linear instability "
                     "an autonomous network is simply dead and has no dimensionality; the "
                     "driven one still responds.", sharey=True)
    rows = []
    for d, ax, ttl in ((dr, axes[0], "Driven  (sigma = 0.01)"),
                       (au, axes[1], "Autonomous")):
        for k in C.KEYS:
            dd = d[d.series == k]
            if dd.empty:
                continue
            m = med_by(dd, ["rung"])
            ax.plot(m.rung, m["med"], "-o", color=C.COLOR[k], ms=4.5, lw=2.0, zorder=3,
                    markeredgecolor="white", markeredgewidth=0.8)
            rows.append(m.assign(series=k, drive=ttl.split()[0].lower()))
        rung_axis(ax)
        style(ax, title=ttl, logy=True)
    axes[0].set_ylabel("covariance PR")
    legend_right(fig)
    caption(fig, "The autonomous panel is empty below the linear instability because "
                 "nothing is alive there. The driven panel is not, and it shows something "
                 "the three-family comparison could not: in the stable regime the "
                 "noise-driven response is near full dimension for alpha = 2 (2014 of a "
                 "possible 3000), for signed log-normal (2008) and for both spatial "
                 "families (~2300) — but NOT for heavy tails. It falls "
                 "monotonically with alpha, to 188 at alpha = 1.75, 36 at alpha = 1.5 and "
                 "under 15 at alpha = 1.25 and 1. A few outsized weights dominate the "
                 "linear response, so even pure noise is confined to a small subspace. "
                 "The excursions the two spatial families make between the landmarks are "
                 "the frozen rungs from the previous figure, where PR is measured on a "
                 "settled pattern.")
    return fig, pd.concat(rows, ignore_index=True)


def f08_svca(D):
    df = frame(D, "svca", "n_reliable")
    if df is None:
        return None, None
    d = df[df.gn_mle >= 0.99]
    fig, axes = page(1, "Reliable dimensions — shared-variance component analysis",
                     "Components whose variance reproduces on held-out time. Unlike the "
                     "participation ratio this counts directions without weighting them by "
                     "how much variance each carries, so the two answer different "
                     "questions about the same attractor.")
    ax = axes[0]
    t = lines(ax, d, "gn_mle", band=True)
    mle_axis(ax)
    style(ax, xlabel="g / g*$_{MLE}$", ylabel="reliable components", logy=True)
    legend_right(fig)
    caption(fig, "The ordering survives, but the spread does not: SVCA compresses the eight "
                 "series into far less than one decade, where the participation ratio spread "
                 "them over nearly two. The spatial families are no longer outliers here at "
                 "all. The next figure puts the two counts side by side.")
    return fig, t


def f09_pr_vs_svca(D):
    pr = frame(D, "pr_cov", "pr")
    sv = frame(D, "svca", "n_reliable")
    if pr is None or sv is None:
        return None, None
    pr = pr[np.isclose(pr.gn_mle, 2.0)]
    sv = sv[np.isclose(sv.gn_mle, 2.0)]
    t = (med_by(pr, ["series"]).rename(columns={"med": "pr"})[["series", "pr"]]
         .merge(med_by(sv, ["series"]).rename(columns={"med": "svca"})[["series", "svca"]],
                on="series"))
    t["ratio"] = t.svca / t.pr
    t = order_series(t)
    fig, axes = page(1, "Wherever the participation ratio is low, far more dimensions are "
                        "live than it reports",
                     "Two counts of the same attractor at g = 2 g*_MLE. The participation "
                     "ratio weights each direction by its variance; SVCA counts directions "
                     "whose variance reproduces on held-out time, however small.",
                     legend=False, left=0.185)
    ax = axes[0]
    y = np.arange(len(t))[::-1]
    for yi, r in zip(y, t.itertuples()):
        ax.plot([r.pr, r.svca], [yi, yi], "-", color=W.GRID, lw=3.0, zorder=2)
        ax.plot(r.pr, yi, "o", color=C.COLOR[r.series], ms=9, zorder=4,
                markeredgecolor="white", markeredgewidth=1.2)
        ax.plot(r.svca, yi, "D", color=C.COLOR[r.series], ms=8, zorder=4,
                markeredgecolor="white", markeredgewidth=1.2)
        ax.annotate(f"{r.ratio:.2f}x" if r.ratio < 1 else f"{r.ratio:.1f}x",
                    (max(r.pr, r.svca), yi), xytext=(13, 0), textcoords="offset points",
                    fontsize=9, fontweight="bold", color=W.INK, va="center")
        ax.annotate(f"{r.pr:,.0f}", (r.pr, yi), xytext=(0, -17),
                    textcoords="offset points", fontsize=8, color=W.INK2, ha="center")
        ax.annotate(f"{r.svca:,.0f}", (r.svca, yi), xytext=(0, 10),
                    textcoords="offset points", fontsize=8, color=W.INK2, ha="center")
    ax.set_yticks(y)
    ax.set_yticklabels([C.LABEL[s] for s in t.series], fontsize=10)
    ax.set_ylim(-0.8, len(t) - 0.2)
    ax.set_xscale("log")
    ax.set_xlim(8, 3000)
    ax.tick_params(axis="y", length=0)
    ax.grid(True, axis="x", zorder=0)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    from matplotlib.lines import Line2D
    ax.legend([Line2D([], [], marker="o", ls="", color=W.INK2, ms=9),
               Line2D([], [], marker="D", ls="", color=W.INK2, ms=8)],
              ["participation ratio", "SVCA reliable components"],
              loc="upper left", bbox_to_anchor=(0.015, 0.99), frameon=False)
    caption(fig, "Bold number is SVCA / PR. The two agree only where the PR is high. "
                 "Every series whose PR is low reports far MORE reliable directions than "
                 "the PR counts, and the gap grows smoothly as the PR falls — it is "
                 "not a property of spatial connectivity, it is what a low PR means. "
                 "Whatever drives the PR down is concentrating variance into a few modes, "
                 "not switching directions off.")
    return fig, t


M_GRID = [64, 256, 1024]
# The whole-network PR is computed at M = 3000, not at N: that is what the metric layer
# ran, on both corpora. The new families are N = 3025, the alpha-stable set N = 3000.
M_FULL = 3000


def f10_sdpr(D):
    wide, cols = curve(D, "sdpr", "d_pr", 16)
    if wide is None or not cols:
        return None, None
    top = wide[np.isclose(wide.gn_mle, 2.0)]
    fig, axes = page(3, "Dimension depends on the scale you look at — and the sign of "
                        "that dependence flips",
                     "Participation ratio inside a ball of radius r, averaged over 100 "
                     "centres (Recanatesi et al. 2022), at g = 2 g*_MLE. Each panel is one "
                     "subset size; the x axis is each recording's own scale range, from the "
                     "smallest well-sampled radius to the cloud diameter.")
    xs = np.linspace(0.0, 1.0, len(cols))
    rows = []
    for ax, M in zip(axes, M_GRID):
        d = top[top.M == M]
        decs = []
        for k in C.KEYS:
            dd = d[d.series == k]
            if dd.empty:
                continue
            med = dd[cols].median().values
            ax.plot(xs, med, "-", color=C.COLOR[k], lw=2.0, zorder=3)
            decs.append(np.log10(dd.r_max / dd.r_min).median())
            rows.append(pd.DataFrame({"series": k, "M": M,
                                      "point": np.arange(1, len(cols) + 1), "d_pr": med}))
        ax.set_xticks([0, 0.5, 1.0])
        ax.set_xticklabels(["r$_{min}$", "", "r$_{max}$"])
        style(ax, xlabel=f"ball radius  ({min(decs):.2f}-{max(decs):.2f} decades)",
              title=f"M = {M} neurons", logy=True)
    axes[0].set_ylabel("participation ratio in the ball")
    legend_right(fig)
    caption(fig, "This does not split by family, it splits by dimension. The high-PR "
                 "series (alpha = 2, 1.75, 1.5 and log-normal) RISE toward their global "
                 "value, local/global about 0.8-0.96 — the ordinary picture. "
                 "Every low-PR series FALLS: 1.2 at alpha = 1.25, 1.5 at alpha = 1, and "
                 "2.2 for both spatial families, whose small balls carry over twice the "
                 "dimension of the whole cloud. The crossover sits between PR 286 and PR "
                 "119, and alpha = 1 needs no spatial structure to show it. Read the "
                 "decade counts first: distances concentrate in high dimension, so the "
                 "high-PR series have very little scale range to resolve.")
    return fig, pd.concat(rows, ignore_index=True)


def f11_subsample(D):
    wide, cols = curve(D, "sdpr", "d_pr", 16)
    full = frame(D, "pr_cov", "pr")
    if wide is None or not cols or full is None:
        return None, None
    last = cols[-1]                     # largest radius: the ball is the whole cloud
    top = wide[np.isclose(wide.gn_mle, 2.0)]
    full = full[np.isclose(full.gn_mle, 2.0)]
    fig, axes = page(2, "Recording M neurons: when does the subsample recover the network?",
                     "PR measured on a random subset of M neurons, against the "
                     "whole-network value at the right-hand end of each curve (M = 3000, "
                     "the largest subset the metric layer runs at). Same networks, same "
                     "gain g = 2 g*_MLE — only how many neurons you look at changes.",
                     sharey=False)
    rows = []
    for k in C.KEYS:
        d = top[top.series == k]
        fv = full[full.series == k]["value"].dropna()
        if d.empty or not len(fv):
            continue
        fv = float(np.median(fv))
        ms = [M for M in M_GRID if len(d[d.M == M])]
        ys = [float(d[d.M == M][last].median()) for M in ms]
        axes[0].plot(ms + [M_FULL], ys + [fv], "-o", color=C.COLOR[k], ms=5.5, lw=2.0,
                     zorder=3, markeredgecolor="white", markeredgewidth=0.9)
        axes[1].plot(ms, [100 * y / fv for y in ys], "-o", color=C.COLOR[k], ms=5.5,
                     lw=2.0, zorder=3, markeredgecolor="white", markeredgewidth=0.9)
        for M, y in zip(ms, ys):
            rows.append({"series": k, "M": M, "PR_of_subset": y, "PR_whole": fv,
                         "pct_recovered": 100 * y / fv})
    mm = np.array([50, M_FULL])
    axes[0].plot(mm, mm, ":", color=W.INK2, lw=1.4, zorder=2)
    axes[0].annotate("ceiling: PR = M", (M_FULL, M_FULL), xytext=(-8, -20),
                     textcoords="offset points", fontsize=8, color=W.INK2, ha="right")
    axes[0].set_xscale("log")
    style(axes[0], xlabel="M (neurons recorded)", ylabel="participation ratio",
          title="Measured dimension", logy=True)
    axes[1].axhline(100, color=W.INK2, ls=":", lw=1.4, zorder=2)
    axes[1].set_xscale("log")
    axes[1].set_ylim(0, 115)
    style(axes[1], xlabel="M (neurons recorded)",
          ylabel="% of the whole-network PR recovered", title="Fraction recovered")
    legend_right(fig)
    caption(fig, "A subsample recovers the dimension only when the dimension is small "
                 "relative to the subsample. The two spatial families are already at "
                 "87-93 % with 64 neurons. Every high-PR series instead tracks the PR = M "
                 "ceiling, so the number it reports is the electrode count rather than "
                 "the circuit: with 64 neurons alpha = 2 recovers 8 % and signed "
                 "log-normal 8 %, rising steadily with tail heaviness to 21 % at "
                 "alpha = 1. This is the project's own question, answered on eight "
                 "connectivities at once.")
    return fig, pd.DataFrame(rows)


def f12_corrdim(D):
    wide, cols = curve(D, "corr_dim", "d_corr", 32)
    if wide is None or not cols:
        return None, None
    top = wide[np.isclose(wide.gn_mle, 2.0)]
    er = 2 * np.log10(15000)
    fig, axes = page(3, "Correlation dimension ranks the series the same way — but "
                        "every value is above what 15,000 samples can support",
                     "Local slope dlog C(r)/dlog r at g = 2 g*_MLE, on each recording's own "
                     "radius grid. The plateau height is the usual estimator; the dashed "
                     "rule is the largest dimension this recording length can resolve.")
    xs = np.linspace(0.0, 1.0, len(cols))
    rows = []
    for ax, M in zip(axes, M_GRID):
        d = top[top.M == M]
        for k in C.KEYS:
            dd = d[d.series == k]
            if dd.empty:
                continue
            med = dd[cols].median().values
            ax.plot(xs, med, "-", color=C.COLOR[k], lw=2.0, zorder=3)
            rows.append(pd.DataFrame({"series": k, "M": M,
                                      "point": np.arange(1, len(cols) + 1),
                                      "d_corr": med}))
        ax.axhline(er, color=W.INK2, ls="--", lw=1.6, zorder=4)
        ax.set_ylim(1.0, 400.0)
        ax.set_xticks([0, 0.5, 1.0])
        ax.set_xticklabels(["r$_{min}$", "", "r$_{max}$"])
        style(ax, xlabel="ball radius", title=f"M = {M} neurons", logy=True)
    axes[0].set_ylabel("correlation dimension")
    # Below the rule and hard left is the only empty corner: the curves start high and
    # only plunge past mid-radius.
    axes[0].annotate(f"Eckmann-Ruelle limit\n2 log$_{{10}}$T = {er:.1f}", (0.03, er),
                     xytext=(0, -9), textcoords="offset points", fontsize=8,
                     color=W.INK2, va="top")
    legend_right(fig)
    caption(fig, "Every curve peaks above the dashed rule and the peak keeps rising with M, "
                 "so none of these values has converged: they are lower bounds set by the "
                 "recording length, not dimension estimates. The ordering between series "
                 "survives and matches the participation ratio; the values do not. Below "
                 "the axis cut the curves are only C(r) saturating at the cloud diameter.")
    return fig, pd.concat(rows, ignore_index=True)



def f13_vs_pr(D):
    """Both disagreement diagnostics against the PR itself.

    Comparing all eight series at once is what makes this figure possible: with only
    alpha = 2 and the three new families it looked like spatial connectivity flipped the
    sign of the scale dependence. Across the full tail sweep it is plainly a function of
    the dimension, and the spatial families are just its far end.
    """
    pr = frame(D, "pr_cov", "pr")
    sv = frame(D, "svca", "n_reliable")
    wide, cols = curve(D, "sdpr", "d_pr", 16)
    if pr is None or sv is None or wide is None or not cols:
        return None, None
    pr = pr[np.isclose(pr.gn_mle, 2.0)]
    sv = sv[np.isclose(sv.gn_mle, 2.0)]
    top = wide[np.isclose(wide.gn_mle, 2.0) & (wide.M == 256)]
    rows = []
    for k in C.KEYS:
        p_ = pr[pr.series == k]["value"].dropna()
        s_ = sv[sv.series == k]["value"].dropna()
        d_ = top[top.series == k]
        if not len(p_) or not len(s_) or d_.empty:
            continue
        p_ = float(np.median(p_))
        rows.append({"series": k, "pr": p_, "svca_over_pr": float(np.median(s_)) / p_,
                     "local_over_global": float(d_[cols[0]].median())
                                          / float(d_[cols[-1]].median())})
    t = order_series(pd.DataFrame(rows))

    fig, axes = page(2, "Both ways the participation ratio misleads are functions of the "
                        "participation ratio itself",
                     "Each point is one series at g = 2 g*_MLE. Left: how many more "
                     "directions SVCA calls reliable than the PR counts. Right: the "
                     "dimension inside a small ball divided by the dimension of the whole "
                     "cloud (M = 256). Both against the whole-network PR.",
                     sharey=False)
    from matplotlib.ticker import FixedLocator, FuncFormatter
    for ax, col, ylab, ticks in (
            (axes[0], "svca_over_pr", "SVCA / PR", [0.8, 1, 2, 4, 8]),
            (axes[1], "local_over_global", "local dimension / global dimension",
             [0.8, 1, 1.5, 2, 2.5])):
        t2 = t.sort_values("pr")
        ax.plot(t2.pr, t2[col], "-", color="#c9c9c9", lw=1.6, zorder=2)
        for r in t.itertuples():
            ax.plot(r.pr, getattr(r, col), "o", color=C.COLOR[r.series], ms=11, zorder=4,
                    markeredgecolor="white", markeredgewidth=1.4)
        ax.axhline(1.0, color=W.INK2, ls=":", lw=1.4, zorder=1)
        ax.set_xscale("log")
        style(ax, xlabel="whole-network participation ratio", ylabel=ylab, logy=True)
        # A log axis over less than a decade labels almost nothing by default.
        ax.yaxis.set_major_locator(FixedLocator(ticks))
        ax.yaxis.set_minor_locator(FixedLocator([]))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    # Annotations go bottom-left: the points occupy the top-left corner.
    # Top-right is the empty corner in both panels: high PR never pairs with a high ratio.
    axes[0].annotate("above the rule, the PR\nundercounts live directions", (0.97, 0.96),
                     xycoords="axes fraction", fontsize=8.5, color=W.INK2,
                     ha="right", va="top")
    axes[1].annotate("above the rule, small balls are\nhigher-dimensional than the cloud",
                     (0.97, 0.96), xycoords="axes fraction", fontsize=8.5,
                     color=W.INK2, ha="right", va="top")
    legend_right(fig)
    caption(fig, "Eight series, two very different connectivity axes, one monotone "
                 "curve each. Nothing here is about spatial structure as such: "
                 "alpha-stable weights with alpha = 1 sit on the same curve as the "
                 "spatial families, just not as far along it. The two diagnostics do not "
                 "turn over together — SVCA exceeds the PR below a "
                 "whole-network PR of roughly 600, while small balls only become "
                 "higher-dimensional than the cloud below roughly 200 — so "
                 "they are related but not the same statement. The practical reading is "
                 "that a LOW measured PR is the warning sign: once it drops into the "
                 "low hundreds the participation ratio stops being a count of active "
                 "directions and becomes a statement about how unevenly variance is "
                 "spread across them.")
    return fig, t


FIGURES = [
    ("01_landmarks", f01_landmarks),
    ("02_pr_above_onset", f02_pr_above),
    ("03_pr_between_landmarks", f03_pr_below),
    ("04_pr_at_top_rung", f04_pr_top),
    ("05_cov_over_corr_pr", f05_cov_corr),
    ("06_state_along_ladder", f06_state),
    ("07_driven_vs_autonomous", f07_driven),
    ("08_svca_reliable", f08_svca),
    ("09_pr_vs_svca", f09_pr_vs_svca),
    ("10_sdpr_vs_scale", f10_sdpr),
    ("11_subsampling", f11_subsample),
    ("12_correlation_dimension", f12_corrdim),
    ("13_measures_vs_pr", f13_vs_pr),
]


def title_page(pdf):
    from datetime import date
    fig = plt.figure(figsize=PAGE)
    fig.text(0.07, 0.70, "Eight connectivities, one ladder", fontsize=32,
             fontweight="bold", color=W.INK)
    fig.text(0.07, 0.625, "Five alpha-stable tail widths and three new weight families,\n"
             "compared on every metric in the corpus", fontsize=15, color=W.INK2,
             linespacing=1.5)
    fig.text(0.07, 0.40, f"RNN dynamics project  ·  {date.today().isoformat()}",
             fontsize=11, color=W.INK2)
    fig.text(0.07, 0.31,
             "1728 recordings  ·  8 series × 18 gain rungs × 6 realizations "
             "× 2 drives\n"
             "alpha-stable at N = 3000, new families at N = 3025; PR measured at M = 3000 "
             "on both\n"
             "every figure also written as a CSV of the values it plots",
             fontsize=11, color=W.INK2, linespacing=1.6)
    fig.add_artist(plt.Line2D([0.07, 0.42], [0.585, 0.585], color=C.COLOR["levy_1p50"],
                              lw=3))
    pdf.savefig(fig)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=OUT_DEFAULT)
    ap.add_argument("--dpi", type=int, default=170)
    args = ap.parse_args()
    out = os.path.abspath(args.out_dir)
    os.makedirs(out, exist_ok=True)
    D = load()

    with PdfPages(os.path.join(out, "comparison_all_families.pdf")) as pdf:
        title_page(pdf)
        for name, fn in FIGURES:
            fig, tbl = fn(D)
            if fig is None:
                print(f"  SKIP {name} (no data)")
                continue
            fig.savefig(os.path.join(out, name + ".png"), dpi=args.dpi)
            pdf.savefig(fig)
            plt.close(fig)
            if tbl is not None and len(tbl):
                tbl.to_csv(os.path.join(out, name + ".csv"), index=False)
            print(f"  wrote {name}.png" + ("  + .csv" if tbl is not None else ""))
    print("\nout: " + out)


if __name__ == "__main__":
    main()
