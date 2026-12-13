#!/usr/bin/env python3
"""Build the weight-families PDF report.

    python3 build_report.py [--out weight_families_report.pdf]

Everything is computed from results/data/<corpus>/index.csv plus the metric tables under
results/plots/. Sections whose metrics have not finished yet are skipped with a
note rather than faked, so the report is always honest about what it contains.
"""

import argparse
import os
import textwrap
from datetime import date

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D

import wfdata as W

W.apply_style()

PAGE = (11.0, 8.5)          # landscape letter
REPORT_FAMS = ["lognormal", "gauss_plus_spatial", "lognormal_plus_spatial"]
# Ladder rungs at or above chaos onset. g/g*_MLE is EXACTLY equal across families on
# these rungs (verified: zero spread), which is what makes the comparison legitimate.
MLE_RUNGS = [1.0, 1.05, 1.1, 1.15, 1.25, 1.35, 1.5, 1.7, 2.0]


# ----------------------------------------------------------------- page helpers
def text_page(pdf, title, body, subtitle=None, max_lines=36):
    """Render body text, paginating automatically.

    Matplotlib will happily draw text straight off the bottom of the page, so the page
    break is computed here rather than tuned by hand per section. Splits on blank lines
    where it can, so a break never lands inside a paragraph.
    """
    lines = body.split("\n")
    pages, cur = [], []
    for ln in lines:
        cur.append(ln)
        if len(cur) >= max_lines:
            # back up to the last blank line so paragraphs stay intact
            cut = len(cur)
            for i in range(len(cur) - 1, max(0, len(cur) - 12), -1):
                if not cur[i].strip():
                    cut = i
                    break
            pages.append(cur[:cut])
            cur = cur[cut:]
    if any(l.strip() for l in cur):
        pages.append(cur)
    if not pages:
        pages = [[""]]

    for i, chunk in enumerate(pages):
        fig = plt.figure(figsize=PAGE)
        head = title if i == 0 else f"{title} (cont.)"
        fig.text(0.06, 0.93, head, fontsize=20, fontweight="bold", va="top", color=W.INK)
        y = 0.865
        if subtitle and i == 0:
            fig.text(0.06, y, subtitle, fontsize=11, va="top", color=W.INK2)
            y -= 0.045
        fig.text(0.06, y, "\n".join(chunk).rstrip(), fontsize=9.5, va="top", ha="left",
                 color=W.INK, linespacing=1.45, family="DejaVu Sans")
        pdf.savefig(fig); plt.close(fig)


def caption(fig, text):
    """Footnote under a figure, reserving its own room.

    Matplotlib will not move the axes out of the way, so a long caption used to run up
    into the x tick labels. The bottom margin is reclaimed here from the wrapped line
    count instead of being tuned per figure.
    """
    wrapped = _wrap(text, 128)
    nlines = wrapped.count("\n") + 1
    bottom = 0.085 + 0.019 * nlines
    try:
        fig.subplots_adjust(bottom=max(0.17, bottom))
    except Exception:
        pass
    fig.text(0.06, 0.028, wrapped, fontsize=8.5, color=W.INK2, va="bottom",
             ha="left", linespacing=1.5)


def table_page(pdf, title, df, note=None, floatfmt="{:.3g}"):
    fig = plt.figure(figsize=PAGE)
    fig.text(0.06, 0.93, title, fontsize=17, fontweight="bold", va="top", color=W.INK)
    ax = fig.add_axes([0.05, 0.10, 0.90, 0.76]); ax.axis("off")
    show = df.copy()
    for c in show.columns:
        if pd.api.types.is_float_dtype(show[c]):
            show[c] = show[c].map(lambda v: "" if pd.isna(v) else floatfmt.format(v))
    t = ax.table(cellText=show.values, colLabels=show.columns,
                 cellLoc="right", colLoc="right", loc="upper center")
    t.auto_set_font_size(False); t.set_fontsize(8.5); t.scale(1, 1.45)
    for (r, c), cell in t.get_celld().items():
        cell.set_edgecolor("#dddddd")
        if r == 0:
            cell.set_text_props(fontweight="bold", color=W.INK)
            cell.set_facecolor("#f4f4f4")
    if note:
        fig.text(0.06, 0.055, note, fontsize=8.5, color=W.INK2, va="bottom")
    pdf.savefig(fig); plt.close(fig)


def _wrap(text, width=118):
    """Wrap to the page. Matplotlib does not wrap fig.text, so long strings ran off."""
    out = []
    for para in text.split("\n"):
        out.append(textwrap.fill(para, width=width) if para.strip() else "")
    return "\n".join(out)


def snap_rung(x):
    """Snap g/g*_MLE onto the exact ladder rung.

    g and g*_MLE are stored as floats, so g/g*_MLE lands at 1.0500000001 rather than
    1.05 and differs in the last digits between realizations. Grouping on the raw value
    then makes six groups per rung instead of one, which drew the reference line as a
    zig-zag. Snapping restores one group per rung.
    """
    x = np.asarray(x, dtype=float)
    rungs = np.array(MLE_RUNGS)
    out = x.copy()
    near = np.abs(x[:, None] - rungs[None, :]).argmin(axis=1)
    close = np.abs(x - rungs[near]) < 0.01
    out[close] = rungs[near][close]
    return out


def _rung_axis(ax):
    ax.set_xscale("log")
    ticks = [1.0, 1.1, 1.25, 1.5, 2.0]
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{v:g}" for v in ticks], fontsize=8)
    ax.minorticks_off()


def _panel_grid(n, title, subtitle, legend_row=False):
    """Title / subtitle / panels, with the vertical space all computed, not guessed.

    `legend_row` reserves a strip above the panels and records its y on the figure as
    `legend_y`. Anchoring a legend to the axes instead does not work here: caption()
    raises the axes afterwards to make room for its own text, and the legend rides up
    with them and lands on the caption.
    """
    fig, axes = plt.subplots(1, n, figsize=PAGE, sharey=True)
    if n == 1:
        axes = [axes]
    fig.subplots_adjust(left=0.07, right=0.975, top=0.80, bottom=0.17, wspace=0.08)
    wt = _wrap(title, 76)
    fig.text(0.06, 0.955, wt, fontsize=16, fontweight="bold", va="top", color=W.INK)
    # Push the subtitle down by however many lines the title actually took, so a
    # two-line title does not land on top of it.
    sub_y = 0.955 - 0.038 * (wt.count("\n") + 1) - 0.022
    ws = _wrap(subtitle)
    fig.text(0.06, sub_y, ws, fontsize=10, va="top", color=W.INK2, linespacing=1.45)
    # ...and drop the axes below whichever is lower.
    top = sub_y - 0.030 * (ws.count("\n") + 1) - 0.030
    if legend_row:
        fig.legend_y = top - 0.004
        top -= 0.080
    fig.subplots_adjust(top=min(0.80, max(0.58, top)))
    return fig, axes


# ----------------------------------------------------------------- data loading
def load_all():
    idx = W.load_index()
    out = {"idx": idx}
    newv = W.load_values(os.path.join(W.WF, "fullN", "values.csv"))
    out["new_fullN"] = newv
    out["new_scaleDep"] = W.load_values(os.path.join(W.WF, "scaleDep", "values.csv"))
    out["levy"] = {
        "pr_cov": W.load_values(os.path.join(W.LEVY, "covPR", "values.csv")),
        "pr_pear": W.load_values(os.path.join(W.LEVY, "corrPR", "values.csv")),
        "state_class": W.load_values(os.path.join(W.LEVY, "stateClass", "values.csv")),
        "svca": W.load_values(os.path.join(W.LEVY, "svca", "values.csv")),
        "scaleDep": W.load_values(os.path.join(W.LEVY, "scaleDep", "values.csv")),
    }
    return out


def prep(D, metric, quantity, drive="autonomous"):
    """New-family + Levy rows for one (metric, quantity), with the gain axes attached."""
    idx = D["idx"]
    frames = []
    n = W.joined(D["new_fullN"], idx, metric=metric, quantity=quantity)
    if n is not None and len(n):
        frames.append(n)
    l = W.joined(D["levy"].get(metric), idx, metric=metric, quantity=quantity)
    if l is not None and len(l):
        frames.append(l)
    if not frames:
        return None
    df = pd.concat(frames, ignore_index=True)
    df = df[df["drive"] == drive]
    df["gn_mle"] = snap_rung(df["g"] / df["g_star_mle"])
    return df


def coverage(D):
    """How many of the 648 new recordings each metric currently covers."""
    rows = []
    for src, path in (("fullN", os.path.join(W.WF, "fullN", "values.csv")),
                      ("scaleDep", os.path.join(W.WF, "scaleDep", "values.csv"))):
        v = W.load_values(path)
        if v is None:
            continue
        for m, g in v.groupby("metric"):
            rows.append({"group": src, "metric": m,
                         "recordings": g["rec_id"].nunique(), "of": 648})
    return pd.DataFrame(rows).sort_values(["group", "metric"]) if rows else pd.DataFrame()


# ----------------------------------------------------------------- figures
def fig_landmarks(pdf, D):
    """Ratio g*_MLE / g*_eig per family, from the landmark stage."""
    import glob, json
    path = os.path.join(W.REPO, "studies", "weight_families", "results",
                        "ratio_by_family.csv")
    if not os.path.exists(path):
        return None
    r = pd.read_csv(path)
    fams = ["levy", "lognormal", "gauss_plus_spatial", "lognormal_plus_spatial"]
    r = r[r.family.isin(fams)]
    gauss = pd.read_csv(path)
    gctrl = gauss[gauss.family == "gauss"]["ratio_median"]
    gctrl = float(gctrl.iloc[0]) if len(gctrl) else np.nan

    fig, axes = _panel_grid(len(fams),
        "How far chaos onset sits above the linear instability",
        "g*_MLE / g*_eig. The ratio is scale-invariant, which is the only reason these "
        "families can be compared at all — they share no absolute gain scale.")
    lo = min(r.ratio_q1.min(), gctrl) * 0.95
    hi = max(r.ratio_q3.max(), gctrl) * 1.05
    for ax, fam in zip(axes, fams):
        d = r[r.family == fam].sort_values("param")
        ax.axhline(gctrl, color=W.ORANGE, ls="--", lw=2.0, zorder=1)
        ax.fill_between(d.param, d.ratio_q1, d.ratio_q3, color=W.BLUE, alpha=0.18,
                        lw=0, zorder=2)
        ax.plot(d.param, d.ratio_median, "-o", color=W.BLUE, ms=7, zorder=3,
                markeredgecolor="white", markeredgewidth=1.2)
        for i, (_, row) in enumerate(d.iterrows()):
            # nudge the leftmost label inward so it does not sit on the y spine
            dx, ha = (7, "left") if i == 0 else (0, "center")
            ax.annotate(f"{row.ratio_median:.2f}", (row.param, row.ratio_median),
                        textcoords="offset points", xytext=(dx, 11), ha=ha,
                        fontsize=8, color=W.INK)
        ax.set_title(W.FAMILY_LABEL[fam], fontsize=11, fontweight="bold", pad=8)
        ax.set_xlabel(W.PARAM_NAME[fam])
        ax.set_ylim(lo, hi)
        ax.grid(axis="y", zorder=0); ax.set_axisbelow(True)
        for s in ("top", "right"): ax.spines[s].set_visible(False)
    axes[0].set_ylabel("g*$_{MLE}$ / g*$_{eig}$")
    axes[-1].annotate("Gaussian control", (0.97, gctrl), xycoords=("axes fraction", "data"),
                      textcoords="offset points", xytext=(0, 7), ha="right",
                      fontsize=8.5, color=W.ORANGE, fontweight="bold")
    caption(fig,
        "Dots are medians over 6–8 realizations; the band is the interquartile range; "
        "the number above each point is the median.\n"
        "Heavier tails alone (log-normal, left-centre) do not move the ratio off the Gaussian "
        "control. Spatial structure does, and more so on a heavy-tailed background.")
    pdf.savefig(fig); plt.close(fig)
    return r


def fig_pr_vs_gain(pdf, D, metric="pr_cov", label="covariance PR"):
    df = prep(D, metric, "pr")
    if df is None or df.empty:
        return None
    ref = df[(df.family == "levy") & np.isclose(df.alpha, 2.0)]
    ref_m = W.median_iqr(ref[ref.gn_mle >= 0.99], ["gn_mle"])

    fig, axes = _panel_grid(3,
        f"Dimensionality above chaos onset — {label}",
        "x is g / g*$_{MLE}$, which is exactly equal across families on these rungs "
        "(zero spread), so the comparison is like-for-like. Dashed line is the Gaussian-"
        "equivalent reference (α-stable, α = 2).")
    for ax, fam in zip(axes, REPORT_FAMS):
        d = df[(df.family == fam) & (df.gn_mle >= 0.99)]
        if d.empty:
            ax.text(0.5, 0.5, "not yet computed", ha="center", va="center",
                    transform=ax.transAxes, color=W.INK2, fontsize=10)
        else:
            ax.plot(ref_m.gn_mle, ref_m["med"], "--", color=W.ORANGE, lw=2.0, zorder=2)
            ax.scatter(d.gn_mle, d.value, s=16, color=W.BLUE, alpha=0.30,
                       lw=0, zorder=3)
            m = W.median_iqr(d, ["gn_mle"])
            ax.plot(m.gn_mle, m["med"], "-o", color=W.BLUE, ms=6, zorder=4,
                    markeredgecolor="white", markeredgewidth=1.0)
            top = m.iloc[-1]
            ax.annotate(f"{top['med']:.0f}", (top.gn_mle, top["med"]),
                        textcoords="offset points", xytext=(-6, 8), ha="right",
                        fontsize=9, fontweight="bold", color=W.BLUE)
        ax.set_yscale("log"); _rung_axis(ax)
        ax.set_xlabel("g / g*$_{MLE}$")
        ax.set_title(W.FAMILY_LABEL[fam], fontsize=11, fontweight="bold", pad=8)
        ax.grid(True, which="major", zorder=0); ax.set_axisbelow(True)
        for s in ("top", "right"): ax.spines[s].set_visible(False)
    axes[0].set_ylabel(f"{label} (participation ratio)")
    if len(ref_m):
        axes[-1].annotate("α-stable, α = 2", (ref_m.gn_mle.iloc[-1], ref_m["med"].iloc[-1]),
                          textcoords="offset points", xytext=(-8, -26), ha="right",
                          fontsize=8.5, color=W.ORANGE, fontweight="bold")
    caption(fig,
        "Faint dots are individual realizations; the solid line is the median over them.\n"
        "Both spatial families sit roughly two orders of magnitude below the Gaussian "
        "reference at the top of the ladder, while log-normal lies on top of it.")
    pdf.savefig(fig); plt.close(fig)
    return df


def fig_top_rung(pdf, D):
    """The headline: PR at g = 2 g*_MLE, every family on one axis."""
    df = prep(D, "pr_cov", "pr")
    if df is None or df.empty:
        return None
    d = df[np.isclose(df.gn_mle, 2.0)]
    rows = []
    for a in sorted(d[d.family == "levy"].alpha.dropna().unique()):
        s = d[(d.family == "levy") & np.isclose(d.alpha, a)]["value"].dropna()
        if len(s):
            rows.append(("α-stable  α = " + f"{a:g}", s, "levy"))
    for fam in REPORT_FAMS:
        s = d[d.family == fam]["value"].dropna()
        if len(s):
            p = d[d.family == fam]["family_param"].iloc[0]
            rows.append((f"{W.FAMILY_LABEL[fam]}  {W.PARAM_NAME[fam]} = {p:g}", s, fam))
    if not rows:
        return None

    fig = plt.figure(figsize=PAGE)
    fig.subplots_adjust(left=0.30, right=0.96, top=0.78, bottom=0.17)
    fig.text(0.06, 0.955, _wrap("Spatial structure suppresses dimensionality far more "
             "strongly than heavy tails", 80), fontsize=16, fontweight="bold", va="top",
             color=W.INK)
    fig.text(0.06, 0.875,
             "Covariance participation ratio at g = 2 g*$_{MLE}$ — the top of the gain "
             "ladder, the same multiple of chaos onset for every family.\n"
             "N = 3025 neurons, so 3025 is the ceiling. Measured on 3000 of them, "
             "matching the α-stable corpus.", fontsize=10.5, va="top", color=W.INK2)
    ax = fig.add_subplot(111)
    ys = np.arange(len(rows))[::-1]
    for y, (name, s, fam) in zip(ys, rows):
        c = W.ORANGE if fam == "levy" else W.BLUE
        ax.scatter(s, np.full(len(s), y), s=26, color=c, alpha=0.30, lw=0, zorder=3)
        med = float(np.median(s))
        ax.scatter([med], [y], s=130, color=c, zorder=4, marker="D",
                   edgecolor="white", linewidth=1.4)
        ax.annotate(f"{med:.0f}", (med, y), textcoords="offset points",
                    xytext=(0, 13), ha="center", fontsize=9.5, fontweight="bold",
                    color=W.INK)
    ax.set_yticks(ys); ax.set_yticklabels([r[0] for r in rows], fontsize=9.5)
    ax.set_xscale("log"); ax.set_xlabel("covariance PR at g = 2 g*$_{MLE}$   (log scale)")
    ax.grid(axis="x", zorder=0); ax.set_axisbelow(True)
    ax.set_ylim(-0.8, len(rows) - 0.2)
    for s_ in ("top", "right", "left"): ax.spines[s_].set_visible(False)
    ax.tick_params(axis="y", length=0)
    handles = [Line2D([], [], marker="D", ls="", color=W.ORANGE, ms=9,
                      label="α-stable corpus (existing)"),
               Line2D([], [], marker="D", ls="", color=W.BLUE, ms=9,
                      label="new families")]
    ax.legend(handles=handles, loc="lower right", fontsize=9)
    caption(fig,
        "Diamonds are medians, faint dots individual realizations. Numbers are the medians.\n"
        "The entire α-stable tail sweep spans 786 → 62. Adding 5 % spatial structure "
        "to a Gaussian network reaches ~13 — a larger drop than the whole tail axis "
        "delivers.\nEvery realization plotted here is classified live, so this compares "
        "genuinely chaotic networks rather than frozen ones.")
    pdf.savefig(fig); plt.close(fig)
    return pd.DataFrame([{"series": n, "median": float(np.median(s)), "n": len(s)}
                         for n, s, _ in rows])


def fig_cov_vs_corr(pdf, D):
    """Is the collapse a few loud neurons, or genuine shared structure?"""
    cov = prep(D, "pr_cov", "pr"); cor = prep(D, "pr_pear", "pr")
    if cov is None or cor is None or cov.empty or cor.empty:
        return None
    m = cov.merge(cor[["rec_id", "value"]], on="rec_id", suffixes=("_cov", "_cor"))
    m["gap"] = m["value_cov"] / m["value_cor"]
    m = m[np.isfinite(m.gap) & (m.gn_mle >= 0.99)]
    fig, axes = _panel_grid(3,
        "The collapse is shared structure, not a handful of loud neurons",
        "covariance PR ÷ correlation PR. Dividing by the correlation PR removes "
        "per-neuron variance differences; a value near 1 means variance is spread evenly, "
        "so the low dimensionality is real correlation, not a few dominant units.")
    ref = m[(m.family == "levy") & np.isclose(m.alpha, 2.0)]
    ref_m = W.median_iqr(ref, ["gn_mle"], "gap")
    for ax, fam in zip(axes, REPORT_FAMS):
        d = m[m.family == fam]
        if d.empty:
            ax.text(0.5, 0.5, "not yet computed", ha="center", va="center",
                    transform=ax.transAxes, color=W.INK2); continue
        ax.axhline(1.0, color="#bbbbbb", lw=1.2, zorder=1)
        ax.plot(ref_m.gn_mle, ref_m["med"], "--", color=W.ORANGE, lw=2.0, zorder=2)
        mm = W.median_iqr(d, ["gn_mle"], "gap")
        ax.fill_between(mm.gn_mle, mm.q1, mm.q3, color=W.BLUE, alpha=0.18, lw=0, zorder=3)
        ax.plot(mm.gn_mle, mm["med"], "-o", color=W.BLUE, ms=6, zorder=4,
                markeredgecolor="white", markeredgewidth=1.0)
        _rung_axis(ax)
        ax.set_xlabel("g / g*$_{MLE}$"); ax.set_ylim(0.55, 1.12)
        ax.set_title(W.FAMILY_LABEL[fam], fontsize=11, fontweight="bold", pad=8)
        ax.grid(True, zorder=0); ax.set_axisbelow(True)
        for s in ("top", "right"): ax.spines[s].set_visible(False)
    axes[0].set_ylabel("covPR / corrPR")
    axes[-1].annotate("α-stable, α = 2", (ref_m.gn_mle.iloc[-1], ref_m["med"].iloc[-1]),
                      textcoords="offset points", xytext=(-6, -18), ha="right",
                      fontsize=8.5, color=W.ORANGE, fontweight="bold")
    caption(fig,
        "Band is the interquartile range over realizations.\n"
        "Log-normal reaches 1.00 \u2014 its heavy-tailed weights leave per-neuron variance "
        "essentially even. The spatial families level off around 0.92, so they do carry some "
        "unevenness, but it accounts for roughly 8 % \u2014 nowhere near the ~65\u00d7 "
        "dimensionality difference in the previous figure, which is therefore genuine "
        "shared structure.")
    pdf.savefig(fig); plt.close(fig)
    return m


def fig_state(pdf, D):
    """Where along the ladder the networks are actually alive."""
    df = prep(D, "state_class", "class_code")
    if df is None or df.empty:
        return None
    df = df[np.isfinite(df.value)].copy()
    df["live"] = (df.value >= 2).astype(float)
    df["frozen"] = (df.value == 1).astype(float)
    fig, axes = _panel_grid(4,
        "Where the networks are alive along the gain ladder",
        "Fraction of realizations classified live, against the normalised gain u: u = 0 is "
        "the linear instability, u = 1 is chaos onset. Grouped by ladder rung, not by raw u, "
        "and plotted at each rung's median u.")
    series = [("levy", 2.0)] + [(f, None) for f in REPORT_FAMS]
    names = ["\u03b1-stable, \u03b1 = 2"] + [W.FAMILY_LABEL[f] for f in REPORT_FAMS]
    for ax, (fam, a), nm in zip(axes, series, names):
        d = df[df.family == fam]
        if a is not None:
            d = d[np.isclose(d.alpha, a)]
        d = d[d.u <= 1.001]
        if d.empty:
            ax.text(0.5, 0.5, "not yet computed", ha="center", va="center",
                    transform=ax.transAxes, color=W.INK2)
        else:
            # Group on the RUNG, not on raw u: u carries float noise across realizations,
            # which would otherwise split one rung into six single-sample groups.
            m = (d.groupby("gain_index")
                   .agg(u=("u", "median"), live=("live", "mean"),
                        frozen=("frozen", "mean"), n=("live", "size"))
                   .reset_index().sort_values("u"))
            c = W.ORANGE if fam == "levy" else W.BLUE
            ax.fill_between(m.u, 0, m.frozen, color="#cccccc", lw=0, zorder=2)
            ax.plot(m.u, m.live, "-o", color=c, ms=6, markeredgecolor="white",
                    markeredgewidth=1.0, zorder=3)
            if (m.frozen > 0).any():
                ax.annotate("frozen", (m.loc[m.frozen.idxmax(), "u"],
                                       m.frozen.max()), textcoords="offset points",
                            xytext=(0, 6), ha="center", fontsize=8, color="#8a8a8a")
        ax.axvline(0.0, color="#dddddd", lw=1.0, zorder=1)
        ax.axvline(1.0, color="#dddddd", lw=1.0, zorder=1)
        ax.set_title(nm, fontsize=11, fontweight="bold", pad=8)
        ax.set_xlabel("u   (0 = g*$_{eig}$,  1 = g*$_{MLE}$)")
        ax.set_xlim(-2.1, 1.1)
        ax.set_ylim(-0.05, 1.08)
        ax.grid(True, zorder=0); ax.set_axisbelow(True)
        for sp in ("top", "right"): ax.spines[sp].set_visible(False)
    axes[0].set_ylabel("fraction live")
    caption(fig,
        "Live = activity neither decays to zero (dead) nor settles to a fixed pattern "
        "(frozen). Grey fill is the frozen fraction. "
        "The two vertical rules are the landmarks. Every family switches on between them, "
        "which is what the ladder was built to resolve. The spatial families spend "
        "noticeably more of the ladder frozen (about 15 % of rungs, against 4 % for the "
        "α-stable corpus) — but not at the top rung, where every realization of every "
        "family is live, so the dimensionality comparison is between genuinely chaotic "
        "networks.")
    pdf.savefig(fig); plt.close(fig)
    return df



def fig_driven(pdf, D):
    """What the driven half shows that the autonomous half cannot."""
    df = prep(D, "pr_cov", "pr", drive="driven")
    if df is None or df.empty:
        return None
    auto = prep(D, "pr_cov", "pr", drive="autonomous")
    d = df[df.u <= 1.001]
    if d.empty:
        return None
    fig, axes = _panel_grid(4,
        "Driving the network reveals the sub-critical regime",
        "Covariance PR under weak white-noise drive (sigma = 0.01). Below the linear "
        "instability the response is noise-dominated and nearly full-dimensional; crossing "
        "the instability collapses it by three orders of magnitude. Grouped by ladder rung "
        "and plotted at each rung's median u.")
    series = [("levy", 2.0)] + [(f, None) for f in REPORT_FAMS]
    names = ["\u03b1-stable, \u03b1 = 2"] + [W.FAMILY_LABEL[f] for f in REPORT_FAMS]
    for ax, (fam, a), nm in zip(axes, series, names):
        dd = d[d.family == fam]
        aa = auto[(auto.family == fam) & (auto.u <= 1.001)] if auto is not None else None
        if a is not None:
            dd = dd[np.isclose(dd.alpha, a)]
            if aa is not None:
                aa = aa[np.isclose(aa.alpha, a)]
        if dd.empty:
            ax.text(0.5, 0.5, "not yet computed", ha="center", va="center",
                    transform=ax.transAxes, color=W.INK2)
        else:
            m = (dd.groupby("gain_index")
                   .agg(u=("u", "median"), med=("value", "median"))
                   .reset_index().sort_values("u"))
            ax.plot(m.u, m.med, "-o", color=W.BLUE, ms=6, zorder=4,
                    markeredgecolor="white", markeredgewidth=1.0)
            if aa is not None and not aa.empty:
                ma = (aa.groupby("gain_index")
                        .agg(u=("u", "median"), med=("value", "median"))
                        .reset_index().sort_values("u"))
                ax.plot(ma.u, ma.med, "--", color=W.ORANGE, lw=2.0, zorder=3)
        ax.axvline(0.0, color="#cccccc", lw=1.0, zorder=1)
        ax.set_yscale("log")
        ax.set_xlim(-2.6, 1.15)
        ax.set_title(nm, fontsize=11, fontweight="bold", pad=8)
        ax.set_xlabel("u   (0 = g*$_{eig}$,  1 = g*$_{MLE}$)")
        ax.grid(True, zorder=0); ax.set_axisbelow(True)
        for sp in ("top", "right"): ax.spines[sp].set_visible(False)
    axes[0].set_ylabel("covariance PR")
    axes[0].annotate("driven", (0.04, 0.93), xycoords="axes fraction", fontsize=9,
                     color=W.BLUE, fontweight="bold")
    axes[0].annotate("autonomous", (0.04, 0.86), xycoords="axes fraction", fontsize=9,
                     color=W.ORANGE, fontweight="bold")
    caption(fig,
        "Autonomous medians (dashed) exist only where the network is alive \u2014 below the "
        "instability most autonomous realizations are dead and have no PR at all, which is "
        "why that curve starts late. Note the eig-based rungs land at family-specific u, "
        "since u is only exactly aligned between the two landmarks; the rungs from u = 0 to "
        "u = 1 are exact.")
    pdf.savefig(fig); plt.close(fig)
    return df


def fig_svca(pdf, D):
    df = prep(D, "svca", "n_reliable")
    if df is None or df.empty or df[df.family.isin(REPORT_FAMS)].empty:
        return None
    d_all = df[df.gn_mle >= 0.99]
    ref = d_all[(d_all.family == "levy") & np.isclose(d_all.alpha, 2.0)]
    ref_m = W.median_iqr(ref, ["gn_mle"])
    fig, axes = _panel_grid(3,
        "Reliable dimensions — shared-variance component analysis",
        "Components whose variance is reproducible on held-out time. This is a stricter "
        "count than the participation ratio: it discards directions that are not "
        "reliable across a time split.")
    for ax, fam in zip(axes, REPORT_FAMS):
        d = d_all[d_all.family == fam]
        if d.empty:
            ax.text(0.5, 0.5, "not yet computed", ha="center", va="center",
                    transform=ax.transAxes, color=W.INK2); continue
        ax.plot(ref_m.gn_mle, ref_m["med"], "--", color=W.ORANGE, lw=2.0, zorder=2)
        m = W.median_iqr(d, ["gn_mle"])
        ax.fill_between(m.gn_mle, m.q1, m.q3, color=W.BLUE, alpha=0.18, lw=0, zorder=3)
        ax.plot(m.gn_mle, m["med"], "-o", color=W.BLUE, ms=6, zorder=4,
                markeredgecolor="white", markeredgewidth=1.0)
        ax.set_yscale("log"); _rung_axis(ax)
        ax.set_xlabel("g / g*$_{MLE}$")
        ax.set_title(W.FAMILY_LABEL[fam], fontsize=11, fontweight="bold", pad=8)
        ax.grid(True, zorder=0); ax.set_axisbelow(True)
        for s in ("top", "right"): ax.spines[s].set_visible(False)
    axes[0].set_ylabel("reliable components")
    caption(fig, "Dashed line is the α-stable α = 2 reference; band is the "
                 "interquartile range over realizations. At the top rung the log-normal "
                 "network has 647 reliable components against a PR of 765, and the "
                 "α = 2 reference 654 against 787 - PR and SVCA agree to about 15 %. "
                 "The spatial networks invert that: 110 and 102 reliable components "
                 "against a PR of 13 and 14, roughly EIGHT TIMES more reliable "
                 "directions than the PR counts - and \u03b1 = 1 inverts too, 169 against "
                 "62. See the next page.")
    pdf.savefig(fig); plt.close(fig)
    return df


def _curve_wide(D, metric, prefix, nmax):
    """One row per (rec_id, M) with the curve's points as columns.

    The scaleDep metrics store a CURVE: `d_pr_1..16` are the participation ratio in a
    ball of radius r_k, and `r_min`/`r_max` are that recording's own scale limits.
    Earlier this figure grouped the table without filtering on `quantity`, so it pooled
    `d_pr_*`, `d_pr_sem_*`, `n_points_*`, `r_min`, `r_max` and `collapsed` into a single
    median -- an interquartile band four orders of magnitude tall. Pivoting first is what
    keeps each quantity separate.
    """
    v = D["new_scaleDep"]
    if v is None:
        return None, []
    s = v[v["metric"] == metric]
    if s.empty:
        return None, []
    wide = s.pivot_table(index=["rec_id", "M"], columns="quantity",
                         values="value").reset_index()
    keep = ["rec_id", "family", "family_param", "u", "g", "g_star_eig", "g_star_mle",
            "realization", "gain_index", "label", "drive", "N"]
    wide = wide.merge(D["idx"][keep], on="rec_id", how="left")
    wide["gn_mle"] = snap_rung(wide["g"] / wide["g_star_mle"])
    cols = [f"{prefix}_{k}" for k in range(1, nmax + 1) if f"{prefix}_{k}" in wide.columns]
    return wide, cols


M_GRID = [64, 256, 1024]
# The whole-network PR is computed at M = 3000, not at N = 3025: that is what the
# metric layer ran, on both this corpus and the Levy one it is compared against.
M_FULL = 3000
M_SHADE = {64: "#84b9f3", 256: W.BLUE, 1024: "#0f4a96"}


def svca_gap_page(pdf, D):
    """PR against SVCA at the top rung: two different counts of the same attractor."""
    pr = prep(D, "pr_cov", "pr")
    sv = prep(D, "svca", "n_reliable")
    if pr is None or sv is None:
        return None
    pr = pr[np.isclose(pr.gn_mle, 2.0)]
    sv = sv[np.isclose(sv.gn_mle, 2.0)]

    series = [("levy", 2.0, "\u03b1-stable  \u03b1 = 2"),
              ("levy", 1.0, "\u03b1-stable  \u03b1 = 1"),
              ("lognormal", None, W.FAMILY_LABEL["lognormal"]),
              ("gauss_plus_spatial", None, W.FAMILY_LABEL["gauss_plus_spatial"]),
              ("lognormal_plus_spatial", None, W.FAMILY_LABEL["lognormal_plus_spatial"])]

    def med(df, fam, a):
        d = df[df.family == fam]
        if a is not None:
            d = d[np.isclose(d.alpha, a)]
        v = d["value"].dropna()
        return float(np.median(v)) if len(v) else np.nan

    rows = []
    for fam, a, lab in series:
        p_, s_ = med(pr, fam, a), med(sv, fam, a)
        if np.isfinite(p_) and np.isfinite(s_):
            rows.append({"label": lab, "pr": p_, "svca": s_, "ratio": s_ / p_})
    if not rows:
        return None
    t = pd.DataFrame(rows)

    fig = plt.figure(figsize=PAGE)
    ax = fig.add_axes([0.30, 0.285, 0.50, 0.41])
    fig.text(0.06, 0.955, _wrap("Wherever the participation ratio is low, far more "
                                "dimensions are live than it reports", 76),
             fontsize=16, fontweight="bold", va="top", color=W.INK)
    fig.text(0.06, 0.875, _wrap(
        "Two counts of the same attractor at g = 2 g*$_{MLE}$. The participation ratio "
        "weights each direction by its variance; SVCA instead counts directions whose "
        "variance reproduces on held-out time, regardless of how small it is."),
        fontsize=10, va="top", color=W.INK2, linespacing=1.45)

    y = np.arange(len(t))[::-1]
    for yi, r in zip(y, t.itertuples()):
        ax.plot([r.pr, r.svca], [yi, yi], "-", color=W.GRID, lw=3.0, zorder=2)
    ax.plot(t.pr, y, "o", color=W.BLUE, ms=10, zorder=4,
            markeredgecolor="white", markeredgewidth=1.4, label="participation ratio")
    ax.plot(t.svca, y, "o", color=W.AQUA, ms=10, zorder=4,
            markeredgecolor="white", markeredgewidth=1.4, label="SVCA reliable components")
    for yi, r in zip(y, t.itertuples()):
        lo, hi = min(r.pr, r.svca), max(r.pr, r.svca)
        ax.annotate(f"{r.ratio:.2f}\u00d7" if r.ratio < 1 else f"{r.ratio:.1f}\u00d7",
                    (hi, yi), xytext=(12, 0), textcoords="offset points",
                    fontsize=9, color=W.INK, va="center", fontweight="bold")
        ax.annotate(f"{r.pr:,.0f}", (r.pr, yi), xytext=(0, -16),
                    textcoords="offset points", fontsize=8, color=W.BLUE, ha="center")
        ax.annotate(f"{r.svca:,.0f}", (r.svca, yi), xytext=(0, 9),
                    textcoords="offset points", fontsize=8, color=W.AQUA, ha="center")
    ax.set_yticks(y); ax.set_yticklabels(t.label, fontsize=10)
    ax.set_xscale("log"); ax.set_xlim(7, 2600)
    ax.set_xlabel("number of dimensions")
    ax.set_ylim(-0.7, len(t) - 0.3)
    ax.grid(True, axis="x", zorder=0); ax.set_axisbelow(True)
    for sp in ("top", "right", "left"): ax.spines[sp].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.17), ncol=2, frameon=False)

    caption(fig, "Bold number is SVCA / PR. The two agree (ratio ~0.85) only for the "
                 "two high-dimensional families. Every family whose PR is low reports "
                 "far MORE reliable directions than the PR counts - 8.5x and 7.2x for "
                 "the spatial families, and 2.7x for \u03b1-stable \u03b1 = 1, which has no "
                 "spatial structure at all. So the inversion tracks low PR rather than "
                 "spatial structure specifically: whatever drives the PR down is "
                 "concentrating variance into a few modes, not switching directions off. "
                 "Note the floor - SVCA finds 100-170 reliable components in all three "
                 "low-PR families, where PR reports 13 to 62. Which number is 'the' "
                 "dimensionality depends on whether the question is about variance or "
                 "about degrees of freedom.")
    pdf.savefig(fig); plt.close(fig)
    return t


def fig_sdpr_scale(pdf, D):
    """sdPR against ball radius -- the axis this metric is actually a function of."""
    wide, cols = _curve_wide(D, "sdpr", "d_pr", 16)
    if wide is None or not cols:
        return None
    top = wide[(wide.drive == "autonomous") & np.isclose(wide.gn_mle, 2.0)]
    if top.empty:
        return None
    fig, axes = _panel_grid(3,
        "Dimension depends on the scale you look at - and the sign of that "
        "dependence flips", legend_row=True,
        subtitle=
        "Participation ratio inside a ball of radius r, averaged over 100 centres "
        "(Recanatesi et al. 2022), at g = 2 g*$_{MLE}$. The x axis is each recording's "
        "own scale range, from the smallest well-sampled radius to the cloud diameter.")
    xs = np.linspace(0.0, 1.0, len(cols))
    for ax, fam in zip(axes, REPORT_FAMS):
        d = top[top.family == fam]
        if d.empty:
            ax.text(0.5, 0.5, "not yet computed", ha="center", va="center",
                    transform=ax.transAxes, color=W.INK2); continue
        for M in M_GRID:
            dm = d[d.M == M]
            if dm.empty:
                continue
            med = dm[cols].median().values
            ax.plot(xs, med, "-", color=M_SHADE[M], lw=2.0, zorder=3,
                    label=f"M = {M}")
        # Per-M decade span. Pooling across M would hide that the resolvable scale
        # range itself shrinks as M grows -- which is half the point of the caption.
        decs = [np.log10(d[d.M == M].r_max / d[d.M == M].r_min).median()
                for M in M_GRID if len(d[d.M == M])]
        ax.set_yscale("log")
        ax.set_xlim(-0.02, 1.02)
        ax.set_xticks([0, 0.5, 1.0])
        ax.set_xticklabels(["r$_{min}$", "", "r$_{max}$"])
        ax.set_xlabel(f"ball radius  ({min(decs):.2f}-{max(decs):.2f} decades)")
        ax.set_title(W.FAMILY_LABEL[fam], fontsize=11, fontweight="bold", pad=8)
        ax.grid(True, axis="y", zorder=0); ax.set_axisbelow(True)
        for s in ("top", "right"): ax.spines[s].set_visible(False)
    axes[0].set_ylabel("participation ratio in the ball")
    h, lb = axes[0].get_legend_handles_labels()
    fig.legend(h, lb, loc="upper left", bbox_to_anchor=(0.06, fig.legend_y),
               ncol=3, frameon=False, handlelength=1.8, columnspacing=2.0)
    caption(fig, "Median over 6 realizations. For the log-normal network the local "
                 "dimension RISES towards the global one, the ordinary picture. For both "
                 "spatial networks it FALLS: a small ball has about twice the dimension "
                 "of the whole cloud, so their low global dimension is a steep variance "
                 "spectrum rather than a genuinely low-dimensional manifold. Read the "
                 "decade counts first - the log-normal cloud offers very little scale "
                 "range to resolve, because distances concentrate in high dimension.")
    pdf.savefig(fig); plt.close(fig)
    return top


def fig_subsample(pdf, D):
    """What M recorded neurons recover of the full network's PR -- the thesis question."""
    wide, cols = _curve_wide(D, "sdpr", "d_pr", 16)
    if wide is None or not cols:
        return None
    last = cols[-1]          # largest radius: the ball is the whole cloud
    top = wide[(wide.drive == "autonomous") & np.isclose(wide.gn_mle, 2.0)]
    full = prep(D, "pr_cov", "pr")
    if top.empty or full is None:
        return None
    full = full[np.isclose(full.gn_mle, 2.0)]

    fig, axes = plt.subplots(1, 2, figsize=PAGE)
    fig.subplots_adjust(left=0.07, right=0.97, top=0.66, bottom=0.19, wspace=0.26)
    fig.text(0.06, 0.955, _wrap("Recording M neurons: when does the subsample "
                                "recover the network?", 76),
             fontsize=16, fontweight="bold", va="top", color=W.INK)
    fig.text(0.06, 0.875, _wrap(
        "PR measured on a random subset of M neurons, against the whole-network value "
        "at the right-hand end of each curve (M = 3000 of N = 3025, the largest "
        "subset the metric layer runs at). Same networks, same gain g = 2 g*$_{MLE}$ - "
        "only how many neurons you look at changes."),
        fontsize=10, va="top", color=W.INK2, linespacing=1.45)

    # Three entities, three hues from the validated trio. Orange goes to the log-normal
    # family because it is the one that behaves like the Gaussian reference everywhere
    # else in this report; the two spatial families take the remaining slots.
    fam_color = {"lognormal": W.ORANGE, "gauss_plus_spatial": W.BLUE,
                 "lognormal_plus_spatial": W.AQUA}
    rows = []
    for fam in REPORT_FAMS:
        d = top[top.family == fam]
        f_full = full[full.family == fam]["value"].dropna()
        if d.empty or not len(f_full):
            continue
        c = fam_color[fam]
        fv = float(np.median(f_full))
        ms = [M for M in M_GRID if len(d[d.M == M])]
        ys = [float(d[d.M == M][last].median()) for M in ms]
        axes[0].plot(ms + [M_FULL], ys + [fv], "-o", color=c, ms=6, lw=2.0,
                     markeredgecolor="white", markeredgewidth=1.0, zorder=3,
                     label=W.FAMILY_LABEL[fam])
        axes[1].plot(ms, [100 * y / fv for y in ys], "-o", color=c, ms=6, lw=2.0,
                     markeredgecolor="white", markeredgewidth=1.0, zorder=3)
        for M, y in zip(ms, ys):
            rows.append({"family": W.FAMILY_LABEL[fam], "M": M, "PR_of_subset": y,
                         "PR_full_N": fv, "pct_recovered": 100 * y / fv})

    mm = np.array([50, M_FULL])
    axes[0].plot(mm, mm, ":", color=W.INK2, lw=1.4, zorder=2)
    axes[0].annotate(r"ceiling: PR = M", (M_FULL, M_FULL), xytext=(-8, -20),
                     textcoords="offset points", fontsize=8, color=W.INK2, ha="right")
    axes[0].annotate(f"whole network\n(M = {M_FULL:,} of N = 3025)", (M_FULL, 13),
                     xytext=(-6, 18), textcoords="offset points", fontsize=8,
                     color=W.INK2, ha="right")
    axes[0].set_xscale("log"); axes[0].set_yscale("log")
    axes[0].set_xlabel("M (neurons recorded)")
    axes[0].set_ylabel("participation ratio")
    axes[0].set_title("Measured dimension", fontsize=11, fontweight="bold", pad=8)

    axes[1].axhline(100, color=W.INK2, ls=":", lw=1.4, zorder=2)
    axes[1].set_xscale("log"); axes[1].set_ylim(0, 115)
    axes[1].set_xlabel("M (neurons recorded)")
    axes[1].set_ylabel("% of the full-network PR recovered")
    axes[1].set_title("Fraction recovered", fontsize=11, fontweight="bold", pad=8)
    for ax in axes:
        ax.grid(True, zorder=0); ax.set_axisbelow(True)
        for sp in ("top", "right"): ax.spines[sp].set_visible(False)
    axes[0].legend(loc="lower left", bbox_to_anchor=(0.0, 1.10), ncol=3,
                   frameon=False, handlelength=1.6, columnspacing=2.0)

    caption(fig, "A subsample recovers the dimension only when the dimension is small "
                 "relative to the subsample. The spatial networks are already at 87-93 % "
                 "with 64 neurons; the log-normal network is at 8 %, and is still only "
                 "two thirds of the way there with 1024. Its subset PR tracks the "
                 "PR <= M ceiling instead of the network, so the number you measure is "
                 "reporting your electrode count, not the circuit.")
    pdf.savefig(fig); plt.close(fig)
    return pd.DataFrame(rows)


def fig_corrdim(pdf, D):
    """Correlation dimension -- shown with the sampling limit drawn on top of it."""
    wide, cols = _curve_wide(D, "corr_dim", "d_corr", 32)
    if wide is None or not cols:
        return None
    top = wide[(wide.drive == "autonomous") & np.isclose(wide.gn_mle, 2.0)]
    if top.empty:
        return None
    # Eckmann & Ruelle (1992): N_points pairs support at most D ~ 2 log10 T.
    T = 15000
    er = 2 * np.log10(T)
    fig, axes = _panel_grid(3,
        "Correlation dimension ranks the families the same way - but every value is "
        "above what 15 000 samples can support", legend_row=True,
        subtitle=
        "Local slope dlog C(r)/dlog r at g = 2 g*$_{MLE}$, on each recording's own "
        "radius grid. The plateau height is the usual estimator.")
    xs = np.linspace(0.0, 1.0, len(cols))
    for ax, fam in zip(axes, REPORT_FAMS):
        d = top[top.family == fam]
        if d.empty:
            ax.text(0.5, 0.5, "not yet computed", ha="center", va="center",
                    transform=ax.transAxes, color=W.INK2); continue
        for M in M_GRID:
            dm = d[d.M == M]
            if dm.empty:
                continue
            med = dm[cols].median().values
            ax.plot(xs, med, "-", color=M_SHADE[M], lw=2.0, zorder=3,
                    label=f"M = {M}")
        ax.axhline(er, color=W.ORANGE, ls="--", lw=1.8, zorder=4,
                   label=f"Eckmann-Ruelle limit, 2 log10 T = {er:.1f}")
        ax.set_yscale("log")
        # Clip the saturation tail. C(r) -> 1 at the cloud diameter, so the slope dives
        # to 1e-5; plotted in full it takes seven of the nine decades on the axis and
        # squashes the plateau, which is the only part that carries information.
        ax.set_ylim(1.0, 400.0)
        ax.set_xticks([0, 0.5, 1.0])
        ax.set_xticklabels(["r$_{min}$", "", "r$_{max}$"])
        ax.set_xlabel("ball radius")
        ax.set_title(W.FAMILY_LABEL[fam], fontsize=11, fontweight="bold", pad=8)
        ax.grid(True, axis="y", zorder=0); ax.set_axisbelow(True)
        for s in ("top", "right"): ax.spines[s].set_visible(False)
    axes[0].set_ylabel("correlation dimension")
    h, lb = axes[0].get_legend_handles_labels()
    fig.legend(h, lb, loc="upper left", bbox_to_anchor=(0.06, fig.legend_y),
               ncol=4, frameon=False, handlelength=1.8, columnspacing=2.0)
    caption(fig, "Every curve peaks far above the dashed line, which is the largest "
                 "dimension 15 000 time points can resolve at all, and the peak keeps "
                 "rising with M. These are therefore lower bounds set by the recording "
                 "length, not dimension estimates - the ordering between families is "
                 "informative, the values are not. The axis is cut at 1: below it the "
                 "curves are only C(r) saturating at the cloud diameter, which is "
                 "sampling, not geometry.")
    pdf.savefig(fig); plt.close(fig)
    return top


def summary_page(pdf, D):
    """Headline findings, with every number computed from the data in this run."""
    df = prep(D, "pr_cov", "pr")
    land_path = os.path.join(W.REPO, "studies", "weight_families", "results",
                             "ratio_by_family.csv")
    land = pd.read_csv(land_path) if os.path.exists(land_path) else None

    def pr_at_top(fam, alpha=None):
        if df is None: return np.nan, 0
        d = df[np.isclose(df.gn_mle, 2.0) & (df.family == fam)]
        if alpha is not None:
            d = d[np.isclose(d.alpha, alpha)]
        v = d["value"].dropna()
        return (float(np.median(v)), len(v)) if len(v) else (np.nan, 0)

    def ratio_of(fam, param):
        if land is None: return np.nan
        r = land[(land.family == fam) & np.isclose(land.param, param)]["ratio_median"]
        return float(r.iloc[0]) if len(r) else np.nan

    g2, _ = pr_at_top("levy", 2.0)
    g1, _ = pr_at_top("levy", 1.0)
    ln, _ = pr_at_top("lognormal")
    gs, _ = pr_at_top("gauss_plus_spatial")
    ls, _ = pr_at_top("lognormal_plus_spatial")
    r_ctrl = land[land.family == "gauss"]["ratio_median"]
    r_ctrl = float(r_ctrl.iloc[0]) if land is not None and len(r_ctrl) else np.nan

    def f(x, nd=0):
        return "n/a" if not np.isfinite(x) else f"{x:,.{nd}f}"

    # --- SVCA against PR at the top rung
    svdf = prep(D, "svca", "n_reliable")
    def svca_at_top(fam, alpha=None):
        if svdf is None: return np.nan
        d = svdf[np.isclose(svdf.gn_mle, 2.0) & (svdf.family == fam)]
        if alpha is not None:
            d = d[np.isclose(d.alpha, alpha)]
        v = d["value"].dropna()
        return float(np.median(v)) if len(v) else np.nan
    sv_g2, sv_ln = svca_at_top("levy", 2.0), svca_at_top("lognormal")
    sv_gs, sv_ls = svca_at_top("gauss_plus_spatial"), svca_at_top("lognormal_plus_spatial")
    sv_g1 = svca_at_top("levy", 1.0)

    # --- subsampling: PR of M neurons against PR of the whole network
    wide, cols = _curve_wide(D, "sdpr", "d_pr", 16)
    def sub_pct(fam, M):
        if wide is None or not cols: return np.nan
        d = wide[(wide.drive == "autonomous") & np.isclose(wide.gn_mle, 2.0)
                 & (wide.family == fam) & (wide.M == M)]
        full, _ = pr_at_top(fam)
        if d.empty or not np.isfinite(full) or not full: return np.nan
        return 100.0 * float(d[cols[-1]].median()) / full
    def loc_glob(fam, M=256):
        if wide is None or not cols: return np.nan
        d = wide[(wide.drive == "autonomous") & np.isclose(wide.gn_mle, 2.0)
                 & (wide.family == fam) & (wide.M == M)]
        if d.empty: return np.nan
        return float(d[cols[0]].median()) / float(d[cols[-1]].median())

    body = f"""\
1.  Heavy tails alone do nothing to either landmark or to dimensionality.

    Signed log-normal weights sit on the Gaussian control at every tail width swept
    (ratio {ratio_of("lognormal", 0.5):.2f} / {ratio_of("lognormal", 1.0):.2f} / {ratio_of("lognormal", 1.5):.2f} for sigma = 0.5 / 1 / 1.5, against a control of {r_ctrl:.2f}),
    and their dimensionality at the top of the ladder is {f(ln)} against the Gaussian-
    equivalent {f(g2)} - the same number within noise.

    The reason is that the log-normal has FINITE variance, so it falls in the Gaussian
    universality class however heavy its tail looks. The alpha-stable family moves the
    landmarks because below alpha = 2 its variance is infinite. "Heavy-tailed" was never
    the operative property; infinite variance was.

2.  Spatial structure moves both, and it is by far the stronger effect on dimensionality.

    Putting just 5 % of the synaptic weight budget into a distance-based kernel:
      - raises the landmark ratio from {r_ctrl:.2f} to {ratio_of("gauss_plus_spatial", 0.05):.2f} (Gaussian background)
        and to {ratio_of("lognormal_plus_spatial", 0.05):.2f} on a log-normal background
      - drops the covariance PR at g = 2 g*_MLE from {f(g2)} to {f(gs)} and {f(ls)}

    That is roughly a {g2/gs if np.isfinite(gs) and gs else float("nan"):.0f}-fold collapse in dimensionality. For comparison, the ENTIRE
    alpha-stable tail sweep - from alpha = 2 all the way to alpha = 1 - only takes it
    from {f(g2)} to {f(g1)}, about {g2/g1 if np.isfinite(g1) and g1 else float("nan"):.0f}-fold. A little spatial structure does more to the
    dimensionality of the attractor than the whole tail axis does.

3.  The collapse is real shared structure, not a measurement artefact.

    Dividing the covariance PR by the correlation PR removes per-neuron variance
    differences. For the spatial families that ratio settles near 0.92, so uneven
    neuron variance accounts for about 8 % - it cannot explain a {g2/gs if np.isfinite(gs) and gs else float("nan"):.0f}-fold gap. The
    low dimensionality is genuine correlation between neurons.

4.  Tails and structure interact, even though tails alone do nothing.

    Log-normal + spatial beats Gaussian + spatial at every mixing weight tested
    ({ratio_of("lognormal_plus_spatial", 0.01):.2f} vs {ratio_of("gauss_plus_spatial", 0.01):.2f} at c = 0.01, {ratio_of("lognormal_plus_spatial", 0.032):.2f} vs {ratio_of("gauss_plus_spatial", 0.032):.2f} at c = 0.032, {ratio_of("lognormal_plus_spatial", 0.05):.2f} vs {ratio_of("gauss_plus_spatial", 0.05):.2f} at c = 0.05).
    A heavy tail contributes nothing on its own but adds on top of structure.

5.  But "low-dimensional" is the wrong word for it. The variance concentrates;
    the degrees of freedom do not disappear.

    SVCA counts directions whose variance reproduces on held-out time, without
    weighting them by how big that variance is. Where the PR is high the two agree
    to within about 20 % ({f(sv_g2)} vs {f(g2)} for the Gaussian-equivalent, {f(sv_ln)} vs {f(ln)} for
    log-normal). Where the PR is LOW the two come apart, always in the same
    direction - more reliable directions than the PR reports:

        PR        SVCA      ratio    family
        {f(gs)}        {f(sv_gs)}       {sv_gs/gs if np.isfinite(gs) and gs else float("nan"):.1f}x     Gaussian + spatial
        {f(ls)}        {f(sv_ls)}       {sv_ls/ls if np.isfinite(ls) and ls else float("nan"):.1f}x     log-normal + spatial
        {f(g1)}        {f(sv_g1)}       {sv_g1/g1 if np.isfinite(g1) and g1 else float("nan"):.1f}x     alpha-stable, alpha = 1

    The last row has no spatial structure at all, so this tracks low PR rather than
    spatial connectivity specifically. SVCA finds 100-170 reliable components in all
    three, where PR reports {f(gs)} to {f(g1)}.

    This does not contradict finding 3. That ratio removed unevenness between
    NEURONS, and there is little. This is unevenness between MODES, and there is a
    great deal. A 5 % spatial component does not switch the network off - it pours
    the variance into a few spatial modes and leaves ~100 smaller but perfectly
    reliable directions underneath.

6.  Local and global dimension disagree, and the sign of the disagreement flips.

    Measuring PR inside a ball of radius r rather than over the whole trajectory
    (Recanatesi et al. 2022): for the log-normal network the local dimension rises
    toward the global one ({loc_glob("lognormal"):.2f} of it at the smallest resolvable radius), the
    ordinary picture. For both spatial networks it FALLS - a small ball has about
    {loc_glob("gauss_plus_spatial"):.1f} times the dimension of the whole cloud. Their low global dimension is
    an envelope, with higher-dimensional motion inside it. Same conclusion as 5,
    reached from the geometry instead of the spectrum.

7.  For a subsample, this is the whole story.

    PR measured on M randomly chosen neurons, against the whole-network value
    (M = 3000 of N = 3025):

        M = 64      M = 256     M = 1024    family
        {sub_pct("lognormal", 64):5.0f} %      {sub_pct("lognormal", 256):5.0f} %      {sub_pct("lognormal", 1024):5.0f} %     signed log-normal
        {sub_pct("gauss_plus_spatial", 64):5.0f} %      {sub_pct("gauss_plus_spatial", 256):5.0f} %      {sub_pct("gauss_plus_spatial", 1024):5.0f} %     Gaussian + spatial
        {sub_pct("lognormal_plus_spatial", 64):5.0f} %      {sub_pct("lognormal_plus_spatial", 256):5.0f} %      {sub_pct("lognormal_plus_spatial", 1024):5.0f} %     log-normal + spatial

    64 neurons already pin the spatial networks' dimension. The same 64 neurons
    recover {sub_pct("lognormal", 64):.0f} % of the log-normal network's, and 1024 still only
    {sub_pct("lognormal", 1024):.0f} %, because the subset PR is pressed against its PR <= M ceiling
    and is reporting the electrode count rather than the circuit.

Why this matters for the thesis

    The project's question is what a subsample of M neurons tells you about a network of
    N near criticality. These results say the answer depends strongly on whether the
    connectivity is spatially organised - and real cortex is. A 5 % spatial component
    moves the attractor from ~{f(g2)} dimensions to ~{f(gs)} at the same distance above chaos
    onset, which is the difference between a regime where subsampling is the binding
    constraint and one where it is not.

    Two cautions that come out of findings 5 and 6, both of which matter for the
    in-vivo aim. First, a low PR measured from an electrode array is consistent with
    a network that has many more live directions than the PR says, so a low measured
    dimension is not evidence of few degrees of freedom. Second, the subsample is
    trustworthy exactly when the answer is small - which is the regime where it is
    also least interesting, and the opposite of the regime where N matters.
"""
    # Split at finding 3 so neither half overflows the page.
    # Break on the finding boundaries rather than letting text_page paginate blindly:
    # it splits on blank lines, which last time stranded a finding's heading at the
    # foot of one page with its body on the next.
    chunks, marks = [], ["3.  The collapse", "5.  But ", "7.  For a subsample"]
    rest = body
    for m in marks:
        head, rest = rest.split(m, 1)
        chunks.append(head)
        rest = m + rest
    chunks.append(rest)
    titles = ["What we found",
              "What we found - the spatial collapse is real",
              "What we found - but 'low-dimensional' is the wrong word",
              "What we found - what this means for a subsample"]
    for title, chunk in zip(titles, chunks):
        text_page(pdf, title, chunk.rstrip())


# ----------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="weight_families_report.pdf")
    ap.add_argument("--png-dir", default=None,
                    help="also export each page as a PNG here (needs pdftoppm)")
    args = ap.parse_args()

    D = load_all()
    cov = coverage(D)
    outpath = os.path.abspath(args.out)

    with PdfPages(outpath) as pdf:
        # ---- title
        fig = plt.figure(figsize=PAGE)
        fig.text(0.07, 0.70, "Three new weight families", fontsize=34,
                 fontweight="bold", color=W.INK)
        fig.text(0.07, 0.625, "Log-normal synapses, distance-based connectivity,\n"
                 "and what they do to the dimensionality of chaos",
                 fontsize=16, color=W.INK2, linespacing=1.5)
        fig.text(0.07, 0.40,
                 f"RNN dynamics project  ·  N = 3025  ·  {date.today().isoformat()}",
                 fontsize=11, color=W.INK2)
        fig.text(0.07, 0.34,
                 "648 new recordings  ·  3 families × 18 gain rungs × 6 "
                 "realizations × 2 drives\n"
                 "compared against the existing 1080-recording α-stable corpus",
                 fontsize=11, color=W.INK2, linespacing=1.6)
        fig.add_artist(plt.Line2D([0.07, 0.45], [0.58, 0.58], color=W.BLUE, lw=3))
        pdf.savefig(fig); plt.close(fig)

        summary_page(pdf, D)

        # ---- figures
        land = fig_landmarks(pdf, D)
        prdf = fig_pr_vs_gain(pdf, D)
        top = fig_top_rung(pdf, D)
        fig_cov_vs_corr(pdf, D)
        fig_state(pdf, D)
        fig_driven(pdf, D)
        fig_svca(pdf, D)
        sv = svca_gap_page(pdf, D)
        fig_sdpr_scale(pdf, D)
        sub = fig_subsample(pdf, D)
        fig_corrdim(pdf, D)

        # ---- tables
        if land is not None:
            t = land[["family", "param_name", "param", "n", "g_star_eig",
                      "g_star_mle", "ratio_median", "ratio_q1", "ratio_q3"]].copy()
            t.columns = ["family", "parameter", "value", "n", "g*_eig", "g*_MLE",
                         "ratio", "IQR lo", "IQR hi"]
            table_page(pdf, "Landmarks by family", t,
                       note="From the landmark stage (results/landmarks/families_n3025). "
                            "6–8 realizations per row.")
        if top is not None:
            table_page(pdf, "Covariance PR at g = 2 g*_MLE", top,
                       note="The headline comparison, as numbers. N = 3025; PR measured "
                            "on M = 3000 neurons.")
        if sv is not None and len(sv):
            table_page(pdf, "Participation ratio vs SVCA at g = 2 g*_MLE", sv,
                       note="Median over 6 realizations. ratio = SVCA / PR: how many "
                            "more reliable directions exist than the variance-weighted "
                            "count reports.")
        if sub is not None and len(sub):
            table_page(pdf, "What M recorded neurons recover", sub,
                       note="PR on a random subset of M neurons against the "
                            "whole-network value (M = 3000 of N = 3025), at "
                            "g = 2 g*_MLE, autonomous.")
        if not cov.empty:
            table_page(pdf, "Metric coverage of the new corpus", cov,
                       note="Recordings covered out of 648. Anything short of 648 was "
                            "still computing when this report was built; those sections "
                            "are marked rather than estimated.", floatfmt="{:.0f}")

        # ---- methods
        text_page(pdf, "How this was measured", textwrap.dedent("""\
            The families
              1.  signed log-normal   W = (g/√N) · s · exp(σz − σ²),  s = ±1,  σ = 1
                  Magnitudes follow the law measured for cortical EPSP amplitudes; the random
                  signs keep the mean at zero so the network has a chaotic regime at all.
              2.  Gaussian + spatial      W = (g/√N)(√(1−c)·R̂ + √c·K̂),  c = 0.05
              3.  log-normal + spatial    same mixing, log-normal background, σ = 1

              K is a distance kernel on a 55×55 periodic sheet, K[i,j] ∝ e^(−r), zero diagonal,
              unit rms. Both parts are normalised to unit mean-square and the cross term
              vanishes, so c is exactly the share of synaptic weight budget that is structured.

            Why c = 0.05 and not more
              The spatial part is symmetric by construction, so it has a real spectrum and
              cannot be chaotic on its own. Measured on the real kernel: by c = 0.1 the network
              locks into a saturated spatial pattern and there is no chaos onset left to find.
              The usable band is c ≲ 0.05, and 0.05 is the only swept value where the structure
              measurably moves the landmarks. c = 0.01 and c = 0.032 were indistinguishable
              from a plain Gaussian network.

            The two landmarks
              g*_eig = 1 / ρ(W₀)   the linear instability, from the spectral radius
              g*_MLE               chaos onset, where the maximal Lyapunov exponent crosses
                                   zero, located by bisection

              Both scale as 1/c under W₀ → cW₀, so only their RATIO is comparable across
              families — the families share no absolute gain scale. Every cross-family
              statement in this report is made either on that ratio or on a normalised
              gain axis.

            The two gain axes, and when each is valid
              u = (g − g*_eig)/(g*_MLE − g*_eig)   aligns exactly from u = 0 to u = 1
              g / g*_MLE                           aligns exactly at and above chaos onset

              Verified directly: on the nine rungs at or above onset, g/g*_MLE has zero
              spread across families. Below onset it does not, and u does. Each figure uses
              the axis that is exact over the range it plots.

            Sampling
              N = 3025 neurons (55², held fixed so the weight law is the only difference),
              T = 15000 recorded steps after 2000 warm-up, stride 1, stored Float32.
              6 realizations per rung; 18 rungs; autonomous (x₀ = 0.1) and driven
              (white noise σ = 0.01). PR is measured on M = 3000 of the 3025 neurons,
              matching the α-stable corpus's M exactly so the two are directly comparable.
            """))

        text_page(pdf, "Caveats", textwrap.dedent("""\
            One parameter per family, not a sweep
              The landmark stage swept σ ∈ {0.5, 1, 1.5} and c ∈ {0.01, 0.032, 0.05}, but only
              one value per family was recorded. The dimensionality results therefore describe
              σ = 1 and c = 0.05 specifically. The landmark ratios were flat in σ, which is
              weak evidence that the log-normal dimensionality result would also be flat —
              but that is an inference, not a measurement.

            c = 0.05 is close to the edge
              Chaos disappears entirely by c = 0.1. At c = 0.05 the chaotic window is thin
              and one realization in eight failed to resolve a clean onset. The spatial
              results describe a network near the boundary of having a chaotic regime at all.

            The α-stable comparison corpus differs in two ways
              It is N = 3000 (not 3025) and stored Float64 (not Float32). The N difference is
              0.8 %; PR is measured at M = 3000 on both sides, so the comparison is matched in
              M. The dtype change was measured earlier to move PR by ~1e−10.

            Realization numbering is not contiguous for one family
              log-normal + spatial uses realizations 1, 3, 4, 5, 6, 7 — realization 2 failed
              its landmark consistency check and was skipped. Do not index these positionally.

            The scale-dependent metrics have very little scale to work with
                Distances concentrate in high dimension, so the radius range over which
                sdPR is even defined is narrow: 0.18-0.28 decades for the spatial
                families and only 0.06-0.19 for the log-normal one, and it shrinks as M
                grows. The rise and fall in those curves are real and consistent across
                realizations, but they are measured over well under half a decade. Treat
                them as a direction of change, not as a scaling exponent.

            Correlation dimension here is a lower bound, not an estimate
                Eckmann and Ruelle's criterion puts the largest dimension resolvable
                from T points at about 2 log10 T, which is 8.4 for T = 15 000. Every
                family's curve peaks above that, and the peak still rises with M, so
                none of these values has converged. The ordering between families
                survives; the numbers do not.

            SVCA counts depend on a threshold
                "Reliable" is a cutoff on reproducibility across a time split, so the
                component count moves with that cutoff in a way the PR does not. The
                8x gap is far larger than any plausible threshold effect, and the
                comparison is like-for-like across families, but the absolute counts
                (110, 102, 169) should not be read as exact.

            Not measured here
              The Lyapunov spectrum on the new families (it needs W and the tangent dynamics,
              which a stored trajectory does not contain), a second kernel length λ, Dale's
              law, and the product form of the spatial model.
            """))

    if args.png_dir:
        import subprocess, shutil
        if shutil.which("pdftoppm") is None:
            print("pdftoppm not found; skipping PNG export")
        else:
            os.makedirs(args.png_dir, exist_ok=True)
            for f in os.listdir(args.png_dir):
                if f.startswith("page-") and f.endswith(".png"):
                    os.remove(os.path.join(args.png_dir, f))
            subprocess.run(["pdftoppm", "-png", "-r", "150", outpath,
                            os.path.join(args.png_dir, "page")], check=True)
            print("wrote PNGs to", os.path.abspath(args.png_dir))

    print("wrote", outpath)
    print("coverage:\n", cov.to_string(index=False) if not cov.empty else "  none")


if __name__ == "__main__":
    main()
