"""Study 7 figures.

    python3 src/plots.py [alpha N g_ratio]                      results/      (run_s7.py, N <= 4000)
    python3 src/plots.py --res bigN [alpha N g_ratio]           results/bigN/ (run_bigN.py, N <= 32000)

    default example network: 2.0 4000 2.0 (results/), 2.0 32000 2.0 (bigN)

fig1_example   one network, one recording: the curve from the notes, the straight-line view,
               and the formula-II fit landscape (the ridge)
fig2_recovery  every network: what each formula returns vs the truth
fig3_vs_K      how the error depends on the number of recorded units K
fig4_vs_N      (bigN only) how everything changes with network size N
"""
import os, sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from s7lib import formula_I, formula_II, fit_I, fit_II, pr_from_c, c_from_pr

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")
FIG = os.path.join(RES, "figures")

# reference categorical palette, fixed order: slot 1 blue, 2 orange, 3 aqua
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#8a8984", "#e6e5e1"
ALPHA_COL = {2.0: BLUE, 1.5: ORANGE, 1.0: AQUA}
GAIN_MARK = {0.9: "o", 1.2: "s", 2.0: "^"}

plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9, "legend.fontsize": 8,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 2,
    "legend.frameon": False, "savefig.dpi": 160, "savefig.bbox": "tight",
})


def save(fig, name):
    os.makedirs(FIG, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(FIG, f"{name}.{ext}"))
    plt.close(fig)
    print("wrote", os.path.join(FIG, name + ".png"))


def panel_label(ax, s):
    ax.text(-0.13, 1.04, s, transform=ax.transAxes, fontsize=11, fontweight="bold", va="bottom")


# ----------------------------------------------------------------------------------------------
def fig1_example(alpha, N_nom, g_ratio):
    z = np.load(os.path.join(RES, "examples", f"a{alpha}_N{N_nom}_g{g_ratio}.npz"))
    M, inv, K = z["M_rec"].astype(float), z["inv_rec"], int(z["K"])
    Mf, invf, N = z["M_full"].astype(float), z["inv_full"], int(z["N"])
    PR_N, c_N, PR_K, c_K = float(z["PR_N"]), float(z["c_N"]), float(z["PR_K"]), float(z["c_K"])
    d = inv.mean(axis=1)
    P_I, c_fit = fit_I(M, d)
    P_known = pr_from_c(N, c_fit)

    fig, axs = plt.subplots(1, 3, figsize=(15, 4.6), gridspec_kw=dict(wspace=0.32))

    # (a) the curve from the notes: harmonic-mean PR, 1 / mean(1/PR), rising with M
    ax = axs[0]
    Mgrid = np.unique(np.round(np.logspace(0, np.log10(N), 200)))
    ax.plot(Mgrid, 1 / formula_I(Mgrid, P_I), color=BLUE, lw=2,
            label="formula I, fitted")
    ax.plot(Mf, 1 / np.nanmean(invf, axis=1), "o", ms=6, mfc="white", mec=INK2, mew=1.4,
            label="whole network (truth)")
    ax.plot(M, 1 / d, "o", ms=7, color=BLUE, mec="white", mew=1.2, zorder=3,
            label=f"{K} recorded units, X = {inv.shape[1]}")
    ax.axhline(PR_N, color=INK, lw=1.2, ls="--")
    ax.text(1.1, PR_N / 1.12, f"true PR(N) = {PR_N:.4g}", va="top", color=INK, fontsize=8)
    ax.axhline(P_I, color=BLUE, lw=1.2, ls=":")
    ax.text(1.1, P_I * 1.12, f"formula I's 'PR(N)' = {P_I:.4g}  (the M → ∞ limit)",
            va="bottom", color=BLUE, fontsize=8)
    for v, lab in ((K, f" K = {K}"), (N, f" N = {N}")):
        ax.axvline(v, color=MUTED, lw=1)
        ax.text(v, 0.97, lab, color=INK2, fontsize=8, va="top", transform=ax.get_xaxis_transform())
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_ylim(0.8, max(P_I, PR_N) * 4)
    ax.set_xlabel("subset size M")
    ax.set_ylabel("1 / mean(1/PR)   (harmonic-mean PR)")
    ax.set_title("The curve in the notes")
    ax.legend(loc="lower right")
    panel_label(ax, "a")

    # (b) straight-line view: M * mean(1/PR) - 1 = (M - 1) * c. One number: the slope c.
    ax = axs[1]
    ax.plot(Mf - 1, Mf * np.nanmean(invf, axis=1) - 1, "o", ms=6, mfc="white", mec=INK2, mew=1.4,
            label="whole network")
    ax.plot(M - 1, M * d - 1, "o", ms=7, color=BLUE, mec="white", mew=1.2, zorder=3,
            label=f"{K} recorded units")
    x = np.array([1, N])
    ax.plot(x, c_N * x, color=INK, lw=1.2, ls="--", label=f"whole network: c = {c_N:.4g}")
    ax.plot(x, c_fit * x, color=BLUE, lw=2, label=f"fitted to subsets: c = {c_fit:.4g}")
    ax.plot(x, c_K * x, color=ORANGE, lw=1.2, ls=":",
            label=f"PR(K) alone: c = {c_K:.4g}")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("M − 1")
    ax.set_ylabel("M · mean(1/PR) − 1")
    ax.set_title("Same data on a straight line: only the slope c is free")
    ax.legend(loc="upper left", fontsize=7.5)
    panel_label(ax, "b")

    # (c) formula II fit quality over (N, PR(N)): a flat valley, not a point
    ax = axs[2]
    Ng = np.logspace(np.log10(K / 1.3), 6, 260)
    Pg = np.logspace(0, np.log10(max(N, 3 * P_I) * 3), 260)
    NN, PP = np.meshgrid(Ng, Pg)
    pred = formula_II(M[:, None, None], NN[None], PP[None])
    loss = np.sum((pred / d[:, None, None] - 1) ** 2, axis=0)
    loss = np.where((PP <= NN) & (NN >= K), loss, np.nan)    # PR <= N, and N >= K
    im = ax.pcolormesh(NN, PP, np.log10(loss), cmap="Blues_r", shading="auto",
                       vmin=np.log10(np.nanmin(loss)), vmax=np.log10(np.nanmin(loss)) + 5,
                       rasterized=True)
    cb = fig.colorbar(im, ax=ax, pad=0.02)
    cb.set_label("misfit, log10 (darker = better)")
    ax.plot(Ng[Ng >= K], pr_from_c(Ng[Ng >= K], c_fit), color=ORANGE, lw=2, label="best fit: every point on this line")
    starts = [K, 3 * K, 10 * K, 100 * K, 1e6]
    ends = [fit_II(M, d, N0=n0, P0=PR_K, N_min=K) for n0 in starts]
    ax.plot([e[0] for e in ends], [e[1] for e in ends], "D", ms=7, color=ORANGE, mec="white",
            mew=1.2, label="where the fit stops, 5 starting guesses")
    ax.plot([N], [PR_N], "*", ms=16, color=INK, mec="white", mew=1, label="truth (N, PR(N))")
    ax.plot([K], [PR_K], "o", ms=8, color=BLUE, mec="white", mew=1.2,
            label="the recorded units alone (K, PR(K))")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlim(Ng[0], Ng[-1]); ax.set_ylim(Pg[0], Pg[-1])
    ax.set_xlabel("network size N")
    ax.set_ylabel("PR(N)")
    ax.set_title("Formula II: N and PR(N) trade off exactly")
    ax.grid(False)
    ax.legend(loc="upper left", fontsize=7.5)
    panel_label(ax, "c")

    fig.suptitle(f"One network (α = {alpha}, N = {N}, g = {g_ratio} × g*), "
                 f"K = {K} recorded units", y=1.02, fontsize=11)
    save(fig, "fig1_example")
    return dict(P_I=P_I, P_known=P_known, PR_N=PR_N, ends=ends)


# ----------------------------------------------------------------------------------------------
def per_network(rec, K):
    r = rec[rec.K == K].copy()
    r["errI"] = r.P_I / r.PR_N - 1
    r["errK"] = r.P_Nknown / r.PR_N - 1
    g = r.groupby(["alpha", "N", "g_ratio"])
    q = lambda p: (lambda s: s.quantile(p))
    out = g.agg(PR_N=("PR_N", "first"), N_active=("N_active", "first"),
                P_I=("P_I", "median"), P_I_lo=("P_I", q(0.1)), P_I_hi=("P_I", q(0.9)),
                P_kn=("P_Nknown", "median"), P_kn_lo=("P_Nknown", q(0.1)), P_kn_hi=("P_Nknown", q(0.9)),
                N_II=("N_II", "median"), N_II_lo=("N_II", q(0.1)), N_II_hi=("N_II", q(0.9)),
                errI=("errI", "median")).reset_index()
    out["p"] = out.PR_N / out.N_active
    return out


def scatter_by_condition(ax, df, x, y, lo=None, hi=None):
    for (a, gr), s in df.groupby(["alpha", "g_ratio"]):
        kw = dict(marker=GAIN_MARK[gr], ms=6, color=ALPHA_COL[a], mec="white", mew=0.8, ls="none")
        if lo is not None:
            ax.errorbar(s[x], s[y], yerr=[s[y] - s[lo], s[hi] - s[y]], elinewidth=1,
                        ecolor=ALPHA_COL[a], capsize=0, **kw)
        else:
            ax.plot(s[x], s[y], **kw)


def condition_legend(ax, loc):
    h = [Line2D([], [], color=c, marker="o", ls="none", ms=6, label=f"α = {a}")
         for a, c in ALPHA_COL.items()]
    h += [Line2D([], [], color=INK2, marker=m, ls="none", ms=6, mfc="none", label=f"g = {g} × g*")
          for g, m in GAIN_MARK.items()]
    ax.legend(handles=h, loc=loc, ncol=2)


def fig2_recovery(rec, K):
    df = per_network(rec, K)
    start = 5.0 * K
    fig, axs = plt.subplots(2, 2, figsize=(11, 9.5), gridspec_kw=dict(wspace=0.28, hspace=0.34))

    lim = [df.PR_N.min() / 1.6, max(df.PR_N.max(), df.P_I_hi.max()) * 1.6]
    ax = axs[0, 0]
    ax.plot(lim, lim, color=MUTED, lw=1)
    scatter_by_condition(ax, df, "PR_N", "P_I", "P_I_lo", "P_I_hi")
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(lim); ax.set_ylim(lim)
    ax.set_xlabel("true PR(N)"); ax.set_ylabel("formula I estimate of PR(N)")
    ax.set_title("Formula I (no N needed)")
    condition_legend(ax, "upper left")
    panel_label(ax, "a")

    ax = axs[0, 1]
    p = np.logspace(np.log10(df.p.min() / 1.5), np.log10(min(df.p.max() * 1.5, 0.95)), 100)
    ax.plot(p, 1 / (1 - p), color=INK, lw=1.2, ls="--",
            label="expected:  1 / (1 − PR(N)/N)")
    ax.axhline(1, color=MUTED, lw=1)
    scatter_by_condition(ax, df.assign(e=1 + df.errI), "p", "e")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("PR(N) / N   (fraction of the network the activity spans)")
    ax.set_ylabel("formula I estimate ÷ true PR(N)")
    ax.set_title("Formula I is only right when PR(N) ≪ N")
    ax.legend(loc="upper left")
    panel_label(ax, "b")

    ax = axs[1, 0]
    nlim = [K / 1.5, df.N_active.max() * 1.6]
    ax.plot(nlim, nlim, color=MUTED, lw=1, label="estimate = truth")
    ax.axhline(start, color=ORANGE, lw=1.2, ls="--", label=f"the fit's starting guess, N = 5K = {start:.0f}")
    jit = {0.9: 0.93, 1.2: 1.0, 2.0: 1.07}
    scatter_by_condition(ax, df.assign(Nj=df.N_active * df.g_ratio.map(jit)), "Nj", "N_II", "N_II_lo", "N_II_hi")
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(nlim); ax.set_ylim(nlim)
    ax.set_xlabel("true N"); ax.set_ylabel("formula II estimate of N")
    ax.set_title("Formula II returns its starting guess, not N")
    ax.legend(loc="upper left")
    panel_label(ax, "c")

    ax = axs[1, 1]
    ax.plot(lim, lim, color=MUTED, lw=1)
    scatter_by_condition(ax, df, "PR_N", "P_kn", "P_kn_lo", "P_kn_hi")
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(lim); ax.set_ylim(lim)
    ax.set_xlabel("true PR(N)"); ax.set_ylabel("estimate of PR(N), N given")
    ax.set_title("If N is known: PR(N) = N / (1 + (N − 1) c)")
    panel_label(ax, "d")

    fig.suptitle(f"All {len(df)} networks, K = {K} recorded units "
                 f"(markers: median of 20 recordings; bars: 10th–90th percentile)", y=0.95, fontsize=11)
    save(fig, "fig2_recovery")
    return df


def fig3_vs_K(rec):
    r = rec.copy()
    r["eK"] = 100 * (r.P_Nknown / r.PR_N - 1).abs()
    r["eI"] = r.P_I / r.PR_N
    r["eS"] = 100 * (r.c_fit / r.c_K - 1).abs()
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.4), gridspec_kw=dict(wspace=0.3))
    specs = [("eK", "error of PR(N) estimate, N given (%)",
              "N known: error shrinks with K"),
             ("eI", "formula I estimate ÷ true PR(N)",
              "Formula I: error stops at its bias"),
             ("eS", "fitted c differs from c of PR(K) by (%)",
              "The subsets add nothing to PR(K)")]
    for ax, (col, ylab, title), lab in zip(axs, specs, "abc"):
        for a, c in ALPHA_COL.items():
            for gr, ls in zip(GAIN_MARK, [":", "-", "--"]):
                s = r[(r.alpha == a) & (r.g_ratio == gr)].groupby("K")[col]
                med = s.median()
                ax.plot(med.index, med.values, color=c, ls=ls, lw=1.6, marker=GAIN_MARK[gr], ms=5,
                        mec="white", mew=0.6)
        ax.set_xscale("log")
        ax.set_xticks([25, 50, 100, 200, 400]); ax.set_xticklabels([25, 50, 100, 200, 400])
        ax.set_xlabel("recorded units K")
        ax.set_ylabel(ylab)
        ax.set_title(title)
        panel_label(ax, lab)
    axs[0].set_yscale("log")
    axs[1].set_yscale("log"); axs[1].axhline(1, color=MUTED, lw=1)
    plain = matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}")
    axs[1].yaxis.set_major_formatter(plain); axs[1].yaxis.set_minor_formatter(plain)
    axs[2].set_yscale("log")
    h = [Line2D([], [], color=c, lw=2, label=f"α = {a}") for a, c in ALPHA_COL.items()]
    h += [Line2D([], [], color=INK2, ls=ls, marker=m, lw=1.6, ms=5, label=f"g = {g} × g*")
          for (g, m), ls in zip(GAIN_MARK.items(), [":", "-", "--"])]
    fig.legend(handles=h, loc="upper center", ncol=6, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle(f"Median over 20 recordings per K and over network sizes "
                 f"N = {r.N.min()}–{r.N.max()}", y=1.02, fontsize=11)
    save(fig, "fig3_vs_K")


def fig4_vs_N(net, rec, K):
    r = rec[rec.K == K].copy()
    r["ratioI"] = r.P_I / r.PR_N
    r["eK"] = 100 * (r.P_Nknown / r.PR_N - 1).abs()
    r["plain_vs_long"] = r.P_Nknown / r.PR_N_split
    r["eK_split"] = 100 * (r.P_Nknown_split / r.PR_N_split - 1).abs()
    med = r.groupby(["alpha", "g_ratio", "N"])[["ratioI", "eK", "plain_vs_long", "eK_split"]] \
        .median().reset_index()
    nt = net.assign(p=net.PR_N / net.N_active, split=net.PR_N_split / net.PR_N)
    fig, axs = plt.subplots(2, 3, figsize=(16, 9.4), gridspec_kw=dict(wspace=0.3, hspace=0.42))
    specs = [(nt, "p", "PR(N) / N", "Fraction of the network the activity spans"),
             (nt, "split", "split-halves PR(N) ÷ plain PR(N)",
              "A 10,000-step recording understates PR(N)"),
             (med, "ratioI", "formula I estimate ÷ plain PR(N)",
              f"Formula I's overestimate (K = {K})"),
             (med, "eK", "error vs plain PR(N) (%)",
              f"N known, plain c: recovers the plain PR(N)"),
             (med, "plain_vs_long", "estimate ÷ split-halves PR(N)",
              f"…but not what a long recording would show"),
             (med, "eK_split", "error vs split-halves PR(N) (%)",
              f"N known, c from split halves of the K units")]
    for ax, (df, col, ylab, title), lab in zip(axs.flat, specs, "abcdef"):
        for a, c in ALPHA_COL.items():
            for gr, ls in zip(GAIN_MARK, [":", "-", "--"]):
                s_ = df[(df.alpha == a) & (df.g_ratio == gr)].sort_values("N")
                ax.plot(s_.N, s_[col], color=c, ls=ls, lw=1.6, marker=GAIN_MARK[gr], ms=5,
                        mec="white", mew=0.6)
        ax.set_xscale("log"); ax.set_yscale("log")
        Ns = sorted(df.N.unique())
        ax.set_xticks(Ns); ax.set_xticklabels([f"{n // 1000}k" for n in Ns])
        ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        ax.set_xlabel("network size N")
        ax.set_ylabel(ylab)
        ax.set_title(title)
        panel_label(ax, lab)
    plain = matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}")
    for ax in (axs[0, 1], axs[0, 2], axs[1, 1]):
        ax.axhline(1, color=MUTED, lw=1)
        ax.yaxis.set_major_formatter(plain); ax.yaxis.set_minor_formatter(plain)
    lo = min(axs[1, 0].get_ylim()[0], axs[1, 2].get_ylim()[0])
    hi = max(axs[1, 0].get_ylim()[1], axs[1, 2].get_ylim()[1])
    for ax in (axs[1, 0], axs[1, 2]):
        ax.set_ylim(lo, hi)
    h = [Line2D([], [], color=c, lw=2, label=f"α = {a}") for a, c in ALPHA_COL.items()]
    h += [Line2D([], [], color=INK2, ls=ls, marker=m, lw=1.6, ms=5, label=f"g = {g} × g*")
          for (g, m), ls in zip(GAIN_MARK.items(), [":", "-", "--"])]
    fig.legend(handles=h, loc="upper center", ncol=6, bbox_to_anchor=(0.5, 0.04))
    fig.suptitle(f"Network size N = {net.N.min():,}–{net.N.max():,}, recording length T = 10,000; "
                 f"one network per point (c–f: median of 20 recordings)", y=0.96, fontsize=11)
    save(fig, "fig4_vs_N")


if __name__ == "__main__":
    args = sys.argv[1:]
    sub = ""
    if "--res" in args:
        i = args.index("--res")
        sub = args[i + 1]
        del args[i:i + 2]
    RES = os.path.join(HERE, "..", "results", sub)
    FIG = os.path.join(RES, "figures")
    default = ["2.0", "32000", "2.0"] if sub else ["2.0", "4000", "2.0"]
    ex = args[:3] if len(args) >= 3 else default
    rec = pd.read_csv(os.path.join(RES, "recordings.csv"))
    out = fig1_example(float(ex[0]), int(ex[1]), float(ex[2]))
    print("example:", {k: v for k, v in out.items() if k != "ends"})
    print("example fit-II ends (N, PR):", [(round(e[0]), round(e[1], 2)) for e in out["ends"]])
    fig2_recovery(rec, 200)
    fig3_vs_K(rec)
    net = pd.read_csv(os.path.join(RES, "networks.csv"))
    if "PR_N_split" in net:
        fig4_vs_N(net, rec, 200)
