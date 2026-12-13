#!/usr/bin/env python3
"""Study 6: is D(M) under random subsampling just a one-number (or two-number) hyperbola?

READ-ONLY on a Q1 run. Nothing is simulated; every number comes from that run's `metrics.csv`.

The identity being tested
-------------------------
Correlation-based PR of M neurons (each neuron scaled to variance 1, so the matrix R has 1s on the
diagonal and the pairwise correlations rho_ij off it):

    PR = tr(R)^2 / tr(R^2) = M^2 / (M + sum_{i != j} rho_ij^2) = M / (1 + (M-1) * cbar)

where cbar is the average squared correlation over the M(M-1) ordered pairs. This is exact for one
subset. For a *uniformly random* subset, every pair in it is a uniformly random pair of the full
network, so the expected cbar equals the full network's value c for every M. Hence the prediction

    D_corr(M) ~ M / (1 + (M-1) * c),   c = (N/D(N) - 1) / (N - 1)            ("one-number")

read off the full network (M = N) alone, with no fitting.

Covariance-based PR adds a second number, how unequal the neurons' variances are:

    D_cov(M) ~ M / (a + (M-1) * b),   a = <v^2>/<v>^2 >= 1,  b = <C_ij^2>/<v>^2   ("two-number")

(Recanatesi et al. 2022, supplement eq. 16, after Dahmen et al. 2020.) With a = 1 it reduces to the
one-number form.

What this script does
---------------------
1. verify(): checks the identity on synthetic data (eigenvalue PR == formula) and checks the run's
   shape and that M = N really is the same neurons in every repeat.
2. For each network (alpha, realization, gain rung): average D over the random subsets at each M,
   then compare it with
     - the one-number prediction (correlation-based and covariance-based), anchored at M = N;
     - the two-number fit (covariance-based), fitted to all M by weighted least squares on M/D.
3. Writes per_network.csv, misses.csv, one figure per alpha, and a summary figure.

Usage:  python3 hyperbola.py [RUN_DIR]     (default: Q1 v1 conj/a1-a2)
"""
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import BoundaryNorm, LinearSegmentedColormap, ListedColormap, TwoSlopeNorm

HERE = os.path.dirname(os.path.abspath(__file__))
STUDY = os.path.dirname(HERE)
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
DEFAULT_RUN = _study("q1_dimensionality", "v1", "results", "conj", "a1-a2")
RESULTS = os.path.join(STUDY, "results")
FIGDIR = os.path.join(RESULTS, "figures")

KEYS = ["alpha", "realization", "gain_index"]

# ---- style (reference palette: blue sequential ramp, blue<->red diverging with gray midpoint) ----
INK = "#0b0b0b"
INK2 = "#52514e"
GRID = "#e4e3df"
BLUE_RAMP = ["#86b6ef", "#6da7ec", "#5598e7", "#3987e5", "#2a78d6", "#256abf",
             "#1c5cab", "#184f95", "#104281", "#0d366b"]          # steps 250..700 (ordinal-safe)
SEQ_BLUE = ["#f0efec", "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
SEQ_ORANGE = ["#f0efec", "#fbd9c9", "#f6b294", "#f08a5f", "#eb6834", "#c4501f", "#9a3d15"]
DIVERGING = ["#184f95", "#3987e5", "#b7d3f6", "#f0efec", "#f3c4c2", "#e34948", "#a32b2a"]
MISS_CMAP = LinearSegmentedColormap.from_list("miss", DIVERGING)
MISS_LIM = 20.0          # % ; one shared scale for every miss heatmap, so colors compare across panels

plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 9.5, "axes.labelsize": 9,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "text.color": INK, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "figure.facecolor": "white",
})


def log(*a):
    print(*a, flush=True)


# ------------------------------------------------------------------------------------------------
# checks
# ------------------------------------------------------------------------------------------------
def check_identity(rng):
    """PR from eigenvalues of the correlation matrix == M / (1 + (M-1) * mean squared correlation)."""
    worst = 0.0
    for M, T, k in [(8, 500, 2), (50, 2000, 5), (300, 4000, 20)]:
        Z = rng.standard_normal((M, k)) @ rng.standard_normal((k, T)) + rng.standard_normal((M, T))
        Z *= rng.lognormal(0, 1, (M, 1))                        # unequal variances on purpose
        R = np.corrcoef(Z)
        lam = np.linalg.eigvalsh(R)
        pr_eig = lam.sum() ** 2 / (lam ** 2).sum()
        off = R[~np.eye(M, dtype=bool)]
        pr_formula = M / (1 + (M - 1) * np.mean(off ** 2))
        worst = max(worst, abs(pr_eig / pr_formula - 1))
    assert worst < 1e-10, f"identity check failed: worst relative difference {worst:.2e}"
    return worst


def check_random_subset_mean(rng):
    """Mean of cbar over uniformly random subsets equals the full-network value, at every M."""
    N, T = 400, 3000
    Z = rng.standard_normal((N, 6)) @ rng.standard_normal((6, T)) * rng.lognormal(0, 0.7, (N, 1)) \
        + rng.standard_normal((N, T))
    R = np.corrcoef(Z)
    off = ~np.eye(N, dtype=bool)
    c_full = np.mean(R[off] ** 2)
    out = {}
    for M in (8, 32, 128):
        cb = []
        for _ in range(4000):
            idx = rng.choice(N, M, replace=False)
            S = R[np.ix_(idx, idx)]
            cb.append(np.mean(S[~np.eye(M, dtype=bool)] ** 2))
        out[M] = np.mean(cb) / c_full
    assert all(abs(v - 1) < 0.02 for v in out.values()), f"subset-mean check failed: {out}"
    return out


def check_run(m, N):
    need = {"alpha", "realization", "gain_index", "label", "M", "repeat", "pr_pear", "pr_pear_sb",
            "pr_cov", "pr_cov_sb"}
    missing = need - set(m.columns)
    assert not missing, f"metrics.csv lacks columns {missing}"
    assert m.M.max() == N, f"largest M is {m.M.max()}, expected N = {N}"
    full = m[m.M == N]
    spread = full.groupby(KEYS)[["pr_pear_sb", "pr_cov_sb"]].agg(lambda s: s.max() - s.min())
    worst = float(np.nanmax(spread.values))
    assert worst < 1e-6, f"M = N differs between repeats by {worst}: not the same neurons?"
    return worst


# ------------------------------------------------------------------------------------------------
# analysis
# ------------------------------------------------------------------------------------------------
def fit_two_number(M, D):
    """Weighted least squares of y = M/D on x = M-1 (weights 1/y^2 = relative error in D)."""
    y = M / D
    x = M - 1.0
    w = 1.0 / y ** 2
    X = np.c_[np.ones_like(x), x]
    A = X.T @ (w[:, None] * X)
    a, b = np.linalg.solve(A, X.T @ (w * y))
    return a, b


def analyse(m, N):
    metrics = {"corr": "pr_pear_sb", "corr_naive": "pr_pear", "cov": "pr_cov_sb"}
    g = m.groupby(KEYS + ["M"]).agg(
        label=("label", "first"),
        **{f"D_{k}": (c, "mean") for k, c in metrics.items()},
        **{f"cv_{k}": (c, lambda s: s.std() / s.mean()) for k, c in metrics.items()},
    ).reset_index()

    rows, nets = [], []
    for key, s in g.groupby(KEYS):
        s = s.sort_values("M")
        if s.M.max() != N or s[[f"D_{k}" for k in metrics]].isna().any().any():
            continue                                   # dead / incomplete unit (e.g. v2 below onset)
        M = s.M.values.astype(float)
        rec = dict(zip(KEYS, key), label=s.label.iloc[0])
        preds = {}
        for k in metrics:
            D = s[f"D_{k}"].values
            c = (N / D[-1] - 1) / (N - 1)
            preds[f"{k}_one"] = M / (1 + (M - 1) * c)
            rec[f"c_{k}"] = c
            rec[f"D_full_{k}"] = D[-1]
        a, b = fit_two_number(M, s["D_cov"].values)
        preds["cov_two"] = M / (a + (M - 1) * b)
        rec.update(a_cov=a, b_cov=b, Dinf_cov=1 / b, Mhalf_cov=a / b - 1)
        for p, pred in preds.items():
            base = "D_" + p.rsplit("_", 1)[0]
            ratio = s[base].values / pred
            rec[f"maxmiss_{p}"] = float(np.max(np.abs(ratio - 1)))
            for Mi, r, pv in zip(s.M.values, ratio, pred):
                rows.append(dict(zip(KEYS, key), M=Mi, model=p, ratio=r, pred=pv))
        nets.append(rec)

    nets = pd.DataFrame(nets)
    long = pd.DataFrame(rows)
    # network-averaged miss: geometric mean of the ratio over networks -> the systematic part
    long["logr"] = np.log(long.ratio)
    misses = (long.groupby(["alpha", "gain_index", "M", "model"])
              .agg(logr_mean=("logr", "mean"), logr_sd=("logr", "std"), n=("logr", "size"))
              .reset_index())
    misses["miss_pct"] = (np.exp(misses.logr_mean) - 1) * 100
    misses["miss_pct_per_network_sd"] = misses.logr_sd * 100
    labels = nets.groupby("gain_index").label.first()
    misses["label"] = misses.gain_index.map(labels)
    return g, nets, long, misses, labels


# ------------------------------------------------------------------------------------------------
# figures
# ------------------------------------------------------------------------------------------------
def rung_colors(rungs):
    cmap = LinearSegmentedColormap.from_list("rung", BLUE_RAMP)
    n = len(rungs)
    return {r: cmap(i / max(n - 1, 1)) for i, r in enumerate(rungs)}, ListedColormap(
        [cmap(i / max(n - 1, 1)) for i in range(n)])


def heat(ax, misses, alpha, model, rungs, labels, Ms, title, show_y):
    t = (misses[(misses.alpha == alpha) & (misses.model == model)]
         .pivot(index="gain_index", columns="M", values="miss_pct").reindex(index=rungs, columns=Ms))
    im = ax.imshow(t.values, origin="lower", aspect="auto", cmap=MISS_CMAP,
                   norm=TwoSlopeNorm(0, -MISS_LIM, MISS_LIM), interpolation="nearest")
    ax.set_xticks(range(len(Ms)), [str(v) for v in Ms], rotation=45)
    ax.set_yticks(range(len(rungs)), [labels[r] for r in rungs] if show_y else [])
    ax.set_xlabel("M (neurons sampled)")
    ax.grid(False)
    for sp in ax.spines.values():
        sp.set_visible(False)
    worst = np.nanmax(np.abs(t.values))
    ax.set_title(f"{title}\nlargest miss {worst:.1f}%", loc="left")
    return im


def figure_alpha(alpha, g, nets, long, misses, rungs, labels, N, colors, rung_cmap):
    Ms = sorted(g.M.unique())
    fig = plt.figure(figsize=(14.5, 8.6))
    gs = fig.add_gridspec(2, 4, width_ratios=[1, 1, 1, 0.05], hspace=0.42, wspace=0.32)
    a_ax = [fig.add_subplot(gs[0, i]) for i in range(3)]
    h_ax = [fig.add_subplot(gs[1, i]) for i in range(3)]

    ga = g[g.alpha == alpha]
    la = long[long.alpha == alpha]
    for r in rungs:
        s = ga[ga.gain_index == r].groupby("M")[["D_corr", "D_cov"]].median()
        pc = la[(la.gain_index == r) & (la.model == "corr_one")].groupby("M").pred.median()
        p2 = la[(la.gain_index == r) & (la.model == "cov_two")].groupby("M").pred.median()
        if s.empty:
            continue
        col = colors[r]
        Mv = s.index.values.astype(float)
        # (a) the test as proposed: M/D - 1 against M - 1
        y = Mv / s.D_corr.values - 1
        ok = (Mv > 1) & (y > 0)
        a_ax[0].plot(Mv[ok] - 1, y[ok], "o", ms=4.5, color=col, mec="white", mew=0.6, zorder=3)
        yp = Mv / pc.reindex(s.index).values - 1
        okp = (Mv > 1) & (yp > 0)
        a_ax[0].plot(Mv[okp] - 1, yp[okp], "-", lw=1.2, color=col, zorder=2)
        # (b) D(M), correlation-based, measured vs one-number prediction
        a_ax[1].plot(Mv, s.D_corr.values, "o", ms=4.5, color=col, mec="white", mew=0.6, zorder=3)
        a_ax[1].plot(Mv, pc.reindex(s.index).values, "-", lw=1.2, color=col, zorder=2)
        # (c) D(M), covariance-based, measured vs two-number fit
        a_ax[2].plot(Mv, s.D_cov.values, "o", ms=4.5, color=col, mec="white", mew=0.6, zorder=3)
        a_ax[2].plot(Mv, p2.reindex(s.index).values, "-", lw=1.2, color=col, zorder=2)

    a_ax[0].set(xscale="log", yscale="log", xlabel="M − 1", ylabel="M / D − 1")
    a_ax[0].set_title("(a) Correlation-based: the proposed test\n"
                      "dots = measured, line = prediction (slope 1)", loc="left")
    for ax, t in [(a_ax[1], "(b) Correlation-based D(M)\ndots = measured, line = one-number prediction"),
                  (a_ax[2], "(c) Covariance-based D(M)\ndots = measured, line = two-number fit")]:
        ax.plot([Ms[0], N], [Ms[0], N], ":", color=INK2, lw=1, zorder=1)
        ax.text(40, 250, "dotted: D = M", color=INK2, fontsize=8, ha="right")
        ax.set(xscale="log", yscale="log", xlabel="M (neurons sampled)", ylabel="D (participation ratio)")
        ax.set_title(t, loc="left")

    cax = fig.add_subplot(gs[0, 3])
    sm = plt.cm.ScalarMappable(cmap=rung_cmap, norm=BoundaryNorm(np.arange(len(rungs) + 1) - 0.5,
                                                                  len(rungs)))
    cb = fig.colorbar(sm, cax=cax, ticks=range(len(rungs)))
    cb.ax.set_yticklabels([labels[r] for r in rungs], fontsize=7.5)
    cb.set_label("gain step (low → high)", color=INK)
    cb.outline.set_visible(False)

    im = heat(h_ax[0], misses, alpha, "corr_one", rungs, labels, Ms,
              "(d) Correlation-based, one-number prediction", True)
    heat(h_ax[1], misses, alpha, "cov_one", rungs, labels, Ms,
         "(e) Covariance-based, one-number prediction", False)
    heat(h_ax[2], misses, alpha, "cov_two", rungs, labels, Ms,
         "(f) Covariance-based, two-number fit", False)
    hcax = fig.add_subplot(gs[1, 3])
    cb2 = fig.colorbar(im, cax=hcax, extend="both")
    cb2.set_label("measured / predicted − 1  (%)\naveraged over the 8 networks", color=INK)
    cb2.outline.set_visible(False)

    n_net = nets[nets.alpha == alpha].realization.nunique()
    fig.suptitle(f"α = {alpha:g}  —  does D(M) follow  D = M / (a + (M−1)·b) ?   "
                 f"(N = {N}, {n_net} networks, mean over 10 random subsets per M; "
                 f"dots and lines in (a)–(c) are medians over networks)",
                 x=0.01, ha="left", fontsize=10.5)
    stem = f"hyperbola_alpha_{alpha:g}".replace(".", "p")
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(FIGDIR, f"{stem}.{ext}"), dpi=200 if ext == "png" else None,
                    bbox_inches="tight")
    plt.close(fig)
    return stem


def figure_summary(nets, misses, rungs, labels):
    alphas = sorted(nets.alpha.unique())
    largest = (misses.assign(abs_miss=misses.miss_pct.abs())
               .groupby(["alpha", "gain_index", "model"]).abs_miss.max().reset_index())
    a_med = nets.groupby(["alpha", "gain_index"]).a_cov.median().reset_index()

    fig = plt.figure(figsize=(16, 5.6))
    gs = fig.add_gridspec(1, 7, width_ratios=[1, 1, 1, 0.05, 0.42, 1.15, 0.05], wspace=0.14)
    axs = [fig.add_subplot(gs[0, i]) for i in (0, 1, 2, 5)]
    seq = LinearSegmentedColormap.from_list("seq", SEQ_BLUE)
    panels = [("corr_one", "Correlation-based,\none-number prediction"),
              ("cov_one", "Covariance-based,\none-number prediction"),
              ("cov_two", "Covariance-based,\ntwo-number fit")]
    for i, (model, title) in enumerate(panels):
        t = (largest[largest.model == model].pivot(index="gain_index", columns="alpha", values="abs_miss")
             .reindex(index=rungs, columns=alphas))
        im = axs[i].imshow(t.values, origin="lower", aspect="auto", cmap=seq, vmin=0, vmax=MISS_LIM,
                           interpolation="nearest")
        axs[i].set_title(f"{title}\nlargest miss over M (%)", loc="left")
    t = a_med.pivot(index="gain_index", columns="alpha", values="a_cov").reindex(index=rungs,
                                                                                 columns=alphas)
    im_a = axs[3].imshow(t.values, origin="lower", aspect="auto",
                         cmap=LinearSegmentedColormap.from_list("seqo", SEQ_ORANGE), vmin=1,
                         vmax=max(2.0, np.nanmax(t.values)), interpolation="nearest")
    axs[3].set_title("a = unevenness of neuron variances\n(1 = all equal; median over networks)",
                     loc="left")
    for j, ax in enumerate(axs):
        ax.set_xticks(range(len(alphas)), [f"{a:g}" for a in alphas])
        ax.set_yticks(range(len(rungs)), [labels[r] for r in rungs] if j == 0 else [])
        ax.set_xlabel("α (tail index; 2 = Gaussian)")
        ax.grid(False)
        for sp in ax.spines.values():
            sp.set_visible(False)
    cb = fig.colorbar(im, cax=fig.add_subplot(gs[0, 3]), extend="max")
    cb.set_label("% (averaged over networks; ≥ 20 is darkest)")
    cb.outline.set_visible(False)
    cb2 = fig.colorbar(im_a, cax=fig.add_subplot(gs[0, 6]))
    cb2.outline.set_visible(False)
    fig.suptitle("How well does one number (or two) describe the whole D(M) curve?", x=0.01, y=1.06,
                 ha="left", fontsize=11)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(FIGDIR, f"hyperbola_summary.{ext}"), dpi=200 if ext == "png" else None,
                    bbox_inches="tight")
    plt.close(fig)


# ------------------------------------------------------------------------------------------------
def main():
    global RESULTS, FIGDIR
    run = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_RUN
    if run != DEFAULT_RUN:                      # any other run gets its own folder, never overwrites v1's
        RESULTS = os.path.join(RESULTS, os.path.basename(run.rstrip("/")))
        FIGDIR = os.path.join(RESULTS, "figures")
    os.makedirs(FIGDIR, exist_ok=True)
    rng = np.random.default_rng(20261125)

    log(f"run: {run}")
    log(f"[check 1] identity PR(eigenvalues) == M/(1+(M-1)cbar): worst rel. diff "
        f"{check_identity(rng):.1e}  PASS")
    sub = check_random_subset_mean(rng)
    log("[check 2] mean cbar over random subsets / full-network c: "
        + ", ".join(f"M={k}: {v:.4f}" for k, v in sub.items()) + "  PASS")

    m = pd.read_csv(os.path.join(run, "metrics.csv"))
    N = int(m.M.max())
    log(f"[check 3] M = N = {N} is identical across repeats: worst spread "
        f"{check_run(m, N):.1e}  PASS")
    log(f"data: {len(m)} rows; alphas {sorted(m.alpha.unique())}; "
        f"{m.realization.nunique()} networks; {m.gain_index.nunique()} gain steps; "
        f"M {sorted(m.M.unique())}; {m.repeat.nunique()} subsets per M")

    g, nets, long, misses, labels = analyse(m, N)
    rungs = sorted(nets.gain_index.unique())
    nets.to_csv(os.path.join(RESULTS, "per_network.csv"), index=False)
    misses.drop(columns=["logr_mean", "logr_sd"]).to_csv(os.path.join(RESULTS, "misses.csv"),
                                                         index=False)

    colors, rung_cmap = rung_colors(rungs)
    for alpha in sorted(nets.alpha.unique()):
        stem = figure_alpha(alpha, g, nets, long, misses, rungs, labels, N, colors, rung_cmap)
        log(f"figure: {os.path.relpath(os.path.join(FIGDIR, stem + '.png'), STUDY)}")
    figure_summary(nets, misses, rungs, labels)
    log(f"figure: {os.path.relpath(os.path.join(FIGDIR, 'hyperbola_summary.png'), STUDY)}")

    # ---- printed summary ----
    pd.set_option("display.width", 200)
    largest = (misses.assign(a=misses.miss_pct.abs()).groupby(["model", "alpha"]).a.max()
               .unstack("model"))
    log("\nLargest network-averaged miss over all gain steps and M (%), by alpha:")
    log(largest[["corr_one", "corr_naive_one", "cov_one", "cov_two"]].round(1).to_string())
    small = misses[misses.M < N]
    for model in ["corr_one", "cov_one", "cov_two"]:
        s = small[small.model == model].miss_pct.abs()
        log(f"{model:9s}: share of (alpha, gain, M) cells with |miss| > 2% : {np.mean(s > 2):.3f};"
            f"  > 5% : {np.mean(s > 5):.3f}")
    per_net = long[(long.model == "corr_one") & (long.M < N)]
    log("\nSingle networks (not averaged), correlation-based one-number: median |miss| by M (%):")
    log((per_net.assign(a=(per_net.ratio - 1).abs() * 100).groupby("M").a.median()).round(2)
        .to_string())
    cv = g[g.M < N].groupby("M").cv_corr.median()
    log("Spread of D between the 10 random subsets (median coefficient of variation) by M:")
    log(cv.round(3).to_string())
    log("\nTwo-number fit, a (variance unevenness), median over networks and gain steps, by alpha:")
    log(nets.groupby("alpha").a_cov.median().round(2).to_string())


if __name__ == "__main__":
    main()
