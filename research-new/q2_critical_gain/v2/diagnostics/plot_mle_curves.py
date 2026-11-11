"""MLE(g) probe curves for units flagged not_mono / multi-crossing.

Reads the saved probe curves (probe_gains / probe_mles / probe_ses) -- no new simulation.
Colour encodes POLARITY of the exponent at each probe, which is a diverging job:
  confidently positive (chaotic)  -> red   pole
  confidently negative (ordered)  -> blue  pole
  |MLE| < Z*se (unresolved)       -> neutral grey midpoint
"""
import csv, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import NullFormatter

BASE = "/home/gal-ashkenazi/code/RNN Research/NewRNN/research-new/q2_critical_gain/v2/results"
RUN  = "q2v2_mle_20261109T163929"
OUT  = f"{BASE}/{RUN}/figures"
os.makedirs(OUT, exist_ok=True)
Z = 2.0

# --- design tokens (dataviz reference palette, light surface) ---
SURFACE   = "#fcfcfb"
INK       = "#0b0b0b"
INK_2     = "#52514e"
MUTED     = "#898781"
GRID      = "#e1e0d9"
AXIS      = "#c3c2b7"
POS       = "#e34948"   # diverging warm pole: MLE > 0, chaotic
NEG       = "#2a78d6"   # diverging cool pole: MLE < 0, ordered
NEUTRAL   = "#898781"   # neutral midpoint: unresolved

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE, "text.color": INK,
    "axes.labelcolor": INK_2, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.edgecolor": AXIS, "font.size": 8, "axes.titlesize": 9,
})

BARNOTE = "Bars show the spread of the running Lyapunov estimate over the final half of accumulation (mle_se) — a convergence floor,\nnot a sampling standard error; it is the quantity the bisection's stop-at-noise rule compares |MLE| against."

rows = list(csv.DictReader(open(f"{BASE}/{RUN}/units.csv")))

def probe(a, r):
    d = np.load(f"{BASE}/{RUN}/probes/probe_a{a}_r{r}.npz")
    g, m, s = d["probe_gains"], d["probe_mles"], d["probe_ses"]
    return g, m, np.where(s > 0, s, np.nan)

def classify(m, s):
    z = m / s
    st = np.full(len(m), "noise", dtype=object)
    st[z >  Z] = "pos"
    st[z < -Z] = "neg"
    return st

def geig_of(rec):
    return float(rec["g_star_eig"])

recs = {(r["alpha"], r["realization"]): r for r in rows}
flagged, genuine = [], []
for rec in rows:
    a, r = rec["alpha"], rec["realization"]
    if not (rec["not_mono"] == "true" or int(rec["n_sign_changes"]) > 1): continue
    g, m, s = probe(a, r); st = classify(m, s)
    gen = False
    for i in range(len(m)):
        if st[i] == "pos":
            gen = any(st[j] == "neg" for j in range(i+1, len(m))); break
    flagged.append((rec, g, m, s, st, gen))
    if gen: genuine.append((rec, g, m, s, st, gen))

def draw_panel(ax, rec, g, m, s, st):
    geig = geig_of(rec); x = g / geig
    ax.axhline(0, color=AXIS, lw=1.0, zorder=1)
    ax.plot(x, m, "-", color=MUTED, lw=1.2, alpha=.55, zorder=2)
    for state, col in (("neg", NEG), ("pos", POS), ("noise", NEUTRAL)):
        k = st == state
        if not k.any(): continue
        ax.errorbar(x[k], m[k], yerr=s[k], fmt="o", ms=5.5, lw=0, elinewidth=1.4,
                    capsize=2.5, color=col, ecolor=col, zorder=4,
                    markeredgecolor=SURFACE, markeredgewidth=0.8)
    ratio = float(rec["ratio"]) if rec["ratio"] not in ("", "NaN") else np.nan
    if np.isfinite(ratio):
        ax.axvline(ratio, color=INK_2, ls=(0, (3, 2)), lw=1.1, zorder=3)
    ax.set_xscale("log"); ax.set_yscale("symlog", linthresh=1e-5, linscale=0.7)
    ax.set_xticks([0.6, 1.0, 1.5, 2.6]); ax.set_xticklabels(["0.6", "1", "1.5", "2.6"])
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.grid(True, which="major", color=GRID, lw=.7, zorder=0)
    ax.set_axisbelow(True)
    for sp in ("top", "right"): ax.spines[sp].set_visible(False)
    ax.set_title(f"α={rec['alpha']}  r={rec['realization']}   ratio={ratio:.3f}",
                 color=INK, pad=4)

LEG = [Line2D([], [], marker="o", ls="", ms=6, color=NEG,     label="MLE < 0, clear of the convergence floor: ordered"),
       Line2D([], [], marker="o", ls="", ms=6, color=POS,     label="MLE > 0, clear of the convergence floor: chaotic"),
       Line2D([], [], marker="o", ls="", ms=6, color=NEUTRAL, label=f"|MLE| < {Z:.0f}x convergence floor: unresolved"),
       Line2D([], [], ls=(0, (3, 2)), color=INK_2, label="reported g*_MLE / g*_eig")]

def figure(items, fname, title, sub, ncol=4):
    n = len(items); nrow = int(np.ceil(n / ncol))
    head_in = 0.34 + 0.165 * (sub.count("\n") + 1)   # inches reserved for title + note
    fig_h = 2.5*nrow + head_in + 0.55
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.05*ncol, fig_h), squeeze=False)
    for ax in axes.flat: ax.set_visible(False)
    for ax, (rec, g, m, s, st, _) in zip(axes.flat, items):
        ax.set_visible(True); draw_panel(ax, rec, g, m, s, st)
    for i in range(nrow):
        axes[i][0].set_ylabel("MLE  (symlog)", color=INK_2)
    for j in range(ncol):
        for i in range(nrow - 1, -1, -1):
            if axes[i][j].get_visible(): axes[i][j].set_xlabel("g / g*_eig", color=INK_2); break
    fig.suptitle(title, color=INK, fontsize=12, x=0.012, ha="left", y=1 - 0.16/fig_h, weight="bold")
    fig.text(0.012, 1 - 0.40/fig_h, sub, color=INK_2, fontsize=8.0, ha="left", va="top")
    fig.legend(handles=LEG, loc="lower center", ncol=4, frameon=False,
               bbox_to_anchor=(0.5, -0.004), fontsize=8.2, labelcolor=INK_2)
    fig.tight_layout(rect=[0, 0.45/fig_h, 1, 1 - head_in/fig_h])
    fig.savefig(f"{OUT}/{fname}", dpi=160, bbox_inches="tight")
    plt.close(fig); print(f"wrote {OUT}/{fname}  ({len(items)} panels)")

figure(genuine, "mle_curves_genuine_nonmono.png",
       "Genuinely non-monotonic MLE(g)",
       f"{len(genuine)} of {len(flagged)} flagged units: a resolved positive exponent is followed by a resolved negative one.\n"
       "The exponent truly returns below zero above the first crossing — these are not noise.\n" + BARNOTE, ncol=4)

noise = [f for f in flagged if not f[5]]
noise.sort(key=lambda f: (float(f[0]["alpha"]), int(f[0]["realization"])))
sel = noise[::max(1, len(noise)//12)][:12]
figure(sel, "mle_curves_noise_flagged.png",
       "Noise-flagged “multi-crossings”",
       f"{len(noise)} of {len(flagged)} flagged units. Every sign flip sits within {Z:.0f}σ of zero (grey):\n"
       "the exponent is unresolved near g*_eig, so its sign is decided by convergence noise, not dynamics.\n" + BARNOTE, ncol=4)
