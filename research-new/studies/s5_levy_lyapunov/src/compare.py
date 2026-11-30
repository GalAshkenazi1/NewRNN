# Compare simulated top Lyapunov exponents with the predicted bulk edge [L14].
# Writes results/comparison.csv and results/edge_vs_sim.png.
import os, json, csv, warnings
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__)); RES = os.path.join(HERE, "..", "results")
import sys; sys.path.insert(0, HERE)
from theory import edge, Xs

sim = [json.loads(l) for l in open(os.path.join(RES, "sim_results.jsonl"))]
th = {(d["alpha"], d["g"]): d for d in json.load(open(os.path.join(RES, "theory_results.json")))}

# group seeds
grp = {}
for r in sim:
    grp.setdefault((r["alpha"], r["g"], r["N"]), []).append(r)
rows = []
for (a, g, N), rs in sorted(grp.items()):
    lam1 = [r["lam"][0] for r in rs]
    lam8 = [r["lam"][7] for r in rs]
    medh = float(np.mean([r["med_abs_h"] for r in rs]))
    sig_emp = medh / float(np.median(np.abs(Xs(a))))
    lam_emp = None
    if a < 2 and N == 4000 and sig_emp > 1e-3:
        lam_emp = edge(g, a, nth=16, sigma=sig_emp)["lam"]
    t = th[(a, g)]
    rows.append(dict(alpha=a, g=g, N=N, n_seeds=len(rs), sim_lam1=float(np.mean(lam1)),
                     sim_lam1_spread=float(np.ptp(lam1)), sim_lam8=float(np.mean(lam8)),
                     sim_med_abs_h=medh, theory_med_abs_h=t["med_abs_h_pred"],
                     theory_edge=t["lam"], theory_theta=t["th"], theory_edge_annealed=t["lam_annealed"],
                     theory_edge_with_sim_sigma=lam_emp))
with open(os.path.join(RES, "comparison.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)

# ---- figure: one panel per alpha, shared y ----
INK, MUTED, GRID = "#2b2b29", "#8a8984", "#e6e5e0"
NCOL = {1000: "#2a78d6", 2000: "#eb6834", 4000: "#1baf7a"}   # categorical slots 1-3, fixed order
NMK = {1000: "o", 2000: "s", 4000: "^"}
alphas = sorted({r["alpha"] for r in rows}, reverse=True)
fig, axes = plt.subplots(1, len(alphas), figsize=(4.2*len(alphas), 3.8), sharey=True)
for ax, a in zip(np.atleast_1d(axes), alphas):
    gs = sorted({g for (aa, g) in th if aa == a})
    ax.axhline(0, color=GRID, lw=1, zorder=0)
    ax.plot(gs, [th[(a, g)]["lam"] for g in gs], color=INK, lw=2, label="theory, N = ∞ [L14]", zorder=3)
    for N in sorted(NCOL):
        sub = [r for r in rows if r["alpha"] == a and r["N"] == N]
        ax.plot([r["g"] for r in sub], [r["sim_lam1"] for r in sub], ls="none", marker=NMK[N], ms=8,
                mfc=NCOL[N], mec="white", mew=1.2, label=f"simulation, N = {N}", zorder=4)
    if a < 2:
        sub = [r for r in rows if r["alpha"] == a and r["N"] == 4000 and r["theory_edge_with_sim_sigma"] is not None]
        ax.plot([r["g"] for r in sub], [r["theory_edge_with_sim_sigma"] for r in sub], ls="--", color=MUTED, lw=2,
                label="theory using the simulated input size (N = 4000)", zorder=2)
    ax.set_title(f"α = {a:g}" + ("  (Gaussian)" if a == 2 else ""), color=INK, fontsize=11)
    ax.set_xlabel("gain g", color=INK)
    ax.set_xscale("log"); ax.set_xticks(gs); ax.set_xticklabels([f"{g:g}" for g in gs])
    ax.minorticks_off()
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    for s in ("left", "bottom"): ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelcolor=INK)
    ax.grid(axis="y", color=GRID, lw=0.8)
np.atleast_1d(axes)[0].set_ylabel("top Lyapunov exponent (per step)", color=INK)
h, l = np.atleast_1d(axes)[-1].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=3, frameon=False, fontsize=9, bbox_to_anchor=(0.5, -0.02))
fig.tight_layout(rect=(0, 0.1, 1, 1))
fig.savefig(os.path.join(RES, "edge_vs_sim.png"), dpi=150, facecolor="#fcfcfb")
print("wrote", len(rows), "rows")
