# Top exponent vs network size for the three (alpha, g) cases run up to N = 32000, with formula [L14] as a reference level.
import os, json, csv
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
HERE = os.path.dirname(os.path.abspath(__file__)); RES = os.path.join(HERE, "..", "results")
th = {(d["alpha"], d["g"]): d["lam"] for d in json.load(open(os.path.join(RES, "theory_results.json")))}
pts = {}
for r in csv.DictReader(open(os.path.join(RES, "comparison.csv"))):
    pts.setdefault((float(r["alpha"]), float(r["g"])), []).append((int(r["N"]), float(r["sim_lam1"])))
for l in open(os.path.join(RES, "bigN_results.jsonl")):
    d = json.loads(l); pts.setdefault((d["alpha"], d["g"]), []).append((d["N"], d["lam"][0]))
ann = {}
for l in open(os.path.join(RES, "annealed_results.jsonl")):
    d = json.loads(l); ann.setdefault((d["alpha"], d["g"]), []).append((d["N"], d["lam"][0]))
INK, MUTED, GRID = "#2b2b29", "#8a8984", "#e6e5e0"
cases = [((1.0, 1.5), "#2a78d6", "o"), ((1.5, 1.5), "#eb6834", "s"), ((1.5, 0.75), "#1baf7a", "^")]
fig, ax = plt.subplots(figsize=(7.2, 4.4))
for (a, g), col, mk in cases:
    P = sorted(pts[(a, g)]); N = [p[0] for p in P]; L = [p[1] for p in P]
    ax.plot(N, L, color=col, lw=2, marker=mk, ms=8, mec="white", mew=1.2, label=f"α = {a:g}, g = {g:g}: fixed W", zorder=3)
    A = sorted(ann[(a, g)]); ax.plot([p[0] for p in A], [p[1] for p in A], ls="none", marker=mk, ms=8, mfc="none", mec=col, mew=1.5,
                                    label=f"α = {a:g}, g = {g:g}: W redrawn each step", zorder=3)
    ax.axhline(th[(a, g)], color=col, lw=1.5, ls="--", zorder=1)
    ax.annotate(f"formula [L14] = {th[(a, g)]:.3f}", (520, th[(a, g)]), xytext=(0, 4), textcoords="offset points", color=INK, fontsize=8.5)
ax.set_xscale("log"); Ns = [500, 1000, 2000, 4000, 8000, 16000, 32000]
ax.set_xticks(Ns); ax.set_xticklabels([f"{n//1000}k" if n >= 1000 else str(n) for n in Ns]); ax.minorticks_off()
ax.set_xlabel("network size N", color=INK); ax.set_ylabel("top Lyapunov exponent (per step)", color=INK)
for s in ("top", "right"): ax.spines[s].set_visible(False)
for s in ("left", "bottom"): ax.spines[s].set_color(MUTED)
ax.tick_params(colors=MUTED, labelcolor=INK); ax.grid(axis="y", color=GRID, lw=0.8)
ax.legend(frameon=False, fontsize=8.5, loc="center left", bbox_to_anchor=(1.0, 0.5))
fig.tight_layout(); fig.savefig(os.path.join(RES, "lambda_vs_N.png"), dpi=150, facecolor="#fcfcfb")
