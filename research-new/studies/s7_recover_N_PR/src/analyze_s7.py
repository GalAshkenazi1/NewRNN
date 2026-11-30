"""Study 7 numbers for the README.

    python3 src/analyze_s7.py > logs/analysis.txt                 # results/      (N <= 4000)
    python3 src/analyze_s7.py bigN > logs/analysis_bigN.txt       # results/bigN/ (N <= 32000)
"""
import os, sys
import numpy as np
import pandas as pd

SUB = sys.argv[1] if len(sys.argv) > 1 else ""
RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", SUB)
net = pd.read_csv(os.path.join(RES, "networks.csv"))
r = pd.read_csv(os.path.join(RES, "recordings.csv"))
pct = lambda s, q: float(np.percentile(s, q))

print(f"{len(net)} networks, {len(r)} recordings; silent units in any network: {net.n_silent.sum()}")
print(f"PR(N)/N ranges {net.PR_over_N.min():.4f} .. {net.PR_over_N.max():.3f}\n")

print("1. Formula II's misfit is the same at every point of the ridge (and equals formula I's)")
L = r[["loss_I", "loss_II", "loss_ridge_Ntrue", "loss_ridge_K"]].to_numpy()
spread = (L.max(1) - L.min(1)) / L.min(1)
print(f"   largest relative difference between the four misfits, over all recordings: {spread.max():.1e}\n")

print("2. The subset fit returns the recorded units' own c (from PR(K) alone)")
e = (r.c_fit / r.c_K - 1).abs() * 100
for K, s in e.groupby(r.K):
    print(f"   K={K:3d}: median {s.median():.2f}%   90th pct {pct(s, 90):.2f}%")
print()

print("3. Formula II's N estimate vs the truth (start N0 = 5K)")
r["N0"] = 5.0 * r.K
for K, s in r.groupby("K"):
    rho = np.corrcoef(np.log(s.N_active), np.log(s.N_II))[0, 1]
    print(f"   K={K:3d}: N_hat/N0 median {np.median(s.N_II / s.N0):.2f} "
          f"[10-90%: {pct(s.N_II / s.N0, 10):.2f}-{pct(s.N_II / s.N0, 90):.2f}]   "
          f"N_hat/N_true median {np.median(s.N_II / s.N_active):.2f} "
          f"[{pct(s.N_II / s.N_active, 10):.2f}-{pct(s.N_II / s.N_active, 90):.2f}]   "
          f"corr(log N_hat, log N) = {rho:+.2f}")
print()

print("4. Formula I overestimates PR(N) by about p/(1-p), p = PR(N)/N  (K = 400 where possible)")
best = r[r.K == r.groupby(["alpha", "N", "g_ratio"]).K.transform("max")]
g = best.groupby(["alpha", "N", "g_ratio"]).agg(p=("PR_N", "first"), N=("N_active", "first"),
                                                errI=("P_I", "median"), PR_N=("PR_N", "first"))
g["p"] = g.PR_N / g.N
g["errI"] = 100 * (g.errI / g.PR_N - 1)
g["theory"] = 100 * g.p / (1 - g.p)
pd.set_option("display.width", 140)
print(g.sort_values("p")[["PR_N", "p", "errI", "theory"]].round(3).to_string())
for lo, hi in [(0, 0.01), (0.01, 0.05), (0.05, 0.2), (0.2, 1)]:
    s = g[(g.p >= lo) & (g.p < hi)]
    if len(s):
        print(f"   PR/N in [{lo}, {hi}): {len(s)} networks, formula I overestimate median "
              f"{s.errI.median():.1f}%, range {s.errI.min():.1f}..{s.errI.max():.1f}%")
print()

print("5. PR(N) estimate with N given: |error| by K (all networks, all recordings)")
r["eK"] = 100 * (r.P_Nknown / r.PR_N - 1)
for K, s in r.groupby("K"):
    print(f"   K={K:3d}: median |err| {s.eK.abs().median():5.1f}%   90th pct {pct(s.eK.abs(), 90):6.1f}%   "
          f"median signed {s.eK.median():+5.1f}%")
print("   ... split by alpha (K = 200):")
for a, s in r[r.K == 200].groupby("alpha"):
    print(f"   alpha={a}: median |err| {s.eK.abs().median():5.1f}%   90th pct {pct(s.eK.abs(), 90):6.1f}%")
print("   ... split by gain (K = 200):")
for gr, s in r[r.K == 200].groupby("g_ratio"):
    print(f"   g={gr}: median |err| {s.eK.abs().median():5.1f}%   90th pct {pct(s.eK.abs(), 90):6.1f}%")
print()

print("6. Is the recorded c an unbiased guess of the network's c? median c_K/c_N - 1 by K")
for K, s in r.groupby("K"):
    print(f"   K={K:3d}: median {100 * np.median(s.c_K / s.c_N - 1):+.1f}%  "
          f"mean {100 * np.mean(s.c_K / s.c_N - 1):+.1f}%")

if "PR_N_split" in net:
    print("\n7. By network size N (K = 200): PR(N)/N, recording-length effect, and both N-known estimates")
    r2 = r[r.K == 200].copy()
    r2["eK_abs"] = 100 * (r2.P_Nknown / r2.PR_N - 1).abs()
    r2["plain_vs_long"] = r2.P_Nknown / r2.PR_N_split
    r2["eKs_abs"] = 100 * (r2.P_Nknown_split / r2.PR_N_split - 1).abs()
    r2["eKs"] = 100 * (r2.P_Nknown_split / r2.PR_N_split - 1)
    r2["ratioI"] = r2.P_I / r2.PR_N
    nt = net.assign(p=net.PR_N / net.N_active, split_over_plain=net.PR_N_split / net.PR_N)
    for N, s_ in r2.groupby("N"):
        n_ = nt[nt.N == N]
        print(f"   N={N:6d}: PR/N median {n_.p.median():.3f} [{n_.p.min():.3f}-{n_.p.max():.3f}]   "
              f"split/plain PR(N) median {n_.split_over_plain.median():.2f} [max {n_.split_over_plain.max():.2f}]   "
              f"formula I / truth median {s_.ratioI.median():.2f}   "
              f"N known: |err| vs plain {s_.eK_abs.median():.1f}% (90th {pct(s_.eK_abs, 90):.1f}%)   "
              f"plain est / split truth median {s_.plain_vs_long.median():.2f} [min {s_.plain_vs_long.min():.2f}]   "
              f"split est |err| {s_.eKs_abs.median():.1f}% (90th {pct(s_.eKs_abs, 90):.1f}%, signed median {s_.eKs.median():+.1f}%)")
    print("\n8. Networks where the recording length matters most (split/plain PR(N) > 1.3)")
    print(nt[nt.split_over_plain > 1.3].sort_values("split_over_plain", ascending=False)
          [["alpha", "N", "g_ratio", "PR_N", "PR_N_split", "split_over_plain"]].round(2).to_string(index=False))
    print("\n9. Split-halves N-known estimate by K, all N (|error| vs split-halves truth)")
    rr = r.assign(e=100 * (r.P_Nknown_split / r.PR_N_split - 1))
    for K, s_ in rr.groupby("K"):
        print(f"   K={K:3d}: median |err| {s_.e.abs().median():5.1f}%   90th {pct(s_.e.abs(), 90):6.1f}%   "
              f"signed median {s_.e.median():+5.1f}%")
