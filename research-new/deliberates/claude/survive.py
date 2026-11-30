import os, numpy as np, pandas as pd
Q2 = "research-new/q2_critical_gain/v3/results_combined/q2v3_combined_20261125"
LAD = np.array([0.6,0.8,0.95,1.05,1.2,1.5,2.0,2.6])
u = pd.read_csv(os.path.join(Q2,"units.csv")); u["excluded"]=u.excluded.astype(bool)
u = u[~u.excluded].reset_index(drop=True)
L = np.empty((len(u),8))
for i,rec in enumerate(u.itertuples()):
    p = os.path.join(Q2,"probes",f"probe_a{float(rec.alpha)!s}_r{int(rec.realization)}.npz")
    if not os.path.exists(p): p = os.path.join(Q2,"probes",f"probe_a{rec.alpha:g}_r{int(rec.realization)}.npz")
    z = np.load(p); g = np.asarray(z["probe_gains"],float); o=np.argsort(g)
    L[i] = np.asarray(z["probe_mles"],float)[o]
# s(gtil) = exp(lambda)/gtil : the per-step growth rate relative to the frozen-at-origin value g*rho(W0)
S = np.exp(L)/LAD[None,:]
rows=[]
for a in sorted(u.alpha.unique()):
    m = (u.alpha==a).to_numpy()
    rows.append([a, m.sum()] + list(np.median(S[m],axis=0)))
df = pd.DataFrame(rows, columns=["alpha","n"]+[f"{x:g}" for x in LAD])
pd.set_option("display.width",200)
print("median s = exp(lambda)/gtil, per alpha, at the 8 ladder rungs\n")
print(df.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
print("\nmedian lambda, same cells (for the doc's cross-check)\n")
rows=[[a,(u.alpha==a).sum()]+list(np.median(L[(u.alpha==a).to_numpy()],axis=0)) for a in sorted(u.alpha.unique())]
print(pd.DataFrame(rows,columns=["alpha","n"]+[f"{x:g}" for x in LAD]).to_string(index=False,float_format=lambda v:f"{v:+.4f}"))
