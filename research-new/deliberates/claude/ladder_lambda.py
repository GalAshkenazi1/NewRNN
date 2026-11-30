import numpy as np, pandas as pd, os
R="research-new/q2_critical_gain/v3/results/q2v3_20261118T162235"
u=pd.read_csv(f"{R}/units.csv")
kept=u[~u.excluded.astype(bool)]
rows=[]
for a,grp in kept.groupby("alpha"):
    M=[]; G=[]
    for _,r in grp.iterrows():
        f=f"{R}/probes/probe_a{r.alpha}_r{int(r.realization)}.npz"
        if not os.path.exists(f): continue
        d=np.load(f)
        M.append(d["probe_mles"]); G.append(d["probe_gains"]/r.g_star_eig)
    M=np.array(M); G=np.array(G)
    assert np.allclose(G, G[0], rtol=1e-9), a
    rows.append(dict(alpha=a, n=len(M), **{f"g{g:.2f}": np.median(M[:,i]) for i,g in enumerate(G[0])}))
df=pd.DataFrame(rows)
pd.set_option("display.width",200)
print(df.to_string(index=False, float_format=lambda x: f"{x:+.4f}"))
print()
# how far up the normalised gain axis does |median lambda| stay under each band?
gt=G[0]
for band in (0.001,0.01,0.025,0.05):
    out=[]
    for _,r in df.iterrows():
        lam=np.array([r[f"g{g:.2f}"] for g in gt])
        sel=gt>=1.0
        ok=np.abs(lam[sel])<=band
        # last ladder gain from 1.05 up at which |lam| still <= band (contiguous)
        last=1.0
        for g,o in zip(gt[sel],ok):
            if o: last=g
            else: break
        out.append(f"a={r.alpha}: {last}")
    print(f"|lambda|<={band}: ", "  ".join(out))
