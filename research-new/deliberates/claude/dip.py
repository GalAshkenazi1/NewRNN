import numpy as np, pandas as pd, os
R="research-new/q2_critical_gain/v3/results_combined/q2v3_combined_20261125"
LAD=np.array([0.6,0.8,0.95,1.05,1.2,1.5,2.0,2.6])
u=pd.read_csv(f"{R}/units.csv"); u=u[~u.excluded.astype(bool)]
rows=[]
for a,grp in u.groupby("alpha"):
    M=[];S=[]
    for _,r in grp.iterrows():
        f=f"{R}/probes/probe_a{r.alpha}_r{int(r.realization)}.npz"
        if not os.path.exists(f): continue
        d=np.load(f); M.append(d["probe_mles"]); S.append(d["probe_ses"])
    M=np.array(M); S=np.array(S)
    l105,l120,l150=M[:,3],M[:,4],M[:,5]
    # dip floor over the rungs strictly above the instability and at/below g*_MLE median
    above=M[:,3:6]                      # 1.05, 1.2, 1.5
    floor=above.min(axis=1)
    argf=LAD[3:6][above.argmin(axis=1)]
    # per-unit: does lambda fall between 1.05 and 1.2, beyond 3 combined SEs?
    se=np.sqrt(S[:,3]**2+S[:,4]**2)
    falls=(l120 < l105-3*se)
    rows.append(dict(alpha=a,n=len(M),
        lam105=np.median(l105),lam120=np.median(l120),lam150=np.median(l150),
        med_floor=np.median(floor), med_argfloor=np.median(argf),
        frac_falls=falls.mean(), frac_floor_at_105=(argf==1.05).mean()))
df=pd.DataFrame(rows)
pd.set_option("display.width",250)
print(df.to_string(index=False,float_format=lambda x:f"{x:+.4f}"))
