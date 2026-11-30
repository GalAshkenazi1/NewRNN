import numpy as np, pandas as pd, os
from scipy.stats import spearmanr
R="research-new/q2_critical_gain/v3/results_combined/q2v3_combined_20261125"
u=pd.read_csv(f"{R}/units.csv"); u=u[~u.excluded.astype(bool)]
rows=[]
for a,grp in u.groupby("alpha"):
    dep=[];gap=[];rat=[];rho=[]
    for _,r in grp.iterrows():
        f=f"{R}/probes/probe_a{r.alpha}_r{int(r.realization)}.npz"
        if not os.path.exists(f): continue
        d=np.load(f); M=d["probe_mles"]
        dep.append(-min(M[3:6].min(),0.0))       # depth of the dip below zero
        gap.append(r.g_star_mle-r.g_star_eig); rat.append(r.ratio); rho.append(r.rho_W0)
    dep=np.array(dep);gap=np.array(gap);rat=np.array(rat)
    s1=spearmanr(dep,gap); s2=spearmanr(dep,rat)
    rows.append(dict(alpha=a,n=len(dep),med_depth=np.median(dep),
        rho_depth_gap=s1.statistic,p_gap=s1.pvalue,
        rho_depth_ratio=s2.statistic,p_ratio=s2.pvalue))
df=pd.DataFrame(rows); pd.set_option("display.width",250)
print(df.to_string(index=False,float_format=lambda x:f"{x:+.4f}"))
