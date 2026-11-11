import csv, numpy as np, os, collections, sys
BASE="/home/gal-ashkenazi/code/RNN Research/NewRNN/research-new/q2_critical_gain/v2/results"
RUN=sys.argv[1] if len(sys.argv)>1 else "q2v2_mle_20261109T163929"
Z=2.0
rows=list(csv.DictReader(open(f"{BASE}/{RUN}/units.csv")))
out=[]
for rec in rows:
    a,r=rec['alpha'],rec['realization']
    p=f"{BASE}/{RUN}/probes/probe_a{a}_r{r}.npz"
    if not os.path.exists(p): continue
    d=np.load(p); g,m,s=d['probe_gains'],d['probe_mles'],np.where(d['probe_ses']>0,d['probe_ses'],np.nan)
    geig=float(rec['g_star_eig']); x=g/geig; z=m/s
    # FIRST sign change (what the code reports)
    first=next((i for i in range(len(m)-1) if m[i]<=0<m[i+1]), None)
    # LAST transition into a terminal all-positive tail
    last=None
    for i in range(len(m)-1):
        if m[i]<=0<m[i+1] and all(m[j]>0 for j in range(i+1,len(m))): last=i
    # is there a RESOLVED negative probe strictly above the first crossing?
    resolved_neg_above = first is not None and any(z[j]<-Z for j in range(first+1,len(m)))
    out.append(dict(a=float(a), r=int(r),
                    rep=float(rec['ratio']) if rec['ratio'] not in ('','NaN') else np.nan,
                    first_mid=(x[first]+x[first+1])/2 if first is not None else np.nan,
                    last_mid=(x[last]+x[last+1])/2 if last is not None else np.nan,
                    rneg=resolved_neg_above))
print(f"RUN {RUN}  n={len(out)}")
bad=[o for o in out if o['rneg']]
print(f"\nUnits with a RESOLVED NEGATIVE exponent ABOVE the reported crossing: {len(bad)}/{len(out)} ({len(bad)/len(out)*100:.1f}%)")
print("  -> for these the reported g*_MLE cannot be chaos onset.\n")
ct=collections.Counter(o['a'] for o in out); cb=collections.Counter(o['a'] for o in bad)
print("  by alpha:")
for a in sorted(ct): print(f"    alpha={a:<5} {cb.get(a,0):2}/{ct[a]:2} ({cb.get(a,0)/ct[a]*100:5.1f}%)")
print("\nImpact on the ratio, using the LAST crossing instead of the first:")
print(f"{'alpha':>5} {'n':>3} {'median reported':>15} {'median last-cross':>18} {'x factor':>9}")
for a in sorted(ct):
    g=[o for o in out if o['a']==a and np.isfinite(o['rep']) and np.isfinite(o['last_mid'])]
    if not g: continue
    mr=float(np.median([o['rep'] for o in g])); ml=float(np.median([o['last_mid'] for o in g]))
    print(f"{a:5} {len(g):3} {mr:15.4f} {ml:18.4f} {ml/mr:9.2f}")
