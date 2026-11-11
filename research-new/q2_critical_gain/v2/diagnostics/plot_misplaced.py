import csv, os, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import NullFormatter
exec(open("/tmp/claude-1000/-home-gal-ashkenazi-code-RNN-Research-NewRNN/78e37d76-cd47-487b-bae6-1906b2990768/scratchpad/plot_mle_curves.py").read().split("rows = list(csv.DictReader")[0])

BASE="/home/gal-ashkenazi/code/RNN Research/NewRNN/research-new/q2_critical_gain/v2/results"
RUN="q2v2_mle_20261109T163929"; OUT=f"{BASE}/{RUN}/figures"; Z=2.0
rows=list(csv.DictReader(open(f"{BASE}/{RUN}/units.csv")))
GOOD="#0ca30c"

items=[]
for rec in rows:
    a,r=rec['alpha'],rec['realization']
    p=f"{BASE}/{RUN}/probes/probe_a{a}_r{r}.npz"
    if not os.path.exists(p): continue
    d=np.load(p); g,m=d['probe_gains'],d['probe_mles']
    s=np.where(d['probe_ses']>0,d['probe_ses'],np.nan); z=m/s
    first=next((i for i in range(len(m)-1) if m[i]<=0<m[i+1]), None)
    if first is None: continue
    if not any(z[j]<-Z for j in range(first+1,len(m))): continue   # need a RESOLVED negative above
    last=None
    for i in range(len(m)-1):
        if m[i]<=0<m[i+1] and all(m[j]>0 for j in range(i+1,len(m))): last=i
    items.append((rec,g,m,s,z,first,last))
items.sort(key=lambda t:(float(t[0]['alpha']), int(t[0]['realization'])))
items=[t for t in items if float(t[0]['alpha'])==1.0][:12]

ncol=4; nrow=int(np.ceil(len(items)/ncol))
fig,axes=plt.subplots(nrow,ncol,figsize=(3.05*ncol,2.5*nrow+1.15),squeeze=False)
for ax in axes.flat: ax.set_visible(False)
for ax,(rec,g,m,s,z,first,last) in zip(axes.flat,items):
    ax.set_visible(True); geig=float(rec['g_star_eig']); x=g/geig
    ax.axhline(0,color=AXIS,lw=1.0,zorder=1)
    ax.plot(x,m,"-",color=MUTED,lw=1.2,alpha=.55,zorder=2)
    st=np.where(z>Z,"pos",np.where(z<-Z,"neg","noise"))
    for state,col in (("neg",NEG),("pos",POS),("noise",NEUTRAL)):
        k=st==state
        if k.any():
            ax.errorbar(x[k],m[k],yerr=s[k],fmt="o",ms=5.5,lw=0,elinewidth=1.4,capsize=2.5,
                        color=col,ecolor=col,zorder=4,markeredgecolor=SURFACE,markeredgewidth=0.8)
    rep=float(rec['ratio'])
    ax.axvline(rep,color=INK_2,ls=(0,(3,2)),lw=1.2,zorder=3)
    if last is not None:
        lm=(x[last]+x[last+1])/2
        ax.axvline(lm,color=GOOD,ls="-",lw=1.6,alpha=.85,zorder=3)
        ax.set_title(f"α={rec['alpha']}  r={rec['realization']}\nreported {rep:.3f}  →  last crossing ≈ {lm:.2f}   ({lm/rep:.1f}×)",
                     color=INK,pad=4,fontsize=8.2)
    else:
        ax.set_title(f"α={rec['alpha']}  r={rec['realization']}\nreported {rep:.3f}  →  never resolved positive",
                     color=INK,pad=4,fontsize=8.2)
    ax.set_xscale("log"); ax.set_yscale("symlog",linthresh=1e-5,linscale=0.7)
    ax.set_xticks([0.6,1.0,1.5,2.6]); ax.set_xticklabels(["0.6","1","1.5","2.6"])
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.grid(True,which="major",color=GRID,lw=.7,zorder=0); ax.set_axisbelow(True)
    for sp in ("top","right"): ax.spines[sp].set_visible(False)
for i in range(nrow): axes[i][0].set_ylabel("MLE  (symlog)",color=INK_2)
for j in range(ncol):
    for i in range(nrow-1,-1,-1):
        if axes[i][j].get_visible(): axes[i][j].set_xlabel("g / g*_eig",color=INK_2); break
LEG=[Line2D([],[],marker="o",ls="",ms=6,color=NEG,label="MLE < 0, clear of the convergence floor: ordered"),
     Line2D([],[],marker="o",ls="",ms=6,color=POS,label="MLE > 0, clear of the convergence floor: chaotic"),
     Line2D([],[],marker="o",ls="",ms=6,color=NEUTRAL,label="|MLE| < 2x convergence floor: unresolved"),
     Line2D([],[],ls=(0,(3,2)),color=INK_2,label="reported g*_MLE (first crossing)"),
     Line2D([],[],ls="-",lw=1.6,color=GOOD,label="last crossing into the chaotic tail")]
fig.suptitle("Reported g*_MLE is not chaos onset:  α = 1.0",color=INK,fontsize=12,x=0.012,ha="left",y=0.995,weight="bold")
fig.text(0.012,0.957,
  "find_g_mle returns the FIRST sign change. Near g*_eig the exponent is unresolved, so a noise-driven flip is\n"
  "recorded as onset — while the exponent is still decisively NEGATIVE (blue) at much larger gains.\n"
  "Bars = spread of the running estimate over the final half of accumulation (a convergence floor, not a sampling SE).\n"
  "The finding does not rest on them: using an se-free threshold (MLE < -1e-3) gives 30.0% of alpha=1 units, same as here.",
  color=INK_2,fontsize=8.6,ha="left",va="top")
fig.legend(handles=LEG,loc="lower center",ncol=5,frameon=False,bbox_to_anchor=(0.5,-0.004),fontsize=8.2,labelcolor=INK_2)
fig.tight_layout(rect=[0,0.038,1,0.925])
fig.savefig(f"{OUT}/mle_misplaced_onset_alpha1.png",dpi=160,bbox_inches="tight")
print(f"wrote {OUT}/mle_misplaced_onset_alpha1.png ({len(items)} panels)")
