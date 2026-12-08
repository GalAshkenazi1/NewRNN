import numpy as np
from math import pi, gamma, cos, log
rng = np.random.default_rng(23)
def sas(a,size,rng):
    th=(rng.random(size)-0.5)*pi; E=rng.exponential(size=size)
    return np.sin(a*th)/np.cos(th)**(1/a)*(np.cos(th*(1-a))/E)**((1-a)/a)
def Ca(a): return 2/pi if abs(a-1)<1e-12 else (1-a)/(gamma(2-a)*cos(pi*a/2))

GG=np.exp(np.linspace(np.log(0.02),np.log(1.5),400))
print("medians over seeds.  g_eig=1/rho (first fixed point born);")
print("g_Sig(t) = lowest gain with Sigma=(1/N)S log+(g|lam|) >= t  (t=0.01 ~ collective);")
print("g*_Xie   = Monte-Carlo Eq.7 at this N.\n")
print(f"{'alpha':>5} {'N':>5} {'seeds':>5} {'g_eig':>8} {'g_Sig(.003)':>12} {'g_Sig(.01)':>11} {'g_Sig(.03)':>11} {'g*_Xie':>8}")
for a in (1.0,1.5,1.8,2.0):
    for N,S in ((500,16),(1000,8),(2000,4)):
        ge,gs3,gs1,gs30=[],[],[],[]
        for _ in range(S):
            m=np.abs(np.linalg.eigvals(sas(a,(N,N),rng)/N**(1/a)))
            ge.append(1/m.max())
            S_=np.array([np.mean(np.maximum(np.log(g*m),0)) for g in GG])
            for lst,t in ((gs3,0.003),(gs1,0.01),(gs30,0.03)):
                i=np.argmax(S_>=t); lst.append(GG[i] if S_[i]>=t else np.nan)
        Xi=np.array([(1/a)*np.log(np.mean(np.abs(sas(a,N,rng))**a)) for _ in range(4000)])
        gx=float(np.exp(-Xi.mean()))
        f=lambda L: np.nanmedian(L)
        print(f"{a:>5} {N:>5} {S:>5} {f(ge):>8.4f} {f(gs3):>12.4f} {f(gs1):>11.4f} {f(gs30):>11.4f} {gx:>8.4f}")
