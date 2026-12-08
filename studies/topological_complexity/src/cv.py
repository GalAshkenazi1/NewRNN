import numpy as np
from math import pi
rng=np.random.default_rng(99)
def sas(a,size,rng):
    th=(rng.random(size)-0.5)*pi; E=rng.exponential(size=size)
    return np.sin(a*th)/np.cos(th)**(1/a)*(np.cos(th*(1-a))/E)**((1-a)/a)
GG=np.exp(np.linspace(np.log(0.02),np.log(1.5),500))
print("seed-to-seed scatter, N=1000, 16 seeds\n")
print(f"{'alpha':>5} {'quantity':>14} {'median':>8} {'CV':>7} {'min':>8} {'max':>8}")
for a in (1.0,1.5,2.0):
    ge,gs=[],[]
    for _ in range(16):
        m=np.abs(np.linalg.eigvals(sas(a,(1000,1000),rng)/1000**(1/a)))
        ge.append(1/m.max())
        S_=np.array([np.mean(np.maximum(np.log(g*m),0)) for g in GG])
        i=np.argmax(S_>=0.01); gs.append(GG[i])
    for nm,L in (("g_eig=1/rho",ge),("g_Sigma(0.01)",gs)):
        L=np.array(L)
        print(f"{a:>5} {nm:>14} {np.median(L):>8.4f} {L.std()/L.mean():>7.3f} {L.min():>8.4f} {L.max():>8.4f}")
