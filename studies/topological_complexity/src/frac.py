import numpy as np
from math import pi
rng = np.random.default_rng(11)

def sas(a,size,rng):
    th=(rng.random(size)-0.5)*pi; E=rng.exponential(size=size)
    return np.sin(a*th)/np.cos(th)**(1/a)*(np.cos(th*(1-a))/E)**((1-a)/a)

RS=(1.5,2.0,3.0,4.0,6.0)
print("count of |lam|>r  (mean per matrix)   and   fraction = count/N")
for a in (1.0,1.5,1.8):
    print(f"\n--- alpha={a} ---")
    print(f"{'N':>6} {'seeds':>5} " + "".join(f"{'r='+str(r):>22}" for r in RS))
    for N,S in ((250,24),(500,16),(1000,8),(2000,4)):
        mods=[np.abs(np.linalg.eigvals(sas(a,(N,N),rng)/N**(1/a))) for _ in range(S)]
        row=""
        for r in RS:
            c=np.array([(m>r).sum() for m in mods], float)
            row += f"   {c.mean():>7.2f} ({c.mean()/N:>8.5f})"
        print(f"{N:>6} {S:>5} "+row)
