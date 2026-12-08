import numpy as np
from math import gamma, cos, pi, log
rng = np.random.default_rng(7)

def sas(alpha, size, rng):
    th = (rng.random(size) - 0.5) * pi
    E  = rng.exponential(size=size)
    return np.sin(alpha*th)/np.cos(th)**(1/alpha) * (np.cos(th*(1-alpha))/E)**((1-alpha)/alpha)

def W1(alpha, N, rng):          # unit-gain matrix, exactly src/weights.jl with g=1
    return sas(alpha, (N,N), rng) / N**(1/alpha)

GS = np.array([0.02,0.05,0.1,0.2,0.3,0.5,0.7,1.0,1.4,2.0])

print("=== (A) rotational-invariance identity:  (1/N)S log|1-g.lam|   vs   (1/N)S log+(g|lam|) ===")
print(f"{'alpha':>5} {'N':>5} " + " ".join(f"{g:>13}" for g in GS))
for alpha in (1.0, 1.5, 1.8, 2.0):
    for N in (1500,):
        lam = np.linalg.eigvals(W1(alpha, N, rng))
        a = [np.mean(np.log(np.abs(1-g*lam))) for g in GS]
        b = [np.mean(np.maximum(np.log(g*np.abs(lam)), 0.0)) for g in GS]
        print(f"{alpha:>5} {N:>5} " + " ".join(f"{x:>6.4f}/{y:<6.4f}" for x,y in zip(a,b)))

print()
print("=== (B) does Sigma(g) converge in N?  (1/N)S log+(g|lam|), 2 seeds ===")
print(f"{'alpha':>5} {'N':>5} " + " ".join(f"{g:>7}" for g in GS) + "   rho_N")
for alpha in (1.0, 1.5, 1.8, 2.0):
    for N in (375, 750, 1500, 3000):
        vals, rhos = [], []
        for _ in range(2):
            lam = np.linalg.eigvals(W1(alpha, N, rng))
            vals.append([np.mean(np.maximum(np.log(g*np.abs(lam)),0.0)) for g in GS])
            rhos.append(np.abs(lam).max())
        v = np.mean(vals,0)
        print(f"{alpha:>5} {N:>5} " + " ".join(f"{x:>7.4f}" for x in v) + f"   {np.mean(rhos):.3f}")

print()
print("=== (C) eigenvalue-modulus tail exponent:  frac(|lam|>r) ~ K r^-a  (N=3000, 3 seeds) ===")
for alpha in (1.0, 1.5, 1.8):
    mods = np.concatenate([np.abs(np.linalg.eigvals(W1(alpha,3000,rng))) for _ in range(3)])
    print(f" alpha={alpha}: ", end="")
    for r in (1,2,4,8,16):
        f = (mods>r).mean()
        print(f"P(>{r})={f:.5f} [K={f*r**alpha:.4f}]  ", end="")
    print()
