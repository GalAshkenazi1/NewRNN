import numpy as np
from math import gamma, cos, pi, log

rng = np.random.default_rng(0)

def sas(alpha, size, rng):
    """Chambers-Mallows-Stuck, same formula as src/weights.jl (unit scale, cf=exp(-|t|^a))."""
    th = (rng.random(size) - 0.5) * pi
    E  = rng.exponential(size=size)
    return np.sin(alpha*th)/np.cos(th)**(1/alpha) * (np.cos(th*(1-alpha))/E)**((1-alpha)/alpha)

def C(alpha):
    """Samorodnitsky-Taqqu tail constant: P(|X|>x) ~ C_a x^-a for SaS scale 1."""
    if abs(alpha-1) < 1e-12: return 2/pi
    return (1-alpha)/(gamma(2-alpha)*cos(pi*alpha/2))

print("C_alpha:", {a: round(C(a),4) for a in (0.8,1.0,1.2,1.5,1.8,1.9,1.95)})
print()
print(f"{'alpha':>6} {'N':>8} {'g*_MC (Xie Eq7)':>16} {'(C_a lnN)^-1/a':>16} {'ratio':>7}")
for alpha in (1.0, 1.2, 1.5, 1.8):
    for N in (10**2, 10**3, 10**4, 10**5, 10**7):
        reps = max(200, min(20000, 10**7//N))
        Xi = np.empty(reps)
        for i in range(reps):
            z = sas(alpha, N, rng)
            Xi[i] = (1/alpha)*np.log(np.mean(np.abs(z)**alpha))
        gmc = float(np.exp(-Xi.mean()))
        gth = (C(alpha)*log(N))**(-1/alpha)
        print(f"{alpha:>6} {N:>8} {gmc:>16.4f} {gth:>16.4f} {gmc/gth:>7.3f}")
