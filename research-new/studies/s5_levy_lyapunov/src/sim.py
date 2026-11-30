# Top Lyapunov exponents of r(n+1) = tanh(W r(n)), W = g N^{-1/a} X, X ~ SaS (CMS, char exp(-|k|^a)).
# Same convention as HeavyRNN make_symmetric_stable_sampler. Tangent in r-coordinates: v' = diag(1-r'^2) W v.
import os, sys, json, itertools
os.environ["OMP_NUM_THREADS"] = "1"; os.environ["OPENBLAS_NUM_THREADS"] = "1"; os.environ["MKL_NUM_THREADS"] = "1"
import numpy as np
from multiprocessing import Pool

def cms(a, size, rng):
    th = (rng.random(size) - 0.5) * np.pi
    E = rng.exponential(size=size)
    if a == 1.0:
        return np.tan(th)
    return np.sin(a*th) / np.cos(th)**(1/a) * (np.cos(th*(1-a)) / E)**((1-a)/a)

def run(args):
    a, g, N, seed = args
    rng = np.random.default_rng(1000003*seed + 7919*N + int(1000*a) + int(100*g))
    W = g * N**(-1/a) * cms(a, (N, N), rng)
    r = np.tanh(rng.standard_normal(N))
    for _ in range(1500):
        r = np.tanh(W @ r)
    k = 8
    Q = np.linalg.qr(rng.standard_normal((N, k)))[0]
    T = 4000
    S = np.zeros(k)
    hs = []
    for t in range(T):
        Y = W @ np.column_stack([r, Q])
        h = Y[:, 0]
        r = np.tanh(h)
        V = (1 - r*r)[:, None] * Y[:, 1:]
        Q, R = np.linalg.qr(V)
        S += np.log(np.abs(np.diag(R)))
        if t % 20 == 0:
            hs.append(h[:: max(1, N // 500)].copy())
    hs = np.abs(np.concatenate(hs))
    lam = np.sort(S / T)[::-1]
    return dict(alpha=a, g=g, N=N, seed=seed, lam=lam.tolist(),
                med_abs_h=float(np.median(hs)), q90_abs_h=float(np.quantile(hs, 0.9)))

if __name__ == "__main__":
    alphas = [2.0, 1.5, 1.0]
    gs = [0.3, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0]
    Ns = [4000, 2000, 1000]
    seeds = [0, 1]
    jobs = list(itertools.product(alphas, gs, Ns, seeds))
    jobs.sort(key=lambda j: -j[2])  # big first
    with Pool(18) as p, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "sim_results.jsonl"), "w") as f:
        for res in p.imap_unordered(run, jobs):
            f.write(json.dumps(res) + "\n"); f.flush()
    print("done", len(jobs))
