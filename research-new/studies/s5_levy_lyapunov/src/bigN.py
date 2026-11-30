# Larger-N check of the top exponent (multithreaded BLAS, float32 weights). Run after sim.py.
import os, sys, json, time
import numpy as np
from sim import cms
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, "..", "results", "bigN_results.jsonl")

def run(a, g, N, seed, burn=1000, T=2500, k=4):
    rng = np.random.default_rng(424242 + 1000003*seed + N + int(1000*a) + int(100*g))
    W = np.empty((N, N), dtype=np.float32)
    for i in range(0, N, 2000):  # fill in row blocks to bound float64 temporaries
        W[i:i+2000] = (g * N**(-1/a) * cms(a, (min(2000, N-i), N), rng)).astype(np.float32)
    r = np.tanh(rng.standard_normal(N)).astype(np.float32)
    for _ in range(burn):
        r = np.tanh(W @ r)
    Q = np.linalg.qr(rng.standard_normal((N, k)))[0].astype(np.float32)
    S = np.zeros(k); t0 = time.time()
    for _ in range(T):
        Y = W @ np.column_stack([r, Q])
        r = np.tanh(Y[:, 0])
        V = ((1 - r*r)[:, None] * Y[:, 1:]).astype(np.float64)
        Qd, R = np.linalg.qr(V)
        S += np.log(np.abs(np.diag(R))); Q = Qd.astype(np.float32)
    return dict(alpha=a, g=g, N=N, seed=seed, lam=sorted((S/T).tolist(), reverse=True), secs=time.time()-t0)

if __name__ == "__main__":
    jobs = [(a, g, N, s) for N in (8000, 16000, 32000) for (a, g) in ((1.5, 1.5), (1.0, 1.5), (1.5, 0.75)) for s in (0,)]
    with open(OUT, "a") as f:
        for j in jobs:
            res = run(*j); print(json.dumps(res), flush=True); f.write(json.dumps(res) + "\n"); f.flush()
