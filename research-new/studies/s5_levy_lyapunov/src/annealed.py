# Same model, but W is redrawn at every step (HeavyRNN's Annealed mode). No coupling is ever reused,
# which is the situation the infinite-N tree describes. Single-time activity statistics are unchanged.
import os, sys, json
os.environ["OMP_NUM_THREADS"] = "1"; os.environ["OPENBLAS_NUM_THREADS"] = "1"
import numpy as np
from multiprocessing import Pool
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from sim import cms

def run(args):
    a, g, N, seed = args
    rng = np.random.default_rng(99991 + 7*seed + N + int(1000*a) + int(100*g))
    sc = g * N**(-1/a)
    r = np.tanh(rng.standard_normal(N)); k = 4
    Q = np.linalg.qr(rng.standard_normal((N, k)))[0]; S = np.zeros(k); T = 2000; burn = 300
    for t in range(burn + T):
        W = sc * cms(a, (N, N), rng)
        Y = W @ np.column_stack([r, Q]); r = np.tanh(Y[:, 0])
        V = (1 - r*r)[:, None] * Y[:, 1:]
        Q, R = np.linalg.qr(V)
        if t >= burn: S += np.log(np.abs(np.diag(R)))
    return dict(alpha=a, g=g, N=N, seed=seed, lam=sorted((S/T).tolist(), reverse=True))

if __name__ == "__main__":
    jobs = [(a, g, N, s) for a, g in ((1.5, 1.5), (1.0, 1.5), (1.5, 0.75), (2.0, 1.5)) for N in (500, 1000, 2000) for s in (0,)]
    with Pool(6) as p, open(os.path.join(HERE, "..", "results", "annealed_results.jsonl"), "w") as f:
        for res in p.imap_unordered(run, jobs):
            print(json.dumps(res), flush=True); f.write(json.dumps(res) + "\n"); f.flush()
