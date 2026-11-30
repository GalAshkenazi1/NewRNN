# Short-time growth of the squared tangent norm from random starting vectors, vs the tree prediction:
# step 1 factor = m(1) (one step from the stationary law), later steps = rho(1) (Perron root), at theta = 1.
import os, sys, json, warnings
warnings.filterwarnings("ignore")
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from sim import cms
from theory import solve_sigma, rho

def measure(a, g, N, seed=0, starts=30, nvec=64, steps=25):
    rng = np.random.default_rng(seed + 77)
    W = (g * N**(-1/a) * cms(a, (N, N), rng)).astype(np.float32)
    r = np.tanh(rng.standard_normal(N)).astype(np.float32)
    for _ in range(1000): r = np.tanh(W @ r)
    logG = np.zeros(steps); 
    for s in range(starts):
        for _ in range(37): r = np.tanh(W @ r)          # decorrelate start times
        V = rng.standard_normal((N, nvec)).astype(np.float32); rr = r.copy()
        prev = np.sum(V.astype(np.float64)**2)
        for n in range(steps):
            Y = W @ np.column_stack([rr, V]); rr = np.tanh(Y[:, 0])
            V = (1 - rr*rr)[:, None] * Y[:, 1:]
            cur = np.sum(V.astype(np.float64)**2); logG[n] += np.log(cur/prev); prev = cur
            V /= np.sqrt(cur / (N*nvec)); prev = N*nvec   # rescale (keeps the ratio of summed norms)
    return logG / starts

if __name__ == "__main__":
    a, g, N = float(sys.argv[1]), float(sys.argv[2]), int(sys.argv[3])
    sig = solve_sigma(g, a)
    m1 = rho(1 - 1e-9, g, a, sig, iid=True); r1 = rho(1 - 1e-9, g, a, sig)
    lg = measure(a, g, N)
    out = dict(alpha=a, g=g, N=N, pred_step1=float(np.log(m1)), pred_later=float(np.log(r1)), sim_log_growth=lg.tolist())
    print(json.dumps(out))
    open(os.path.join(HERE, "..", "results", "shorttime_results.jsonl"), "a").write(json.dumps(out) + "\n")
