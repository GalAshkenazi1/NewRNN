"""Study 7 sweep: simulate a network, 'record' K of its N units, run the subset algorithm from the
notes on the recorded units only, fit formulas I and II, and compare with the full network.

    python3 src/run_s7.py            # full sweep -> results/   (~15 min on 4 workers)
    python3 src/run_s7.py --smoke    # tiny, seconds

Outputs (results/):
    networks.csv     one row per network: true PR(N), c(N), PR(N)/N, ...
    recordings.csv   one row per (network, K, recording): fits of formulas I and II
    examples/*.npz   per network: the subset draws for one recording (K = 200) and for the
                     full network, for the figures
    meta.json        the configuration
"""
import os, sys, json, time, itertools
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
import numpy as np
import pandas as pd
from multiprocessing import Pool

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from s7lib import (make_network, simulate, corr_matrix, pr_from_corr, c_from_pr, pr_from_c,
                   subset_draws, m_ladder, fit_I, fit_II, rel_loss_II)

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "..", "results")

CFG = dict(
    alphas=[2.0, 1.5, 1.0],
    Ns=[500, 1000, 2000, 4000],
    g_ratios=[0.9, 1.2, 2.0],      # x g*_eig; driven, so 0.9 still has activity
    Ks=[25, 50, 100, 200, 400],    # recorded units (only K < N used)
    n_recordings=20,               # independent random choices of WHICH K units are recorded
    X=50,                          # random subsets per M (the notes' X)
    T_warm=1000, T_rec=10_000,
    sigma=0.01,                    # input noise, as Q1 v1
    x0_scale=0.1,
    fitII_start_N_over_K=5.0,      # formula II starting guess: N0 = 5 K, P0 = PR(K)
    example_K=200,
    seed_base=7000,
    workers=4,
)
SMOKE = dict(alphas=[2.0], Ns=[300], g_ratios=[1.2], Ks=[25, 100], n_recordings=3, X=20,
             T_warm=200, T_rec=2000, example_K=100, workers=1)


def run_network(job):
    cfg, alpha, N, g_ratio = job
    t0 = time.time()
    seed = cfg["seed_base"] + int(1000 * alpha) * 7 + N * 13 + int(100 * g_ratio)
    W, rho, g = make_network(N, alpha, g_ratio, seed)
    A = simulate(W, cfg["T_warm"], cfg["T_rec"], cfg["sigma"], cfg["x0_scale"], seed + 1)
    del W
    sd = A.std(axis=1)
    active = np.flatnonzero(sd > 1e-12)        # a constant unit has no correlation; no recording
    n_silent = N - active.size                 # could see it either
    A = A[active]
    Na = active.size
    C = corr_matrix(A)
    del A
    PR_N = pr_from_corr(C)
    c_N = c_from_pr(Na, PR_N)
    net = dict(alpha=alpha, N=N, N_active=Na, n_silent=n_silent, g_ratio=g_ratio, rho=rho, g=g,
               PR_N=PR_N, c_N=c_N, PR_over_N=PR_N / Na, seed=seed, secs=0.0)

    rng = np.random.default_rng(seed + 2)
    rows, example = [], None
    for K in cfg["Ks"]:
        if K >= Na:
            continue
        M = m_ladder(K)
        for rec in range(cfg["n_recordings"]):
            idx = rng.choice(Na, K, replace=False)        # which units the 'electrode' sees
            CK = C[np.ix_(idx, idx)]
            PR_K = pr_from_corr(CK)
            c_K = c_from_pr(K, PR_K)
            inv = subset_draws(CK, M, cfg["X"], rng)
            d = inv.mean(axis=1)                          # d[M] = mean of 1/PR, as in the notes
            P_I, c_fit = fit_I(M, d)
            loss_I = rel_loss_II(M, d, 1e12, P_I)         # formula I == formula II at N -> inf
            N0 = cfg["fitII_start_N_over_K"] * K
            N_II, P_II, loss_II = fit_II(M, d, N0=N0, P0=PR_K, N_min=K)
            rows.append(dict(
                alpha=alpha, N=N, N_active=Na, g_ratio=g_ratio, K=K, rec=rec, n_M=len(M),
                PR_N=PR_N, c_N=c_N, PR_K=PR_K, c_K=c_K, c_fit=c_fit,
                P_I=P_I, loss_I=loss_I, N_II=N_II, P_II=P_II, loss_II=loss_II,
                # the same loss evaluated at two other points on the ridge
                loss_ridge_Ntrue=rel_loss_II(M, d, Na, pr_from_c(Na, c_fit)),
                loss_ridge_K=rel_loss_II(M, d, K, pr_from_c(K, c_fit)),
                P_Nknown=pr_from_c(Na, c_fit)))
            if K == cfg["example_K"] and rec == 0:
                example = dict(M_rec=M, inv_rec=inv, idx=idx, PR_K=PR_K, c_K=c_K, K=K)

    # the same algorithm on the whole network, for the 'truth' curve in the figures
    if example is not None:
        Mf = np.append(m_ladder(Na), Na)
        inv_full = subset_draws(C, Mf[:-1], cfg["X"], rng)
        inv_full = np.vstack([inv_full, np.full((1, cfg["X"]), 1.0 / PR_N)])  # M = N: one subset
        os.makedirs(os.path.join(cfg["out"], "examples"), exist_ok=True)
        np.savez(os.path.join(cfg["out"], "examples", f"a{alpha}_N{N}_g{g_ratio}.npz"),
                 M_full=Mf, inv_full=inv_full, PR_N=PR_N, c_N=c_N, N=Na,
                 alpha=alpha, g_ratio=g_ratio, **example)
    net["secs"] = time.time() - t0
    return net, rows


def main():
    cfg = dict(CFG)
    smoke = "--smoke" in sys.argv
    if smoke:
        cfg.update(SMOKE)
    cfg["out"] = os.path.abspath(os.path.join(RESULTS, "smoke") if smoke else RESULTS)
    os.makedirs(cfg["out"], exist_ok=True)
    with open(os.path.join(cfg["out"], "meta.json"), "w") as f:
        json.dump({k: v for k, v in cfg.items() if k != "out"}, f, indent=1)

    jobs = [(cfg, a, N, g) for a, N, g in itertools.product(cfg["alphas"], cfg["Ns"], cfg["g_ratios"])]
    jobs.sort(key=lambda j: -j[2])                      # biggest first
    nets, recs = [], []
    t0 = time.time()
    with Pool(cfg["workers"]) as pool:
        for net, rows in pool.imap_unordered(run_network, jobs):
            nets.append(net)
            recs.extend(rows)
            print(f"[{time.time() - t0:6.0f}s] alpha={net['alpha']} N={net['N']} "
                  f"g/g*={net['g_ratio']}  PR(N)={net['PR_N']:.1f}  PR/N={net['PR_over_N']:.3f}  "
                  f"silent={net['n_silent']}  ({net['secs']:.0f}s)  [{len(nets)}/{len(jobs)}]",
                  flush=True)
            pd.DataFrame(nets).sort_values(["alpha", "N", "g_ratio"]).to_csv(
                os.path.join(cfg["out"], "networks.csv"), index=False)
            pd.DataFrame(recs).sort_values(["alpha", "N", "g_ratio", "K", "rec"]).to_csv(
                os.path.join(cfg["out"], "recordings.csv"), index=False)
    print("done", len(nets), "networks,", len(recs), "recordings")


if __name__ == "__main__":
    main()
