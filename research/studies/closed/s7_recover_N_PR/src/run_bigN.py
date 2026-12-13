"""Study 7, large N: the same experiment as run_s7.py for N up to 32,000, with the dynamics on the GPU.

    python3 src/run_bigN.py            # sweep -> results/bigN/      (~1.5 h)
    python3 src/run_bigN.py --smoke    # N = 1000 and 2000, one condition -> results/bigN_smoke/
    python3 src/run_bigN.py --check    # GPU step == numpy step on the same W (catches a transpose)

Per network:
  1. W0 = N^(-1/alpha) * SaS draws (float32, s7lib.make_W0_f32); rho(W0) by ARPACK (matches dense
     eigvals to ~1e-5 at N = 4000); g = (g/g*) / rho.
  2. src/sim_gpu.jl runs x(t+1) = tanh(g W0 x + sigma*noise) on the GPU and saves h = g W0 x + noise.
  3. Here: x = tanh(h) in float64, then exactly the analysis of run_s7.py -- same K, recordings, X,
     M ladder, fits, and column names -- except that the N x N correlation matrix is never formed
     (PR(N) comes from the smaller of Z Z^T and Z^T Z).
  Extra columns (not in run_s7.py): the finite-recording-length bias. Every squared sample
  correlation is inflated by ~1/T, and the formulas multiply c by N, so at N >> T the inflation
  dominates. PR_N_split / c_N_split: the whole network's PR and c from two halves of the recording
  (independent noise, so no inflation). c_K_split, P_I_split, P_Nknown_split: the same estimates
  as c_K, P_I, P_Nknown but with c from split halves of the K recorded units.

Raw W and trajectory files go to a scratch directory (RAW below) and are deleted unless --keep-raw.
"""
import os, sys, json, time, subprocess, itertools
os.environ.setdefault("OPENBLAS_NUM_THREADS", "6")
import numpy as np
import pandas as pd
from multiprocessing import Pool

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from s7lib import (make_W0_f32, spectral_radius_arpack, standardize, sum_sq_corr, split_halves,
                   pr_split_from_halves, c_split, pr_from_corr, c_from_pr, pr_from_c, subset_draws,
                   m_ladder, fit_I, fit_II, rel_loss_II)

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, *[".."] * 3))   # studies/s7_*/src -> repo root
RESULTS = os.path.join(HERE, "..", "results")
# rho(W0) already measured for some networks (an interrupted first attempt). W0 is a fixed function
# of its seed, so the cached value is that matrix's radius; reusing it skips the slow ARPACK step.
RHO_CACHE = os.path.join(RESULTS, "bigN_rho_cache.csv")
RAW = os.environ.get("S7_RAW", "/tmp/claude-1000/-home-gal-ashkenazi-code-RNN-Research-NewRNN/"
                     "66559ac2-7c6c-4f37-a47e-55e64b6ebcc7/scratchpad/s7_raw")

CFG = dict(
    alphas=[2.0, 1.5, 1.0],
    Ns=[1000, 2000, 4000, 8000, 16000, 32000],
    g_ratios=[0.9, 1.2, 2.0],
    Ks=[25, 50, 100, 200, 400],
    n_recordings=20,
    X=50,
    T_warm=1000, T_rec=10_000,
    sigma=0.01,
    x0_scale=0.1,
    fitII_start_N_over_K=5.0,
    example_K=200,
    example_M_max=4096,      # whole-network subset draws stop here (then M = N exactly)
    example_X_large=10,      # draws per M above 512 for the whole network (the spread there is tiny)
    split_gap=100,
    seed_base=9000,
    workers=2,               # two pipelines, so one's CPU work overlaps the other's GPU run
)
SMOKE = dict(alphas=[2.0], Ns=[1000, 2000], g_ratios=[2.0], n_recordings=5, workers=1)


def run_julia(args):
    cmd = ["julia", "--project=" + REPO, os.path.join(HERE, "sim_gpu.jl")] + [str(a) for a in args]
    out = subprocess.run(cmd, capture_output=True, text=True)
    if out.returncode != 0:
        raise RuntimeError("sim_gpu.jl failed:\n" + out.stderr[-3000:])
    return out.stdout


def run_network(job):
    cfg, alpha, N, g_ratio = job
    t0 = time.time()
    tag = f"a{alpha}_N{N}_g{g_ratio}"
    seed = cfg["seed_base"] + int(1000 * alpha) * 7 + N * 13 + int(100 * g_ratio)
    os.makedirs(RAW, exist_ok=True)
    wfile, hfile = os.path.join(RAW, f"W_{tag}.f32"), os.path.join(RAW, f"H_{tag}.f32")

    W0 = make_W0_f32(N, alpha, seed)
    cache = pd.read_csv(RHO_CACHE) if os.path.exists(RHO_CACHE) else pd.DataFrame()
    hit = cache[(cache.alpha == alpha) & (cache.N == N) & (cache.g_ratio == g_ratio) &
                (cache.seed == seed)] if len(cache) else cache
    if len(hit):
        rho, rho_ok = float(hit.rho.iloc[0]), bool(hit.rho_converged.iloc[0])
    else:
        rho, rho_ok = spectral_radius_arpack(W0)
    g = g_ratio / rho
    W0.tofile(wfile)
    del W0
    t_prep = time.time() - t0
    run_julia([wfile, N, repr(g), cfg["T_warm"], cfg["T_rec"], cfg["sigma"], cfg["x0_scale"],
               seed + 1, hfile])
    os.remove(wfile)
    t_sim = time.time() - t0 - t_prep

    H = np.fromfile(hfile, dtype=np.float32).reshape(cfg["T_rec"], N)
    if not cfg.get("keep_raw"):
        os.remove(hfile)
    X = np.tanh(H.T.astype(np.float64, order="C"))   # units x time, rows contiguous
    del H
    sd = X.std(axis=1)
    active = np.flatnonzero(sd > 1e-12)
    n_silent = N - active.size
    X = X[active]
    Na = active.size
    Z1, Z2, h = split_halves(X, cfg["split_gap"])   # for the finite-recording-bias-free versions
    PR_N_split = pr_split_from_halves(Z1, Z2, h)
    c_N_split = c_from_pr(Na, PR_N_split)
    Z = standardize(X)                            # in place: X is gone after this
    T = Z.shape[1]
    PR_N = Na * Na / sum_sq_corr(Z)
    c_N = c_from_pr(Na, PR_N)

    rng = np.random.default_rng(seed + 2)
    rows, example = [], None
    for K in cfg["Ks"]:
        if K >= Na:
            continue
        M = m_ladder(K)
        for rec in range(cfg["n_recordings"]):
            idx = rng.choice(Na, K, replace=False)
            ZK = Z[idx]
            CK = ZK @ ZK.T / T
            PR_K = pr_from_corr(CK)
            c_K = c_from_pr(K, PR_K)
            inv = subset_draws(CK, M, cfg["X"], rng)
            d = inv.mean(axis=1)
            P_I, c_fit = fit_I(M, d)
            loss_I = rel_loss_II(M, d, 1e12, P_I)
            N_II, P_II, loss_II = fit_II(M, d, N0=cfg["fitII_start_N_over_K"] * K, P0=PR_K, N_min=K)
            cK_split = c_split(Z1[idx], Z2[idx], h)
            rows.append(dict(
                alpha=alpha, N=N, N_active=Na, g_ratio=g_ratio, K=K, rec=rec, n_M=len(M),
                PR_N=PR_N, c_N=c_N, PR_K=PR_K, c_K=c_K, c_fit=c_fit,
                P_I=P_I, loss_I=loss_I, N_II=N_II, P_II=P_II, loss_II=loss_II,
                loss_ridge_Ntrue=rel_loss_II(M, d, Na, pr_from_c(Na, c_fit)),
                loss_ridge_K=rel_loss_II(M, d, K, pr_from_c(K, c_fit)),
                P_Nknown=pr_from_c(Na, c_fit),
                # the same, with c from split halves of the recorded units (no ~1/T inflation),
                # compared against the whole network's split-halves PR
                PR_N_split=PR_N_split, c_N_split=c_N_split, c_K_split=cK_split,
                P_I_split=1.0 / cK_split, P_Nknown_split=pr_from_c(Na, cK_split)))
            if K == cfg["example_K"] and rec == 0:
                example = dict(M_rec=M, inv_rec=inv, idx=idx, PR_K=PR_K, c_K=c_K, K=K)

    if example is not None:          # whole-network subset draws, for figure 1
        Mf = m_ladder(min(Na, cfg["example_M_max"] + 1))
        Xmax = cfg["X"]
        inv_full = np.full((len(Mf) + 1, Xmax), np.nan)
        for i, m in enumerate(Mf):
            nx = Xmax if m <= 512 else cfg["example_X_large"]
            for x in range(nx):
                Zs = Z[rng.choice(Na, m, replace=False)]
                inv_full[i, x] = 1.0 / pr_from_corr(Zs @ Zs.T / T)
        inv_full[-1] = 1.0 / PR_N                    # M = N: the one possible subset
        np.savez(os.path.join(cfg["out"], "examples", f"{tag}.npz"),
                 M_full=np.append(Mf, Na), inv_full=inv_full, PR_N=PR_N, c_N=c_N, N=Na,
                 alpha=alpha, g_ratio=g_ratio, **example)

    net = dict(alpha=alpha, N=N, N_active=Na, n_silent=n_silent, g_ratio=g_ratio, rho=rho,
               rho_converged=rho_ok, rho_cached=bool(len(hit)), g=g, PR_N=PR_N, c_N=c_N,
               PR_over_N=PR_N / Na, PR_N_split=PR_N_split, c_N_split=c_N_split, seed=seed, secs_prep=t_prep, secs_sim=t_sim,
               secs=time.time() - t0)
    return net, rows


def check():
    """The GPU step must equal numpy's g * W0 @ v exactly up to float32 rounding (a transposed W0
    has the same statistics, so only an exact comparison catches it)."""
    os.makedirs(RAW, exist_ok=True)
    N, g = 3000, 0.7
    W0 = make_W0_f32(N, 1.5, 123)
    f = os.path.join(RAW, "W_check.f32")
    W0.tofile(f)
    line = [l for l in run_julia([f, N, g, "--check"]).splitlines() if l.startswith("CHECK")][0]
    os.remove(f)
    gpu = np.array([float(s) for s in line.split()[1:]])
    cpu = (g * W0.astype(np.float64)) @ np.sin(np.arange(1, N + 1))
    cpu_T = (g * W0.T.astype(np.float64)) @ np.sin(np.arange(1, N + 1))
    err, err_T = np.max(np.abs(gpu / cpu[:3] - 1)), np.max(np.abs(gpu / cpu_T[:3] - 1))
    ok = err < 1e-4
    print(f"[{'pass' if ok else 'FAIL'}] GPU step vs numpy g*W0@v: rel. diff {err:.1e} "
          f"(vs the TRANSPOSE: {err_T:.1e})")
    return ok


def main():
    if "--check" in sys.argv:
        sys.exit(0 if check() else 1)
    cfg = dict(CFG)
    smoke = "--smoke" in sys.argv
    if smoke:
        cfg.update(SMOKE)
    cfg["keep_raw"] = "--keep-raw" in sys.argv
    cfg["out"] = os.path.abspath(os.path.join(RESULTS, "bigN_smoke" if smoke else "bigN"))
    os.makedirs(os.path.join(cfg["out"], "examples"), exist_ok=True)
    with open(os.path.join(cfg["out"], "meta.json"), "w") as f:
        json.dump({k: v for k, v in cfg.items() if k != "out"}, f, indent=1)

    jobs = [(cfg, a, N, g) for a, N, g in itertools.product(cfg["alphas"], cfg["Ns"], cfg["g_ratios"])]
    jobs.sort(key=lambda j: -j[2])
    nets, recs = [], []
    t0 = time.time()
    with Pool(cfg["workers"]) as pool:
        for net, rows in pool.imap_unordered(run_network, jobs):
            nets.append(net)
            recs.extend(rows)
            print(f"[{time.time() - t0:6.0f}s] alpha={net['alpha']} N={net['N']} g/g*={net['g_ratio']}  "
                  f"rho={net['rho']:.4f}{'' if net['rho_converged'] else ' (ARPACK not converged)'}  "
                  f"PR(N)={net['PR_N']:.1f}  PR/N={net['PR_over_N']:.3f}  "
                  f"split-halves PR(N)={net['PR_N_split']:.1f}  silent={net['n_silent']}  "
                  f"(prep {net['secs_prep']:.0f}s, sim {net['secs_sim']:.0f}s, all {net['secs']:.0f}s)  "
                  f"[{len(nets)}/{len(jobs)}]", flush=True)
            pd.DataFrame(nets).sort_values(["alpha", "N", "g_ratio"]).to_csv(
                os.path.join(cfg["out"], "networks.csv"), index=False)
            pd.DataFrame(recs).sort_values(["alpha", "N", "g_ratio", "K", "rec"]).to_csv(
                os.path.join(cfg["out"], "recordings.csv"), index=False)
    print("done", len(nets), "networks,", len(recs), "recordings")


if __name__ == "__main__":
    main()
