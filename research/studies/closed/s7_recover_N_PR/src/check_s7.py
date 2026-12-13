"""Study 7 checks, on synthetic data (no network). Run before trusting the sweep:

    python3 src/check_s7.py
"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from s7lib import (corr_matrix, pr_from_corr, c_from_pr, pr_from_c, subset_draws, m_ladder,
                   formula_I, formula_II, fit_I, fit_II, rel_loss_II, standardize, sum_sq_corr,
                   pr_split_halves)

rng = np.random.default_rng(1)
ok = True


def report(name, passed, detail):
    global ok
    ok &= passed
    print(f"[{'pass' if passed else 'FAIL'}] {name}: {detail}")


# Synthetic 'recording': 3 shared latent signals + private noise, K = 120 units, T = 4000.
K, T = 120, 4000
A = rng.standard_normal((K, 3)) @ rng.standard_normal((3, T)) * 0.5 + rng.standard_normal((K, T))
C = corr_matrix(A)
PR_K = pr_from_corr(C)
c_K = c_from_pr(K, PR_K)

# 1. PR from eigenvalues equals K / (1 + (K-1) c), c = mean squared off-diagonal correlation.
lam = np.linalg.eigvalsh(C)
pr_eig = lam.sum() ** 2 / (lam ** 2).sum()
c_direct = (np.sum(C * C) - np.trace(C * C)) / (K * (K - 1))
diff = abs(pr_eig - pr_from_c(K, c_direct)) / pr_eig
report("PR identity", diff < 1e-12, f"eigenvalue PR vs K/(1+(K-1)c): rel. diff {diff:.1e}")

# 2. Averaging 1/PR over random subsets gives formula II with the recorded units' own c, at every M.
M = np.array([4, 16, 64])
inv = subset_draws(C, M, 20000, rng)
pred = formula_I(M, 1.0 / c_K)
se = inv.std(axis=1) / np.sqrt(inv.shape[1])
z = (inv.mean(axis=1) - pred) / se
report("subset average", np.all(np.abs(z) < 4),
       f"mean of 1/PR vs (1/M)(1+(M-1)c_K), in standard errors: {np.round(z, 2)}")

# 3. Formula II gives the SAME prediction for every (N, PR(N)) with the same c -- including the
#    recorded set itself (N = K, PR = PR(K)).
Ms = np.arange(2, K)
base = formula_II(Ms, K, PR_K)
worst = max(np.max(np.abs(formula_II(Ms, Nx, pr_from_c(Nx, c_K)) / base - 1))
            for Nx in [K, 500, 5000, 1e6])
report("ridge", worst < 1e-12,
       f"N in {{K, 500, 5000, 1e6}} with PR(N) = N/(1+(N-1)c): predictions differ by {worst:.1e}")

# 4. Noise-free data: formula I recovers c exactly; formula II returns a point on the ridge whose
#    N depends on where the fit starts.
Mf = m_ladder(K).astype(float)
dclean = formula_II(Mf, 2000, pr_from_c(2000, c_K))
P_I, q = fit_I(Mf, dclean)
report("fit I exact", abs(q / c_K - 1) < 1e-10, f"c recovered to {abs(q / c_K - 1):.1e}")
ends = [fit_II(Mf, dclean, N0=n0, P0=PR_K, N_min=K) for n0 in (K, 1000, 2000, 1e5)]
cs = [c_from_pr(n, p) for n, p, _ in ends]
report("fit II lands on ridge", np.allclose(cs, c_K, rtol=1e-6),
       "starts N0 = K, 1000, 2000 (true), 1e5 end at N = "
       + ", ".join(f"{n:.0f}" for n, _, _ in ends) + " -- all with c = c_K")

# 6. (large-N path) sum of squared correlations through the time x time Gram matrix equals the
#    direct unit x unit one, so PR(N) can be computed without the N x N matrix.
Zw = standardize(rng.standard_normal((300, 120)) + rng.standard_normal((1, 120)))
direct = float(np.sum(corr_matrix(Zw) ** 2))
gram = float(np.sum((Zw.T @ Zw) ** 2)) / 120 ** 2
report("Gram route", abs(gram / direct - 1) < 1e-12 and abs(sum_sq_corr(Zw) / direct - 1) < 1e-12,
       f"units x units vs time x time: rel. diff {abs(gram / direct - 1):.1e}")

# 7. (large-N path) split halves remove the ~1/T upward bias of squared correlations: on
#    independent white noise the true PR is N; plain PR falls short, split halves do not.
Nw, Tw = 400, 2000
Aw = rng.standard_normal((Nw, Tw))
plain = pr_from_corr(corr_matrix(Aw))
split = pr_split_halves(Aw.copy(), gap=0)
report("split halves", abs(split / Nw - 1) < 0.05 and plain / Nw < 0.9,
       f"independent units, true PR = {Nw}: plain PR {plain:.0f}, split-halves PR {split:.0f}")

print("ALL CHECKS PASS" if ok else "SOME CHECKS FAILED")
sys.exit(0 if ok else 1)
