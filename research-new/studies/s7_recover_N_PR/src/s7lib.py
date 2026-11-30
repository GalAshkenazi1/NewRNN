"""Study 7 -- can random subsets of K recorded units tell us N and PR(N)?

Naming (project convention):
    N  network size
    K  number of RECORDED units (Gal's notes call this M)
    M  subset size drawn from the K recorded units (Gal's notes call this m)
    X  number of random subsets drawn per M

PR is always the correlation-based participation ratio, PR = tr(C)^2 / tr(C^2) with C the
correlation matrix (every unit scaled to variance 1), exactly as in the notes.

The two formulas from the notes (25 Nov 2026), with c = mean squared pairwise correlation:

    I.  E[1/PR(M)] = (1/M) * (1 + (M-1) / PR(N))                         (needs N >> PR(N))
    II. E[1/PR(M)] = (1/M) * (1 + (M-1)/(N-1) * (N/PR(N) - 1))           (exact)

Formula II is formula I with 1/PR(N) replaced by c = (N/PR(N) - 1)/(N - 1). Both depend on the
data only through c, which is why the fit cannot separate N from PR(N) -- see README.
"""
import numpy as np
from scipy.optimize import least_squares


# ----------------------------------------------------------------------------------------------
# Network (same model and coupling convention as HeavyRNN / study 5)
# ----------------------------------------------------------------------------------------------
def cms(alpha, size, rng):
    """Symmetric alpha-stable draws, Chambers-Mallows-Stuck, characteristic fn exp(-|k|^alpha).
    Same formula as src/weights.jl make_symmetric_stable_sampler (alpha = 2 -> variance 2)."""
    th = (rng.random(size) - 0.5) * np.pi
    E = rng.exponential(size=size)
    if alpha == 1.0:
        return np.tan(th)
    return (np.sin(alpha * th) / np.cos(th) ** (1 / alpha)
            * (np.cos(th * (1 - alpha)) / E) ** ((1 - alpha) / alpha))


def make_network(N, alpha, g_ratio, seed):
    """W = g * N^(-1/alpha) * X with g = g_ratio * g*_eig, g*_eig = 1 / spectral radius of W0."""
    rng = np.random.default_rng(seed)
    W0 = N ** (-1.0 / alpha) * cms(alpha, (N, N), rng)
    rho = float(np.abs(np.linalg.eigvals(W0)).max())
    g = g_ratio / rho
    return g * W0, rho, g


def simulate(W, T_warm, T_rec, sigma, x0_scale, seed):
    """x(t+1) = tanh(W x(t) + sigma * noise), as src/simulate.jl. Returns A: units x time."""
    rng = np.random.default_rng(seed)
    N = W.shape[0]
    x = x0_scale * rng.standard_normal(N)
    for _ in range(T_warm):
        x = np.tanh(W @ x + sigma * rng.standard_normal(N))
    out = np.empty((T_rec, N))
    for t in range(T_rec):
        x = np.tanh(W @ x + sigma * rng.standard_normal(N))
        out[t] = x
    return out.T


# ----------------------------------------------------------------------------------------------
# Participation ratio
# ----------------------------------------------------------------------------------------------
def corr_matrix(A):
    """Correlation matrix of the rows of A (units x time)."""
    Z = A - A.mean(axis=1, keepdims=True)
    Z /= np.sqrt((Z * Z).mean(axis=1, keepdims=True))
    return (Z @ Z.T) / A.shape[1]


def pr_from_corr(C):
    """PR = tr(C)^2 / tr(C^2). tr(C^2) = sum of every entry squared (C is symmetric)."""
    return float(np.trace(C) ** 2 / np.sum(C * C))


def c_from_pr(n, pr):
    """Mean squared off-diagonal correlation, from PR = n / (1 + (n-1) c)."""
    return (n / pr - 1.0) / (n - 1.0)


def pr_from_c(n, c):
    return n / (1.0 + (n - 1.0) * c)


# ----------------------------------------------------------------------------------------------
# The algorithm in the notes (page 3)
# ----------------------------------------------------------------------------------------------
def subset_draws(C, M_list, X, rng):
    """For each M: draw X random subsets of M units out of the K recorded, compute PR of each.

    Returns inv[i, x] = 1 / PR of draw x at size M_list[i]; d[M] = inv.mean(axis=1).

    Shortcut: the correlation matrix of a subset is the sub-block of the recorded units'
    correlation matrix, so it is computed once (identical to recomputing it per subset).
    """
    K = C.shape[0]
    C2 = C * C
    inv = np.empty((len(M_list), X))
    for i, M in enumerate(M_list):
        for x in range(X):
            idx = rng.choice(K, M, replace=False)
            tr = C[idx, idx].sum()
            inv[i, x] = C2[np.ix_(idx, idx)].sum() / tr ** 2
    return inv


def m_ladder(K):
    """Subset sizes 2, 4, 8, ... strictly below K (the notes: m_1 < ... < m_k < K)."""
    out, m = [], 2
    while m < K:
        out.append(m)
        m *= 2
    return np.array(out)


# ----------------------------------------------------------------------------------------------
# The two formulas and their fits
# ----------------------------------------------------------------------------------------------
def formula_I(M, P):
    return (1.0 + (M - 1.0) / P) / M


def formula_II(M, N, P):
    return (1.0 + (M - 1.0) / (N - 1.0) * (N / P - 1.0)) / M


def fit_I(M, d):
    """Fit formula I, minimising the summed squared RELATIVE error.

    Formula I is linear in q = 1/P:  M*d - 1 = (M-1) q.  The relative residual is
    ((M-1) q - (M d - 1)) / (M d), so this is weighted linear least squares with a closed form.
    Returns P_hat = 1/q_hat. q_hat is also the estimate of c.
    """
    M = np.asarray(M, float)
    y = M * d - 1.0
    w2 = 1.0 / (M * d) ** 2
    q = np.sum(w2 * (M - 1) * y) / np.sum(w2 * (M - 1) ** 2)
    return 1.0 / q, q


def rel_loss_II(M, d, N, P):
    r = formula_II(M, N, P) / d - 1.0
    return float(np.sum(r * r))


def fit_II(M, d, N0, P0, N_min, N_max=1e7):
    """Fit formula II for (N, P), relative error, in log coordinates, N >= N_min.

    N_min = K (at least K units exist). Returns N_hat, P_hat, loss.
    """
    M = np.asarray(M, float)

    def res(p):
        return formula_II(M, np.exp(p[0]), np.exp(p[1])) / d - 1.0

    sol = least_squares(res, [np.log(N0), np.log(P0)],
                        bounds=([np.log(N_min), 0.0], [np.log(N_max), np.log(N_max)]),
                        x_scale="jac", xtol=1e-12, ftol=1e-12, gtol=1e-12)
    N_hat, P_hat = np.exp(sol.x)
    return float(N_hat), float(P_hat), float(np.sum(sol.fun ** 2))


# ----------------------------------------------------------------------------------------------
# Large-N helpers (run_bigN.py): W in float32 built in row blocks, spectral radius by ARPACK
# ----------------------------------------------------------------------------------------------
def make_W0_f32(N, alpha, seed, block_rows=1000):
    """N^(-1/alpha) * SaS draws, float32, built in row blocks so peak memory is ~1x the matrix.
    Same distribution as make_network (different random stream, so not the same matrix)."""
    rng = np.random.default_rng(seed)
    W0 = np.empty((N, N), dtype=np.float32)
    s = N ** (-1.0 / alpha)
    for r in range(0, N, block_rows):
        rows = min(block_rows, N - r)
        W0[r:r + rows] = s * cms(alpha, (rows, N), rng)
    return W0


def spectral_radius_arpack(W, k=8, tol=1e-3):
    """Largest |eigenvalue| by implicitly restarted Arnoldi (scipy.sparse.linalg.eigs).
    Only needs matrix-vector products, so it works where a dense eigvals is out of reach.

    tol = 1e-3 (ARPACK's residual tolerance), not tighter: for alpha = 2 the spectrum is a disc
    with no gap at its edge and ARPACK slows sharply as tol shrinks (tol = 1e-6 had not finished
    after 25 min at N = 32000). Against dense eigvals the radius at tol = 1e-3 is still within
    3e-6 at N = 4000 and 8000 (all alphas), and tol 1e-2 vs 1e-3 differ by 0.1% at N = 16000."""
    from scipy.sparse.linalg import eigs, LinearOperator, ArpackNoConvergence
    N = W.shape[0]
    op = LinearOperator((N, N), matvec=lambda v: W @ v.astype(np.float32), dtype=np.float32)
    try:
        vals = eigs(op, k=k, which="LM", tol=tol, ncv=max(4 * k, 40), maxiter=5000,
                    return_eigenvectors=False)
        converged = True
    except ArpackNoConvergence as e:
        vals, converged = e.eigenvalues, False
    return float(np.abs(vals).max()), converged


def standardize(A):
    """Rows of A (units x time) to mean 0, variance 1, as float64 (A is overwritten if float64)."""
    Z = np.asarray(A, dtype=np.float64)
    Z -= Z.mean(axis=1, keepdims=True)
    Z /= np.sqrt((Z * Z).mean(axis=1, keepdims=True))
    return Z


def sum_sq_corr(Z):
    """sum of every entry of C^2, C = Z Z^T / T, through whichever Gram matrix is smaller:
    ||Z Z^T||_F = ||Z^T Z||_F."""
    n, T = Z.shape
    G = Z @ Z.T if n <= T else Z.T @ Z
    return float(np.sum(G * G)) / T ** 2


def split_halves(Z_raw, gap=100):
    """First and second half of the recording (separated by `gap` steps), each standardized on its
    own. Returns Z1, Z2 (units x h) and h."""
    n, T = Z_raw.shape
    h = (T - gap) // 2
    return standardize(Z_raw[:, :h].copy()), standardize(Z_raw[:, h + gap:h + gap + h].copy()), h


def pr_split_from_halves(Z1, Z2, h):
    """tr(C1) tr(C2) / tr(C1 C2) = n^2 / tr(C1 C2), with tr(C1 C2) = ||Z1^T Z2||_F^2 / h^2 when
    there are more units than samples (else through the n x n matrices)."""
    n = Z1.shape[0]
    if n > h:
        X = Z1.T @ Z2
        t12 = float(np.sum(X * X)) / h ** 2
    else:
        t12 = float(np.sum((Z1 @ Z1.T) * (Z2 @ Z2.T))) / h ** 2
    return n * n / t12


def c_split(Z1, Z2, h):
    """Mean squared off-diagonal correlation with the finite-recording bias removed: average over
    pairs i != j of C1_ij * C2_ij. Each half's estimate carries its own noise; the noises are
    independent, so their product does not inflate the way C_ij^2 does (by ~1/T)."""
    n = Z1.shape[0]
    C1, C2 = Z1 @ Z1.T / h, Z2 @ Z2.T / h
    return (float(np.sum(C1 * C2)) - float(np.sum(np.diag(C1) * np.diag(C2)))) / (n * (n - 1))


def pr_split_halves(Z_raw, gap=100):
    """Correlation PR with the finite-recording bias removed (split halves). Squared sample
    correlations are biased up by ~1/T; the product of two independent halves is not."""
    return pr_split_from_halves(*split_halves(Z_raw, gap))
