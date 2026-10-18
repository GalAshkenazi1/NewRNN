# NewRNN — Dimensionality Metric Code Fixes

Tracker for fixes to the participation ratio (PR) and SVCA functions, collected during the research-proposal revision (Sept 2026). Each item describes the problem, why it matters for the results, and a suggested fix. Code snippets are **sketches to guide the rewrite**, not tested drop-in replacements.

**Status legend:** `[ ]` open · `[~]` in progress · `[x]` done and tested

**Model context (for reference):** discrete-time, post-activation dynamics `x_{t+1} = tanh(W x_t + input)`, with `W = g·W₀`, Lévy α-stable or Gaussian `W₀`. Preliminary runs: N = 2000, T = 10,000, no input.

---

## Summary

| ID | Function | Issue | Severity | Status |
|---|---|---|---|---|
| PR-1 | `compute_participation_ratio` | Collapsed runs return PR = 1 instead of being flagged | High | [ ] |
| PR-2 | `compute_participation_ratio` | Unnecessary eigendecomposition | Low (speed) | [ ] |
| PR-3 | `compute_participation_ratio` | Add correlation-based PR alongside covariance-based PR | Medium (new metric) | [ ] |
| PR-4 | new: `estimate_T_eff`, `compute_pr_split_block` | Finite-sample bias: PR is biased low and capped by effective sample size | High | [ ] |
| SVCA-1 | `compute_svca_spectrum` | Training cross-covariance is not centered | High (bug) | [ ] |
| SVCA-2 | `compute_svca_spectrum` | Single neuron split and single train/test split | Medium | [ ] |
| SVCA-3 | `svca_log_log_fit` | Fit uses wrong component indices | High (bug) | [ ] |
| SVCA-4 | `svca_log_log_fit` | Fit range grows with M | High | [ ] |
| SVCA-5 | `svca_explained_var` | Degenerate runs return 1 instead of being flagged | Medium | [ ] |
| SVCA-6 | Figure 2 plotting code | Misleading axis label | Low (reporting) | [ ] |
| LYAP-1 | `extract_lyapunov_spectrum` | Q is not aligned before accumulation starts | Medium | [ ] |
| LYAP-2 | `extract_lyapunov_spectrum` | No convergence diagnostics | Medium | [ ] |
| LYAP-3 | `extract_lyapunov_spectrum` | Units and `dt` handling undocumented | Medium | [ ] |
| LYAP-4 | `extract_lyapunov_spectrum` | Full N×N Jacobian formed every step | Low (speed) | [ ] |
| LYAP-5 | `extract_lyapunov_spectrum` + slow-mode mass | Normalization when k < N | Medium | [ ] |

Suggested order: SVCA-1, SVCA-3, PR-1, SVCA-5 (correctness) → PR-4, SVCA-4, SVCA-2, LYAP-1, LYAP-2, LYAP-3, LYAP-5 (validity) → PR-3 (new metric) → PR-2, LYAP-4, SVCA-6 (speed and polish). Figure 2 should be regenerated only after the correctness fixes are in.

---

## Participation ratio

### PR-1 — Flag collapsed runs instead of returning PR = 1

**Problem.** When `sum_sq < 1e-12`, the function returns `pr = 1.0`. A network that collapsed to the fixed point then appears in the results as a genuinely one-dimensional run and silently pulls averages toward 1.

**Why it matters.** Below and near the transition, an autonomous tanh network can decay to x = 0, so collapsed runs are expected in exactly the regimes being compared. The PI asked explicitly how silent or low-variance runs are handled.

**Fix.**
- Return `NaN` for collapsed runs and report how many runs collapsed per condition (α, g/g*, N, M).
- Replace the hard-coded `1e-12` on `sum_sq` with an explicit, documented parameter on **mean per-neuron variance** (`var_tol`). Since tanh output is bounded in [−1, 1], a threshold in activity units is interpretable; `sum_sq` scales as variance², which makes a raw threshold on it hard to reason about.
- Return diagnostics along with PR so collapse can be counted downstream (see sketch under PR-3).

### PR-2 — Drop the eigendecomposition

**Problem.** `eigvals(Symmetric(C))` costs O(M³) per call, repeated across every subsample, realization and gain.

**Fix.** Use trace identities, which give the same PR exactly:

```
Σλᵢ  = tr(C)
Σλᵢ² = tr(C²) = Σᵢⱼ Cᵢⱼ²   (C symmetric)
PR   = tr(C)² / Σᵢⱼ Cᵢⱼ²
```

Forming C is still O(M²T), but the O(M³) step disappears, and the `max.(lambdas, 0.0)` clipping is no longer needed.

### PR-3 — Add correlation-based PR

**Motivation.** Covariance-based PR weights neurons by their variance. With heavy-tailed weights, a few high-variance hub neurons can dominate it. Correlation-based PR gives every neuron equal weight. Both will be reported (decision made during the proposal revision).

**Implementation notes.**
- Correlation requires dividing by each neuron's standard deviation, so silent or near-constant neurons must be removed first (variance below `var_tol`). Record how many were removed.
- Center each neuron by its own mean before either version.

**Sketch combining PR-1, PR-2 and PR-3:**

```julia
"""
    compute_participation_ratio(X; kind=:cov, var_tol=1e-8)

X is M×T (neurons × time), post-activation rates, transient already removed.
kind = :cov  → covariance-based PR
kind = :corr → correlation-based PR (silent neurons dropped first)

Returns (pr, collapsed, n_dropped). pr is NaN if the run collapsed.
"""
function compute_participation_ratio(X::AbstractMatrix; kind::Symbol=:cov,
                                     var_tol::Float64=1e-8)
    M, T = size(X)
    Xc = X .- mean(X, dims=2)
    v  = vec(sum(abs2, Xc, dims=2)) ./ (T - 1)      # per-neuron variance

    if mean(v) < var_tol
        return (pr=NaN, collapsed=true, n_dropped=0)
    end

    n_dropped = 0
    if kind === :corr
        active    = v .>= var_tol
        n_dropped = M - count(active)
        count(active) < 2 && return (pr=NaN, collapsed=true, n_dropped=n_dropped)
        Xc = Xc[active, :] ./ sqrt.(v[active])
    elseif kind !== :cov
        throw(ArgumentError("kind must be :cov or :corr"))
    end

    C   = (Xc * Xc') ./ (T - 1)
    trC = tr(C)
    return (pr=trC^2 / sum(abs2, C), collapsed=false, n_dropped=n_dropped)
end
```

The `normalize` option (PR/N) can be kept as a separate helper. Note that when X is a subsample, the natural normalization is PR/M, not PR/N.

### PR-4 — Finite-sample bias and effective sample size (T_eff)

**The problem, explained.** PR = (Σλ)² / Σλ², where λ are covariance eigenvalues. The true covariance is never available, only an estimate from T time points, and that estimate distorts the eigenvalues in a predictable way:

- The **numerator**, Σλ = tr(C), is the total variance and is estimated well.
- The **denominator**, Σλ², is inflated. With finite data, sample eigenvalues spread out: large ones come out larger and small ones smaller (the Marchenko–Pastur effect). A larger denominator means **PR is biased low**.

*Example.* For M independent, equal-variance neurons the true PR is M, but the sample PR is about M / (1 + M/T). With T = 10,000 and M = 1,750 this gives roughly 1,490 instead of 1,750, which is 15% low. The bias grows with M, so it bends D(M) downward.

**Why it gets worse near criticality.** Consecutive time steps are strongly correlated there, so T steps contain far fewer independent samples. What matters is the effective sample size:

```
T_eff ≈ T / τ_int,   τ_int = 1 + 2 Σ_k ρ(k)   (integrated autocorrelation time)
```

If activity is correlated over hundreds of steps, T_eff can be only a few dozen. The sample covariance then cannot express more than about T_eff independent directions, so **PR hits a ceiling set by the recording length, not by the network**. That ceiling would appear as a plateau exactly near the transition, where growth is being tested.

**Decision: bias-reduced PR is the default.** Plugging T_eff into the formula above is not a valid correction, for two reasons: that formula assumes independent samples and a white covariance, and T_eff is itself noisy to estimate near criticality. The default instead is:

1. **Primary:** a split-block estimator (below), which needs no T_eff value.
2. **Always reported:** the naive PR, for comparison with the literature.
3. **Always reported:** T_eff/M per condition, as a diagnostic. When the naive PR approaches T_eff, the estimate is at its ceiling and must be treated as a lower bound.

T_eff also informs the choice of T in pipeline step P3: choose T so that T_eff/M stays comfortably above 1 at the largest M, near the transition.

**Split-block estimator.** Split the trajectory into two blocks separated by a gap longer than several τ_int, so the blocks are approximately independent. Estimate a covariance in each. Because the sampling noise of independent blocks does not multiply, E[tr(C₁C₂)] = tr(Σ²) holds even though samples *within* each block are correlated.

```julia
"""
    compute_pr_split_block(X; gap)

X is M×T, transient removed. gap should exceed several τ_int.
Returns the bias-reduced PR, or NaN if collapsed (same criterion as PR-1).
"""
function compute_pr_split_block(X::AbstractMatrix; gap::Int)
    M, T = size(X)
    h  = div(T - gap, 2)
    h < 2 && throw(ArgumentError("T too short for this gap"))
    X1 = X[:, 1:h];                 X1 = X1 .- mean(X1, dims=2)
    X2 = X[:, (h + gap + 1):(2h + gap)]; X2 = X2 .- mean(X2, dims=2)
    C1 = (X1 * X1') ./ (h - 1)
    C2 = (X2 * X2') ./ (h - 1)
    denom = sum(C1 .* C2)            # tr(C1*C2) for symmetric matrices
    return tr(C1) * tr(C2) / denom
end
```

Notes for implementation:
- Averaging over several non-overlapping block pairs reduces variance.
- The estimator assumes stationarity across blocks. Run it only after the settled-trajectory check (pipeline step P2).
- The denominator can become small or negative when true structure is weak; handle this explicitly and count such cases.
- The correlation-based version needs a consistent normalization across blocks (for example, per-neuron variance from the whole trajectory).
- Validate on the independent-signal control using AR(1) signals with the same τ_int as the network: the estimator should recover PR ≈ M where the naive PR does not.

**Helper for T_eff:**

```julia
"""
    estimate_T_eff(X; max_lag)

Per-neuron integrated autocorrelation time, truncated at the first
non-positive autocorrelation or max_lag. Returns (T_eff, τ_median).
Report τ with its spread across neurons; the estimate is noisy near criticality.
"""
```

Implementation choices to document: truncation rule, whether τ is computed per neuron or on the leading principal components, and the summary used across neurons (median suggested).

---

## SVCA (Stringer et al., 2019)

### SVCA-1 — Center the training data

**Problem.** `C_AB = (X_A * X_B') / (t_train - 1)` is a raw cross-product, not a cross-covariance, because the neuron means are not subtracted. The test step uses `cov(...)`, which does center, so training and testing are inconsistent.

**Why it matters.** Any nonzero mean activity enters the SVD as a spurious shared "mode," usually as the first SVC. This becomes more important once input is added or if the network settles away from zero.

**Fix.** Subtract the training-set mean of each neuron before forming `C_AB`:

```julia
XA = X_A .- mean(X_A, dims=2)
XB = X_B .- mean(X_B, dims=2)
C_AB = (XA * XB') / (t_train - 1)
```

Document the choice for the test set. The current `cov` on test projections centers by the test mean, which is acceptable; state it in the docstring.

### SVCA-2 — Repeat the neuron and time splits

**Problem.** One random neuron split and one first-half/second-half time split per run. The result depends on that single split, and a contiguous time split is vulnerable to transients: if activity is still decaying, the test half contains little variance.

**Fix.**
- Add `n_splits` and average `R_true` across neuron splits. The vectors have equal length `k = min(n_a, n_b)`, so this is straightforward. Keep the per-split values to report spread.
- Replace the contiguous time split with **interleaved chunks**: divide time into blocks of length `L` and alternate train/test. Choose `L` longer than the autocorrelation time so that adjacent train and test blocks are not strongly correlated. Make `L` a documented parameter.

### SVCA-3 — Use true component indices in the log–log fit

**Problem.** `log_k = log.(1:n)` re-ranks only the positive entries. If component 5 has negative reliable variance, component 6 is plotted and fitted as k = 5, which shifts every later point.

**Fix.**

```julia
ks    = findall(R_true .> 0)
log_k = log.(ks)
log_R = log.(R_true[ks])
```

### SVCA-4 — Fix the fit range across M

**Problem.** The fit covers all positive entries. The number of available SVCs is about M/2 and the number of positive entries grows with M, so each M is fitted over a different range of k, including a noisy tail near zero.

**Why it matters.** This alone can make the slope change with M while PR stays flat. The PI noted exactly this pattern in Figure 2.

**Fix.** Two options; document whichever is chosen:
1. **Fixed range:** fit over `k_min:k_max`, identical for all M. `k_max` must not exceed the smallest half-size in the sweep. For M_min = 250, that means k ≤ 125.
2. **Noise-floor cut:** estimate a null distribution by circularly shifting one neuron half in time relative to the other, which destroys shared structure. Keep only components whose `R_true` exceeds a chosen quantile of the null.

Also return the range actually used (`k_min`, `k_max` or `n_points`) so every reported slope can be traced to its fit range.

### SVCA-5 — Flag degenerate runs in `svca_explained_var`

**Problem.** Same issue as PR-1: when the total positive reliable variance is about 0, the function returns 1, which looks like a real one-component result.

**Fix.** Return a flag (for example `missing` or 0 with a `collapsed` flag) and count these runs separately, using the same collapse criterion as PR-1 so both metrics agree on which runs are excluded.

### SVCA-6 — Correct the axis label

**Problem.** Figure 2's label "SVCA explained variance (90%)" describes a variance fraction, but the plotted quantity is a component count.

**Fix.** Relabel as "Number of SVCs capturing 90% of reliable shared variance." Also make the plot title say "nominal g/g* = 1" rather than "Critical" until the transition is validated dynamically.

---

## Lyapunov spectrum

**Current protocol (for reference).** Standard QR (Benettin-type) method: after `warmup_T` steps, at every step compute the Jacobian of the actual update, propagate `Q ← J·Q`, re-orthonormalize by QR, and accumulate `log|R_ii|`. Exponents are the time-average over `T − warmup_T` steps, sorted descending. For post-activation tanh dynamics the Jacobian is `J_t = diag(1 − x²_{t+1})·W`, which matches the closure's use of the stored pre-activation. The method is sound; the items below are about accuracy, documentation and speed.

### LYAP-1 — Align Q before accumulating

**Problem.** Q is not propagated during warmup. Accumulation starts at `t = warmup_T + 1` with Q = I, which is not aligned with the tangent-space directions. The early accumulated steps therefore mix directions.

**Why it matters.** The error shrinks as 1/T, but it matters most for exponents near zero, which are exactly the ones counted by slow-mode mass.

**Fix.** Split the warmup in two: the state-only warmup as now, then a Q-alignment phase of `align_T` steps in which Q is propagated and re-orthonormalized but `log|R_ii|` is **not** accumulated. Make `align_T` a documented parameter.

### LYAP-2 — Add convergence diagnostics

**Problem.** The function returns only the final average, so there is no way to tell whether T was long enough.

**Fix.** Optionally return the running estimate of the largest few exponents (for example every 500 steps). Report the spread across network realizations alongside the mean. The Lyapunov T is a separate parameter from the T used for PR and may need to be longer; record it in pipeline step P3.

### LYAP-3 — Document units and `dt`

**Problem.** For the discrete-time map, exponents are in units of **per iteration**, and `dt` should play no role. For any Euler-integrated (continuous-time) dynamics option, the accumulated sum must be divided by `dt` to give exponents per unit time. The code never divides by `dt`, and the docstring does not state units.

**Fix.** State the units in the docstring and return value. If continuous-time dynamics are ever used, divide by `n_acc·dt`. Add an assertion or warning when `dt` is passed to a purely discrete update.

Also document the weight mode: `Quenched` (fixed W) versus `Annealed` (W resampled over time) give different dynamical systems, and the proposal should state which one produced each figure.

### LYAP-4 — Avoid forming the full Jacobian

**Problem.** `J` is an N×N matrix filled every step, and then `J·Q` costs O(N²k).

**Fix.** Since `J_t = diag(d_t)·W` with `d_t = 1 − x²_{t+1}`, compute `JQ = d_t .* (W·Q)`. This keeps the same O(N²k) product but removes the N×N fill and the extra buffer. Optionally, re-orthonormalize every `q` steps instead of every step, multiplying the Jacobians in between. This is a standard speedup, but large `q` risks overflow for positive exponents. Make `q` a documented parameter and verify against `q = 1`.

### LYAP-5 — Normalization when only k < N exponents are computed

**Problem.** Slow-mode mass is a fraction of exponents in [−TH, +TH]. If only the top k are computed to save cost, dividing by k (or by N) changes the meaning of the fraction.

**Fix.** Always record `k` with the result. Report the **absolute count** of exponents in [−TH, +TH] among the k computed, and the fraction relative to N only when k = N. Document TH, its units (per iteration) and the estimation interval, as the PI requested.

---

## Related items tracked in the proposal pipeline (not code fixes)

These affect the metrics but are analysis or design decisions, so they live in the research-proposal pipeline:

- **P1, input condition:** autonomous versus noise-driven dynamics.
- **P2, settled-trajectory check:** burn-in removal, stationarity verification and collapse flagging before any metric is computed.
- **P3, simulation parameters:** N, T (informed by T_eff/M, see PR-4), burn-in length, input variance, initial-state variance, gain grid, α values, realizations and subsample repeats.
- **Regime criterion (open, to discuss with PI):** is the target transition fixed-point instability (mass-based: fraction of eigenvalues outside the unit circle) or onset of chaos (MLE-based: largest Lyapunov exponent crossing zero)? g* is estimated per network realization, which requires an empirical criterion, since the theoretical estimate depends only on α and N. The criterion is chosen before D(M) is examined. Related question: does the eigenvalue fraction predict slow-mode mass and the largest Lyapunov exponent?

---

## Reference

Stringer, C., Pachitariu, M., Steinmetz, N., Reddy, C. B., Carandini, M., & Harris, K. D. (2019). Spontaneous behaviors drive multidimensional, brainwide activity. *Science*, 364(6437), eaav7893. *(Verify details before citing.)*