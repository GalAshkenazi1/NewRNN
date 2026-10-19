# Plan: Metric code fixes (`code_fix_oct`)

## Context

Phase 1 of the final thesis proposal (*"The Effect of Neural Subsampling on Effective
Dimensionality Near Criticality"*, Oct 2026) is "correct and test the analysis code and
validate estimators on controls" before any new D(M) sweeps are run. The preliminary
Figure 2 (PR flat at ~1–2, SVCA slope drifting with M) is suspect precisely because of
bugs in the participation-ratio, SVCA and Lyapunov code. `research-new/deliberates/code_fixes.md`
tracks 15 fixes (PR-1..4, SVCA-1..6, LYAP-1..5). This round fixes **everything that lives
in the package** (`src/` + tests): PR-1..4, SVCA-1..5, LYAP-1..5. **Out of scope:** SVCA-6
(a label in archived `research-old/subsampling/src/plot.py`) and regenerating Figure 2 —
both are data/plotting steps for later.

Decisions (from the user): adopt the NamedTuple PR API from the tracker sketch;
SVCA-4 uses a **fixed k-range** (not the surrogate noise-floor).

**All metric functions take `X`/`trajectory` as N×T (rows = neurons, cols = time)** — this
already matches the tracker sketches, so no transpose changes are needed.

## Step 0 — Branch
`git checkout -b code_fix_oct` off `main` (clean tree).

## Participation ratio — [analysis.jl:185](src/analysis.jl#L185)

Rewrite `compute_participation_ratio` to the tracker's combined PR-1/2/3 form:

```julia
compute_participation_ratio(X; kind=:cov, var_tol=1e-8) -> (pr, collapsed, n_dropped)
```
- **PR-1:** center each neuron; `v = per-neuron variance`; if `mean(v) < var_tol` return
  `(pr=NaN, collapsed=true, n_dropped=0)`. `var_tol` is on mean per-neuron variance
  (interpretable in activity units), replacing the raw `1e-12` on `sum_sq`.
- **PR-2:** drop `eigvals(Symmetric(C))`. Use `C=(Xc*Xc')/(T-1)`, `pr = tr(C)^2 / sum(abs2,C)`
  (exact; `sum(abs2,C)=tr(C²)` for symmetric C). Removes O(M³) and the `max.(λ,0)` clip.
- **PR-3:** `kind=:corr` drops silent neurons (`v < var_tol`, record `n_dropped`), divides each
  surviving row by its std; `<2` active → collapsed. `kind=:cov` is default. Invalid kind → throw.
- Drop the `normalize` kwarg; PR/M is `pr / size(X,1)` at the call site (document; subsample
  normalization is PR/**M**, not PR/N).

**New functions (PR-4), same file:**
```julia
estimate_T_eff(X; max_lag) -> (T_eff, tau_median)
compute_pr_split_block(X; gap, kind=:cov, var_tol=1e-8, n_pairs=1) -> (pr, collapsed, n_bad)
```
- `estimate_T_eff`: per-neuron integrated autocorrelation `τ = 1 + 2Σρ(k)`, truncated at the
  first non-positive ρ or `max_lag`; summarize across neurons by **median**; `T_eff = T / τ_median`.
  (Per-neuron, not mean-activity — so it is a new internal, distinct from
  [compute_autocorrelation](src/analysis.jl#L228) which uses mean activity. Document truncation rule.)
- `compute_pr_split_block`: split trajectory into two blocks separated by `gap` (> several τ_int);
  `C1,C2` per block; `denom = sum(C1.*C2)`; `pr = tr(C1)tr(C2)/denom`. Same collapse criterion as
  PR-1. If `denom ≤ 0` (weak structure) → NaN, count in `n_bad`. `n_pairs>1` averages over
  non-overlapping block pairs. `kind=:corr` normalizes rows by whole-trajectory per-neuron std.

**Live caller updates (scalar → `.pr`):** [sweeps.jl:128](src/sweeps.jl#L128),
[example_quickstart.jl:104](example_quickstart.jl#L104).

## SVCA — [svca.jl](src/svca.jl)

- **SVCA-1** (`compute_svca_spectrum`, [svca.jl:46](src/svca.jl#L46)) and the duplicate in
  [`compute_svca_reliable_dimensionality`, analysis.jl:467](src/analysis.jl#L467): mean-center
  `X_A`, `X_B` per neuron before `C_AB`. Document that the test step's `cov(...)` centers by the
  test mean (acceptable).
- **SVCA-2** (`compute_svca_spectrum`): add `n_split_rounds` (average `R_true` across random neuron
  splits; `return_splits=false` optionally returns the k×n_split_rounds matrix for spread) and replace
  the contiguous time split with **interleaved blocks** of length `block_len` (documented param,
  > autocorrelation time) alternating train/test. Returns the averaged `Vector{Float64}` by
  default so downstream functions are unchanged.
- **SVCA-3 + SVCA-4** (`svca_log_log_fit`, [svca.jl:89](src/svca.jl#L89)):
  `svca_log_log_fit(R_true; k_min=1, k_max=nothing) -> (slope, r2, n_points, k_min, k_max)`.
  Use **true component indices**: `ks = findall(R_true .> 0)`, `log_k = log.(ks)` (SVCA-3). Fit
  only over `ks ∩ [k_min,k_max]` — a **fixed range identical across M** (SVCA-4); default
  `k_max` = all positive but caller passes a common `k_max ≤ min half-size` in sweeps. Return the
  range used.
- **SVCA-5** (`svca_explained_var`, [svca.jl:69](src/svca.jl#L69)): return `(n, collapsed)`;
  `collapsed=true` with `n=missing`/0 when total positive `R_true < svar_tol` (same spirit as
  PR-1), so SVCA and PR agree on excluded runs.

## Lyapunov — [analysis.jl:42](src/analysis.jl#L42)

Keep the default return (sorted `Vector`) so [compute_mle](src/analysis.jl#L148),
[sweeps.jl:131](src/sweeps.jl#L131), [gpu.jl:15](src/gpu.jl#L15) and tests keep working.

- **LYAP-1:** add `align_T::Int=0`. After the state-only `warmup_T`, run `align_T` steps that
  propagate and QR-reorthonormalize `Q` **without** accumulating `log|R_ii|`, so Q is aligned
  before accumulation. Document.
- **LYAP-2:** add `return_diagnostics=false`; when true return
  `(spectrum, running, n_acc, k)` where `running` is the running estimate of the top few exponents
  recorded every `record_every` steps.
- **LYAP-3:** docstring states exponents are **per iteration**. Add `continuous_dt=nothing`; when
  set (Euler/leaky dynamics) divide accumulated sum by `dt` to give per-unit-time, and warn if a
  `dt` is supplied for a discrete map. Document Quenched vs Annealed.
- **LYAP-4** (low priority, do last): avoid the N×N `J` fill for the discrete post-activation
  model by computing `JQ .= dvec .* (W*Q)` with `dvec = 1 .- state.^2`; fall back to the bundle
  `jacobian!` for other dynamics (gated by a small `kind` tag added to `DynamicsBundle` in
  [types.jl](src/types.jl)). Optional `reorth_every::Int=1`. Verify against the full-J path.
- **LYAP-5:** add `compute_slow_mode_mass(spectrum; epsilon, N=length(spectrum)) -> (count, fraction)`
  returning the **absolute count** in `[-epsilon,epsilon]` plus `fraction = count/N` (meaningful
  only when `k=N`; document). Keep [compute_slow_mode_count](src/analysis.jl#L391) (already the
  absolute count). Document `epsilon` units = per iteration.

## Exports — [HeavyRNN.jl:112-117](src/HeavyRNN.jl#L112)
Add `estimate_T_eff`, `compute_pr_split_block`, `compute_slow_mode_mass`.

## Tests — [test/runtests.jl](test/runtests.jl)

- **PR:** update existing PR testsets (lines 175–242) to the NamedTuple API. Add: collapse
  (fixed-point trajectory → `pr=NaN, collapsed=true`); `:corr` PR; **trace-identity equivalence**
  (new `pr` ≈ old `eigvals` formula on a random trajectory).
- **PR-4 (key proposal acceptance control):** AR(1) independent signals with a known τ — assert
  `estimate_T_eff` recovers T_eff ≈ T/τ (and ≈ T for white noise), and `compute_pr_split_block`
  recovers `pr ≈ M` where naive PR underestimates. This is the estimator validation Phase 1 requires.
- **SVCA (none exist today):** centering removes a constant-offset spurious first mode; log-log fit
  uses correct indices when `R_true` has a negative entry mid-spectrum; fixed `k_min:k_max`
  respected; `svca_explained_var` collapse flag on ~zero-variance input.
- **LYAP:** deterministic check via `make_discrete_linear` with diagonal W → exponents = `log|W_ii|`
  (validates alignment and, if done, the LYAP-4 fast path to rtol); diagnostics returned when asked.
- Update [test_simple.jl:118](test/test_simple.jl#L118) PR call. `test/test_standalone.jl` is
  **already stale** (calls removed `make_pre_activation` and an old positional PR signature) — flag
  it; minimal fix or exclude, out of this round's scope otherwise.

## Known consequence (archived, not updated)
`research-old/subsampling/src/{simulate,subsample}.jl` and `research-old/n_dim/sweeps/run_n_dim_sweep.jl`
call the old PR/SVCA APIs (`normalize=true`, scalar returns). They are archived and will **not**
run against the new API; re-running old sweeps would require pinning the old package. Flag, don't fix.

## Verification
1. `julia --project -e 'using Pkg; Pkg.test()'` — all testsets green, including the new PR/SVCA/LYAP ones.
2. AR(1) control (in the PR-4 testset): split-block PR ≈ M, naive PR < M — the proposal's estimator check.
3. `check_jacobian` + the diagonal-linear Lyapunov test confirm the LYAP-4 fast path matches full-J.
4. `julia --project example_quickstart.jl` runs clean with the updated call sites.
5. Mark each fixed item `[x]` in `research-new/deliberates/code_fixes.md` as its tests pass;
   commit per logical group (PR, SVCA, LYAP, tests) on `code_fix_oct`.
