# Plan: Q2 v2 — runtime and robustness

## Context

The running sweep works but exposed two engineering problems:

- **Runtime**: 6.6 days instead of the projected 1.9. Calibration timed one *isolated* cell
  (1515 s) and extrapolated linearly to 18 threads; under real concurrency each cell takes
  ~2574 s and the process averages **884% CPU, not 1800%** — threads stall on memory bandwidth
  and GC, they are not idle.
- **Robustness**: `delta = g*_MLE − g*_eig` is positive at every alpha (the solid result), but its
  magnitude is noisy and non-monotonic. The driver is **`ρ(W₀)` realization variance**: at α=2 the
  `g*_eig` SEM is ±0.002, at α=1.9 it is ±0.102 — a 50× spread, because for heavy tails a single
  outlier eigenvalue sets `ρ`. With n=5–6 one extreme draw dominates the mean.

Two measured facts drive everything below: **all Lyapunov buffers are `N×k`, so cost is linear in
`k`** — and `k=N=2000` is huge overkill when the data shows at most ~300 positive exponents — and
`g*_MLE` depends only on the *largest* exponent, so it never needed the full spectrum at all.

### Hard constraints — protecting the live run

**Does editing files now affect the running sweep? No.** Julia compiles the code into memory at
process start; there is no hot-reload without `Revise.jl`, and the sweep was launched as a plain
`julia run.jl`. During execution `run_sweep` only reads its own `state.json` and appends CSV — it
never re-reads source. PID 501008 is therefore immune to edits on disk.

**The real risk is the resume path.** If the sweep crashes and is relaunched with `--resume`, that
*new* process compiles whatever is on disk then. A changed cell-key format, gain grid or
`counts.csv` schema would append rows inconsistent with the 1455 already written — silently
corrupting the dataset. Three rules follow:

1. **Do not modify `q2.jl`, `plots.jl` or `run.jl` in place.** All v2 work goes into **new files**
   (`q2_v2.jl`, `run_v2.jl`), leaving the current run's resume path byte-identical.
2. **No `src/` edits until the sweep finishes (~Oct 28).** The live process is safe, but a resume
   would mix old and new numerics within one dataset, and touching `src` can trigger
   HeavyRNN precompilation that competes for CPU.
3. **Never write into the live results directory**; v2 smoke tests get their own output root, and
   run `nice`-d with 1–2 threads so they don't steal cores from the sweep.

Phase 0 is therefore confined to new files under `research-new/` and uses only **existing**
`extract_lyapunov_spectrum` kwargs (`k`, `reorth_every`, `align_T`, `return_diagnostics`) — all
already implemented and tested.

---

## Two run modes (both produce the full eigenvalue count)

Selected by `mode` in the config (`--mode`), sharing one core so the eigenvalue path cannot drift
between them:

| | **Mode A — `:spectrum`** | **Mode B — `:mle`** |
|---|---|---|
| Lyapunov | full-ish spectrum, `k = k_cap` | largest exponent only, small `k` |
| Gives | `#λ > 0` count curve, `D_KY`, `h_KS` | `g*_MLE` by bisection |
| Gain axis | grid (as now, fewer points) | bisection + free eigen grid |
| Realizations | ~8 | **50–100** |
| Cost/cell | ~5–9× cheaper than now | ~250–470× cheaper per evaluation |

**Both modes always compute the full eigenvalue count curve, `g*_eig = 1/ρ(W₀)` and `g*_theory`** —
that side is free (`eigvals(g·W₀) = g·eigvals(W₀)`, one eigendecomposition per realization).

---

## What "bisection" and "free eigen grid" mean

**Bisection = binary search for the MLE zero crossing.** Today we evaluate the full spectrum at all
27 gains and linearly interpolate between the two points that straddle the sign change — so 25 of
the 27 expensive cells contribute nothing to `g*_MLE`. Bisection instead keeps a bracket
`[g_lo, g_hi]` with `MLE(g_lo) < 0 < MLE(g_hi)`, evaluates the midpoint, and retains the half that
still brackets the crossing. The bracket halves per evaluation, so ~15 evaluations narrow it by
~32,000x — fewer evaluations and precision no longer tied to the grid. (Already implemented in the
D(M) pipeline's `:mle` g* estimator.)

**This removes a second, independent noise source.** The dense grid step is 0.05 in anchor units;
at alpha=2 the anchor is ~0.69, giving a raw-gain spacing of **0.035**. The measured deltas at
alpha = 1.0, 1.5 and 1.95 are 0.023, 0.034 and 0.024 — **at or below that spacing**. For those
alphas the interpolation, not the data, is setting the answer. Bisection eliminates this.

**"Bisection + free eigen grid" = the two sides are measured by different methods**, because one is
expensive and one is free:
- *Lyapunov side (expensive)* -> bisection; evaluated only at the ~15 adaptively chosen gains the
  search visits, which differ per realization as each converges to its own crossing.
- *Eigenvalue side (free)* -> a dense fixed grid, since `eigvals(g*W0) = g*eigvals(W0)` means one
  eigendecomposition yields the count at any gain via `count(|lambda| > 1/g)`.

So Mode B still produces the full smooth eigenvalue-count curve required of both versions; it
simply does not produce a `#lambda>0 vs g` curve on a regular grid, which is Mode A's job.

**Caveat.** Bisection assumes MLE(g) crosses zero once and rises with gain. Near the crossing
`|MLE| ~ 1e-4`, so once the bracket is narrower than the MLE's own uncertainty, further bisection
chases noise — hence the B5 stopping rule (stop at the measured MLE standard error, not a fixed
tolerance), and a few coarse probes first to establish a valid initial bracket.

---

## Axis 1 — compute power and algorithms

**A1. Cut `k` (Mode A).** Pure kwarg, no `src` change. Cost ∝ k; `2000 → 600` is ~5–6×. Add a
**truncation guard**: record `k` and `n_positive`, flag when `n_positive > 0.8·k`, and re-run that
cell at larger `k`. Also record whether the `D_KY` cumulative sum actually turns negative within
`k` — if not, `D_KY` is undefined and must be `NaN` rather than silently wrong.

**A2. `reorth_every = 5` (Mode A).** Already implemented and validated against `q=1` by the
existing test. QR + `ormqr` are ~62% of per-step cost, so amortizing them over 5 steps gives
~1.5× on top of A1. Growth per block is `e^{0.5}` at these exponents — no overflow risk.
**A1+A2 together ≈ 9×**, which alone would turn a 6.6-day sweep into roughly 18 hours.

**A3. Mode B: small `k` + bisection.** `g*_MLE` is the zero crossing of the *largest* exponent, so
the full spectrum is wasted work. Bisecting on `g` also removes grid-resolution error entirely.
⚠️ **`k=1` is memory-bandwidth bound**, not compute bound — a `gemv` streams the whole 32 MB `W`
every step, and 18 threads doing that saturate total bandwidth. **Use `k ≈ 4–8` instead**: it
turns the `gemv` into a small `gemm` that reuses `W` from cache, costs almost the same wall time,
and yields a few extra exponents as a convergence cross-check.

**A4. Thread × BLAS rebalance (config only, zero code risk).** 18 Julia threads × 1 BLAS thread has
18 concurrent 32 MB problems thrashing a shared L3. Benchmark `18×1`, `9×2`, `6×3`, `5×4`; large
`gemm`/QR parallelize well *inside* BLAS. This directly targets the 884% utilization and may be
the cheapest large win. **Must run after the sweep finishes** (any benchmark now is contaminated
and steals cores).

**A5. Zero-allocation diagonal (Phase 1, `src/analysis/lyapunov.jl`).** `r_diag =
Array(diag(F.R))` allocates **twice per QR**; after `geqrf` the R diagonal is just `JQ[i,i]`, so it
can be read with no allocation. Combined with the `qr!` factorization object this is the likely
source of the 7.8 GB RSS and the GC stalling. Guarded by the existing matrix-free-vs-full-Jacobian
equivalence test (agrees to 1e-14) and the diagonal-linear exactness test.

**A6. GPU — evaluated, not recommended.** The RTX 5080 does FP64 at ~1/64 of FP32 (~0.9 TFLOPS),
so per-cell gain is maybe 1.5–2× while losing 18-way CPU concurrency — a net loss for 1944
independent medium problems. FP32 is not an option: we are resolving MLE ~1e-4. Revisit only at
N ≥ 5000, where a single cell stops fitting the CPU-parallel regime.

---

## Axis 2 — units and hyperparameters

**B1. Realizations where the noise actually is.** The dominant variance is `ρ(W₀)` outliers, which
only more draws can fix. Mode B makes that affordable: **50–100 realizations per alpha** instead of
8. Mode A stays at ~8 (the count curves are smooth and self-averaging at N=2000).

**B2. `acc_T` split by purpose.** Mode A keeps 2000 — the *sign* of a clearly positive exponent
converges fast. Mode B goes to **20k–50k**, because near the crossing `|MLE| ~ 1e-4` and the
convergence error (~1/√T) must sit below that; this is affordable only because A3 made each
evaluation cheap.

**B3. Grids.** Mode A: drop to ~15–20 gains (the curve is smooth; the old 27 were redundant).
Mode B: no Lyapunov grid at all — bisection — while the eigenvalue grid stays dense since it's free.

**B4. Robust estimators.** Replace `mean ± SEM` with **median + bootstrap CI** for `delta`, `ratio`
and `g*_eig`. The underlying `ρ` distribution is heavy-tailed, which is exactly where the mean is
the wrong summary and one draw can dominate. Per-realization pairs are already stored, so this is
pure post-processing — applicable to the *current* run too, no re-run.

**B5. Quantified MLE uncertainty.** Use the existing `return_diagnostics` running estimates to get
a per-evaluation MLE standard error, propagate it into a confidence interval on `g*_MLE`, and use
it as a **principled bisection stop** (stop when the bracket is narrower than the MLE noise rather
than at a fixed tolerance).

**B6. Censoring provenance.** Persist `k`, `n_positive`, `truncated`, `d_ky_valid` per cell so a
truncated count can never be mistaken for a real one.

**B7. Count-ratio comparator.** `n_positive / n_eig_outside` at matched gain (≈17% at α=2 vs ≈5% at
α=1 in the partial data) looks far less noisy than the gain-based delta, because it avoids dividing
by an outlier-driven `ρ`. Cheap to add and computable from existing `counts.csv`.

---

## Phasing

**Phase 0 — now: AUTHOR CODE ONLY, zero execution.**
Create **new** `q2_v2.jl` + `run_v2.jl` (leaving `q2.jl`, `run.jl` and `plots.jl` untouched, so the
live run's resume path is unchanged) carrying `mode` (`:spectrum` / `:mle`), `k_cap`,
`reorth_every`, truncation/censoring fields, bisection and the robust estimators.

**No tests, no smoke runs, not even a syntax check** — every Julia invocation spawns a process and
competes with the sweep for CPU. Consequence to accept openly: the new files are **unverified** at
the end of Phase 0 and may contain errors that only surface in Phase 1. That is the deliberate
trade for not perturbing a 5-day run.

**Phase 1 — after the sweep completes (~Oct 28).**
1. Benchmark matrix: `k ∈ {2000, 1000, 600, 300}` × `reorth_every ∈ {1, 5}` × thread/BLAS layouts.
2. Apply A5 (allocation fix) in `src`, re-run the package suite.
3. Launch the Mode B run (many realizations) — the one that fixes `delta(α)`.
4. Re-analyse the completed v1 data with B4 and B7 (no re-run needed).

---

## Verification

1. **Equivalence against ground truth** — the strongest check available: re-run Mode A with
   `k=600, reorth_every=5` on **the same seeds** as completed v1 cells. The positive counts must
   match the `k=2000, q=1` results wherever `n_positive < 0.8k`, and the MLEs must agree within
   convergence noise. v1 becomes the regression oracle for the optimizations.
2. **Mode B vs v1**: bisected `g*_MLE` compared with v1's grid-interpolated crossing on shared
   seeds — should agree within the MLE uncertainty from B5, and with visibly tighter error bars.
3. **Benchmark table** reporting measured cells/hour and CPU utilization per configuration, so the
   next ETA is derived from *concurrent* throughput rather than a single isolated cell — the exact
   mistake that produced the 45.5 h estimate.
4. Package test suite green after the Phase 1 `src` change (158 tests, including the
   matrix-free/full-Jacobian equivalence).
5. Work on a branch off `q2_critical_gain`; commit only after consulting the user.

## One choice to confirm

"Two code versions" is implemented as **one shared core with a `mode` switch** rather than two
separate files, because the eigenvalue-count path must be byte-identical in both — duplicating it
invites silent drift between the two datasets. Switching is a single flag. Say the word if you'd
rather have two physically separate scripts.
