# Plan: Q2 v2 — Phase 1 execution

## Context

The v1 sweep **completed** (1944/1944 cells, 0 errors, ~6.5 days), so every Phase-0 constraint is
lifted: `src/` may be edited, benchmarks are no longer contaminated, and smoke tests no longer
steal cores. This plan executes Phase 1 of
[q2_v2_optimization_plan.md](research-new/q2_critical_gain/../deliberates/q2_v2_optimization_plan.md).

The central fact: **`q2_v2.jl` and `run_v2.jl` have never been run — not even syntax-checked**
(deliberate, to protect the live sweep). They must be treated as untested drafts, not working
code. Everything else depends on that gate.

Decisions taken: stay on branch **`q2_critical_gain`** but keep all v2 work in **separate files**
(`q2.jl`, `run.jl`, `plots.jl` — the validated v1 study — stay untouched); apply the **A5
allocation fix before** launching Mode B; choose production scope **after** benchmarking.

---

## Step 0a — Split v1 and v2 into their own folders (do this first)

```
research-new/q2_critical_gain/
  v1/  src/      q2.jl  run.jl  plots.jl
       results/  q2_20261021T153017/
  v2/  src/      q2.jl  run.jl  plots.jl  verify.jl  bench.jl
       results/
```

Use `git mv` for the tracked `.jl` files so rename history is preserved; the `results/` tree is
gitignored and untracked, so a plain `mv` moves the completed v1 run under `v1/results/`.
The `_v2` suffixes are dropped — redundant once the folder says it.

**Three path fixes this creates, all of which fail silently:**

1. **`v2/src/q2.jl` includes `q2.jl` via `@__DIR__`** to reuse v1's helpers (`spectral_radius`,
   `n_eig_outside`, `interp_zero_crossing`, `build_summary`, `_sem`/`_mn`, the `DEFAULT_*`
   constants). After the move that resolves to **itself**; it must become
   `include(joinpath(@__DIR__, "..", "..", "v1", "src", "q2.jl"))`. The dependency is deliberate —
   it keeps the eigenvalue path byte-identical across versions — and is safe because **v1 is now
   frozen**.
2. **`DEFAULT_OUTPUT_ROOT = abspath(joinpath(@__DIR__, "results"))`** now resolves to
   `v1/src/results` because of the extra `src/` level. **v1 needs editing too** (it would have been
   automatic without `src/`): both become `joinpath(@__DIR__, "..", "results")`.
3. **v2 must not inherit v1's output root.** v2 needs its own
   `V2_OUTPUT_ROOT = abspath(joinpath(@__DIR__, "..", "results"))` as the `output_root` default,
   or its runs land in `v1/results/` and contaminate the finished study.

The existing gitignore rule `research-new/**/results/` already matches both new paths (`**`
matches zero or more directories), so no gitignore change is required.

**Verify the move** before going further: `julia --project=. v1/src/run.jl --plot v1/results/q2_20261021T153017` must still regenerate all 15 figures — proving v1 is intact and
self-consistent in its new location.

## Step 0 — Debug the untested v2 code (gate for everything else)

Fix the one bug already identified by inspection (`v2/q2.jl`, was `q2_v2.jl:425`):
`haskey(state, ukey) && (Threads.atomic_add!(done, 1); continue)` — `continue` inside a `&&`
expression; rewrite as an explicit `if … end`.

Then smoke-run **both modes** at tiny scale into their own output root
(`--output-root /tmp/.../q2v2_smoke`), e.g. `--N 150 --alphas 1.5,2.0 --n-realizations 2
--acc-T 300` and `--mode mle --mle-acc-T 2000`. Iterate until each produces a complete artifact
set (`units.csv`, `counts.csv`, `eigen_curve.csv`, `delta_by_alpha.csv`, `state.json`, `spectra/`).
Also exercise `--dry-run` and `--resume`.

Expect real bugs here; this is debugging, not science.

## Step 1 — Equivalence against the v1 oracle (correctness gate)

The strongest check available, and cheap if done targeted rather than as a full sweep. New file **`v2/verify.jl`**:

1. Read v1 `counts.csv` and sample cells across alphas — **including a high-gain α=2 cell where
   `n_positive ≈ 300`**, the case most at risk from `k_cap=600` truncation.
2. Rebuild each network from the **`seed` recorded in v1's own CSV**, bypassing any seed-stream
   alignment concern. (v1 and v2 do generate seeds identically, but only when `alphas`,
   `n_realizations` and `master_seed` all match — a subset of alphas shifts the stream, so using
   the recorded seed is the robust route.)
3. Recompute each cell at `k=600, reorth_every=5` and compare with v1's `k=2000, reorth_every=1`.

Pass criteria: `n_positive` **identical** wherever `n_positive < 0.8·k`; `mle` agreeing within
convergence noise. Also assert the truncation guard actually fires when `n_positive > 0.8·k`.

## Step 2 — Benchmark matrix (measure *concurrent* throughput)

The lesson from the 45.5 h → 6.6 day miss: **never extrapolate from one isolated cell.** New file **`v2/bench.jl`** measuring a fixed batch of cells run *concurrently*, reporting **cells/hour and
%CPU**, not single-cell seconds.

- Mode A: `k ∈ {2000, 1000, 600, 300}` × `reorth_every ∈ {1, 5}`.
- Thread × BLAS layouts: `18×1`, `9×2`, `6×3`, `5×4` (targets the observed 884%-of-1800% stall).
- Mode B: cost per bisection evaluation at `mle_k ∈ {1, 4, 8, 16}` — tests the claim that `k=1` is
  memory-bandwidth bound and `k≈8` is nearly free by comparison.

Output `v2/bench.csv` plus a short summary, and with it a **measured** ETA for any production run.

## Step 3 — A5 allocation fix in `src` (before the Mode B launch)

In [src/analysis/lyapunov.jl](src/analysis/lyapunov.jl), `r_diag = Array(diag(F.R))` allocates
twice per QR. After `geqrf` the R diagonal is stored in the input matrix, so on CPU it can be read
as `JQ[i,i]` with no allocation.

⚠️ **Must stay device-aware**: scalar `JQ[i,i]` on a `CuArray` triggers scalar indexing, which
CUDA.jl errors on. Branch on the existing `is_gpu` flag — GPU keeps `Array(diag(F.R))`, CPU reads
in place. (`abs()` is applied anyway, so sign conventions are irrelevant.)

Then re-run the package suite (**158 tests**); the matrix-free vs full-Jacobian equivalence
(agrees to 1e-14) and the diagonal-linear exactness test are the guards. Re-benchmark to quantify
the win. The `qr!` τ-allocation could also be removed via raw `geqrf!`/`ormqr!` with preallocated
work buffers — noted as optional, materially more invasive.

## Step 4 — Re-analyse the completed v1 data (cheap, independent)

No re-run needed; v1 already stores per-realization pairs.

- Apply **B4** (median + bootstrap CI) and **B7** (count ratio `n_positive / n_eig_outside`).
- **Investigate the α=1.0 anomaly**: mean `ratio` = 71.9 (not physically possible) and median
  `delta` = 0.007 against mean 0.057. Identify the offending realization, determine whether it is
  a genuine heavy-tail draw or a failed MLE crossing, and decide to flag or exclude it.

Figures go in **`v2/plots.jl`**, reusing `v1/plots.jl`'s functions where the schema matches rather
than duplicating them.

## Step 5 — Decision point: production scope

With measured cells/hour in hand, choose Mode B's realization count (50 vs 100) and whether a
faster Mode A re-run buys anything v1 lacks. Launch under tmux with the resumable path, quoting a
**measured** ETA.

---

## Files

All paths below are under `research-new/q2_critical_gain/`.

| Action | File |
|---|---|
| move (`git mv`) | `q2.jl`, `run.jl`, `plots.jl` → `v1/src/` ; `q2_v2.jl`, `run_v2.jl` → `v2/src/q2.jl`, `v2/src/run.jl` |
| move (`mv`) | `results/q2_20261021T153017/` → `v1/results/` |
| fix | `v2/src/q2.jl` (include → `../../v1/src/q2.jl`; own `V2_OUTPUT_ROOT`; `continue` bug), `v2/src/run.jl` |
| new | `v2/src/verify.jl`, `v2/src/bench.jl`, `v2/src/plots.jl` |
| edit (Step 3) | `src/analysis/lyapunov.jl` |
| **frozen** | `v1/` — the validated study (one-line output-root path fix aside) |

## Verification

1. v1 still regenerates all 15 figures from its new `v1/` location (the move did not break it).
2. Both v2 modes smoke-run clean, including `--resume` and `--dry-run`, writing into `v2/results/`
   (never `v1/results/` — the inherited-constant trap).
3. Equivalence passes: counts identical to v1 where untruncated; truncation guard fires on demand.
4. `bench.csv` produced, with cells/hour from concurrent batches.
5. Package suite **158 green** after the A5 edit.
6. The α=1.0 anomaly explained and handled.
7. Commit per logical step on `q2_critical_gain`, only after consulting the user.
