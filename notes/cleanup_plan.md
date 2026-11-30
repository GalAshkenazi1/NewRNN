# Plan: Analysis-module refactor + API/doc cleanup (branch `code_fix_oct`)

## Context

A two-agent audit confirmed **no broken callers in live code** (`src/`, `runtests.jl`,
`test_simple.jl`, `example_quickstart.jl` all use the new metric API). Based on the audit and the
user's review, this round: (1) deletes the orphaned broken test; (2) removes two legacy metrics —
`compute_two_nn_dimension` and `compute_svca_reliable_dimensionality` — that are superseded and
only referenced by their own tests; (3) splits the ~880-line `src/analysis.jl` into a
`src/analysis/` folder of focused modules; and (4) applies the safe doc/readability fixes.

Removing the two legacy metrics also dissolves most of the earlier "Part B" refactors: the SVCA
code duplication (there is no longer a second SVCA estimator), the one-SVCA-home file-org issue,
and the bare-`Float64`-with-no-collapse-flag inconsistency all disappear with them.

Confirmed removal sites (grep): each legacy function appears only as its own definition in
`analysis.jl`, the export line `HeavyRNN.jl:119`, and its own testset in `runtests.jl` — no other
live caller.

---

## Part A — Removals

- **A1. Delete** [test/test_standalone.jl](test/test_standalone.jl) outright (orphaned; not
  `include`d by the suite; broken against the new API throughout).
- **A2. Remove `compute_two_nn_dimension`** — definition `analysis.jl:778-881`, the export at
  [HeavyRNN.jl:119](src/HeavyRNN.jl#L119), and the "Two-NN intrinsic dimensionality" testset
  (`runtests.jl:543-~600`). Scrub any mention from README/TUTORIAL/agents docs.
- **A3. Remove `compute_svca_reliable_dimensionality`** — definition `analysis.jl:659-777`, the
  export at `HeavyRNN.jl:119`, the "SVCA reliable dimensionality" testset (`runtests.jl:334-363`,
  which also contains the dead `svca_loose`/`svca_strict`), and the stale header comment
  [svca.jl:7](src/svca.jl#L7). *Rationale: superseded by the `svca.jl` spectrum pipeline
  (`compute_svca_spectrum` + `svca_explained_var` + `svca_log_log_fit`) that the proposal uses;
  only its own test and the archived `n_dim` sweep referenced it.*

---

## Part B — Split `analysis.jl` into a `src/analysis/` folder

Create `src/analysis/` with four focused modules; delete the old `src/analysis.jl` and
`src/svca.jl`. Each new file keeps its own `using LinearAlgebra, Statistics, Random` header.

- **`src/analysis/lyapunov.jl`** — tangent-space propagation dispatch (`update_dvec!`,
  `init_tangent_buffers`, `propagate_tangent_space!`), `extract_lyapunov_spectrum`, `compute_mle`,
  `compute_lyapunov_dimension`, `compute_slow_mode_count`, `compute_slow_mode_mass`.
- **`src/analysis/participation.jl`** — `compute_participation_ratio`, `estimate_T_eff`,
  `compute_pr_split_block`.
- **`src/analysis/diagnostics.jl`** — `compute_autocorrelation`, `compute_trajectory_divergence`.
- **`src/analysis/svca.jl`** — moved verbatim from `src/svca.jl` (`_interleaved_time_split`,
  `compute_svca_spectrum`, `svca_explained_var`, `svca_log_log_fit`).

Update [HeavyRNN.jl](src/HeavyRNN.jl#L73): replace `include("analysis.jl")` and
`include("svca.jl")` with includes of the four `analysis/` files, keeping them after
`simulate.jl` (so `step!`, `RNN`, and the activation/tangent types from `types.jl` are already
defined). Order: `lyapunov.jl`, `participation.jl`, `diagnostics.jl`, `svca.jl` (no cross-deps
among them). Exports are unchanged except the two removed names (A2/A3).

---

## Part C — Safe doc / readability fixes (apply)

- **Doc-drift to the new API:** [TUTORIAL.md:170-175](TUTORIAL.md) PR scalar → `res.pr`;
  [README.md:170](README.md) PR return `(pr, collapsed, n_dropped)` and drop the removed metrics
  from any metric list; [agents/capabilities.md](agents/capabilities.md) :365 (scalar PR) and :29
  (`DynamicsBundle` 3→4 type params + `activation`/`tangent` fields); [agents/spec.md:373](agents/spec.md);
  [agents/IMPLEMENTATION_SUMMARY.md](agents/IMPLEMENTATION_SUMMARY.md) — add a "**Superseded** — see
  `research-new/deliberates/code_fixes.md`" banner and fix the PR `normalize` / SVCA `train_frac` lines.
- **Docstring/signature accuracy:** add `reorth_every` to the `extract_lyapunov_spectrum`
  docstring signature; fix the `RNN` docstring type-param list at [types.jl:169](src/types.jl#L169).
- **Dead test code:** remove the unused `W_snap` at [runtests.jl:809](test/runtests.jl#L809);
  define `noop!` once instead of at both :415 and :528. (The dead `svca_loose`/`svca_strict` go
  away with A3.)
- **Comment/docstring:** fix the misleading [sweeps.jl:44](src/sweeps.jl#L44) comment ("Resample W"
  → "Scale frozen W"); add a docstring to `plot_network_norm` and remove the stray double blank
  line at [visualization.jl:24-33](src/visualization.jl#L24).
- **Named constant:** the GPU-GC cadence `t % 1000` in the Lyapunov loop → a `const GC_EVERY = 1000`
  (now in `analysis/lyapunov.jl`).

---

## Part D — Documented only (optional, a later pass)

- `compute_slow_mode_count` could delegate to `compute_slow_mode_mass(...).count`.
- The leaky Jacobians ([dynamics.jl:75-76,:116-117](src/dynamics.jl#L75)) allocate `_diag` every
  call (per-step in the `FullJacobianTangent` loop) — move into `init_tangent_buffers`
  (leaky-only; discrete maps already matrix-free).
- Consolidate the scattered collapse/silent tolerances (`var_tol=1e-8`, silent `1e-12`,
  `svar_tol=1e-12`, active `1e-4`) into a documented constant block (values unchanged).
- `extract_lyapunov_spectrum` (~135 lines) could extract `_select_input` / reorth-accumulate /
  GPU-GC helpers — low priority, touches the just-fixed hot loop.
- The `get_active_W` inline closure → a plain ternary at the use site.

---

## Verification

1. `julia --project -e 'using Pkg; Pkg.test()'` — green. Test count drops (the Two-NN and
   SVCA-reliable testsets are removed); everything else stays.
2. `julia --project example_quickstart.jl` runs clean.
3. `grep` confirms no remaining old-API usage (scalar `compute_participation_ratio`, `normalize=`,
   `train_frac`, 3-arg `DynamicsBundle`) and no references to the two removed functions in live
   code or docs.
4. Commit on `code_fix_oct` (e.g. "Refactor analysis into src/analysis/; drop legacy metrics; doc cleanup").
