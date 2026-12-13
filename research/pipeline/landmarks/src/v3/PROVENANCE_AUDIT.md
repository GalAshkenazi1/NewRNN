# Q2 v3 — was all the data produced the same way?

Audited 2026-11-25, before launching the second alpha fill. **Verdict: yes for the measurement
path, and the one difference is provably inert.** The evidence is below so it can be rechecked
rather than taken on trust.

## Why `git_sha` was not enough

Both finished runs record `provenance.git_sha = 95b63f4`, and `HEAD` is still 95b63f4 today. That
looks like proof and is not: the working tree has been dirty the whole time (`src/HeavyRNN.jl`,
`src/analysis/lyapunov.jl`, `test/runtests.jl` modified; `src/analysis/entropy.jl` untracked), and
all of Q2 v3's own source lives in an untracked directory. A sha records none of that. The audit
therefore rests on file content and mtimes against run start times.

`fingerprint_sources.sh` now records a content hash of every file on the measurement path, and
`launch_alpha_fill2.sh` writes it into the run directory as `source_fingerprint.txt` *before* the
run starts. Future runs answer this question with `diff`; the two existing ones need the argument
below.

**No retrospective fingerprint was written into the two finished runs.** It would be a hash of
today's files, and for `HeavyRNN.jl` that is not what those runs loaded — a file in the run
directory claiming otherwise would be worse than none.

## The two finished runs

| run | start | alphas | units |
|---|---|---|---|
| `results/q2v3_20261118T162235` | 2026-11-18 16:22:35 | 1.0, 1.25, 1.5, 1.75, 1.8, 1.85, 1.9, 1.95, 2.0 | 1350 |
| `results_alpha_fill/q2v3_20261123T201603` | 2026-11-23 20:16:03 | 1.05, 1.1, 1.15, 1.2, 1.375, 1.625 | 900 |

### 1. Config: identical in every key but two — asserted, not eyeballed

Building the combined run's `config.json` compares the two configs key by key and raises unless the
only differences are `alphas` and `output_root`, and unless the alpha sets are disjoint. It passes.
So `N = 2000`, `master_seed = 20261102`, `mle_acc_T = 5000`, `bisect_rel_tol = 1e-3`,
`mle_threshold = 1e-3`, `bisect_probe_factors`, `n_realizations = 150`, `warmup_T`, `align_T`,
`n_blocks`, `n_boot`, `se_mult`, `se_floor`, `dual_rule`, `retest_start_split` and all three
exclusion flags are the same in both.

### 2. Q2's own measurement code: byte-identical across both runs

| file | mtime | relative to both runs |
|---|---|---|
| `src/q2.jl` | 2026-11-18 15:54:41 | 28 min before the first run, unchanged since |
| `src/run.jl` | 2026-11-18 15:54:34 | same |
| `src/analysis.jl` | 2026-11-18 15:51:44 | same |
| `src/verify.jl` | 2026-11-18 15:51:25 | same |

Nothing in the measurement code has been touched since 28 minutes before the published run started,
so the alpha fill ran the same bisection, the same resolved-sign rule and the same exclusion logic.

`src/plots.jl` *was* edited (2026-11-23 14:37) and is deliberately **excluded** from the
fingerprint: figures are regenerated from `units.csv` long after a run, so its content at run time
says nothing about the data. Every figure in `results_combined/` was generated in one pass with one
version of it, so no alpha is plotted by different code than another.

### 3. Engine: one edit before both runs, one after — and the later one cannot matter

| file | mtime | verdict |
|---|---|---|
| `src/analysis/lyapunov.jl` | 2026-11-15 13:11 | **before both runs** — both used it |
| `src/HeavyRNN.jl` | 2026-11-24 16:59 | **after both runs** — see below |
| `src/types.jl`, `dynamics.jl`, `weights.jl`, `recorders.jl`, `simulate.jl`, `sweeps.jl`, `participation.jl`, `diagnostics.jl`, `svca.jl` | 2026-04 .. 2026-11-09 | before both runs |

The `lyapunov.jl` edit widens the `inputs` type to accept a `Function`, adding one `elseif` branch
reached only when `inputs isa Function`. Q2 v3 measures the **autonomous** exponent, so it passes
`inputs = nothing` and takes the pre-existing `_zero_input` branch. The edit predates both runs
anyway, so it cannot differentiate them.

The `HeavyRNN.jl` edit is the only thing a run launched today would not share with the two finished
ones. It is **purely additive**: one `include("analysis/entropy.jl")` and three `export` lines. It
changes no existing function, and `entropy.jl`'s 16 function names were checked against every
function defined in `lyapunov.jl`, `participation.jl`, `svca.jl`, `diagnostics.jl`, `simulate.jl`,
`recorders.jl` and `sweeps.jl` — **zero collisions**, so nothing on the measurement path is
shadowed or redefined. A third run differs from the first two by loading some extra code it never
calls.

## What is NOT established

1. **Nothing is committed.** All of `research/pipeline/landmarks/src/v3/` is untracked, so this audit
   rests on mtimes, which a `touch`, a checkout or a copy would silently destroy. The real fix is a
   commit; until then `source_fingerprint.txt` at least pins content rather than dates.
2. **mtimes are not proof of content at run time** — only that a file has not changed *since*. A
   file edited and reverted between the two runs would leave no trace. There is no reason to think
   that happened; it is simply outside what this method can see.
3. **Julia version and thread count** are recorded per run (1.12.6, 18 threads, same host for both),
   but package versions are not — `Manifest.toml` is not fingerprinted. Worth adding if a run ever
   crosses a `Pkg.update`.
