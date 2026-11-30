# Plan: Q1 initial run — dimensionality vs subset size, D(M), across the critical window

## Context

Q1 is the thesis' main question: how measured dimensionality depends on how much of the network you
observe, and how that dependence changes as the network crosses into chaos. This is a **demo run** —
a complete, analysable pipeline end to end on a reduced grid, not the final dataset.

Two things make it tractable now, and both are the real reason for the design below.

**Q2 gives us a measured gain axis.** The completed sweep
(`research-new/q2_critical_gain/v2/results/q2v2_mle_20261102T120953`, 1350 units, zero failures)
measured **per-realization `g*_eig` and `g*_MLE`** at N=2000 for 150 realizations x 9 alpha. Reusing
the same seeds turns `units.csv` into a lookup table, so gains are anchored on 22 hours of measured
criticality rather than on `predict_critical_gain`'s theoretical estimate — which is what the prior
study used.

**There is a prior D(M) pipeline, and it is half-dead.** `research-old/subsampling/` implements this
exact study (`PLAN.md`: "Does dim(M neurons subsampled from a large-N network) match dim(M-neuron
network)?") with the same three metrics. Its architecture is good and worth copying; its Julia half
is officially archived and API-incompatible (`deliberates/code_fix_plan.md:122` — "will not run
against the new API... Flag, don't fix"); and critically, **its SVCA slope results are affected by
the free-`k_max` bug (SVCA-4)** — the documented cause of the suspect preliminary Figure 2 ("PR flat
at ~1-2, SVCA slope drifting with M", `code_fix_plan.md:7-9`). Fixing that is not a nicety here; it
is the point.

## Decisions taken

| decision | value |
|---|---|
| reuse Q2 seeds | **yes** (demo only) |
| input | Gaussian white noise, **fixed sigma** |
| realizations | **8** per (alpha, gain) |
| subsets | **nested within each of `n_repeats` permutations** |
| participation ratio | **both `:cov` and `:pear`; `:cov` primary** |

---

## 1. The gain grid (the central design choice)

With `master_seed = 20261102` and N=2000 reused, each realization's own `g_star_eig` and
`g_star_mle` come straight from Q2's `units.csv`.

**Anchor per realization, not per alpha.** At alpha=1 the spread of `rho(W0)` across draws is 25x, so
a shared raw-gain grid would place different networks at wildly different points relative to their
own criticality. Each network gets its own grid; curves are plotted in the relative coordinate, with
raw `g` recorded alongside.

12 gains per (alpha, realization), spanning both landmarks and the window between them:

| regime | placement | n |
|---|---|---|
| ordered | `g*_eig x {0.70, 0.85, 0.95}` | 3 |
| **landmark 1** | **`g*_eig`** | 1 |
| transition window | `g*_eig + u*(g*_MLE - g*_eig)`, `u in {0.25, 0.5, 0.75}` | 3 |
| **landmark 2** | **`g*_MLE`** | 1 |
| chaotic | `g*_MLE x {1.05, 1.15, 1.35, 1.70}` | 4 |

Multiplicative spacing outside the window (comparable across alpha, since the window width ranges
from 0.49 to 0.115 of `g*_eig`); linear interpolation inside it. The window between the landmarks is
where the "slow transition to low-dimensional chaos" lives, so it is sampled deliberately rather
than straddled.

**Recorded caveat:** Q2's `g*_MLE` carries the `acc_T` convergence bias — ~3.6% high at alpha=2,
negligible at alpha=1 (`deliberates/q2_acct_refinement_plan.md`). So "exactly at `g*_MLE`" is really
"just barely chaotic" at alpha=2. Acceptable for a demo. Storing both raw `g` and the relative
coordinate `u` makes re-anchoring cheap later.

## 2. Parameters

- **N = 2000.** Not arbitrary: for alpha<2, `rho(W0)` grows with N (heavy-tailed extremes), so
  `g*_eig` is strongly N-dependent at low alpha. Any other N voids the Q2 lookup table.
- **alpha = {1.0, 1.5, 1.9, 2.0}** — 4 of Q2's 9. Spans heavy-tailed to Gaussian and brackets the
  1.9 -> 2.0 region where Q2 found the mass-escape fraction jumps 5x.
- **realizations = 1..8**, the same networks Q2 measured.
- **M = {8, 16, 32, 64, 128, 256, 512, 1024, 2000}**, log-spaced.
- **`n_repeats = 10`** index permutations per realization; within each, nested subsets
  `perm[1:M]` for every M. So consecutive M share neurons (a smooth within-permutation D(M) curve,
  mirroring a recording that grows), while 10 permutations average over which neurons were picked.
- **sigma = 0.01**, fixed. Small enough to keep tanh near-linear so the measurement reflects network
  structure rather than saturation; large enough to excite the subcritical regime. Verified from
  both sides by checks 4-5.
- **Driven, not autonomous.** Below `g*_eig` an autonomous network decays to the fixed point and all
  three metrics are undefined. The landmarks stay *autonomous* properties of W (intrinsic
  criticality); we measure the dimensionality of the *driven response* at those landmarks. The
  writeup must not conflate the two.
- **Grid:** 4 alpha x 12 gains x 8 realizations = **384 units**; 90 metric evaluations each.

## 3. Metrics, and where each is valid

| metric | function | valid M |
|---|---|---|
| PR, `:cov` (primary) and `:pear` | `compute_pr_split_block(X; gap, kind, n_pairs)` | all M |
| PR naive, both kinds (bias check) | `compute_participation_ratio(X; kind)` | all M |
| SVCA components for 90% var | `svca_explained_var(R; threshold=0.90)` | M >= 32 |
| SVCA log-log slope | `svca_log_log_fit(R; k_min=1, k_max=32)` | M >= 64 |

from `src/analysis/participation.jl` and `src/analysis/svca.jl`, with
`R = compute_svca_spectrum(X; n_split_rounds, block_len, rng)`.

Also record **`pr / M`** — `participation.jl:36` notes that for a subsample the natural
normalization is `pr / size(X,1)`, not `pr / N`.

Three traps, all of which the prior study hit or the current `src/` was hardened against:

- **SVCA slope is fit-range dependent (SVCA-4).** `k = floor(M/2)` grows with M, so a free `k_max`
  makes the slope drift with M even when PR is flat — the known defect in the archived results.
  Fix `k_min=1, k_max=32` across *all* M for the primary slope (hence the M >= 64 floor), and record
  the full-range slope separately, clearly labelled as not comparable across M.
- **PR bias at large M.** Naive PR is biased low because the sample `sum(lambda^2)` is inflated by
  finite-sample eigenvalue spread; the bias grows with M, so it **bends D(M) downward**
  (`code_fixes.md:117`). `compute_pr_split_block` is the fix and satisfies `E[tr(C1*C2)] = tr(Sigma^2)`
  *even when samples within a block are correlated*, which is what makes large M affordable without
  an enormous T. Primary; naive recorded beside it as the bias check.
- **Reproducible subsets.** The archived `subsample_once` used bare `randperm(N)` on the global RNG,
  so its subsets were not reproducible. Every permutation here comes from an RNG seeded on
  `(unit_seed, repeat_index)`, and `compute_svca_spectrum` is passed that same `rng`.

**Cheap win:** at M=N every permutation yields the same subset, so PR is identical across repeats —
compute it once. Only the SVCA A/B split genuinely varies there.

## 4. Architecture — single pass, no trajectories written

Every M is derived **in memory, in one pass**; nothing is written to disk but the metric rows. The
archived pipeline staged trajectories to NPZ so it could re-subset offline, but that cost ~61 GB for
this grid and is not needed — all 90 (M, repeat) metric evaluations for a unit are computed while its
trajectory is still in RAM, then the trajectory is discarded.

**Nesting makes this efficient.** Because subsets are nested within a permutation, permuting the rows
**once per repeat** makes every M a contiguous prefix — `@view Xp[1:M, :]` — so no per-M copies are
needed at all. This is strictly better than the archived `subsample_once`, which materialized a fresh
`traj_full[idx, :]` for every (M, group) and churned heavily at large M.

Per thread, two row-major buffers are allocated **once and reused across all units** (not per unit,
to avoid GC churn): the recorded trajectory `X` and the permuted working copy `Xp`. Note
`compute_svca_spectrum` is typed to `AbstractMatrix{Float64}`, so these must be Float64 — about
2 x 320 MB per thread at 2000 x 20000, i.e. ~11.5 GB across 18 threads, comfortable on this machine
but worth watching if `T_rec` grows.

**The trade-off, stated honestly:** any later change to the M grid, `n_repeats`, or the metrics means
re-simulating. Simulation is *not* obviously the cheap half here (rough order: ~160 s versus ~300 s
per unit, which the pilot will pin down), so this is a real cost, not a free one. A
`save_trajectories::Bool = false` flag stays in the config so it can be switched on for a subset of
units if re-analysis later turns out to be worth the disk.

```
research-new/q1_dimensionality/v1/
  src/
    q1.jl       # config, gain grid from the Q2 table, run_unit, resumable threaded sweep
    subsets.jl  # permutations + nested subsets + the three metrics per (M, repeat)
    analysis.jl # aggregation: median + mean, bootstrap CI, per (alpha, u, M)
    plots.jl    # D(M) curves per gain; D vs gain at fixed M
    run.jl      # CLI (--pilot | --sweep | --plot | --dry-run | --smoke)
  results/
```

A **unit = one (alpha, realization, gain)**. Per unit: look up the Q2 landmarks -> `draw_W0` from the
Q2 seed -> `set_gain!` -> simulate driven with strided recording -> loop over repeats and M ->
metrics -> append one row per (M, repeat).

### Reuse (do not rewrite)

| need | existing | path |
|---|---|---|
| per-unit seed | `unit_seed(cfg, alpha, r)` | `v2/src/q2.jl:120` — duck-typed on `cfg.master_seed`, works with a Q1 config as-is |
| draw W0 | `draw_W0` body | `v2/src/q2.jl:123` — typed to `Q2ConfigV2`; add a Q1 method with the same body |
| rescale gain | `set_gain!` | `src/weights.jl` — rescales the same W0, no redraw |
| simulate | `run_simulation!(rnn, T, Quenched(); inputs, warmup_T, recorder)` | `src/simulate.jl:53` |
| input | `make_white_noise_input(N, sigma)` | `src/simulate.jl:144` |
| strided recording | `create_strided_trajectory_recorder(proto, T, stride)` | `src/recorders.jl:179` |
| autocorrelation time | `estimate_T_eff(X)` | `src/analysis/participation.jl:97` |
| sweep harness (resume, atomic state, provenance, interruption-safe ordering) | `run_sweep_v2` | `v2/src/q2.jl:451` |
| **D(M) figures** | `plot_one_gratio` | `research-old/subsampling/src/plot.py:58` — pure pandas/matplotlib on a flat CSV, so **not** affected by the Julia API break |
| power-law fitting | `fit_power_law` | `research-old/n_dim/plotting/fitting.py` — axis-agnostic, transfers directly |

**Emit the archived CSV schema** (`alpha, g_ratio, seed, M, {metric}_mean, {metric}_std,
full_{metric}`) with the gain column carrying our `u` coordinate, so `plot.py` works nearly as-is.
It needs two small fixes: a dead duplicate `fname` assignment (`plot.py:97`) and a missing x
log-scale despite a log-spaced M grid.

Q1's config follows the `Base.@kwdef struct` + `validate(cfg)` + `to_dict(cfg)` pattern of
`Q2ConfigV2` and writes `config.json` with git SHA and thread count.

**Do not reuse:** `run_scaling_experiment` (`src/sweeps.jl:86`) scales **N**, not M, and is
single-gain. `threaded_gain_sweep` (`src/sweeps.jl:38`) has the right frozen-W `set_gain!` pattern
but returns only MLEs, has zero callers, and `deepcopy`s the whole NxN W per thread.

## 5. The one real risk, and the pilot that resolves it

Near criticality the autocorrelation time `tau` grows (critical slowing down), so effective sample
count collapses exactly in the regime of interest — driving both simulation length and storage.

Mitigation is a **recording stride**: run `T_total` steps, record every `stride ~ tau/2`. This
decorrelates samples and cuts storage in one move (a full 2000 x 2e6 trajectory is 32 GB; strided to
20000 samples it is 160 MB in Float32).

`stride` cannot be chosen in advance because `tau` is what we do not know. **The pilot measures it.**
Run ~16 units (4 alpha x 2 landmark gains x 2 realizations):

1. simulate a fixed modest T, call `estimate_T_eff` -> `tau_int` per (alpha, gain)
2. set `stride` and `T_total` from the worst-case `tau`, targeting ~20000 recorded samples
3. set `gap` and `n_pairs` for `compute_pr_split_block`, and `block_len` for SVCA, from the same `tau`
4. time one full unit (all M, all repeats) for a real per-unit cost

Only then quote an ETA for the 384-unit sweep. **No wall-clock estimate appears in this plan on
purpose**: cost projections in this study have missed by 6.6 days and then by 1 hour, and the pilot
costs a fraction of either error.

If `tau` makes 20000 recorded samples unaffordable, the fallback is to cap `M_max` rather than
silently accept bias — and to say so in the output README.

## 6. Verification

| # | check | pass condition |
|---|---|---|
| 1 | Seeds really match Q2 | `seed` equals Q2's `units.csv` for all 32 (alpha, r) pairs |
| 2 | Landmarks really match | recomputed `rho(W0)` equals Q2's `rho_W0` to machine precision |
| 3 | Grid brackets both landmarks | per unit, `min(g) < g*_eig` and `max(g) > g*_MLE` |
| 4 | Subcritical not collapsed | at `0.70 x g*_eig`, `collapsed == false` (sigma large enough) |
| 5 | Not saturated | mean `abs(x)` well below 1 at the highest gain (sigma small enough) |
| 6 | PR sanity | at M=N, alpha=2, deep ordered: PR approaches M (white input, near-linear network) |
| 7 | PR bias check | naive PR < split-block PR at large M, gap shrinking as M/T falls |
| 8 | Nesting is real | for each permutation, the M=8 index set is a subset of M=16, etc. |
| 9 | Subsets reproducible | re-running a unit reproduces identical permutations |
| 10 | Slope comparability | primary slope uses identical `k_min`/`k_max` at every M |
| 11 | Validity floors | SVCA columns are `missing` below their M floor, not 0 or a NaN-as-number |
| 12 | No trajectories written | output dir holds CSV/JSON only, no NPZ; its size is independent of `T_rec` |
| 13 | Buffers reused | per-unit allocation does not grow with `n_repeats` or the M grid |
| 14 | Resume | interrupt mid-sweep, relaunch, no duplicated or missing rows |
| 15 | Smoke test | N=200, 2 alpha, 3 gains, 2 realizations runs the whole path in seconds |

Checks 1-2 are free and strong: they prove the Q2 reuse is real rather than assumed. Checks 4-5
validate the single fixed sigma from both sides — the main thing a fixed-sigma demo can get wrong.
Check 10 is what separates this run from the archived one.

## 7. Out of scope for this demo

- sigma as a second axis (fixed here; the obvious next axis)
- the remaining 5 alpha and realizations 9-150 (seeds already reserved, so extending is additive)
- correcting the `g*_MLE` anchor for the `acc_T` bias (`deliberates/q2_acct_refinement_plan.md`;
  the stored `u` coordinate makes re-anchoring cheap)
- **"Plot B"** — subsampled `D(M)` against true `dim(N=M)` with an identity line. This is the actual
  scientific payoff named in `research-old/subsampling/PLAN.md:141` and never implemented; it needs
  the archived `dim(N)` reference data from `research-old/n_dim/`. Worth doing next, not now.
- spatial / in-vivo aims from the proposal
