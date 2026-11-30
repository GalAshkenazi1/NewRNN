# Q1 v2 — D(M) for an autonomous network

```
./launch_q1_auto.sh pilot      # pre-flight + which rungs still have activity  (~25 min)
./launch_q1_auto.sh sweep      # the 144-unit sweep                           (~1.9 h, 18 threads)
./launch_q1_auto.sh all        # both
./launch_q1_auto.sh sweep --resume results/q1auto_<ts>
```

Everything else:

```
julia --project=. -t 2  src/verify.jl                      # the 7 checks, on their own
julia --project=. -t 18 src/run.jl --dry-run               # resolved config + an example ladder
julia --project=. -t 18 src/run.jl --smoke                 # N=200 end to end, seconds
julia --project=. -e 'include("src/plots.jl"); generate_q1_figures("results/q1auto_<ts>")'
```

## The question

v1 drives every network with Gaussian white noise at `sigma = 0.01` and measures the
dimensionality of the **driven response**. That was deliberate, and its own plan says why
(`deliberates/q1_initial_run_plan.md:97`):

> Driven, not autonomous. Below `g*_eig` an autonomous network decays to the fixed point and all
> three metrics are undefined. The landmarks stay *autonomous* properties of W; we measure the
> dimensionality of the *driven response* at those landmarks. The writeup must not conflate the two.

This study closes that gap. `g*_eig`, `g*_MLE`, the marginal plateau and `lambda = ln(g/g*_eig)`
are all properties of the **autonomous** network, so v1 plotted a driven measurement against an
autonomous gain axis. Remove the input and both are the same system — "D at chaos onset" becomes a
statement about the network's own dynamics rather than about how it filters noise.

## What changed from v1, exactly

Three things, and nothing else.

1. **`inputs = nothing` throughout**, warmup included. The engine needed no change:
   `src/simulate.jl:85` already has a dedicated zero-allocation driveless loop.
2. **The state starts at `x0_scale .* randn(N)`**, not at zeros. `x = 0` is an *exact* fixed point
   of `x <- tanh(Wx)`, so v1's `reset_state!(rnn)` would leave an autonomous run identically zero at
   every gain — a silently empty sweep, not an error. `validate` refuses `autonomous && x0_scale == 0`
   and `verify.jl` check A asserts the fixed point directly. `x0` is keyed on the **network** seed
   alone, so every rung of one network starts from the same state and `D(g)` is a curve for one
   system (the same correction Q2 v3 made to v2's per-gain starts).
3. **Two new per-unit diagnostics**, `drift_var_ratio` and `min_var` — see Stationarity below.

Identical to v1: `N = 2000`, the Q2 v2 seeds and landmarks, rungs 1–14, the M grid, `n_repeats`,
`warmup_T`, `n_record`, `stride`, and all three metrics. So autonomous-vs-driven is a **paired**
comparison on identical `W` at identical `g`, and `verify.jl` check B asserts that pairing against
v1's `units.csv` rather than assuming it (112 rungs, worst relative difference 0.0).

v1 is not edited. This is a standalone study beside it, following the precedent stated in
`q2_critical_gain/v3/src/q2.jl:26` — the duplication of `subsets.jl` and `analysis.jl` buys immunity
to later edits and keeps v1's published 80,640-row dataset unfalsifiable from here.

## Why most of the gain ladder returns no number

With no drive there is nothing to excite a stable network, so below chaos onset the trajectory
relaxes to the origin and there is no activity to measure. At `0.95 x g*_eig` the decay over
`warmup_T = 2000` steps is about `0.95^2000 ~ 1e-45`: the variance underflows, and
`compute_pr_split_block` returns `(pr = NaN, collapsed = true)` from its `var_tol = 1e-8` guard
(`src/analysis/participation.jl:166`).

**Those rungs are kept on purpose.** They are not missing data — they mark where an autonomous
measurement ceases to exist, which is a result the driven run cannot produce. `analysis.jl` already
excludes non-finite values and records how many realizations survived in `<metric>_n`, and
`plots.jl` now shades the rungs where that count is zero and labels them "no autonomous activity",
so the figure distinguishes *no data* from *not drawn*.

## Stationarity — the one assumption that is now measured

Both D metrics are **repeat-free**, so neither needs a stimulus: `compute_svca_spectrum`
(`src/analysis/svca.jl:67`) splits *neurons* into halves and *time* into interleaved train/test
blocks — "reliable" means two neuron populations agree on a latent dimension on held-out time, not
that two presentations of a stimulus agree — and `compute_pr_split_block` splits *time* into two
separated blocks. Removing the input breaks nothing structural in either.

What it does threaten is **stationarity**, which both assume (`participation.jl:157`). Near the
marginal plateau an autonomous network relaxes *slowly* — slowly enough that a recording window can
still look busy while the trajectory is really a decaying transient, and the metric then returns a
finite number that is a measure of the decay. So every unit now records

```
drift_var_ratio = (late-half mean variance) / (early-half mean variance)
```

`~1` means the trajectory is on an attractor; `<< 1` means it is still relaxing, and any D measured
there describes a transient, not a steady state. The pilot reports it per rung with an explicit
`ok / TRANSIENT / DEAD` verdict, and any rung outside `[0.5, 2]` must be quoted as transient or not
quoted.

## The gain ladder

Anchored on **Q2 v2**, on purpose, even though **v3 corrected `g*_MLE`** and v3 is the autonomous
measurement. Re-anchoring would move every rung off v1's gains and destroy the pairing this study
exists to make. Instead each unit records `g_star_mle_v3` and `u_v3` alongside, so re-anchoring
later is a read-time recompute of `u` with no re-simulation. Excluded v3 units record `NaN`, never
a substituted number — v3 excludes a unit precisely when its onset is not a single gain.

At alpha=2 the correction is small but it matters here: for r=1, v2 gives
`g*_MLE/g*_eig = 1.123` against v3's `1.166`, so **the rung labelled `g*_MLE` is probably still
inside the plateau** and the first genuinely chaotic rung is around `mle x 1.05`.

Rungs **15–18** (`mle x {1.10, 1.25, 1.50, 2.00}`) are appended after v1's 14. The chaotic region is
the only place an autonomous network sustains activity at all, and v1 samples it with four rungs
because it did not need more. Appending rather than inserting keeps rungs 1–14 at their v1 indices
*and* their v1 gains, which check B verifies. Because the ladder is therefore not sorted by gain,
`plots.jl` orders the x axis by median `g` while keeping `gain_index` as the pooling key — the data
keeps v1's indexing, only the display is sorted.

## Verification

`src/verify.jl`, all seven, run by the launcher as a pre-flight:

| # | check | result |
|---|---|---|
| 1 | `unit_seed` reproduces Q2's seeds | 8/8 — **pass** |
| 2 | drawn `rho(W0)` equals Q2's | rel 0.0 — **pass** |
| 3 | ladders bracket both landmarks, rung labels shared | **pass** |
| 8 | subsets nested within each permutation | **pass** |
| 9 | permutations reproducible and distinct | **pass** |
| **A** | **the drive is really off** — a zero start stays *exactly* zero at every gain, and `validate` rejects `x0_scale = 0` | **pass** |
| **B** | **rungs 1–14 match v1's gains** | 112 compared, worst relative 0.0 — **pass** |
| **C** | `x0` reproducible, distinct per network, correctly scaled | **pass** |

A and B are the ones that matter. A is the only check that proves no input is leaking in — if any
drive still reached the network the state would move off zero. B proves the autonomous-vs-driven
comparison is paired rather than two curves that merely share an axis.

Check C's scale tolerance is 5%, not tighter, because the sample standard deviation of `N` normals
has its own spread of `1/sqrt(2N) = 1.6%` at `N = 2000`; a 2% bar fails on ordinary sampling.

## Cost

Measured from v1's own alpha=2 units: 30 s simulation + 828 s metrics per unit, so the metrics
dominate and removing the input does not change the cost. 18 rungs x 8 realizations = **144 units,
about 1.9 h on 18 threads**, plus ~25 min for the pilot.

## Output

```
results/q1auto_<ts>/
  config.json, state.json          provenance; state.json makes the run resumable
  units.csv                        one row per (alpha, realization, rung): g, the v2 and v3
                                   landmarks, mean_abs, max_abs, sat_frac, min_var,
                                   drift_var_ratio, T_eff, timings
  metrics.csv                      one row per (unit, M, repeat) -- 90 per unit
  summary.csv, per_realization.csv two-stage aggregation (repeats first, then realizations)
  figures/dgM_a/dgM_a2p0/          THE HEADLINE: D vs gain, one curve per M, at alpha=2
  figures/dm_GAIN/, dg_M/, var_inq/
```

## Limits

1. **alpha = 2 only.** Other alphas are additive (the Q2 seeds are already reserved) but heavy tails
   bring their own problem here: Q2 v3 found genuine start-state multistability near onset at low
   alpha, so a single `x0` per network would not be enough.
2. **One initial condition per network.** D could depend on which attractor is reached. Not tested.
3. **Transient dimensionality below onset is not measured.** Relaxation dimensionality is a
   different question from attractor dimensionality, and mixing them is exactly the conflation v1's
   plan warned against.
4. **The `g*_MLE` rung is mislabelled relative to what we now know** — see The gain ladder. Use
   `u_v3` when quoting where a rung sits relative to true onset.
