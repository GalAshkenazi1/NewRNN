# `metrics/` — things computed from recorded trajectories

```
metrics/
  src/registry.jl        what can be computed, and what cannot
  src/run_metrics.jl     the runner: resumable, threaded, long-format output
  <metric_set>/
    manifest.json        selection, metric params, git_sha
    values.csv           the numbers. Gitignored (regenerable from data/).
```

```
julia --project=. research/pipeline/metrics/run_metrics.jl --list

julia --project=. -t 18 research/pipeline/metrics/run_metrics.jl \
    --dataset q1auto_20261125T120803 \
    --metrics pr_cov,pr_pear,pr_split_block_cov,svca \
    --m-grid 8,16,32,64,128,256,512,1024,2000 --repeats 10 \
    --out metrics/q1auto_a2_v1
```

## The tier distinction, which is the point

Every metric declares what it needs:

- **`:trajectory`** — a function of `X` alone. Computable from a file, years later, by
  someone who never ran the simulation. PR, split-block PR, `T_eff`, SVCA, permutation
  entropy, PE spread, RQA.
- **`:network`** — needs `W` and the tangent dynamics. The Lyapunov family lives here:
  `extract_lyapunov_spectrum` co-evolves a basis through `J = diag(phi'(x_t)) W`, so it
  needs the Jacobian at every step, not the states the Jacobian acted on. **Saving `X`
  does not make it recomputable.** Only re-simulating does.

Writing that down is why the field exists. Without it, "can I get lambda off these
recordings?" has to be re-derived by whoever asks, and a directory full of trajectories
makes the wrong answer look plausible. No `:network` metric is registered yet — doing so
means lifting the studies' `draw_W0` into the package so `W` can be rebuilt bit-identically
from `(alpha, N, seed)`, and checking the rebuilt `rho(W0)` against the one in the index.
Until then the runner refuses them with that explanation.

## Adding a metric

One entry. The runner, the output schema and the resume logic do not change.

```julia
register!(Metric(:my_metric, :trajectory, (threshold = 0.9,),
    (X, p, ctx) -> (value = something(X, p.threshold), collapsed = false),
    "One paragraph on what it measures and when not to trust it."))
```

`ctx` carries `(rec_id, M, repeat)`. One metric needs it and needs it badly: SVCA draws a
**random** neuron split, so without a seed tied to the cell being computed the same metric
on the same file returns a different number every run — a stored table you could only
re-trust, never check. `metric_rng(ctx, :svca)` fixes that.

## Output: long format, on purpose

One row per `(rec_id, M, repeat, metric, quantity, value)`:

```
rec_id, dataset, alpha, realization, gain_index, g, label, drive, M, repeat, metric, quantity, value
```

A new metric adds **rows, never columns**, so it cannot invalidate an existing file or
force a schema migration. Per-scale quantities (MPE at scales 1..10) land as
`mpe_1 … mpe_10` and need no special case. `value` is always `Float64`: booleans become
0/1, `missing` becomes `NaN`.

The selector columns (`alpha`, `gain_index`, `g`, …) are **denormalized from the index**.
That is a deliberate trade: it duplicates data that `results/data/<corpus>/index.csv` already holds, and in
exchange a study can plot straight off `values.csv` with no join. `rec_id` is the key if
you need the full index row.

## Resume, and why it matters more than usual

A re-run skips every `(rec_id, metric, M, repeat)` already in `values.csv`. So pointing the
runner at an existing output directory with one extra `--metrics` name computes **only the
new metric** — which is the whole reorganization in one behaviour. Adding a measurement
used to mean re-running the sweep.

## Params are part of a metric's identity

`pr_split_block` with `gap = 20` and with `gap = 100` are different measurements. Override
with `--params pr_split_block_cov:gap=20,n_pairs=2`, and whatever you pass is recorded in
`manifest.json`. A table that mixed two settings without saying so would be wrong in a way
nobody could see from the file.

## This replaces `subsets.jl`

`q1_dimensionality/*/src/subsets.jl` does the same three things — permute rows once per
repeat, take nested prefixes, apply the metrics — hardcoded into one study, for one metric
set, over trajectories that were discarded afterwards. The nesting is preserved here: one
permutation per `(rec_id, repeat)`, then `@view Xp[1:M, :]`, so the `M = 16` sample is the
`M = 8` sample plus eight more neurons and `D(M)` is a curve for one population rather than
a comparison of unrelated draws. The permutation is keyed on the recording, so two metrics
at `M = 64` see the **same** 64 neurons.

## Equivalence with the old inline pipeline — checked, not assumed

Recomputing from a file reproduces what the sweep computed in memory. Against the Q1
autonomous smoke run, at `M = N`, with matched params:

| metric | max relative difference |
|---|---|
| `pr_cov` | 3.1e-15 |
| `pr_pear` | 6.9e-16 |
| `pr_split_block_cov` | 1.1e-15 |

`svca` agrees to ~3.6% and cannot do better: the inline run drew its neuron split from the
unseeded global RNG, so its exact split is unrecoverable. New SVCA numbers from this layer
are reproducible across runs; old ones are not reproducible at all, which is worth knowing
before comparing the two.
