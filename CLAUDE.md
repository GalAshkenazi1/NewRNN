# HeavyRNN — Project Context & Agent Instructions

*Last full revision: 2026-12-13, after the corpus-first results reorganization (commit `b79d391`).*

## What this project is

An MSc thesis (Gal Ashkenazi, Shriki Lab, BGU) on **how the dimensionality of RNN activity
behaves near the transition to chaos, and what survives when you only record part of the
network.** Three threads:

1. **Where the transition is.** Every network has two landmarks: `g*_eig = 1/ρ(W₀)`, where
   the linearization loses stability, and `g*_MLE`, where the maximal Lyapunov exponent
   crosses zero. They are not the same gain, and the gap between them is termed "The Transition Gap". All gains in the gap are reported as `u = (g − g*_eig)/(g*_MLE − g*_eig)`.
2. **What dimensionality does across that transition**, measured several ways (participation
   ratio, scale-dependent PR, correlation dimension, SVCA spectrum, entropies) and at several
   subset sizes M.
3. **Whether the weight law matters** — symmetric α-stable (heavy-tailed), signed
   log-normal, and five spatially structured families on a periodic sheet.

The long-run aim is in-vivo relevance: a real recording is **driven**, **subsampled**, and
**short**, so a measurement that only works at full sampling on an autonomous network is of
no use. Much of the repository is about which measurements survive those three constraints.

## Agent working rules (non-negotiable)

- **Never `git commit` or `git push` unless the user asks.** Report what changed and why,
  and let them decide.
- **Never delete measurements.** `results/` is the record. Trajectories (`*.npz`) are
  rebuildable from the seed in `index.csv` and may be deleted when space demands; `units.csv`
  costs hours of Lyapunov bisection and must never be.
- **Respect the three trees.** `packages/` is the simulation package — changing it changes
  what every recorded number means. `research/` drives it. `results/` is written only by the
  pipeline. An agent asked to "fix the metrics" works in `research/`, not `packages/src/`.
- **Guard the "why".** Before a major change, ask for purpose, what was already tried, and
  consequences. Several findings in this repo were retracted after re-measurement; the cost
  of a wrong measurement here is months, not minutes.
- **Verify, don't assert.** Where a claim can be checked, check it and show the number. The
  conventions below exist because each was once assumed and turned out to be false.
- **Long runs go in the background** with the PID captured at launch (`$!`), never polled by
  `pgrep` — it returns wrappers and reports a finish that has not happened.
- **Record what was learned, not just what ran.** When a study finishes, a new corpus is
  recorded, or a run changes what we believe, add a short entry to
  [notes/JOURNAL.md](notes/JOURNAL.md) — what was asked, what came back, and the caveat that
  qualifies it. Do it as part of the work, not later: the reasoning is cheapest to write
  down while the numbers are still in front of you, and a run nobody can interpret in six
  months cost its compute for nothing.

  Three records, three jobs — don't write the same thing in all of them:

  | file | holds | written by |
  |---|---|---|
  | `results/log.json` | what ran: stage, corpus, timestamp, outputs, git sha | the pipeline, mechanically |
  | `research/studies/<name>/STUDY.md` | one question: method, what it produced, findings | whoever runs that study |
  | `notes/JOURNAL.md` | the arc across studies, and what changed our mind | updated as work lands |

## Repository layout

```
├── packages/HeavyRNN/        # THE SIMULATION PACKAGE — own Project.toml, 570 tests
│   ├── src/
│   │   ├── HeavyRNN.jl       # module: exports + includes
│   │   ├── types.jl          # RNN struct; the sampler contract f!(W, N, g)
│   │   ├── dynamics.jl       # make_discrete_post_activation (used by every corpus so far),
│   │   │                     #   make_leaky_{pre,post}_activation (continuous time, unused),
│   │   │                     #   make_discrete_linear
│   │   ├── weights.jl        # Gaussian and symmetric α-stable samplers
│   │   ├── weight_families.jl# signed log-normal, spatial kernels, sparse Dale, multiplicative
│   │   ├── simulate.jl       # run_simulation!; the warmup/record split
│   │   ├── record.jl         # recording_id/dir, write/read_recording, index.csv schema
│   │   ├── recorders.jl, sweeps.jl, gpu.jl
│   │   └── analysis/         # lyapunov, participation, sdPR, entropy, svca, state_class,
│   │                         #   diagnostics
│   └── test/runtests.jl
│
├── research/                 # CODE THAT DRIVES THE PACKAGE
│   ├── common/               # paths.jl / paths.py — the one root resolver; series_axis.py
│   ├── pipeline/             # landmarks → recordings → metrics → plots. README each.
│   │   ├── landmarks/        # Q2: bisect the MLE for g*_MLE  → results/<c>/landmarks/
│   │   ├── recordings/       # Q1: 18-rung gain ladder        → results/<c>/data/
│   │   ├── metrics/          # registry + runner + PCA        → results/<c>/{metrics,pcs}/
│   │   └── plots/            # corpus-agnostic figures        → results/<c>/plots/
│   ├── studies/              # one directory per QUESTION, each with a STUDY.md
│   │   ├── spatial_n625/     # active
│   │   ├── weight_families/  # superseded
│   │   └── closed/           # s1..s7, gain_transition, topological_complexity
│   └── tools/                # build_log.py (the ledger), combine_q2.jl
│
├── results/                  # EVERYTHING MEASURED. Never hand-edited.
│   ├── <corpus>/             # levy_n2000, levy_n3000, families_n3025, spatial_n625
│   │   ├── data/             # index.csv + config.json tracked; trajectory.npz ignored
│   │   ├── landmarks/        # units.csv — the g*_eig / g*_MLE tables
│   │   ├── metrics/<set>/    # values.csv (long format) + manifest.json
│   │   ├── pcs/              # pcs_index.csv + scores/*.npz (ignored)
│   │   └── plots/            # EVERY figure for this corpus. No exceptions.
│   ├── studies/<name>/       # output belonging to a question, not a corpus
│   └── log.json              # the run ledger, written by the pipeline
│
├── notes/                    # papers (literature/), JOURNAL.md, reviews
└── agents/                   # LEGACY, superseded by this file. Safe to delete.
```

**Ignore rules**: one file, [.gitignore](.gitignore). It excludes `*.npz` **by extension**
and never a directory that holds measurements — all `units.csv` files must be tracked.

**Never count `..` to the repo root.** Import the resolver; it walks up to `Project.toml`.
Counting levels has broken on both reorganizations this repo has had.

```python
from paths import RESULTS, data, landmarks, metrics, pcs, plots   # research/common/paths.py
```
```julia
include(".../research/common/paths.jl")   # corpus_data, landmarks_dir, metrics_dir, ...
```

## Core pipeline — how the pieces fit

`landmarks → recordings → metrics → plots`, each consuming the previous one's output
directory. A new corpus is "run these four". The order is a **dependency, not a
convention**: the gain ladder is built from each network's own landmarks, so a recording
whose landmarks came from a different N is silently wrong rather than approximately right.

1. **Landmarks** (`research/pipeline/landmarks/`) — draws W₀ from `(family, param, seed)`
   via `build_family_rnn`, computes `g*_eig = 1/ρ(W₀)` exactly, then bisects the MLE for
   `g*_MLE`. Writes `units.csv`: one row per (param, realization) with both landmarks, the
   seed, `ρ(W₀)`, the ratio, and the diagnostics that say whether the bisection was
   trustworthy (`not_mono`, `n_sign_changes`, `excluded`).
   *A unit is unusable if `g_mle ≤ g_eig`; ask for more realizations than you need, because
   exclusion rates vary by family and are not predictable.*

2. **Recordings** (`research/pipeline/recordings/`) — simulates each network along an
   18-rung ladder and stores the trajectory. Writes `index.csv`, the catalogue and the
   authority: `rec_id`, path, seed, `rho_W0`, `g`, `u`, both landmarks, sha256, dtype.
   Three flags fail **quietly**: `--family-side` (defaults to 55), `--q2-v3-run-dir` (no N
   check — omit it and N = 2000 landmarks are silently attached), `--m-values` (the default
   list ends at 2000 and `validate` rejects `M > N`).

3. **Metrics** (`research/pipeline/metrics/`) — `registry.jl` defines them, `run_metrics.jl`
   runs them over a corpus into long-format `values.csv`, one row per
   `(rec_id, M, repeat, metric, quantity)`. Registered:
   `state_class, pr_cov, pr_pear, pr_split_block_{cov,pear}, t_eff, svca, mpe, pe_sd, rqa,
   entropy_all, sdpr, corr_dim`.
   `pca_project.jl` writes `results/<corpus>/pcs/`.
   *`--m-grid` is filtered by `filter(<=(N), mgrid)` — an out-of-range M is **silently
   dropped**, so `--m-grid 3000` on an N = 625 corpus writes a set with no metric rows and
   exit code 0.*

4. **Plots** (`research/pipeline/plots/` for corpus-agnostic, `research/studies/<name>/src/`
   for question-specific) — read `values.csv` and `index.csv`, write to
   `results/<corpus>/plots/` and nowhere else.

## Critical conventions & pitfalls

1. **`u`, not `g`.** `g*_eig` ranges from 0.43 to 0.98 across families, so a shared raw-gain
   axis compares networks at unrelated points in their own transitions. `u = 0` is linear
   instability, `u = 1` is chaos onset.
2. **Never pool autonomous and driven.** Below `g*_eig` an autonomous network has no
   activity and a driven one does; averaging them mixes a measurement with a
   non-measurement.
3. **Below `g*_eig` the autonomous state underflows to zero.** After 17 000 steps it is at
   1e−45 (eig×0.95) or 1e−310 (eig×0.7). Those metrics are NaN *by design*. The runner's
   `--rescale` flag trims the dead tail and normalizes what is left, which recovers
   eig×0.85 and 0.95; eig×0.7 is genuinely gone.
4. **NaN is kept and flagged, never dropped silently.** A figure that drops it cannot tell
   "collapsed" from "never computed". Where a line crosses a gap, say so — matplotlib will
   happily interpolate a straight line through missing data and it looks like a measurement.
5. **PR ≈ 2 is a limit cycle, not a 2-D attractor.** PR is a second-moment measure and
   over-reads any curved low-dimensional manifold: a circle has covariance rank 2. The
   correlation dimension reads the same recordings as 0–0.8. **Disagreement between PR and
   `d_corr` is the diagnostic**, not a bug.
6. **A clean fit is not evidence the number is right.** At T = 15 000 the correlation
   dimension tracks truth to about d = 10 and then saturates near 50 — while r² stays above
   0.99 the whole way. Treat D ≲ 10 as measured, 10–50 as a lower bound, above that as
   unresolved. PCA does not fix this; it makes the estimate track the number of components
   you kept.
7. **Read the variance fraction before the shape.** A round blob holding 1% of the variance
   is a shadow of a high-dimensional cloud, not a sphere.
8. **`gain_index` is not ladder order.** Rungs 15–18 were appended when the ladder was
   extended, so index 15 sits between 11 and 12. Order by `u` or by the `LADDER` list.
9. **Zero fixed point.** For odd activations **0** is a fixed point; always perturb the
   initial state before warmup.
10. **Seeding is the reproducibility contract.** `Random.seed!` lives *inside*
    `build_family_rnn` because Julia's default RNG is task-local and a `@threads` task runs
    several iterations. Networks rebuild bit-for-bit: the rebuilt `ρ(W₀)` matches the
    recorded value to **0.0e+00**, and every migration is verified against that.
11. **Scale is irrelevant and that is load-bearing.** Families have no common absolute
    scale, so only the *ratio* `g*_MLE/g*_eig` is comparable. An absolute gain axis is legal
    only within a set of samplers verified to be unit-rms.
12. **Zero-allocation hot loops**: in-place mutation (`randn!`), pre-allocated buffers,
    `@inbounds @simd`. Long sweeps append to CSV and flush, so a crash loses one row.
13. **Lévy draws produce extreme outliers** — check `isnan`/`isinf` when adding dynamics.
14. **Figures live in `plots/` and nowhere else.** Checkable:
    `find results -name '*.png' -not -path '*/plots/*'` must return nothing. A figure from a
    timestamped run carries the run id as a filename prefix.

## Key metrics

| metric | the number | read it with |
|---|---|---|
| `pr_cov`, `pr_pear` | participation ratio of the covariance / correlation matrix | M, and the limit-cycle caveat above |
| `sdpr` | `d_pr_limit` — D_PR(r→0), read off the lowest radii (no slope: D_PR is already a dimension at each r) | `d_pr_limit_drift` — near zero means the limit exists |
| `corr_dim` | `d_corr_slope` — the log-log slope of C(r) at the smallest usable radii | `d_corr_slope_r2` and the window `_r_lo`/`_r_hi` |
| `svca` | `slope` (spectrum power law), `n_reliable` | — |
| `entropy_all` | `rqa_entr`, `mpe_mf_*`, `n_active` | — |
| `state_class` | `class_code`: 0 dead, 1 frozen, 2 live | — |

Both scale-dependent scalars are **pure functions of the stored curves**, so
`backfill_corr_slope.jl` derives them for an existing metric set in seconds rather than
re-running the metric. Verified identical to a real run, bit for bit, on 108 cells.

**Landmark ratios measured so far** (median `g*_MLE/g*_eig`): Lévy 1.96 (α=1) → 1.17 (α=2);
Gaussian 1.147 at N=3025 and 1.246 at N=625 (**the ratio is N-dependent**); signed
log-normal 1.161; Gaussian+spatial 1.458; DoG 1.32–1.50; sparse Dale 1.59–1.76;
multiplicative 3.26 at λ=1 falling to 1.21 at λ=8.

## Repo state snapshot (2026-12-13 — verify before relying on this)

- **`main` is at `b79d391` and pushed.** The branch `data-oriented-reorg` is merged into it
  and no longer needed.
- **The repo is 1.1 GB.** It was 583 GB until 2026-12-13; `research-old`, all trajectory
  `.npz` and the Lyapunov probe dumps were deleted after an audit confirmed every kept
  measurement was complete. **A new metric on an old corpus now requires a re-record** —
  minutes at N = 625, hours at N = 3025.
- **Four corpora**: `levy_n2000` (no recordings catalogue, predates it), `levy_n3000` (1080
  recordings), `families_n3025` (648), `spatial_n625` (1080).
- **Everything so far uses the discrete map** `x_{t+1} = tanh(W·x_t + u)`. The thesis is
  being re-designed around **continuous-time dynamics**; `make_leaky_pre_activation`
  (the Sompolinsky–Crisanti–Sommers form) already exists in `dynamics.jl` and is unused.
  When that lands, every discrete-map corpus becomes `superseded` in its `STUDY.md`.
- **Open thread, spatial_n625**: inside the transition window, driven networks are bimodal.
  Which branch a realization takes is set by the first eigenvalue to cross — a complex pair
  gives a Hopf bifurcation and a limit cycle (PR ≈ 2, 17/17); a positive real eigenvalue
  gives a pitchfork and a static fixed point, around which the driven response can be
  high-dimensional (median PR 35); a **negative** real eigenvalue gives period-doubling,
  which is a discrete-map artefact with no continuous-time analogue and the source of every
  exception. This is a direct argument for the dynamics change.
- **Known-stale**: `agents/` (superseded by this file), `conTime.md` (a scratch note),
  `research/pipeline/metrics/README_old.md` and `research/studies/README_old.md`.
- **The `--note` flag is not implemented yet.** `results/log.json` has 65 backfilled entries
  with `description: null`; the plan is for every pipeline stage to require a note so new
  runs record what they were *for*.
