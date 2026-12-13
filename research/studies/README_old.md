# `studies/` — one question each

```
studies/
  common/        paths.jl, paths.py   — repo-relative paths, so nothing counts `..` again
  q1_dimensionality/{v1, v2_autonomous}
  q2_critical_gain/{v1, v2, v3}
  s1_start_rule … s7_recover_N_PR
  gain_transition/
```

A study asks one question, reads its inputs from elsewhere, and writes **only** into its
own `results/` and `figures/`. Each has a `README.md` stating the question, what it reads,
what it writes, and what it does not establish.

## The shape

```
<study>/
  README.md     the question, the answer, and the limits
  src/          its code
  results/      its outputs          (gitignored — regenerable)
  logs/         its run logs
```

## Resolving paths

Never count `..` to the repo root. The 2026-11-30 reorganization moved the studies out
from under a `research-new/` parent and silently broke every hardcoded depth:
`os.path.join(STUDY, "..", "..", "..")` started resolving one level *above* the repo, which
is the kind of break that produces an empty result rather than an error.

```python
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "..", "..", "common"))
from paths import study, REPO, DATA, METRICS
Q2 = study("q2_critical_gain", "v2", "results", "q2v2_mle_20261102T120953", "units.csv")
```

```julia
include(joinpath(@__DIR__, "..", "..", "common", "paths.jl"))
const Q2 = study("q2_critical_gain", "v2", "results", "q2v2_mle_20261102T120953")
```

`REPO` is found by walking up to the directory holding `Project.toml`, not by counting
levels, so it cannot break that way again. The one shallow `../../common` is uniform —
every study sits at `studies/<name>/src/` — so it does not drift.

## Where a study gets its data

Three sources, in order of preference:

1. **`metrics/<set>/values.csv`** — a metric already computed over recordings. Join on
   `rec_id`, or use the denormalized selector columns directly.
2. **`results/<corpus>/data/index.csv` + `read_recording`** — when the study needs a metric nobody has
   computed yet. Prefer adding it to `research/pipeline/metrics/registry.jl` and running the runner over
   writing a one-off loop. Recordings are addressed by parameter, so a driven/autonomous
   pair differs only in the first path component.
3. **Another study's `results/`** — for the re-analyses (s3, s4, s6 and
   `gain_transition` all read finished Q1/Q2 runs and simulate nothing).

## The hardcoded-run problem, still open

Most studies pin their input run by timestamp in source: s4 is fixed to
`q2v3_20261118T162235` and cannot see `results_combined` without an edit. Only s3
(`--run`) and s6 (positional argument, with any non-default run getting its own output
folder — `s6_dm_hyperbola/src/hyperbola.py:345`) take it as an argument. **s6's pattern is
the one to copy.** The reorganization repaired only what the move broke; making every study
take its run as an argument is a separate pass.

This matters right now: `tools/combine_q2.jl --all` rebuilds `results_combined` with all 23
alphas, and a study pinned to the 9-alpha run will not notice.

## Two things that live in the wrong place

- `q1_dimensionality/v1/results/conj/a1-a2/replots_xticks/src/` is 400 lines of plotting
  code inside a gitignored results directory.
- The matplotlib style block is byte-identical in three `plots.py` files and has diverged
  in four more; s5 and s7 use a different palette, so the figures are already inconsistent.
  One `studies/common/style.py` would fix it.
