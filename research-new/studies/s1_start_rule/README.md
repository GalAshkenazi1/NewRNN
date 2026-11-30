# s1_start_rule — did moving the initial condition along the gain axis create the double crossing?

```
julia --project=. --threads=4  src/verify_s1.jl      # the checks, before anything long
julia --project=. --threads=18 src/run_s1.jl --pilot 36
julia --project=. --threads=18 src/run_s1.jl         # the run; resumable
python3 src/analyze_s1.py                            # readout + figures
```

## The question

The largest Lyapunov exponent should rise with gain and, once positive, stay positive. On
heavy-tailed networks the measured curves bend back and cross zero more than once, which breaks
`find_g_mle` — bisection assumes a single crossing.

**Every autonomous measurement of that effect in this project changed the starting state at every
gain.** Q2's bisection re-draws it at each probe (`randn(cfg.N)`, unseeded, q2.jl:179); the dense
curves increment the seed with the gain index (`seed = seed + gi`, step3:85). And the size fits: at
α = 1 the exponent moves **0.057–0.082** between starting states at one fixed gain, while the
typical dip is **0.083** deep. Both vanish together at α = 2.

## The test

One dense gain grid, measured twice per network, differing in exactly one line:

| arm | initial condition |
|---|---|
| `fixed` | one state vector, reused at **every** gain |
| `fresh` | a **new** state vector at every gain — what `q2.jl` does |

9 α × 6 networks × 24 gains × 2 arms = 2592 runs. Gains log-spaced over `v = g/g*_eig ∈ [0.7, 3.0]`
(6.5% steps — finer than the 32-point grid on which the dips were first seen).

If `fresh` bends and `fixed` does not, the double crossing is the start rule: a measurement
artifact, fixed by seeding the start, not a property of heavy-tailed networks.

## Written from scratch, on purpose

The hypothesis is that the existing sweep code produced the artifact. Testing it with that code
would be circular — a shared helper carrying the same seeding convention would reproduce the bug in
both arms and hide it. This study depends on the **package only** (`using HeavyRNN`); nothing from
`research-new/*/src/` is loaded, including study 2.

That extends to the error bar. The package reports only *cumulative* running averages, so each
block's own mean is recovered by differencing — `(nᵢ·λ̄ᵢ − nᵢ₋₁·λ̄ᵢ₋₁)/(nᵢ − nᵢ₋₁)`, exact, not an
approximation — and a moving-block bootstrap over those ~40 blocks gives the SE. `verify_s1.jl`
checks the blocks average back to the reported exponent (they match to 1e-9).

## Everything is autonomous

`inputs` is never passed. The dynamics are `x ← tanh(W x)`, no drive, no σ anywhere — `verify_s1.jl`
greps the source (comments stripped) to confirm no drive can be introduced by accident.

## Design notes

- **Networks are Q2's own units, re-derived** from `hash((20261102, α, realization))`, and the run
  **aborts** if the redrawn spectral radius disagrees with `units.csv` by more than 1e-10. A silent
  mismatch would make every comparison refer to different networks.
- `Random.seed!` is called **inside** each worker task — Julia's global RNG is task-local, and the
  α-stable sampler takes no RNG argument, so seeding on the main thread would leave workers
  unseeded.
- **Every start is seeded and written to the output.** The old code's starts came from wherever the
  global RNG happened to be and were never recorded, which is why its spreads could not be
  attributed to anything.
- `acc_T` and `warmup_T` are in the resume key, so a smoke run can never be mistaken for finished
  work. Rows flush every 4 gains rather than at the end of a curve.
- **A step must clear an absolute floor (1e-4) as well as 3× its error bars.** Below criticality
  the trajectory collapses to a fixed point, every block returns the identical value and the
  bootstrap SE reaches ~1e-13; against that, a drop of 1e-11 would read as "many times the error".
  1e-4 is far below the dips (0.05–0.2) and the error bars near criticality (~5e-4), so it
  suppresses nothing real.

## Cost

4.99 s per point on 18 threads → **3.6 h**. The pilot saturates every thread before quoting that:
an earlier pilot that timed one run with the others idle was **4.5× optimistic**, because on this
box memory bandwidth binds rather than arithmetic.
