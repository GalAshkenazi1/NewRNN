# s2_start_spread — how does α affect the spread of the MLE across initial conditions?

```
julia --project=. --threads=4  src/verify_s2.jl
julia --project=. --threads=18 src/run_s2.jl --pilot 36
julia --project=. --threads=18 src/run_s2.jl
python3 src/analyze_s2.py
```

## The question

If `g*_MLE` stays as the upper anchor of the gain ladder, we have to report how reliable it is —
and the suspicion is that it is far less reliable at low α.

`g*_MLE` is found by bisecting on the sign of the exponent. That is only meaningful if the exponent
at a given gain is a property of the **network**. If it depends on where the trajectory started,
there is no single value to bisect towards, and the anchor is not defined for that network.

## The measurement

9 α × 8 networks × 5 gains × 9 starting states = 3240 runs, autonomous.

- **gains** `v = g/g*_eig ∈ {0.90, 1.05, 1.30, 1.70, 2.20}`. `0.90` is the control; the rest span
  where `g*_MLE` actually lands (Q2's median is 1.12–1.49 depending on α).
- **starts** 3 directions × 3 amplitudes {0.01, 0.1, 1.0}. Amplitude is on the axis deliberately:
  if a second attractor is a saturated state, its basin may only be reachable from a large start,
  and varying direction alone at a small amplitude would never find it.

## What it reports

Three statements, in increasing order of how directly they answer the question:

1. the spread of the exponent across starts, in absolute units;
2. the same divided by the measurement's own error bar — so "large" means large compared with what
   the measurement can resolve, not merely non-zero;
3. **the fraction of (network, gain) cells where the starts disagree on the sign** — chaotic from
   some, orderly from others. Where that happens `g*_MLE` does not exist for that network, and more
   bisection will not find it. This is the number to quote.

It also separates *direction* from *amplitude*, so "the start matters" can be said precisely.

## The control is what makes a positive result believable

At `v = 0.90` the network is below criticality: every trajectory decays to the same fixed point, so
every starting state **must** give the same exponent — and that exponent is exactly `log(0.90)`.
Both are checked. If the spread is not ~0 there, the spread everywhere else is the measurement
rather than the networks, and nothing else in the output means anything.

`verify_s2.jl` already confirms this on three starts differing by 100× in amplitude: the exponents
come out **bit-identical**.

## Written from scratch, on purpose

Depends on the **package only** (`using HeavyRNN`). Nothing is shared with study 1 either — the two
are deliberately separate programs, because what is under investigation is whether our own
measurement code manufactured an effect, and a shared helper is exactly how such a thing propagates
unnoticed. The networks, the exponent, the block-differencing, the bootstrap and the IO are all
written independently in each study, and each verifier re-derives its own checks.

## Everything is autonomous

`inputs` is never passed: `x ← tanh(W x)`, no drive, no σ. `verify_s2.jl` greps the source
(comments stripped) to confirm it.

## Design notes

- **Networks are Q2's own units**, re-derived from the seed and checked against `units.csv` to
  1e-10, so the reliability numbers attach to the very units whose `g*_MLE` is already reported.
- The direction seed depends only on the direction index, so the **same** direction is reused
  across amplitudes — which makes direction and amplitude separable in the analysis instead of
  confounded.
- Error bar from scratch: the package gives cumulative running averages only, so block means are
  recovered by differencing (exact) and a moving-block bootstrap gives the SE.
- An absolute floor of 1e-4 accompanies the 3× error-bar test, because below criticality the
  bootstrap SE reaches ~1e-13 and a sign call against that is meaningless.

## Cost

~4.5 h on 18 threads at the measured 4.99 s per run.
