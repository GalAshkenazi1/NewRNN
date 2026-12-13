---
question: How does the tail index alpha affect the spread of the MLE across initial conditions?
status: closed
corpus: [levy_n3000]
started: 2026-11
---

## Question

If the MLE depends on where the trajectory starts, the landmark is not a property of the network. This measures how wide that spread is and whether it grows with heavier tails.

## Method

Many initial conditions per network across the alpha range; spread of the resulting MLE summarised per alpha.

## Produced

`results/studies/s2_start_spread/`

## Findings

See the study README; the spread informed the warmup and accumulation lengths later fixed in the landmark stage.

## Rebuild

```bash
julia --project=. --threads=4 research/studies/closed/s2_start_spread/src/verify_s2.jl
```
