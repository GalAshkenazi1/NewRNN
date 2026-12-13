---
question: Did moving the initial condition along the gain axis create the double crossing in the MLE?
status: closed
corpus: [levy_n3000]
started: 2026-11
---

## Question

The MLE curve crossed zero twice in early sweeps. The suspicion was that this was an artefact of how x0 was chosen at each gain rather than a property of the dynamics.

## Method

Re-ran the gain scan under different initial-condition rules and compared the crossing structure. `src/verify_s1.jl` holds the checks that run before anything long.

## Produced

`results/studies/s1_start_rule/`

## Findings

Recorded in the study's own README and results; the start rule was settled and later sweeps use the resolved convention.

## Rebuild

```bash
julia --project=. --threads=4 research/studies/closed/s1_start_rule/src/verify_s1.jl
```
