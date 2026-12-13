---
question: Is D(M) just one number per network?
status: closed
corpus: [levy_n3000]
started: 2026-11
---

## Question

D measured on a random subset of M units varies with M. If that whole curve is fixed by a single parameter, then reporting D(M) at several M adds nothing over reporting one number.

## Method

Fitted the D(M) curves from Q1 v1 across all alphas against a one-parameter hyperbola.

## Produced

`results/studies/s6_dm_hyperbola/`

## Findings

Under random subsampling the correlation-PR D(M) curve is a one-number hyperbola — the curve carries no information beyond its single parameter.

## Rebuild

```bash
python3 research/studies/closed/s6_dm_hyperbola/src/hyperbola.py
```
