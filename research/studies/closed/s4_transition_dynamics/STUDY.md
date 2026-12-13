---
question: How does lambda approach zero, and how sharply does it cross?
status: closed
corpus: [levy_n3000]
started: 2026-11
---

## Question

The shape of the MLE near its zero crossing determines how precisely g*_MLE can be located at all, and whether the transition is sharp or gradual.

## Method

Fine gain scans around the crossing; six verification checks in `src/common.py`.

## Produced

`results/studies/s4_transition_dynamics/`

## Findings

Feeds the bisection tolerance and the band width used by the landmark stage.

## Rebuild

```bash
python3 research/studies/closed/s4_transition_dynamics/src/common.py
```
