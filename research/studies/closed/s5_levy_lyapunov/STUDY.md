---
question: Does Clark (2026)'s Lyapunov-spectrum theory extend from Gaussian to symmetric alpha-stable weights?
status: closed
corpus: [levy_n3000]
started: 2026-11
---

## Question

Clark's theory predicts the Lyapunov spectrum of random networks with Gaussian weights. This is a walkthrough of the derivation, a reproduction of the Gaussian-only steps, and an attempt to extend it to the SaS family this project uses.

## Method

Analytic walkthrough against `notes/literature/clark 2026.pdf` (arXiv:2610.12426), with equation numbers kept, plus numerical checks of the Gaussian case.

## Produced

`results/studies/s5_levy_lyapunov/`

## Findings

The Gaussian steps reproduce. The SaS extension is written up in the study README; this is the theory thread the thesis builds on.

## Rebuild

```bash
python3 research/studies/closed/s5_levy_lyapunov/src/compare.py
```
