---
question: Is the gap between the chaos onset and the linear instability a property of heavy tails, or of random matrices in general?
status: superseded
corpus: [families_n3025]
started: 2026-12-03
---

## Question

Every network in the project had been a symmetric alpha-stable draw, so the landmark ratio had only ever been asked of one weight law. This adds three families at N = 3025 — signed log-normal, and an exponential distance kernel added to either a Gaussian or a log-normal matrix.

## Method

N = 3025 (55x55 sheet), c = 0.05 for the spatial sums, sigma = 1 for the log-normal. Full pipeline, both drives, 6 realizations.

## Produced

`results/landmarks/families_n3025/`, `results/data/families_n3025/`, `results/metrics/families_n3025/`, `results/plots/families_n3025/`

## Findings

Landmark ratios: signed log-normal 1.161, Gaussian + spatial 1.458, log-normal + spatial 1.699, against Gaussian 1.147 and Levy 1.17–1.96.

**Signed log-normal is indistinguishable from Gaussian** in both spectrum and metrics, and that is universality rather than a bug: its entries have kurtosis 46 against 3, but the circular law needs only iid, zero mean and finite variance, and at sigma = 1 the matrix is in the universal regime (N is 63x the kurtosis). The same sampler leaves the disc decisively at sigma >= 1.75, which is the control that proves the code path is sound. sigma = 1 therefore does not test what the family was added to test.

**The additive spatial kernel is capped at c ~ 0.05** because its uniform (k = 0) mode dominates: eigenvalues 303.9, 297.3, 297.3 at lambda = 1, so the structured term owns the spectrum from c ~ 0.03.

## Rebuild

```bash
research/studies/weight_families/launch_landmarks.sh 8
research/studies/weight_families/launch_recordings.sh <family> <param>
bash research/pipeline/plots/make_family_figures.sh
```
