# Written before the N = 32000 runs finished (2026-11-25; see bigN.log for completion times)

Hypothesis: the simulated top exponent approaches formula [L14] with gap(N) = c * N^(-(a-1)/(a+1)) for a > 1,
and gap(N) = c / ln N at a = 1. The constant c is fixed from ONE size, as stated per line.

| alpha | g | c fixed from | [L14] | predicted lambda_1 at N = 32000 |
|---|---|---|---|---|
| 1.5 | 1.5  | N=1000 (gap 0.158)               | 0.421 | 0.342 |
| 1.0 | 1.5  | N=1000 (gap 0.260, c = 1.80)     | 0.532 | 0.358 |
| 1.5 | 0.75 | N=2000 (gap 0.080; N=1000 is near threshold) | 0.186 | 0.140 |

Alternative ("plain log rise, no specific limit"): lambda_1 grows by the same amount per doubling as between 8k and 16k:
alpha=1.5,g=1.5 -> 0.338; alpha=1,g=1.5 -> 0.364; alpha=1.5,g=0.75 -> 0.126.
