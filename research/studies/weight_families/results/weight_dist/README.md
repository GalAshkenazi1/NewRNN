# Is the signed log-normal sampler secretly drawing Gaussians?

**No.** The entries are nothing like Gaussian; the *spectrum* they produce is, and that is
the circular law doing what it is supposed to do. Asked because the signed log-normal
spectrum (ρ = 1.016, 26% inside ½ρ) and its metrics (landmark ratio 1.161, 3-PC variance
within 1.2 points of Gaussian at every rung) sit on top of the Gaussian ones.

Rebuild:

    julia --project=. research/studies/weight_families/src/check_lognormal.jl   # entry + spectrum checks, ~2 min
    julia --project=. -t 10 research/studies/weight_families/src/sigma_sweep.jl # sigma and N sweeps, ~7 min
    python3 research/studies/weight_families/report/plot_weight_dist.py <npz>

## How the weights are drawn

`make_signed_lognormal_sampler(sigma)` in `src/weight_families.jl`:

    W[i,j] = (g / (sqrt(N) * exp(sigma^2))) * s * exp(sigma * z)      z ~ N(0,1), s = ±1

Magnitudes are log-normal, signs are independent fair coins. The division by `exp(sigma^2)`
is the analytic rms of `exp(sigma*z)`, so entries are unit-rms by construction rather than
by rescaling the realised draw — which keeps W a function of its seed alone. The signs are
what make the family usable: a strictly positive W has one huge real outlier near the row
sum, saturates above `g*_eig` and never becomes chaotic, so there is no `g*_MLE` to find.
**The corpus uses sigma = 1.**

## The sampler does what it claims

Every testable property of the draw, at N = 3025 (9.15M entries):

| check | predicted | measured |
|---|---|---|
| mean / rms | 0 | −2.8e−4 |
| rms | 1 (by construction) | 1.0000 |
| median\|w\| / rms = `exp(−σ²)` | 0.3679 | 0.3678 |
| kurtosis = `exp(4σ²)` | 54.6 | 46.0 † |
| corr(sign, \|w\|) | 0 | −2.2e−5 |
| P(sign = +) | 0.5 | 0.4998 |
| σ → 0 limit | Rademacher (±1) | spread 1e−5 |

† the 4th-moment estimator of a log-normal is dominated by rare events — its own variance
needs `E[w^8] = exp(32σ²)` samples to settle — so 46 against 54.6 at n = 9.15M is sampling
noise, not bias. The median, which is robust, matches to four digits.

**The entries are far from Gaussian.** Kurtosis 46 against 3; the largest entry is 63 rms
against 5.1; 1.8% of entries exceed 3 rms against 0.27%. `weight_dist_vs_spectrum.png`
column 2 shows the tail directly.

## Why the spectrum is Gaussian anyway

The circular law is **universal**: it needs iid entries with zero mean and finite variance,
and nothing else. A log-normal has finite variance at every σ, so its spectrum converges to
the same disc as a Gaussian's. The only question is how fast, and the answer is set by
`N / kurtosis`.

| σ | kurtosis | N/kurt | ρ | frac inside ½ρ |
|---|---|---|---|---|
| 0.5 | 2.7 | 1100 | 1.015 ± 0.003 | 0.257 ± 0.001 |
| **1.0** | **48** | **63** | **1.016 ± 0.006** | **0.260 ± 0.003** |
| 1.25 | 299 | 10 | 1.013 ± 0.007 | 0.270 ± 0.001 |
| 1.5 | 1737 | 1.7 | 1.017 ± 0.004 | 0.300 ± 0.005 |
| 1.75 | 8151 | 0.37 | 1.064 ± 0.061 | 0.406 ± 0.043 |
| 2.0 | 29442 | 0.10 | 1.116 ± 0.129 | 0.594 ± 0.107 |
| 2.5 | 188832 | 0.016 | 0.878 ± 0.162 | 0.867 ± 0.104 |
| Gaussian | 3.0 | — | 1.017 ± 0.001 | 0.259 ± 0.003 |

(N = 3025, 3 seeds; circular law gives exactly 0.25.)

**This is the proof that there is no bug.** The same sampler, the same code path, leaves
the disc decisively at σ ≥ 1.75. A function that had collapsed to a Gaussian draw could not
do that. σ = 1 matches the Gaussian because at σ = 1 the matrix *is* in the universal
regime — N is 63× the kurtosis — not because the draw is Gaussian.

The N sweep separates "finite-N artefact" from "genuinely heavy-tailed" (frac inside ½ρ):

| family | N=500 | N=1000 | N=2000 | N=4000 |
|---|---|---|---|---|
| log-normal σ = 1 | 0.287 | 0.268 | 0.263 | 0.258 |
| log-normal σ = 2 | 0.514 | 0.530 | 0.465 | 0.529 |
| log-normal σ = 2.5 | 0.652 | 0.707 | 0.647 | 0.780 |
| Gaussian | 0.264 | 0.264 | 0.258 | 0.257 |
| α-stable α = 1.5 | 0.786 | 0.811 | 0.772 | 0.813 |

σ = 1 is converging to 0.25; σ ≥ 2 is not, at these N. (σ ≥ 2 must converge eventually —
finite variance guarantees it — but needs N ≫ 3e4.)

## The finding that matters

Not a bug, but **σ = 1 does not test what the family was added to test.** The family exists
to ask whether the landmark gap is a property of heavy tails or of random matrices in
general. At σ = 1 and N = 3025 the matrix is an ordinary finite-variance random matrix, so
"signed log-normal behaves like Gaussian" is a restatement of universality, not a result
about biology.

The swept landmark ratios say the same thing — and go the *wrong* way for a tail-heaviness
knob:

| σ | 0.5 | 1.0 | 1.5 | | Gaussian | α = 2 | α = 1.5 | α = 1 |
|---|---|---|---|---|---|---|---|---|
| ratio | 1.178 | 1.161 | 1.149 | | 1.147 | 1.170 | 1.397 | 1.959 |

The Lévy family's ratio nearly doubles as its tails get heavier. The log-normal's barely
moves across the σ that were run, and drifts slightly *down*. The σ range is simply inside
the Gaussian universality class.

**To make the family informative, run landmarks at σ = 1.75–2.5**, where the spectrum is
measurably not a disc. That is where a log-normal network could plausibly have a different
landmark ratio, and the question the family was added for would get a real answer.

## Confirmed not an accounting error

The two corpora are different recordings, not the same files read twice: 0 shared sha256
across the 216 Gaussian and 216 log-normal recordings, 0 shared seeds, ρ_W0 ≈ 1.43 against
≈ 1.016 (the documented √2 sampler-scale difference), N = 3000 against 3025.
