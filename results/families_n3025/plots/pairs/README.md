# Each unstructured family against its spatial twin

The eight-series comparison answers "which family is where". This asks a narrower,
controlled question: **hold the random part fixed and add a distance kernel — what
changes, and does it change the same way on both backgrounds?**

    Gaussian base      →  Gaussian + spatial      (c = 0.05)
    signed log-normal  →  log-normal + spatial    (c = 0.05, σ = 1)

| file | what it answers |
|---|---|
| `01_landmark_dose.png` | how the landmark ratio moves with c — the only figure with more than one c |
| `02_pr_ladder.png` | PR along the full gain ladder, base × drive |
| `03_measures_at_top.png` | five measures at g = 2 × g\*_MLE, as a fold change |
| `04_spectra.png` | where the kernel shows up in the complex plane |
| `05_scale.png` | local vs global dimension, against subsample size |
| `06_gap_survives.png` | **does Δg\* survive the kernel?** both landmarks on an absolute gain axis |

Each figure ships a `.csv` of its plotted values, and `pairs.pdf` has all five.

    python3 studies/weight_families/report/build_pairs.py

## Two caveats that apply to every figure here

**The Gaussian control is α-stable α = 2, not the `gauss` family.** A pure `gauss` family
was measured at the **landmark stage only** (8 units) — it was never recorded, so it has no
trajectories and no dimensionality metrics. Every figure needing a recording therefore
substitutes α = 2. That is legitimate: the two samplers differ *only* by √2 in scale, and
everything plotted here is scale-invariant. Figure 01 shows the real `gauss` landmark
beside α = 2 (**1.147 vs 1.170**) so the substitution can be checked rather than assumed.

**N is not matched.** α = 2 is N = 3000; the other three are N = 3025 (a 55×55 sheet). All
metrics are at M = 3000 either way.

## Colour

The four series keep the colours they carry in every other figure in this project, so an
entity never changes colour between deliverables. That set passes all-pairs validation on
a light surface (worst CVD ΔE 9.9, deutan), but the teal/pink pair sits at ΔE 6.6 under
tritanopia — legal only with a second encoding. Two are used: the **control is always
dashed with an open marker**, the spatial twin solid and filled, and the two spatial
colours never share a panel. The validator's contrast WARN is answered the same way as
elsewhere — a CSV of every plotted value.

## What the five figures say

**The landmark effect differs between the backgrounds.** Without the kernel the two bases
are nearly identical — ratios 1.147 and 1.161. Add c = 0.05 and the Gaussian goes to 1.45
while the log-normal goes to 1.70. Signed log-normal is *not* heavy-tailed in any spectral
sense (its spectrum is a circular-law disc, ρ = 1.016 against a prediction of 1), so
whatever makes it more susceptible to the kernel is not tail weight. Worth following up.

**The dimensionality effect does not.** At the top of the ladder the kernel does the same
thing to both, to within a percentage point: PR −98% / −98%, reliable SVCA components
−83% / −84%, SVCA slope ×9.8 / ×9.6 steeper.

**Permutation entropy barely moves** — 1.000 → 0.986 and 1.000 → 0.999 — across a step
where PR falls by 98%. It measures temporal disorder, not how many directions carry the
variance, and here the two come apart completely.

**In the spectrum the kernel is a teardrop on the positive real axis** in both pairs, and
it pulls the bulk inward: the share of eigenvalues inside ½ρ goes 26% → 43% and 26% → 45%.

**The landmark gap survives, and it opens from below.** g\*_MLE > g\*_eig in all 60 units
measured across both pairs and all four values of c — it never closes in a single
realization, and the smallest Δ anywhere is 0.06. Δg\* goes 0.15 → 0.34 on the Gaussian
background (×2.4) and 0.16 → 0.53 on the log-normal one (×3.3). But it widens because
**g\*_eig falls** (0.98 → 0.77 and 0.98 → 0.76, since the kernel raises ρ from ≈1.0 to
≈1.31 and g\*_eig = 1/ρ) while **g\*_MLE barely moves** (1.13 → 1.12 and 1.15 → 1.29). The
gain at which these networks become chaotic is close to unchanged; the kernel makes them
lose linear stability much earlier.

Figure 06 is the only one here on an absolute gain axis. That is legitimate because all
four samplers are unit-rms by construction — measured rms(W)·√N = 0.995–0.999 at g = 1 —
whereas α-stable α = 2 comes out at √2, which is why every other cross-family figure uses
the ratio.

**The kernel makes the local dimension a property of the attractor rather than of the
recording.** Without it, local D_PR is 60, 207 and 523 at M = 64, 256, 1024 — that is 94%,
81% and 51% of the neurons recorded, so the measurement is bounded by the subsample, not
the geometry. With it, local D_PR is 14–19 whatever M is, and sits just *above* the
whole-network PR.
