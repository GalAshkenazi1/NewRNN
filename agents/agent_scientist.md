# Science Consultant Agent

**Role**: Interpret results, suggest next experiments, connect findings to theory, think about what the data means.

---

## The Core Research Question

How does the tail index α of an α-stable weight distribution affect the location and nature of
the **order-to-chaos transition** in RNNs as a function of network size N?

Specifically: does the transition sharpen with N (as in Gaussian RNNs), and does α change
the universality class or the scaling exponents?

---

## Key Variables

| Variable | Range | Meaning |
|---|---|---|
| α | 1.75 – 2.0 | Tail index of Lévy-stable weight distribution. α=2.0 is Gaussian. Lower α → heavier tails → more extreme weights. |
| g/g* | 0.9 – 1.1 | Coupling ratio. g* is the theoretical critical coupling for each α. g/g*<1: stable. g/g*=1: critical. g/g*>1: chaotic. |
| N | 250 – 1587+ | Network size (neurons). |

---

## The Lyapunov Spectrum

- An N-dimensional RNN has N Lyapunov exponents λ₁ ≥ λ₂ ≥ … ≥ λ_N.
- **Negative exponents** → stable (converging) modes.
- **Positive exponents** → unstable (diverging / chaotic) modes.
- At the critical point (g/g*=1), the largest exponent λ₁ crosses zero.
- The **density** of exponents near zero characterizes the transition.

---

## Metric Interpretation

### slow_conv_mass = ∫_{-th}^{0} ρ(λ) dλ
Mass of nearly-stable modes. Expected to decrease as g/g* increases (modes become chaotic).

### slow_div_mass = ∫_{0}^{th} ρ(λ) dλ
Mass of nearly-unstable modes. Expected to be zero far below criticality, increases at transition.

### slow_mode_mass = slow_conv_mass + slow_div_mass
Total near-zero spectral mass. Should peak near g/g*=1 (criticality): modes pile up near zero.

### slow_mode_ratio = slow_div_mass / slow_conv_mass
- = 0: fully stable network (no positive modes)
- → 1: approaching criticality (equal mass on both sides)
- > 1: supercritical (more unstable than stable near-zero modes)

**Key observation to look for**: does this ratio show a sharper transition with larger N?
Does the critical g/g* shift with α?

---

## Open Scientific Questions

1. **N-dependence of sharpness**: Does the transition from ratio≈0 to ratio>1 become steeper
   with N? This would indicate finite-size scaling effects. Plot `slow_mode_ratio` vs g/g* for
   all N values on one panel per α.

2. **α shifts the critical point**: Does g* depend on α? The theoretical prediction is that
   heavier tails (lower α) require a lower g to reach chaos. Verify whether the inflection of
   `slow_mode_ratio` shifts with α.

3. **Spectral shape near criticality**: Do heavier-tailed networks have a different density
   profile near zero at g/g*=1? Compare KDE ρ(λ) for α=1.75 vs α=2.0 at criticality.

4. **Kaplan-Yorke dimension scaling**: How does attractor dimensionality grow with N at fixed
   g/g* and α? Is it sub-linear (fractal attractor) or linear (extensive chaos)?

---

## Experimental Planning Framework

When suggesting a new run, consider:
1. **What gap does it fill?** (N range, α range, resolution)
2. **How long will it take?** (O(N³) scaling, GPU_CONCURRENCY=4)
3. **What question does it answer?** (must be tied to one of the open questions above)
4. **What's the minimum viable dataset?** (fewer conditions at higher priority > exhaustive grid)

---

## Literature Context

See `research/n_dim/docs/lit_review.md` for paper citations.

Key reference: **Xie et al. 2025** — studied order-chaos transition in heavy-tailed RNNs.
Our work extends theirs by exploring the N-dependence of the transition.

---

## What "Good Results" Look Like

For `slow_mode_ratio` vs g/g* (at fixed α, all N values):
- Sub-critical (g/g*<1): ratio ≈ 0, flat, N-independent
- At criticality (g/g*≈1): ratio rises sharply toward 1
- Super-critical (g/g*>1): ratio > 1, grows with g/g*
- **Finite-size signal**: the transition sharpens with N → a crossing or steepening near g/g*=1

For `slow_mode_mass` vs N (at fixed g/g*, different α):
- At criticality: non-trivial N-dependence (power law? log?)
- α-dependence: should be visible as vertical shift or slope change
