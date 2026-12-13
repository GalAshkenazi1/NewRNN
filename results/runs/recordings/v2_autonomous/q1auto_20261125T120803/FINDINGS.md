# Q1 v2 — D(M) with no input, alpha = 2

144 units (18 rungs x 8 realizations), 12,960 metric rows, 2.61 h. Same networks and same gains as
the driven run v1, so every comparison below is **paired**: identical `W`, identical `g`, the input
switched off. `verify.jl` check B asserts the pairing (112 rungs, worst relative difference 0.0)
and check A asserts the drive is really off (a zero start stays exactly zero at every gain).

Headline figure: `figures/dgM_a/dgM_a2p0/dgM_a2p0_pr_cov_sb.png`.

## 1. Three regimes, and a sharp boundary between them

| rungs | g | what the autonomous network does | D |
|---|---|---|---|
| `eig x 0.7 / 0.85 / 0.95` | 0.49 – 0.66 | relaxes to the origin; variance underflows | **no measurement exists** |
| `g*_eig` → `g*_MLE` (7 rungs) | 0.69 – 0.80 | sustains activity on the marginal plateau | **2.0 – 2.2, flat** |
| `mle x 1.05` → `x 2.0` (8 rungs) | 0.84 – 1.61 | chaotic | **4.4 → 533, rising steeply** |

D (participation ratio, covariance, split-block), median over 8 realizations, at full sampling
M = 2000:

```
g*_eig  2.0 | u.05 2.0 | u.1 2.0 | u.25 2.0 | u.5 2.0 | u.75 2.1 | g*_MLE 2.2
mle x1.05 4.4 | x1.1 10.2 | x1.15 29.9 | x1.25 153.7 | x1.35 233.0 | x1.5 322.0 | x1.7 419.3 | x2.0 532.8
```

**The whole marginal plateau has D = 2.** Across seven rungs and a 16% span in gain, the autonomous
dimensionality does not move. Then it climbs more than two orders of magnitude over the chaotic
rungs. Q2 v3 found that lambda hugs zero across ~15% of the gain axis at alpha=2; this says that
stretch is not merely marginal in its exponent but **low-dimensional in its activity**, and that
the dimensionality takes off only once the exponent does.

Note the plateau's D is not 1. A fixed point would give D = 1; D = 2 is the signature of a
two-dimensional invariant set, which is what the slowest complex-conjugate eigenvalue pair of `W`
produces as it loses stability. Worth confirming directly against the eigenvalues — not done here.

## 2. D(M) is a hyperbola, so one number describes each rung

Solving `D(M) = 1/(1/M + 1/D_inf)` for `D_inf` **separately at each of the nine M** gives the same
answer every time:

| rung | D_inf from M=8 | 64 | 512 | 2000 | spread |
|---|---|---|---|---|---|
| `g*_eig` | 2.0 | 2.0 | 2.0 | 2.0 | 3.6% |
| `g*_MLE` | 2.6 | 2.3 | 2.2 | 2.2 | 15.9% |
| `mle x 1.15` | 29.7 | 31.4 | 30.3 | 30.3 | 7.7% |
| `mle x 1.35` | 241.9 | 265.9 | 263.6 | 263.7 | 10.7% |
| `mle x 2.0` | 752.6 | 735.4 | 726.5 | 726.2 | 3.9% |

Spread across all nine M is under 16% at every rung and under 11% at most, and `D_inf` is flat from
M = 32 upward — the residual wobble sits at M = 8 and 16, where a PR over 8 units is a coarse
quantity. **This is the one-number hyperbola from study s6, now confirmed on autonomous data**:
subsampling M neurons from a system of true dimensionality `D_inf` returns `D` by that harmonic
law, so `D(M)` carries no information beyond `D_inf`, and the familiar "D grows with M" is a
property of random sampling, not of the dynamics.

The practical consequence for the subsampling question: **a D(M) curve measured at one gain is not
a new observable.** What distinguishes the regimes is `D_inf` alone — 2.0 on the plateau against
726 at `mle x 2.0`. The interesting variation is across gain, not across M.

## 3. Driven vs autonomous: below onset the driven run measures the input

Same networks, same gains, D at M = 2000:

| rung | g | driven (v1, sigma=0.01) | autonomous | ratio |
|---|---|---|---|---|
| `eig x 0.7` | 0.485 | **1557.1** | no activity | — |
| `eig x 0.85` | 0.589 | **1038.4** | no activity | — |
| `eig x 0.95` | 0.659 | **500.8** | no activity | — |
| `g*_eig` | 0.693 | **83.7** | **2.0** | 0.02 |
| `u = 0.05` | 0.699 | 7.5 | 2.0 | 0.3 |
| `u = 0.1` | 0.706 | 3.5 | 2.0 | 0.6 |
| `u = 0.25` | 0.722 | 2.5 | 2.0 | 0.8 |
| `g*_MLE` | 0.802 | 2.6 | 2.2 | 0.8 |
| `mle x 1.05` | 0.842 | 4.9 | 4.4 | 0.9 |
| `mle x 1.15` | 0.923 | 34.5 | 29.9 | 0.9 |
| `mle x 1.35` | 1.083 | 228.9 | 233.0 | **1.0** |
| `mle x 1.7` | 1.364 | 417.7 | 419.3 | **1.0** |

Two clean statements.

**Deep in chaos the drive is irrelevant.** From `mle x 1.35` upward the two agree to 1-2%, at every
M. The attractor sets the dimensionality and a weak input neither adds to it nor is visible in it.

**Below and at onset the driven number is the input's dimensionality, not the network's.** At
`eig x 0.7` the driven run reports D = 1557 where the autonomous network has no activity at all:
a stable network is a linear filter, so what is being measured is near-full-dimensional white
noise passed through it. As `g` rises toward `g*_eig` the slowest mode amplifies and starts to
dominate the filtered noise, so the driven D collapses — 1557, 1038, 501, 84, 7.5 across five
rungs — and only once past onset does it converge onto the autonomous value. **The driven D below
onset is therefore not a weaker measurement of the same thing; it is a measurement of something
else**, which is exactly the conflation `deliberates/q1_initial_run_plan.md:97` warned against.

## 4. What this cost and what it covers

Three of 18 rungs return nothing, by construction: below `g*_eig` there is no autonomous activity
to measure. That is 17% of the compute spent establishing where the measurement stops existing,
which is itself the boundary in section 3. The 15 live rungs all have `drift_var_ratio` = 1.000
(stationary, so these are attractor measurements rather than decaying transients) except `g*_eig`
at 0.85, which is expected right at the instability and is the one rung to treat with care.

## Read before quoting

1. **alpha = 2 only** — Gaussian weights. Nothing here speaks to heavy tails, and Q2 v3 found
   genuine start-state multistability near onset at low alpha, so a single `x0` per network would
   not be enough there.
2. **One initial condition per network.** D could depend on which attractor is reached; untested.
3. **The rung labelled `g*_MLE` is mislabelled relative to current knowledge.** It is anchored on
   Q2 **v2**, which put `g*_MLE/g*_eig` at 1.123 for r=1 against v3's corrected 1.166 — so that
   rung is probably still inside the plateau, and its D = 2.2 belongs with the plateau values, not
   with onset. Every unit records `g_star_mle_v3` and `u_v3` for re-anchoring without re-simulating.
   The anchor was kept on v2 deliberately: re-anchoring would move every rung off v1's gains and
   destroy the pairing section 3 depends on.
4. **Rungs `mle x 1.1, 1.25, 1.5, 2.0` have no driven counterpart** — they were appended for this
   study, so those rows are blank in section 3's comparison.
5. **`D_inf` above is read off the hyperbola, not fitted** with a residual or a CI. The agreement
   across nine M is strong enough to quote the law, but a proper fit with error bars has not been
   done.
