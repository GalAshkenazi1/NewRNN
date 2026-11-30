# Q2 v3 — chaos onset in Lévy random RNNs, measured with a resolved-sign rule

Run `results/q2v3_20261118T162235/`, finished 2026-11-20.
1350 networks (N = 2000, α ∈ {1, 1.25, 1.5, 1.75, 1.8, 1.85, 1.9, 1.95, 2}, 150 realizations each),
19.1 Lyapunov evaluations per network, 33.0 h on 18 threads.

These are the **same 1350 networks** as the published v2 run — the spectral radius of every one is
asserted against v2's `units.csv` to 1e-10 before it is measured, so every difference below is a
difference of method, not of sample.

---

## Why this run exists

v2 located chaos onset by walking an 8-point gain ladder and taking the **first** adjacent pair
whose measured Lyapunov exponents went from ≤ 0 to > 0 — on the raw sign, with no error bar. Near
the eigenvalue criterion `g*_eig = 1/ρ(W₀)` the true exponent is ≈ 0, so its *measured* sign is set
by convergence noise. One spurious flip there was recorded as chaos onset even where the exponent
was decisively negative at much larger gains.

v3 gives a probe three possible verdicts instead of two:

| verdict | condition |
|---|---|
| chaotic | λ > +thr |
| orderly | λ < −thr |
| **unresolved** | &#124;λ&#124; ≤ thr — **abstains**: it neither votes for a crossing nor blocks one |

with `thr = 1e-3`, and bisects two separately-monotone predicates to locate
`g_minus` (last resolved orderly) and `g_plus` (first resolved chaotic).
**Reported onset is `g_plus`** — see finding 3 for why, not the midpoint of the two.

Study 3 (`research-new/studies/s3_threshold/`) established the direction and size of the correction
on v2's saved probe ladders without re-simulating; this run makes the numbers quotable by actually
bisecting them.

---

## Headline

Median `g*_MLE / g*_eig`:

| α | v2 published | study 3 (thr=1e-3, interpolated) | **v3 constant** | v3 `se_boot` |
|---|---|---|---|---|
| 1.00 | 1.493 | 1.744 | **1.878** | 1.841 |
| 1.25 | 1.163 | 1.418 | **1.472** | 1.442 |
| 1.50 | 1.167 | 1.295 | **1.338** | 1.319 |
| 1.75 | 1.125 | 1.219 | **1.252** | 1.264 |
| 1.80 | 1.125 | 1.212 | **1.246** | 1.255 |
| 1.85 | 1.125 | 1.202 | **1.228** | 1.241 |
| 1.90 | 1.125 | 1.190 | **1.211** | 1.211 |
| 1.95 | 1.125 | 1.184 | **1.200** | 1.200 |
| 2.00 | 1.116 | 1.173 | **1.174** | 1.180 |

The correction **strengthens** Q2's first claim: chaos starts above the eigenvalue criterion, by
more than v2 reported, at every α. It is also not an artifact of the threshold's value — study 3
showed the answer is flat across thr = 1e-4 … 1e-2, and the two independent rules here (a fixed
1e-3 and each measurement's own 3·`se_boot`) agree to 1–2%.

No units are right-censored at any α, so these medians need no censoring caveat
(`censor_aware.csv`).

---

## Finding 1 — the offset is additive, not multiplicative

This is the result that reframes the others, and it is not visible in the ratio at all.

| α | median `g*_eig` | median `g*_MLE − g*_eig` | median ratio |
|---|---|---|---|
| 1.00 | 0.171 | **0.157** | 1.878 |
| 1.25 | 0.269 | **0.126** | 1.472 |
| 1.50 | 0.381 | **0.131** | 1.338 |
| 1.75 | 0.502 | **0.129** | 1.252 |
| 1.80 | 0.532 | **0.134** | 1.246 |
| 1.85 | 0.570 | **0.137** | 1.228 |
| 1.90 | 0.605 | **0.133** | 1.211 |
| 1.95 | 0.652 | **0.129** | 1.200 |
| 2.00 | 0.694 | **0.121** | 1.174 |

The gap between the eigenvalue criterion and chaos onset is **≈ 0.13 in gain units at every α**
(0.121–0.157, i.e. ±13% about 0.132), while the ratio spans 1.17–1.88 — a 60% range. The bootstrap
CIs for α = 1.25 … 2 all overlap each other; α=1 is the only one that clears α=2's, and only just
(CI [0.129, 0.168] against [0.116, 0.125]). So there may be a weak upward trend at the heaviest
tail, but it is nothing like the 60% the ratio suggests. The ratio varies because `g*_eig` grows four-fold from α=1 to α=2, not
because the discrepancy does.

So the correct statement is **not** "the eigenvalue criterion fails worse for heavy tails." It is
"the eigenvalue criterion is offset from chaos onset by a roughly constant amount in gain, and
heavy-tailed networks have a small `g*_eig`, so the same offset is proportionally larger there."

`figures/delta_median.png` shows this directly; `figures/critical_gains_median.png` shows the two
curves running nearly parallel, which is the same fact.

---

## Finding 2 — the double crossing was almost entirely an artifact

Units whose measured λ(g) crosses zero more than once, counted on the **full** frame before any
exclusion (`figures/window_prevalence.png`):

| | α=1 | 1.25 | 1.5 | 1.75 | 1.8 | 1.85 | 1.9 | 1.95 | 2 | total |
|---|---|---|---|---|---|---|---|---|---|---|
| v2 published | 49 | 41 | 33 | 27 | 26 | 20 | 16 | 11 | 7 | **230/1350** |
| v3 resolved sign | 4 | 2 | 2 | 0 | 0 | 0 | 0 | 0 | 0 | **8/1350** |

v2's figure shows a clean monotone rise with heavier tails and reads as a genuine heavy-tail
signature — "periodic windows become more common as the tails get heavier." **97% of it was
unresolved probes being given a sign.** What survives is 8 networks, 4 of them at α=1.

This is the direct answer to the PI's Oct-10 question about the double crossing. It is a retraction
of a result, and it should be stated as one.

---

## Finding 3 — λ does not cross zero; at high α it plateaus

λ(g) rises to ≈ 0 from below at `g*_eig` and then **hugs zero** before climbing. Median width of
`[g_minus, g_plus]`, as a percentage of `g*_MLE`:

| α | 1.00 | 1.25 | 1.50 | 1.75 | 1.80 | 1.85 | 1.90 | 1.95 | 2.00 |
|---|---|---|---|---|---|---|---|---|---|
| window width | 0.06%\* | 1.9% | 8.2% | 14.2% | 16.1% | 15.5% | 16.1% | 15.4% | 14.8% |

\* **at the resolution floor, so an upper bound only.** The bisection stops at
`bisect_rel_tol · g*_eig`, which is 0.055% of `g*_MLE` at α=1 — indistinguishable from the measured
0.056%, and 52 of 85 kept α=1 units are flagged `tolerance_limited`. The true α=1 window is
narrower than this run resolved, not equal to it.

Three consequences:

1. **For Gaussian networks (α ≥ 1.75) the window is real and wide** — λ sits within ±1e-3 of zero
   across ~15% of the gain axis, and almost every kept unit there is flagged `threshold_limited`
   — 0 of 428 units at α ≥ 1.9 and only 15 of 381 at α = 1.75–1.85 hit the stopping tolerance —
   meaning the width is set by the physics and not by how hard we chose to look. The pilot established this is not
   a convergence artifact: at 4× accumulation the error bar falls 4× while the plateau values do
   not move, a fixed start reproduces it, and the state is nowhere saturated.
2. **For heavy tails the transition is sharp.** The local slope dλ/d(ln g) at the crossing is ≈ 41
   at α=1 against ≈ 0.06 at α=2 — about 700× steeper. Heavy-tailed networks pass from order to
   chaos abruptly; Gaussian ones drift through a long marginal region.
3. **v2's precise `g*_MLE` was false precision**, and `[g_minus, g_plus]` is **not an error bar**.
   `g_minus` has median ≈ 0.9925 · `g*_eig` for α ≥ 1.8 — i.e. `g*_eig` itself — so the interval
   runs from the eigenvalue instability to true chaos onset. Its width is a *result*, the
   transition window. This is why onset is reported as `g_plus`: throughout the window λ ≤ 0 and
   the network is measurably **not** chaotic, so the midpoint would place "chaos onset" inside a
   non-chaotic region.

`figures/transition_window.png` (left: the window per network; right: its width vs α) and
`figures/mle_curve_examples.png` (top-left panel is the plateau, drawn on one real network).

---

## Finding 4 — some networks are multistable near onset, and that too is a heavy-tail effect

A network with two attractors gives either sign at the same gain depending only on where the
trajectory starts. v3 holds the starting state fixed across all gains within a network, so λ(g) is
a curve whose points are comparable; where a sign still flips back, the two offending gains are
re-measured from three further starts and disagreement is reported separately.

| α | 1.00 | 1.25 | 1.50 | 1.75 | 1.80 | 1.85 | 1.90 | 1.95 | 2.00 |
|---|---|---|---|---|---|---|---|---|---|
| `start_multistable` | 28 | 23 | 12 | 6 | 6 | 4 | 4 | 2 | **0** |

Monotone in α, and exactly zero for Gaussian weights. 85 of 1350 networks (6.3%). Example:
α=1.25 r=2 at one gain gave signs `+ − − − + −` over six starting states, with λ spanning 2.5e-2.

This was found by accident. v2 drew a fresh random start at every measurement and v3 initially
reproduced that, which made neighbouring points on the same curve land in different basins and look
like a window in gain. It is now measured rather than mistaken for something else.

---

## Exclusions — 283 of 1350 (21.0%)

`figures/exclusions.png`, `exclusions.csv`.

| α | kept | `start_multistable` | `non_monotone` | `bisect_inconsistent` |
|---|---|---|---|---|
| 1.00 | 85 | 28 | 2 | 35 |
| 1.25 | 78 | 23 | 2 | 47 |
| 1.50 | 95 | 12 | 0 | 43 |
| 1.75 | 125 | 6 | 0 | 19 |
| 1.80 | 125 | 6 | 0 | 19 |
| 1.85 | 131 | 4 | 0 | 15 |
| 1.90 | 138 | 4 | 0 | 8 |
| 1.95 | 141 | 2 | 0 | 7 |
| 2.00 | **149** | 0 | 0 | 1 |

Exclusion is itself α-dependent — 65 of 150 at α=1 against 1 of 150 at α=2 — so it is a result and
not only bookkeeping. `bisect_inconsistent` fires when the bisection finds a resolved-orderly point
above a gain already known not to be resolved-orderly: a contradiction, which means the predicate is
not monotone there. Taking the last bracket anyway would manufacture a tight window out of noise.

---

## Limitations — read before quoting

**1. At low α the threshold is below the measurement's own noise.** Median `se_boot` at `g_plus`:

| α | 1.00 | 1.25 | 1.50 | 1.75 | 2.00 |
|---|---|---|---|---|---|
| `se_boot` at `g_plus` | 1.8e-3 | 1.2e-3 | 8.8e-4 | 7.0e-4 | 2.8e-4 |

So `thr = 1e-3` is 3.6σ at α=2 but only ≈ 0.6σ at α=1, and **63 of the 85 kept α=1 units have the
threshold below their own error bar**. Two consequences: the high `bisect_inconsistent` rate at low
α is partly the predicate genuinely failing to be monotone within the noise, and the α=1 onset is
the least trustworthy number in the table even though it carries the largest correction. The
`se_boot` rule exists for exactly this and puts α=1 at 1.841 against the constant rule's 1.878 — a
2% difference, which is reassuring but is not independent evidence, since both read the same
measurements.

**2. `acc_T = 5000`**, matching v2 so the runs are comparable. The convergence bias at this length
is ≈ −1e-4, about 10% of the threshold. Study 3 showed the answer is flat for thr ≥ 3e-4, so this
is inside the plateau, but a thesis-grade number for α=1 would want a longer accumulation where the
error bar, not the threshold, is the limit.

**3. Onset is `g_plus`, which is an upper edge by construction.** It is the lowest gain at which λ
is *resolvably* positive. A less conservative definition would sit lower, inside the window. The
window is reported alongside precisely so the choice is visible.

**4. Means are not usable at low α.** The per-network ratio distribution is heavy-tailed like the
weights: at α=1 mean 2.80 with sd 3.33 against median 1.878, driven by a handful of
outlier-ρ networks reaching 21× `g*_eig`. Medians with bootstrap CIs throughout;
`critical_gains_mean.png` is kept only for comparison with v2.

**5. Q1 inherits this.** Q1's gain ladder is anchored on v2's `g*_MLE`, so its 80,640 rows and 225
figures are indexed on gains that this run moves by 5–26%.

---

## Reproducing

```bash
julia --project=. -t 4 research-new/q2_critical_gain/v3/src/verify.jl --full   # 5 checks, free
./research-new/q2_critical_gain/v3/launch_v3.sh                                # 33 h, resumable
julia --project=. -e 'include("research-new/q2_critical_gain/v3/src/plots.jl");
  R="research-new/q2_critical_gain/v3/results/q2v3_20261118T162235";
  generate_run_figures_v3(R); generate_run_figures_v3(R; rule=:seboot)'
```

`verify.jl` checks that v3's Julia crossing rule reproduces study 3's Python over all 1350 saved
ladders (worst relative difference 2.2e-16), that the networks are v2's, that block means invert
the cumulative average exactly, that re-measuring a gain after a detour is bit-identical, and that
every exclusion reason fires on synthetic curves. Run it before committing 33 h.

Both figure sets are built from the same `units.csv`: `figures/` is the constant rule,
`figures_seboot/` is `max(3·se_boot, 1e-4)`. Raw per-gain measurements, including the start-split
retests, are in `probes/probe_a<α>_r<r>.npz` (`all_gains`, `all_mles`, `all_se_boot`, `all_variant`,
`all_phase`), so any other threshold rule can be re-applied without re-simulating.
