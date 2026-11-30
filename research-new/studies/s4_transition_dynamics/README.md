# s4_transition_dynamics — how λ approaches zero, and how sharply it crosses

```
python3 src/common.py            # the six verification checks, on their own
python3 src/fig1_trajectories.py # figure 1
python3 src/fig2_derivatives.py  # figure 2 + both CSVs
```

**No new simulation.** Everything is read off the Q2 v3 run
(`q2_critical_gain/v3/results/q2v3_20261118T162235/`): `units.csv` plus the 1350 saved probe files.
The whole study runs in about a minute.

## The question

v3's `FINDINGS.md` states two things from summary columns, with no figure showing the mechanism:

- the gap `g*_MLE − g*_eig` is ≈ 0.13 in gain units at every α, so the 1.17 → 1.88 spread in the
  *ratio* is `g*_eig` shrinking with α, not the discrepancy growing — a **macroscopic offset**;
- the slope at the crossing is ~700× steeper at α=1 than at α=2 — a **microscopic sharpness**.

This study draws both, and in checking the data for it, found the structure that organises them.

## λ = ln(g̃) below the instability, exactly, for every network

Write g̃ = g / g*_eig. Across **all 1350 networks**, at the three ladder gains below g̃ = 1:

| g̃ | ln(g̃) | measured λ, min … max over 1350 units | max &#124;dev&#124; |
|---|---|---|---|
| 0.60 | −0.510826 | −0.511244 … −0.510367 | 4.58e-4 |
| 0.80 | −0.223144 | −0.223562 … −0.222685 | 4.58e-4 |
| 0.95 | −0.051293 | −0.051712 … −0.050835 | 4.58e-4 |
| 1.05 | +0.048790 | −0.126298 … +0.002980 | **1.75e-1** |
| 1.20 | +0.182322 | −0.466984 … +0.024640 | **6.49e-1** |
| 2.60 | +0.955511 | −1.849478 … +0.249469 | **2.81e0** |

Below the instability the trajectory relaxes to the origin. There `tanh'(0) = 1`, so the tangent
dynamics are exactly `W` and λ₁ = ln(g·ρ(W₀)) = ln(g̃) — independent of α, of the realization and of
the tail. The 4.58e-4 bound is identical at all three gains, which is the signature of a fixed
accumulation offset rather than scatter.

Two things follow.

**It gives every panel a free reference curve**, and `λ − ln(g̃)` isolates the part that varies.
Figure 1's second row exists for that reason: on the raw λ axis, a universal curve spanning 0.5 in
λ dominates all nine panels and the α-dependence is squeezed into the top corner.

**Three of v3's eight ladder probes measured a quantity fixed by g̃ alone** — 37% of the ladder, and
since every unit measures all eight, 3 of its 19.1 evaluations, i.e. 16% of the run, about 5 of the
33 hours. A future sweep can replace
them with the analytic value, or spend them above g̃ = 1 where the information is. *Not* acted on
here; v3's data stands as measured.

## The universal shape, in the derivative

Median per-unit chord slope `dλ/d ln g̃` on each ladder interval (`crossing_derivatives_by_alpha.csv`):

| α | 0.6→0.8 | 0.8→0.95 | 0.95→1.05 | 1.05→1.2 | 1.2→1.5 | 1.5→2 | 2→2.6 |
|---|---|---|---|---|---|---|---|
| 1.00 | 1.000 | 1.000 | 0.290 | −0.002 | 0.045 | 0.215 | 0.183 |
| 1.25 | 1.000 | 1.000 | 0.511 | −0.000 | 0.150 | 0.215 | 0.221 |
| 1.50 | 1.000 | 1.000 | 0.512 | 0.000 | 0.218 | 0.239 | 0.257 |
| 1.75 | 1.000 | 1.000 | 0.512 | 0.002 | 0.206 | 0.262 | 0.306 |
| 1.85 | 1.000 | 1.000 | 0.512 | 0.008 | 0.219 | 0.274 | 0.327 |
| 1.95 | 1.000 | 1.000 | 0.512 | 0.021 | 0.228 | 0.294 | 0.356 |
| 2.00 | 1.000 | 1.000 | 0.512 | 0.040 | 0.244 | 0.308 | 0.369 |

Read left to right, the transition has four stages and the first three are **the same at every α**:

1. **slope exactly 1** — the analytic branch, λ = ln(g̃);
2. **slope 0.512** across g̃ = 0.95 → 1.05 — the handoff. 0.512 is what you get when λ(1.05) ≈ 0
   exactly: (0 − ln 0.95)/ln(1.05/0.95) = 0.512. The origin loses stability at g̃ = 1 and λ stops
   following the branch *immediately*, landing on zero rather than overshooting it. Identical for
   every α from 1.25 up; **α=1 alone departs early**, at 0.290, meaning its exponent has already
   gone *below* the branch by g̃ = 1.05;
3. **slope ≈ 0** across g̃ = 1.05 → 1.2 — the marginal plateau, at every α;
4. **slope 0.18–0.37** above g̃ = 1.2 — chaotic growth, and the only stage that rises monotonically
   with α.

So "chaos onset moves with α" is not a statement about *where λ crosses the branch* — that is
always g̃ = 1. It is a statement about **how long λ stays stuck near zero afterwards, and how far
below zero it dips first.**

## The two scales, side by side

`crossing_derivatives.png`, from `crossing_derivatives_by_alpha.csv`:

| α | kept | onset g̃ | window width (% of g*) | dλ/d ln g at onset | tolerance-limited |
|---|---|---|---|---|---|
| 1.00 | 85 | 1.878 | **0.056%** | **40.17** | 52/85 |
| 1.25 | 78 | 1.472 | 1.93% | 0.287 | 24/78 |
| 1.50 | 95 | 1.338 | 8.21% | 0.147 | 19/95 |
| 1.75 | 125 | 1.252 | 14.21% | 0.099 | 6/125 |
| 1.80 | 125 | 1.246 | 16.07% | 0.078 | 5/125 |
| 1.85 | 131 | 1.228 | 15.46% | 0.069 | 4/131 |
| 1.90 | 138 | 1.211 | 16.07% | 0.066 | **0/138** |
| 1.95 | 141 | 1.200 | 15.40% | 0.063 | **0/141** |
| 2.00 | 149 | 1.174 | 14.84% | 0.060 | **0/149** |

Onset falls smoothly, 1.878 → 1.174. Sharpness does not: it is **flat from α=2 down to α=1.25**
(0.060 → 0.287, a factor of 5) and then jumps **140×** between α=1.25 and α=1. The "~700× spread"
is almost entirely one step at the heaviest tail, not a trend across α. Panel B2 is on a log axis
for that reason.

## Why the derivative is taken on the ladder and nowhere else

v3's bisection places its probes adaptively, clustered around each unit's own transition. Smallest
adjacent gap in ln g̃ per unit: p0 = 1.6e-5, p1 = 8.5e-5, p5 = 2.2e-4, and **378 of 1350 units have
their closest pair under 2e-3**. Against λ noise of 1e-4–1e-3, a difference across Δln g = 1.6e-5
yields a spurious slope of order 60 — the same size as the real α=1 result of 40. **Pointwise
differentiation of that grid would manufacture this study's headline.** No smoother repairs it:
Savitzky-Golay and splines both address noise in λ, and the fault is the spacing of the abscissa.

The ladder is the way out. v3's 8 probe gains are `probe_factors × g*_eig`, so in g̃ they are
**identically 0.6, 0.8, 0.95, 1.05, 1.2, 1.5, 2.0, 2.6 for every network at every α** (verified to
5e-12 relative). Every unit contributes a difference over the *same* interval, all ≥ 0.100 in
ln g̃, so no unit can spike, and medians and quartiles across units need no interpolation at all.
`common.chord_slopes` raises rather than returns if any interval falls below 0.01.

## Limits — read before quoting

**1. The α=1 slope is a lower bound, not a derivative.** Its bracket is *tolerance-limited*: median
width 0.056% of `g*_MLE` against v3's stopping floor of `bisect_rel_tol × g*_eig` = 0.055%, with
52 of 85 kept units flagged. The chord is taken across an interval narrower than the run resolved,
so the true slope is **at least** 40, by an unknown factor. At α ≥ 1.9 no unit is tolerance-limited
and the slope is a genuine chord. Panel B2 draws the two cases as open and filled markers and
annotates the affected counts; the per-α `n_tolerance_limited` column carries it in the CSV.

**2. The two slope measures differ by three orders of magnitude at α=1** — ladder chord 0.045 near
onset against refined chord 40.17 — and both are correct. The ladder chord averages over a 22% gain
interval that is mostly flat plateau; the refined chord spans the 0.06% where the jump happens.
Panel A is the first, Panel B2 the second. Neither alone describes the curve.

**3. Exclusion is 21% and α-dependent** (65/150 at α=1 against 1/150 at α=2). Every median, IQR and
CI here uses kept units only. Excluded units are drawn in Figure 1 as a grey underlay so a reader
can see they share the same gross shape, but they are excluded because their onset is not a single
number and they must not enter a statistic.

**4. The α=1 threshold sits below its own noise.** v3's median `se_boot` at `g_plus` is 1.8e-3 at
α=1 against the 1e-3 threshold, so 63 of 85 kept α=1 units are resolved at under 1σ. That caveat
from `FINDINGS.md` applies to every α=1 number in this study too.

**5. `acc_T = 5000`,** inherited. The ~−1e-4 convergence bias is the 4.58e-4 offset visible on the
analytic branch, and it is the same at all three sub-instability gains.

## Verification — printed before any figure, in `logs/analysis.txt`

| # | check | result |
|---|---|---|
| 1 | λ = ln(g̃) at g̃ ≤ 0.95, and not at 1.05 | max dev 4.58e-4 / 1.75e-1 — **pass** |
| 2 | ladder is a common grid in g̃ | worst relative 4.95e-12 — **pass** |
| 3 | dedup: retest rows dropped, gains strictly sorted | 1698 dropped, 0 units bad — **pass** |
| 4 | no chord interval below the floor | narrowest 0.1001 vs 0.01 — **pass** |
| 5 | onset slopes match `FINDINGS.md` | 40.175 / 0.0600, ratio 669× — **pass** |
| 6 | coverage and kept counts | 1350 files, 1067 kept — **pass** |

Check 2 is the one the derivative method rests on: if a future run uses a denser ladder, it fails
and the chord-slope design must be revisited rather than quietly degraded. Check 5 ties these
numbers to the ones already written down.

The tolerance in check 2 is **relative** and 1e-10, not machine epsilon, for a documented reason:
v3 keys its measurement store on `round(g, sigdigits=12)` (`q2.jl`'s `gkey`), so saved gains carry
that rounding — a uniform ~5e-12 relative floor, e.g. a gain stored as exactly `1.02575959713`.
An absolute 1e-12 assertion fails on that arithmetic, not on the data.

## Output

```
logs/analysis.txt                      the full readout, all six checks
results/figures/                       BOTH figures, png + pdf (same files as below)
results/crossing_derivatives_by_alpha.csv   per α: medians + bootstrap 95% CIs, the 7 chord slopes
results/crossing_slopes_per_unit.csv        one row per kept unit, for direct quoting

../../q2_critical_gain/v3/results/q2v3_20261118T162235/figures_transition_dynamics/
  transition_trajectories.png / .pdf   figure 1 — 2 rows x 9 α
  crossing_derivatives.png / .pdf      figure 2 — panels A, B1, B2
  (both CSVs are copied here too)
```

## Note for the PI

The clean statement of Q2 is now: **below the eigenvalue criterion the exponent is exactly the
linear prediction, ln(g/g*_eig), for every network and every tail index. The whole α-dependence of
chaos onset is a nonlinear effect that begins at g̃ = 1** — and it takes the form of a marginal
plateau whose length sets onset, not a shift in where λ leaves the linear branch. For Gaussian
weights that plateau is ~15% of the gain axis; at α=1 the network instead dips below zero and then
crosses abruptly, at 1.88 × g*_eig, with a slope at least 670× steeper. The α=1 sharpness is a
lower bound — its bracket hit v3's stopping tolerance.
