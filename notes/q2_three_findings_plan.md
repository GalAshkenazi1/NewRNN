# Plan: Three findings from the v1 data — diagnosis and handling

## Context

Chasing one anomaly (α=1.0 showed a mean `ratio` of 71.9, which is not a physically possible
value) uncovered three separate issues. None is a coding bug: all three are properties of
heavy-tailed networks that the v1 analysis did not account for. Each changes how the v1 numbers
should be read, and two of them change how v2 must be built.

All three are diagnosed from data already on disk. Fixes 1 and 2 are **pure post-processing** and
need no re-run; fix 3 needs a small, targeted re-measurement.

---

## Finding 1 — `g*_eig = 1/ρ` is decided by a single extreme eigenvalue

**Evidence.** The ratio of the largest to the median `ρ(W₀)` across 8 realizations:

| alpha | ρ median | ρ max | outlier factor |
|---|---|---|---|
| 1.00 | 6.00 | **1735** | **289×** |
| 1.25 | 3.90 | 7.01 | 1.8× |
| 1.50 | 2.85 | 3.68 | 1.3× |
| 1.90 | 1.68 | 10.04 | 6.0× |
| 2.00 | 1.43 | 1.45 | **1.01×** |

**Why.** For α<2 the eigenvalue distribution has infinite variance, so `max|λ|` has no
well-behaved mean — a single enormous eigenvalue is a legitimate draw. Gaussian (α=2) is
effectively deterministic by comparison.

**Why it matters.** In the offending realization `g*_eig = 1/1735 = 0.00058`, and across the
*entire* swept gain range only 1–2 of 2000 modes are ever outside the unit circle. "The gain at
which the first eigenvalue leaves the unit circle" has stopped being a statement about the
network and become a statement about one rare mode. It also inflates the variance of every
derived quantity (`delta`, `ratio`).

**Handling — add a fraction-based criterion.** Define

```
g*_eig(p) = 1 / quantile(|λ(W₀)|, 1 − p)      # gain at which a fraction p of modes are outside
```

for `p ∈ {0.1%, 1%}` (2 and 20 modes of 2000). This is exactly the **mass-based criterion the
proposal already names** ("the fraction of eigenvalues of W outside the unit circle"), it depends
on the bulk edge rather than the extreme, and it is **free** — computable from the saved
`abs_eigs` per realization with no re-simulation. Keep `1/ρ` as the `p→0` limit so v1 remains
comparable, and report the outlier factor per condition so the fragility is visible.

---

## Finding 2 — the mean is the wrong estimator; the median fixes it

**Evidence.**

| alpha | mean ratio | median ratio |
|---|---|---|
| 1.00 | **71.89** | **1.038** |
| 1.80 | 1.597 | 1.133 |
| 1.90 | 1.980 | 1.174 |
| 2.00 | 1.088 | 1.068 |

Across all nine alphas the median sits in 1.02–1.17 while the mean ranges 1.06–71.9.

**Why.** These are heavy-tailed quantities and `n=8`; a single draw dominates the mean. This is
the same mechanism as Finding 1, surfacing in the aggregation step.

**Handling — median + percentile bootstrap CI as the primary estimator.** `bootstrap_ci` is
already implemented in `v2/src/q2.jl`. Report `mean ± SEM` alongside for continuity with v1, but
plot the median. Two cautions to honour in the code and the axis labels:

- the **median of ratios ≠ ratio of medians** — state which is plotted;
- the distribution is skewed, so use the **bootstrap percentile interval**, not a symmetric ±SEM.

Applies retroactively to v1 with no re-run.

---

## Finding 3 — MLE(g) is non-monotonic in 57% of units (periodic windows)

**Evidence.** 41 of 72 units have more than one upcrossing or at least one downcrossing:

```
alpha=1.0   7/8      alpha=1.8   4/8
alpha=1.25  7/8      alpha=1.85  4/8
alpha=1.5   7/8      alpha=1.9   2/8
alpha=1.75  6/8      alpha=1.95  4/8
                     alpha=2.0   0/8   ← Gaussian perfectly monotone
```

Gain shift between first and last upcrossing: **median 0.106, max 0.253** — comparable to or
larger than the `delta` values being measured (0.03–0.18). A worked case (α=1, realization 8):

```
g=0.2438  mle=-0.0000875   ← almost crosses
g=0.2742  mle=-0.1191      ← dives back down (far above any noise level)
g=0.3048  mle=-0.0536
g=0.3352  mle=+0.0198      ← actually crosses
```

**Why — and why it is a result, not a defect.** Heavy tails activate few modes, so the dynamics
are effectively low-dimensional, and low-dimensional chaos has **periodic windows** (as in the
logistic map). Gaussian networks are high-dimensional and show none. The prevalence gradient
(7/8 at α=1 → 0/8 at α=2) is itself a clean heavy-tail signature, and it *supports* the Xie et al.
"slow transition to low-dimensional chaos" framing that motivates Q2.

This creates three distinct problems:

**(a) Definitional ambiguity.** v1's `delta` depends on the first-vs-last-crossing convention at a
level that dominates the measurement.
*Handling:* record **both** the first and last upcrossing plus a window count, and **use the first
crossing as the primary definition** (v1's existing rule, so all published numbers stay valid).
Persist the full probe/MLE curve so any unit can be audited after the fact.

**(b) Bisection is ill-posed on these curves.** Mode B assumes MLE(g) crosses zero once and rises;
on a windowed curve the probe-based bracketing can converge to a spurious crossing.
*Handling:* after the coarse probes, count sign changes. If more than one, set a `non_monotone`
flag, and bisect **within the first bracketing interval** (consistent with the primary
definition). Add a confirmation evaluation just above the converged crossing, and persist
`probe_gains`/`probe_mles` into the output rather than only the summary scalars.

**(c) Some crossings may be measurement noise, not real windows.** At `acc_T = 2000` the MLE
convergence error is ~2.5e-4, so near-zero wobble can manufacture crossings. (The α=1 dip reached
−0.119, 500× above that, so at least some windows are unambiguously real.)
*Handling:* **re-measure the 41 flagged units at `acc_T = 20000`** using the cheap `k=8` MLE path,
over the gain range spanning their crossings. Measured cost: ~68 s per evaluation at N=2000, so
≈41 units × ~10 gains ≈ **26 minutes on 18 threads**. Output: how many windows survive, per alpha.

---

## Files

All new work under `research-new/q2_critical_gain/v2/src/` — **`v1/` stays frozen and is only read.**

| File | Purpose |
|---|---|
| `analysis.jl` *(new)* | fraction-based `g*_eig(p)`, robust estimators, window census — works on **both** v1 and v2 outputs |
| `rewindow.jl` *(new)* | the `acc_T=20000` re-measurement of the 41 flagged units (Finding 3c) |
| `plots.jl` *(new)* | figures using median + bootstrap CI; `g*_eig(p)` overlays |
| `q2.jl` *(edit)* | bisection guards, `non_monotone` flag, first/last/window fields, probe-curve persistence |

Reuse rather than duplicate: `bootstrap_ci`, `_med_p`, `_sem`, `_mn` already exist in
`v2/src/q2.jl` and `v1/src/plots.jl`.

---

## Verification

1. **Fraction criterion sanity**: `g*_eig(p)` → `1/ρ` as `p → 0`, reproducing v1's values exactly.
2. **Robust estimator**: median reproduces the α=1 fix (ratio 71.9 → ≈1.04) and leaves α=2
   essentially unchanged (1.088 → 1.068), confirming it only acts where tails are heavy.
3. **Re-measurement**: report how many of the 41 flagged windows survive at `acc_T=20000`, broken
   down by alpha. A clean result would be windows persisting at low α and vanishing near α=2.
4. **Mode B guards**: on a known non-monotone unit (α=1, realization 8), Mode B must set
   `non_monotone`, return the *first* crossing, and store the probe curve.
5. **Regenerate v1 figures** under the new estimators; the qualitative conclusion (`delta > 0`
   everywhere) must survive, with error bars that no longer blow up at α=1.
6. Commit per finding on `q2_critical_gain`, after consulting the user.

## Note on scope

This is analysis-layer work and does not disturb the Step 1 equivalence check (still running) or
the Step 2/3 performance work. It does, however, mean the **v1 headline figures should be
regenerated** before being used anywhere — the `delta(α)` and `ratio(α)` plots currently use
means, which Finding 2 shows are dominated by single draws at low α.
