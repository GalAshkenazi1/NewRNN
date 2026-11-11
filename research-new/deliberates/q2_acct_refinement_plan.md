# Plan: resolving the `g*_MLE` precision and bias caveat (paired `acc_T` refinement)

Status: **planned, not run.** Written against the completed 150-realization Mode B sweep
`v2/results/q2v2_mle_20261102T120953` (1350 units, 22.2 h, zero failures).

## Context — what the big run settled, and what it did not

The sweep answered Q2 at the level of *ordering*: the eigen-mass criterion tracks chaos onset
(`g*_MLE / g*_eigenmass` = 0.97–1.09 across all alpha) while `1/rho` fires systematically early
(`g*_MLE / g*_eig` = 1.49 at alpha=1 falling to 1.12 at alpha=2), with the discrepancy tracking
the rho spread across draws (25x at alpha=1, 1x at alpha=2).

What it did **not** settle is the fine shape of those curves, for two distinct reasons that are
easy to conflate.

### Problem A — quantization (a precision limit)

`bisect_stop_at_noise` halts once `|MLE| < se(MLE)`. At `acc_T = 5000` that happens early:

| statistic | value |
|---|---|
| `stopped_by = noise` | 1032 / 1350 (76.4%) |
| `bisect_iters` | median **3**, mean 4.57, max 15 |
| final bracket width | ~`0.15 * g*_eig / 2^3` ≈ **0.019** in ratio units |

So `g*_MLE` lands on dyadic points of the probe grid. The ratio histogram piles up on
1.025 (x205), 1.125 (x136), 1.0875 (x47). `ratio_median` reads *exactly* 1.125 for alpha =
1.75, 1.8, 1.85 and 1.9 — a bracket artifact, not a plateau. The real values sit somewhere in
[1.05, 1.2] and are unresolved, because the resolution (0.019) is the same size as the
differences being asked about.

### Problem B — an alpha-dependent bias (an accuracy limit, and the more serious one)

The MLE carries a systematic **negative** convergence bias that scales as `1/acc_T`
(measured earlier: -2.55e-4 at `acc_T = 2000`, -9e-6 at 50000; so ~-1.0e-4 at 5000). A negative
bias means the exponent must overshoot before it reads positive, which pushes the apparent
crossing **upward**. The size of that push is `bias / (dMLE/dg)`, and `dMLE/dg` varies ~70x
across alpha — flattest at alpha=2. Hence:

| alpha | estimated inflation of `g*_MLE` at `acc_T = 5000` |
|---|---|
| 1.0 | ~0.06% |
| 2.0 | ~3.6% |

This does not merely add noise — it **distorts the shape** of every curve in alpha. Part of the
observed rise of `g*_MLE / g*_eigenmass` toward alpha=2 (reaching 1.09) may be this artifact.

### Why B now matters more than when it was first noted

The new `mass_gradient.png` places `g*_MLE` inside a ladder of mass-escape contours, and shows
that **the fraction of the spectrum that must escape before chaos grows with alpha**: at alpha=1
`g*_MLE` sits between the 1% and 2% contours, while at alpha=2 it sits *above* the 5% contour.

That is a genuinely new claim, and it is exactly the claim most exposed to Problem B, since the
bias is largest at alpha=2 — the end doing the most work. A rough correction (0.773 -> ~0.746 at
alpha=2) leaves it still above the 5% contour, so the finding looks directionally robust, but its
*magnitude* is bias-sensitive. It should not be published uncorrected.

---

## Design: pair on seeds

Seeds are deterministic in `(master_seed, alpha, realization)`
(`unit_seed`), so re-running with the **same `master_seed`** redraws the *identical* networks.
The per-unit difference

```
Delta = g*_MLE(acc_T = 20000) - g*_MLE(acc_T = 5000)
```

is then a **paired** measurement, cancelling between-network variance entirely. This is what makes
a small subset sufficient: unpaired, resolving 0.01 in ratio would need ~540 realizations
(sigma ~= 0.186 at alpha=1.8); paired, ~25 suffice.

## Recommended configuration

| parameter | value | why |
|---|---|---|
| alphas | **1.0, 1.75, 1.8, 1.85, 1.9, 2.0** | all four pinned values plus both anchors |
| realizations | **1–25** | same networks as the main run (pairing) |
| units | **150** | |
| `mle_acc_T` | **20000** (4x) | see below |
| `master_seed` | **20261102**, unchanged | *required* for pairing |
| everything else | identical to the main run | |

**Why exactly 4x.** `se ~ 1/acc_T`, and each bisection level halves `|MLE|` at the midpoint, so
the stopping depth satisfies `L > log2(s * w_0 / se) - 1`. Quadrupling `acc_T` therefore buys
exactly **two more levels**:

- bracket width 0.019 -> **0.0047** in ratio units (resolves the 1.75–1.9 question)
- bias at alpha=2 falls 3.6% -> 0.9%, making the paired shift (~-2.7% of `g*`, ~0.021 in ratio)
  comfortably measurable at n=25

**Cost.** ~4x per evaluation plus ~2 extra levels ≈ 4.7x per unit; 60.3 units/h -> ~12.8 units/h
-> **≈ 12 h** for 150 units. One overnight run.

## Optional: warm-start the bracket (halves the run)

Each unit's crossing is already known to +/-2%. Rather than re-probing 8 gains from scratch, start
from `[0.95, 1.05] * g*_prev`, confirm the two signs, and bisect deep immediately — ~2 evaluations
instead of 8. That cuts the run to **≈ 7 h** and is reusable for any later refinement pass. Needs a
`--warm-start <units.csv>` path in `find_g_mle` that skips the probe ladder when a prior estimate
is supplied (falling back to full probing if the supplied bracket does not straddle zero).

## Run a pilot first

One 18-unit wave at `acc_T = 20000` (~1.5 h) before committing the full 12 h, to confirm bisection
actually reaches ~5 levels and to measure real per-unit cost. Cost projections in this study have
missed twice (once by 6.6 days, once by 1 h); 1.5 h is cheap insurance.

## Verification

| # | Check | Pass condition |
|---|---|---|
| 1 | Pairing is real | re-run seeds match the main run's `seed` column exactly, 150/150 |
| 2 | Depth increased | median `bisect_iters` rises from 3 to ~5; bracket width ~0.005 |
| 3 | De-quantized | ratio values no longer pile onto 1.025 / 1.125 / 1.0875 |
| 4 | Bias has the predicted sign | paired `Delta` is **negative** (g* moves down as bias shrinks) |
| 5 | Bias is alpha-dependent as predicted | `|Delta|/g*` much larger at alpha=2 than alpha=1 |
| 6 | Plateau question answered | alpha = 1.75–1.9 either separate beyond CI, or are flat at 0.005 resolution |
| 7 | Mass-gradient claim survives | corrected `g*_MLE` at alpha=2 still above the 5% contour |
| 8 | Nothing else moved | `g*_eig` and `g*_eigenmass` per unit identical to the main run (they are `acc_T`-independent) |

Check 8 is a free, strong correctness test: the eigenvalue criteria must come out bit-identical,
since they do not depend on `acc_T` at all. Any difference means the pairing is broken.

## What this delivers

1. An **alpha-resolved bias correction** applicable to all 1350 units without re-running them — so
   the final headline table is the 22 h sweep plus a 7–12 h correction, not a second sweep.
2. A real answer on whether `g*_MLE / g*_eig` is genuinely flat across alpha = 1.75–1.9.
3. A corrected version of the mass-gradient finding (how much spectral mass must escape before
   chaos, as a function of alpha) — currently the most interesting and most bias-exposed result.

## Deferred / out of scope

- Re-measuring all 1350 units at high `acc_T` (would be ~4.7 x 22 h ≈ 4.3 days; the paired
  correction makes it unnecessary).
- `acc_T = 50000` as a third rung to test the `1/acc_T` scaling directly. Worth doing on ~20 units
  only, as a check that the correction extrapolates, if checks 4–5 come out ambiguous.
- Re-examining the `not_mono` units (32.7% -> 4.7% across alpha) at higher `acc_T` to separate
  real periodic windows from convergence wobble. Related, but a separate question from the
  crossing location, and the v2 rate (20.5% overall) is already far below v1's 57% because the
  noise floor is lower.

---

# AMENDMENT (2026-11-09) — scope extended to re-anchor Q1

Status: **verified and ready to launch; not yet run.** Decision taken 2026-11-09 after the Q1 demo
(`q1_dimensionality/v1/results/q1_20261103T171311`, 448 units) and the SVCA speedup (`9809125`).

## Why the scope grew: the Q1 `u` axis is the real casualty

The original plan picked alphas {1.0, 1.75, 1.8, 1.85, 1.9, 2.0} to answer the *plateau* question.
That is no longer the main reason to run it. The Q1 demo anchors its gain axis on `g*_MLE`, and the
`u` coordinate (`g = g*_eig + u*(g*_MLE - g*_eig)`) is **baked in at simulation time**. The bias
therefore distorts the x-axis of every Q1 figure, by an amount that varies with alpha:

| alpha | `g*_MLE/g*_eig` | window width (in `g*_eig`) | bias in `g*_MLE` | **distortion of the `u` axis** |
|---|---|---|---|---|
| 1.0 | 1.49 | 0.49 | ~0.06% | **0.2%** |
| 2.0 | 1.12 | 0.12 | ~3.6% | **33%** |

At alpha=2 the window's upper third is misplaced; at alpha=1 it is essentially exact. Since the
central Q1 claim is *where inside the transition window dimensionality collapses, as a function of
alpha*, that comparison is currently read off a ruler whose alpha=2 end is stretched by a third.
The demo's single most load-bearing number -- `D = 2.6` at alpha=2, measured **exactly at
`g*_MLE`**, the bottom of the U -- sits precisely where the bias is largest, so "at chaos onset"
may really be "just inside chaos".

To serve re-anchoring, the refinement must cover **every alpha and every realization Q1 will use**,
not just the plateau alphas.

## Amended configuration

| parameter | original plan | **amended** | why |
|---|---|---|---|
| alphas | 6 (plateau subset) | **all 9** (`DEFAULT_ALPHAS`) | Q1 re-anchoring needs every alpha |
| realizations | 1–25 | **1–24** | matches the planned full-Q1 realization count |
| units | 150 | **216** | |
| `mle_acc_T` | 20000 | 20000 (unchanged) | 4x; buys exactly two more bisection levels |
| `master_seed` | 20261102 | 20261102 (unchanged) | **required** for pairing |

### Launch command (verified by `--dry-run`: 216 units, `acc_T=20000`, `total_T=20700`)

```
julia --project=. --threads=18 research-new/q2_critical_gain/v2/src/run.jl \
  --mode mle --n-realizations 24 --mle-acc-T 20000 --master-seed 20261102
```

No code changes are required -- every knob is already on the CLI, and `alphas`, `N`, `warmup_T`
(500) and `align_T` (200) all default to exactly the completed run's values.

### TRAP: `--master-seed` is NOT optional

`DEFAULT_MASTER_SEED = 20_261_021` (`v1/src/q2.jl:41`), but the completed run used **20261102**,
supplied on the command line. Omitting the flag does not degrade the pairing -- it destroys it:

```
seed matches Q2 run                       : 216 / 216   (with --master-seed 20261102)
seed matches if the flag is omitted       :   0 / 216
```

Verified 2026-11-09 by reproducing `unit_seed` against the completed run's `units.csv`. This is
plan check #1, and it is now **passed in advance, at zero compute cost** -- the refinement is
guaranteed to redraw the identical 216 networks.

## Amendment: drop the separate pilot, use resume instead

The original plan called for a standalone 18-unit pilot (~1.5 h) before committing. That is now
redundant: `run_sweep_v2` is resumable and writes `units.csv` incrementally, so the **first ~18
units of the real run are the pilot**. Inspect `bisect_iters` and the bracket width after ~1.5 h;
if the depth has not increased as predicted, kill it and nothing is wasted -- those units are
already on disk and a corrected relaunch resumes past them. This removes a 1.5 h serial step
without removing the safeguard it provided.

## Why this comes before the full Q1, not after

Post-SVCA-fix the full Q1 grid (9 alpha x 14 gains x 24 realizations = 3024 units) costs roughly
10-15 h, against 22 h for the Q2 sweep it depends on. Running Q1 first and correcting later would
mean **re-simulating all 3024 units**, because `u` is fixed at simulation time. Running the 216-unit
correction first costs ~17 h once and makes the Q1 run final. Sequence: refinement -> apply the
alpha-resolved correction to all 1350 units -> full Q1 on corrected anchors.
