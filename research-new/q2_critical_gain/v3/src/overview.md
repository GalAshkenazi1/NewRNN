# V3 code — overview

A map of the Q2 v3 code: what changed from v2, and why. For the research rationale see
`research-new/deliberates/` and `research-new/studies/s3_threshold/`.

## The five files

| file | role |
|---|---|
| `q2.jl` | the simulation engine |
| `analysis.jl` | tables: summaries, exclusions, censor-aware medians |
| `plots.jl` | figures |
| `run.jl` | command-line entry |
| `verify.jl` | pre-flight checks |

**v3 is standalone.** It depends on `HeavyRNN` and nothing else in this repo — no `include` of v1
or v2. The shared helpers (`unit_seed`, `draw_W0`, `n_eig_outside`, …) are copied, which costs a
few dozen lines and buys immunity to later edits in the frozen studies. The include chain is
`plots.jl → analysis.jl` and `run.jl / verify.jl → q2.jl`, and the two never meet, so the figure
path does not compile the engine.

---

## What v3 changes

v2 found chaos onset by taking the **first** adjacent pair of probe gains whose exponents went from
`<=0` to `>0`, on the raw sign. Near `g*_eig` the true exponent is ≈0, so its *measured* sign is
convergence noise, and one spurious flip is recorded as onset. Study 3 measured the damage on v2's
own saved probes: **78% of 1350 units move** under a threshold, and the non-monotone count collapses
**230/1350 → 7/1350**.

### 1. Three-way signs

| | |
|---|---|
| chaotic | `mle > +thr` |
| orderly | `mle < -thr` |
| **unresolved** | `\|mle\| <= thr` |

An unresolved probe **abstains**: it is dropped from the sequence, so its resolved neighbours become
adjacent. It must never **veto** a pair. v2's `analysis.jl::crossings(noise_tol)` makes exactly that
mistake — it requires *both* probes of a pair to clear the tolerance — and at `thr = 1e-3` it keeps
**405 of 1350** units where abstention keeps **1338**. Turning that knob up censors the dataset
instead of correcting it.

### 2. Two-sided bisection

Bisecting toward `mle = 0` is impossible under a threshold: every midpoint near the crossing is
unresolved, so the sign test that bisection depends on returns nothing. v3 instead bisects two
predicates that *are* separately monotone:

```
P₋(g) = mle(g) < −thr   →  g_minus = sup{g : P₋}
P₊(g) = mle(g) > +thr   →  g_plus  = inf{g : P₊}

g*_MLE = g_plus                        window = [g_minus, g_plus]
```

The property that makes this work: **an unresolved midpoint is informative for both.** It proves
`g_minus < mid < g_plus`, which splits the band into two independent sub-searches. The search never
stalls.

Midpoints are **geometric** (`sqrt(lo*hi)`) because the probe ladder is geometric and the gains span
65× across α.

### 3. Exclusion

A network whose onset is not defined is flagged, kept in `units.csv`, and filtered at plot time:

| reason | meaning |
|---|---|
| `no_resolved_negative` / `no_resolved_positive` | no resolved point of that sign anywhere, even after extensions |
| `start_multistable` | the sign at the offending gain depends on the **starting state**, not on the gain — see below |
| `non_monotone` | still crosses zero more than once under the resolved rule |
| `bisect_inconsistent` | the bisection contradicted itself — see below |
| `hit_maxiter` | the iteration cap was reached |

`bisect_inconsistent` is the guard that matters. Where the measurement noise approaches `thr` the
predicates are *not* monotone, and a bisection that ignores that converges on a noise artifact with
a spuriously **narrow** band. Finding a resolved-negative above a gain already known not to be
resolved-negative (or the mirror case) is a contradiction, so the unit is excluded rather than
believed. It is hidden non-monotonicity, which is exactly what exclusion is for.

`start_multistable` separates two things that `non_monotone` and `bisect_inconsistent` would
otherwise merge. A network with more than one attractor can give either sign at the same gain,
depending only on where the trajectory starts; measured along a curve that holds the start fixed
this is rare, but a large enough step in gain can still carry the state from one attractor to the
other, and the result looks exactly like a window in gain. So wherever a flip-back survives, its
two gains are re-measured from `n_retest_starts` further starts (`start_split_retest`). Resolved
signs that disagree ⇒ `start_multistable`; signs that all agree ⇒ the original reason stands.

The pilot found both kinds, one each. At α=1.8, r=2, six starts gave λ = −3.26e-3 … −3.38e-3 at
the offending gain — a genuine window. At α=1.25, r=2, six starts gave `+ − − − + −` with λ
spanning 2.5e-2 — one network, one gain, both answers.

Retest measurements are stored under `variant ≥ 1` and are read by nothing else: no ladder, no
bisection, no diagnostic. Turning the retest off cannot move a single reported onset. Columns:
`start_split_tested`, `start_split`, `start_split_detail` (e.g. `0.3767:+---;0.378:++++`).

**Exclusion is decided on the ladder, not the full measured path.** Bisection midpoints can reveal
extra sign changes; if those fed the rule, exclusion would be path-dependent, irreproducible, and no
longer comparable with study 3's count. `n_sign_changes_all` records the full-path count as a
diagnostic only.

---

## Two rules, one run

The primary rule is a **constant `thr = 1e-3`**. Study 1's bootstrap error near the crossing runs
5e-5 (α=2) to 3.7e-4 (α=1), so 1e-3 is roughly the 3-sigma constant, frozen so it cannot drift
between units; study 3 showed the answer is flat across 1e-4 … 1e-2.

The secondary rule is **per-gain**: `thr_i = max(3·se_boot(g_i), 1e-4)`. After the primary bisection
converges, the same interval-splitting search runs again for the secondary rule, **seeded with every
measurement already taken**. Most units need no new evaluations; only those whose `se_boot` band
reaches beyond the constant rule's band do. That costs ~+7% and makes both rules properly bisected,
so `figures/` and `figures_seboot/` are directly comparable.

The two rules **cross over**: `3·se_boot` is ≈7.5e-5 at α=2 (looser than 1e-3) but up to ≈2.7e-3 in
the α=1 tail (stricter). The variant is α-adaptive, not uniformly tighter.

---

## Onset is `g_plus`, and the window is a result

λ(g) does **not** cross zero sharply. It rises to ≈0 from *below* at `g*_eig`, then hugs zero — at
about −5e-5 — across **10–30% of the gain axis**, and only then climbs. The pilot established that
this plateau is real, not noise:

| test | result |
|---|---|
| 4× accumulation (`acc_T` 5000 → 20000) | error bar falls 4× (1.3e-4 → 3.2e-5); **plateau values do not move** |
| a second fixed start | same curve — not start noise |
| saturation fraction | 0 everywhere — not a saturated attractor |

So throughout `[g_minus, g_plus]` the exponent is ≤ 0 and the network is **not chaotic**. The
geometric midpoint of that band would place "chaos onset" at a gain where the system is measurably
not chaotic, so **onset is `g_plus`** — the lowest gain at which λ is resolvably positive, the only
one of the candidates that is actually an onset of chaos. It also tracks study 3's published
numbers to **1.2%**, where the midpoint sits 6.5% below them.

Two consequences:

- **v2's precise-looking `g*_MLE` was false precision.** It reported one point from inside a
  10–30%-wide region where λ ≈ 0, bisected to 0.1%.
- **`[g_minus, g_plus]` is not an error bar.** `g_minus` has median ≈ `0.9925·g*_eig`, i.e. `g*_eig`
  itself, so the window runs from the eigenvalue instability to true chaos onset. Its width is the
  **transition window** — a result, and the quantity the research proposal is about.

`g_star_mle_midpoint` and `g_cross_interp` are kept as columns so either alternative can be
recovered without re-simulating. `interval_source` distinguishes `threshold_limited` (the real
window) from `tolerance_limited` (narrower than `bisect_rel_tol·g*_eig`, so only how hard we looked).
`thr_over_se` is the measurement-reliability number: where it approaches 1 the threshold is no
better than the noise, which is the α=1 tail.

---

## Correctness details that bite

- **Pristine `W0`.** v3 does `rnn.W .= g .* W0`, not v2's in-place `set_gain!` (`W .*= g_new/g_old`).
  In-place rescaling makes a measurement depend on which gains were visited before it, which kills
  bit-exact reproducibility — and with adaptive bisection the visit order is path-dependent.
  `verify.jl` asserts that re-measuring a gain after a detour gives an identical result.
- **The start is seeded by the NETWORK, not by the gain or by the measurement index**:
  `start_seed_for(unit_seed)`. Every gain in a unit is released from the same state, so λ(g) is a
  curve whose points are comparable with each other. v2 drew a fresh start per measurement, and v3
  first reproduced that as `hash((unit_seed, gain))` — order-independent and idempotent, which is
  what a path-dependent bisection needs, but hashing the unit alone has those properties too. The
  gain bought nothing and cost comparability: see `start_multistable` above for what it produced.
- **`record_every` is forced to a multiple of `reorth_every`.** `extract_lyapunov_spectrum` fires its
  snapshot on `n_acc % record_every < steps_since_qr` and `n_acc` advances in whole QR blocks, so a
  non-multiple lands off the boundaries and the recovered block means come out uneven.
  `validate` also requires `acc_T % reorth_every == 0`.
- **`master_seed = 20261102`**, from the published v2 run's CLI — *not* v1/v2's struct default
  `20261021`. The wrong value would measure 1350 different networks with nothing to signal it, so
  every unit asserts its redrawn `rho_W0` against v2's `units.csv` to 1e-10.
- **Resume carries a config fingerprint.** A resume into a directory whose measurement settings
  differ is refused; v2 had no such guard, so a smoke run could pass for finished work.

---

## The figure set

Smaller than v2's 16 on purpose: everything built on `g*_eigenmass` (including the mass gradient)
and every ratio plot is dropped. `g_star_eigenmass` is still computed — it is free from the same
eigendecomposition — just not drawn.

```
critical_gains_{median,mean}.png    g*_eig and g*_MLE vs alpha
delta_{median,mean}.png             g*_MLE - g*_eig
exclusions.png                      stacked counts per alpha, by reason
transition_window.png               the window per network, and thr vs the noise
window_prevalence.png               non-monotone fraction -- ON THE FULL FRAME
mle_curve_examples.png              measured MLE(g) with the +/-thr band, full + zoom
```

**`window_prevalence` and `mle_curve_examples` are built from the UNFILTERED frame.** Non-monotone
units are precisely the ones exclusion removes, so a prevalence computed after filtering reads 0 by
construction — a tautology that would erase the headline (230/1350 → ~7/1350) and with it the direct
answer to the PI's double-crossing question.

---

## Running it

```bash
# pre-flight; free, and checks the Julia rule against study 3's Python on all 1350 v2 ladders
julia --project=. -t 4 research-new/q2_critical_gain/v3/src/verify.jl --full

julia --project=. -t 18 research-new/q2_critical_gain/v3/src/run.jl --dry-run
julia --project=. -t 18 research-new/q2_critical_gain/v3/src/run.jl --n-realizations 2   # pilot
./research-new/q2_critical_gain/v3/launch_v3.sh                                          # full, ~31 h

julia --project=. -e 'include("research-new/q2_critical_gain/v3/src/plots.jl");
    generate_run_figures_v3("DIR"); generate_run_figures_v3("DIR"; rule=:seboot)'
```
