# MLE crossing diagnostics

Post-hoc analysis of the saved probe curves (`<run>/probes/probe_a<alpha>_r<r>.npz`,
written for every unit when `save_spectra=true`). **No new simulation is needed** — these
scripts read `probe_gains`, `probe_mles`, `probe_ses` from disk.

| script | what it answers |
|---|---|
| `classify.py` | splits `not_mono` flags into genuine non-monotonicity vs noise-level sign flips |
| `lastcross.py` | compares the reported (first) crossing against the last crossing into the chaotic tail |
| `plot_mle_curves.py` | MLE(g) small multiples: genuine non-monotonic units, and noise-flagged ones |
| `plot_misplaced.py` | the alpha=1 units whose reported `g*_MLE` is provably not chaos onset |

Run from the repo root, e.g. `python3 research-new/q2_critical_gain/v2/diagnostics/lastcross.py`.
Pass a run directory name as argv[1] to target a different run (default: the acc_T=20000 refinement).

## The finding

`find_g_mle` (`src/q2.jl:271-273`) takes the **first** bracket where `pm[i] <= 0 < pm[i+1]`,
using raw signs and ignoring `mle_se`. Near `g*_eig` the true exponent is ~0, so its measured
sign is set by convergence noise. A spurious flip there is recorded as chaos onset even when
the exponent is decisively negative (many sigma) at much larger gains.

Measured on the completed 1350-unit run: **11.6% of units** have a resolved-negative probe
*above* their reported `g*_MLE` (30.0% at alpha=1.0, falling monotonically to 4.0% at alpha=2.0).

Two consequences, both concentrated at low alpha:

- `g*_MLE / g*_eig` median: alpha=1.0 **1.479 -> 1.750**, alpha=1.75 **1.125 -> 1.350**;
  alpha >= 1.8 unchanged. The published "1.49 falling to 1.12" becomes "1.75 falling to 1.125" —
  the qualitative claim strengthens, the numbers move.
- `g*_MLE / g*_eigenmass` median range: published **0.99-1.09** -> **1.04-1.28**, with alpha=1.0
  moving 1.070 -> 1.281. The "eigen-mass criterion essentially IS chaos onset" claim holds for
  light tails but weakens materially at alpha=1.

Separately, of 37 units flagged `not_mono` in the refinement run, only **4** are genuinely
non-monotonic (a resolved positive exponent followed by a resolved negative one); the other 33
are noise-level flips.

## What the error bars are (and why the finding does not depend on them)

`mle_se` is **not** a sampling standard error. `mle_with_se` (`src/q2.jl:203-214`) defines it as the
standard deviation of the *running* Lyapunov estimate over the final half of the accumulation
window — a convergence/drift proxy, as its own docstring states. There is no sampling
distribution behind it, so "2 sigma" here is a heuristic threshold, not a 95% statement, and
ratios like `MLE/se` must not be read as significance. In particular, when the trajectory settles
onto a fixed point or limit cycle the running estimate stops moving and `se` collapses (values of
8e-8 and even 3e-10 occur), which inflates `MLE/se` without any statistical meaning.

It is plotted because it is exactly what `bisect_stop_at_noise` compares `|MLE|` against — it is
the algorithm's own noise floor, made visible.

The headline result is independent of it. Re-running the "resolved negative probe above the
reported crossing" count with **se-free absolute thresholds** on the 1350-unit run:

| criterion | overall | alpha=1.0 | alpha=2.0 |
|---|---|---|---|
| `MLE < -2*se` | 11.6% | 30.0% | 4.0% |
| `MLE < -1e-4` | 12.7% | 32.7% | 2.7% |
| `MLE < -1e-3` | 9.3% | **30.0%** | 0.0% |
| `MLE < -1e-2` | 7.0% | 24.0% | 0.0% |

alpha=1.0 sits at 24-33% under every criterion. The se-free thresholds also sharpen the
alpha-dependence: at alpha=2.0 the few flagged units are marginal (they vanish below -1e-3),
whereas the alpha=1.0 cases are deep.

## Caveat

The "last crossing" here is a probe-bracket midpoint on an 8-point ladder, so it is a coarse
estimate, not a bisected value. Correcting properly means re-bisecting on the last crossing
with a significance-aware sign test (require `|MLE| > Z*se` before accepting a sign), not
re-reading these numbers as final.
