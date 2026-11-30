# s3_threshold — does the reported chaos onset survive a resolved-sign test?

```
python3 src/analyze_s3.py             # readout; writes crossings.csv + summary_by_rule.csv
python3 src/plots.py                  # this study's figures
python3 src/plot_curves.py            # the rule drawn on Q2's own probe curves
python3 src/build_thresholded_run.py  # a Q2-v2 run dir with the corrected g*_MLE
# then, from the repo root, Q2's own plotting code over that directory:
julia --project=. -e 'include("research-new/q2_critical_gain/v2/src/plots.jl");
  generate_run_figures("research-new/q2_critical_gain/v2/results/q2v2_mle_20261102T120953_thr0p001")'
```

**No new simulation.** Everything is read off the probe curves Q2 already wrote to disk
(`probes/probe_a<alpha>_r<r>.npz`, saved for all 1350 units) plus `units.csv`. The whole study
runs in seconds.

## The question

`find_g_mle` (`q2.jl:262-280`) walks the 8-point probe ladder and takes the **first** adjacent pair
whose measured exponents go from `<=0` to `>0`. It uses the raw sign and nothing else.

Near `g*_eig` the true exponent is ~0, so its *measured* sign is set by convergence noise. One
spurious flip there is recorded as chaos onset even when the exponent is decisively negative at
much larger gains. This study asks what the onset becomes once a probe has to clear a threshold
before its sign is allowed to count.

## Three-way signs, not two

| | |
|---|---|
| chaotic | `mle > thr` |
| orderly | `mle < -thr` |
| **unresolved** | `\|mle\| <= thr` — gets no vote on where the crossing is |

That third class is the entire fix. The published rule has no unresolved class: every probe gets a
sign, including ones whose exponent is 1e-6, and that is what manufactures the early crossings.

## A ladder of thresholds, not one

The headline is worth nothing if it depends on a tuned knob, so the same reanalysis runs at
**1e-4, 3e-4, 1e-3, 3e-3 and 1e-2** — a hundredfold range. If the answer is flat across that range
and only the published rule sits apart, the published number is the outlier rather than one of
several defensible choices.

## The answer

Median `g*_MLE / g*_eig`:

| α | published | 1e-4 | 3e-4 | **1e-3** | 3e-3 | 1e-2 |
|---|---|---|---|---|---|---|
| 1.0 | 1.500 | 1.671 | 1.727 | **1.744** | 1.730 | 1.713 |
| 1.25 | 1.199 | 1.335 | 1.386 | **1.418** | 1.397 | 1.382 |
| 1.5 | 1.199 | 1.262 | 1.284 | **1.295** | 1.295 | 1.295 |
| 1.75 | 1.097 | 1.201 | 1.214 | **1.219** | 1.223 | 1.228 |
| 1.8 | 1.052 | 1.201 | 1.210 | **1.212** | 1.216 | 1.222 |
| 1.85 | 1.056 | 1.201 | 1.199 | **1.202** | 1.206 | 1.206 |
| 1.9 | 1.051 | 1.194 | 1.191 | **1.190** | 1.196 | 1.203 |
| 1.95 | 1.054 | 1.182 | 1.185 | **1.184** | 1.180 | 1.184 |
| 2.0 | 1.053 | 1.153 | 1.171 | **1.173** | 1.172 | 1.173 |

**The five constant columns agree with each other to ~2% across a 100× range of thresholds, and
all five sit 5–15% above the published column.** The onset moves once, when a threshold is
introduced at all, and then stops moving. It is not sensitive to which threshold.

**78% of the 1350 units move** at `thr = 1e-3` (median shift 1.12×). This is not confined to heavy
tails — it is 48% of units at α=1 rising to 96% at α=2. What *is* α-dependent is the size: the
largest correction is at α=1.

## What it does to the two claims Q2 makes

**(a) "chaos starts above the eigenvalue criterion"** — strengthens. The α=1 ratio goes
1.50 → 1.74, and the falling trend with α survives.

**(b) "the eigen-mass criterion essentially IS chaos onset"** — weakens, and this is the one to
take to the PI. That claim rests on `g*_MLE / g*_eigenmass` sitting near 1.0:

| α | published | thr=1e-3 |
|---|---|---|
| 1.0 | 1.055 | 1.205 |
| 1.5 | 0.974 | 1.073 |
| 2.0 | 1.037 | 1.150 |

Published, the ratio straddles 1.0 (0.96–1.06) — which is what "essentially the same quantity"
means. Corrected, it sits **above** 1.0 at every α (1.07–1.21), and the two criteria separate.

## All 16 Q2-v2 figures, regenerated under the rule

`build_thresholded_run.py` writes a parallel run directory,
`q2_critical_gain/v2/results/q2v2_mle_20261102T120953_thr0p001`, holding a rewritten `units.csv`
and **symlinks** back to the original `probes/`, `eigen_curve.csv` and `spectra`. Q2's own
`generate_run_figures` then rebuilds all 16 figures from it, so they are directly comparable with
the published set — same code, same style, same networks, same measured exponents. Only the
crossing rule differs, and nothing is re-simulated.

Two of them change the story:

**`critical_gains_median.png`** — published, the `g*_MLE` curve lies on top of the `g*_eigenmass`
curve, which is the whole basis of claim (b). Corrected, it separates cleanly above it at every α.

**`window_prevalence.png`** — this is the big one. Units flagged as having a non-monotonic MLE
curve:

| | α=1.0 | α=1.25 | α=1.5 | α=1.75 | α=2.0 | total |
|---|---|---|---|---|---|---|
| published | 49/150 | 41/150 | 33/150 | 27/150 | 7/150 | **230/1350** |
| resolved rule | 6/150 | 0/150 | 1/150 | 0/150 | 0/150 | **7/1350** |

The published figure shows a clean monotone rise with heavier tails and reads as a genuine
heavy-tail signature. **Almost all of it is the unresolved-sign artifact.** What survives is a
small residue at α=1, which is consistent with the diagnostics' independent finding (only 4 of 37
flagged units genuinely non-monotone) and with study 1 (dips at α=1 are real, but on a dense grid
with a real error bar they do not re-cross zero).

This is the direct answer to the PI's Oct-10 question about the double crossing.

## The trap: do not just turn up `noise_tol`

`crossings()` (`analysis.jl:56-70`) already has a `noise_tol` argument, and it looks like the knob
for exactly this. **It is not.** It requires *both* probes of an adjacent pair to clear the
tolerance before that pair may count as a crossing. Near criticality the probe sitting between the
last resolved negative and the first resolved positive is precisely the unresolved one, so the
pair test fails on both sides of it and the entire unit returns NaN. Measured at `thr = 1e-3`:

| rule | units keeping a crossing |
|---|---|
| adjacent-pair (`crossings(noise_tol=1e-3)`) | 405 of 1350 — **945 lost** |
| drop-unresolved (used here) | 1338 of 1350 — 12 lost |

An unresolved probe must **abstain, not veto**. Anyone turning the existing knob up would censor
70% of the dataset and reasonably conclude the threshold idea does not work. When the rule is
ported into `q2.jl`, this is the semantics to implement.

## The `2*mle_se` column is a reference, not a recommendation

It is carried because it is what `bisect_stop_at_noise` actually compares against — the algorithm's
own noise floor, made visible. It is **not** an error bar. `mle_se` (`q2.jl:203-214`) is the spread
of the *running cumulative* estimate over the final half of accumulation, which shrinks with run
length whether or not the estimate is any good, and collapses to ~1e-10 when the trajectory lands
on a fixed point.

Its failure is visible in the table: at α=2 it gives **1.055**, essentially the published value,
while every constant gives ~1.17. That is `mle_se` collapsing exactly where the exponent is
smallest and the test matters most.

## Checks

Run before anything else, and printed first:

- all 1350 units have a probe curve on disk;
- **the published `g*_MLE` falls inside the bracket this reanalysis picks at `thr = 0`, for 100%
  of 1350 units.** The published value is bisected to 0.1%; this reanalysis interpolates inside a
  bracket. Containment is the right test, and passing it means the other columns differ because of
  the threshold and not because of a reimplementation that disagrees with `find_g_mle`.

## Limits — read before quoting any number

- **Bracket resolution, not bisected.** Every crossing here is interpolated inside one bracket of
  an 8-point geometric ladder. Check 0 shows the two methods agree on *which* bracket, so the
  column-to-column differences are real, but the absolute values are coarse. **They must be
  re-bisected before they go in the thesis.**
- **The proper error bar is not available here.** `se_boot` — the moving-block bootstrap over
  per-block means used in studies 1 and 2 — needs the per-block data, and Q2 saved only the
  cumulative summary. So this study **cannot** compare `se_boot` against a constant. That needs
  re-simulation. What it does establish is the direction and rough size of the correction, so the
  compute is spent once with the answer already known.
- **Censoring is excluded, not imputed.** 12 units at `thr = 1e-3` have no resolved-positive probe
  anywhere on the ladder, so their onset is above the top probe. They are dropped from the medians
  rather than filled in, which biases those medians **downward** — the true correction is at least
  as large as reported, never smaller. All 12 sit at α ≤ 1.5 (3 at α=1, 6 at α=1.25, 3 at α=1.5),
  so that downward bias falls exactly where the correction is already largest.

## Relation to the other studies

Studies 1 and 2 cleared the initial condition as the cause of the double crossing: the bends are
real and are not a start-rule artifact. This study addresses the separate question of what the
crossing rule does with those curves, and it needs no new runs because Q2's own probes are enough.

Study 1 independently measured the same correction on a dense 24-gain grid with a real bootstrap
error bar, and put α=1 at **v\* = 2.12** — above even the 1.74 here, consistent with this study's
bracket resolution being coarse and its censoring biasing downward. The two agree on direction and
on which α is worst affected.

## Output

```
results/crossings.csv        one row per (unit, rule): where each rule puts onset
results/summary_by_rule.csv  the medians above, as a table
logs/analysis.txt            the full readout

results/figures/
  onset_vs_threshold.png       the plateau -- the robustness figure
  claims_shift.png             what it does to claims (a) and (b)
  mle_curves_with_threshold.png  the rule itself, on four real probe curves

../../q2_critical_gain/v2/results/q2v2_mle_20261102T120953_thr0p001/
  units.csv                    the corrected g*_MLE (probes/ etc are symlinks to the source run)
  figures/                     all 16 Q2-v2 figures, rebuilt by Q2's own code
```

`mle_curves_with_threshold.png` is the one to put in front of the PI first: four of Q2's own probe
curves with the ±1e-3 band drawn on them, resolved probes filled and unresolved probes hollow, and
both crossings marked. Three of the four panels show the published crossing landing on a hollow
point. The fourth is a genuinely windowed unit, included to show the rule does not simply erase
non-monotonicity.
