# replots_xticks — the conj/a1-a2 gain figures on a real numeric x-axis

`python3 src/replot_xticks.py [--metric pr_cov_sb] [--agg median|mean|geomean]`  (seconds; reads only, writes only here)

## Why

The existing gain-axis figures (`../figures/dg_M/`, `../figures/dgM_a/`) plot against the ladder
**rung** — an ordinal index labelled `eig x 0.7`, `g*_MLE`, `mle x 1.35`. `plots.jl:93-100` gives the
reason, and it was correct at the time: raw `g` differs ~4× across α and the interpolation
coordinate `u` up to 50× across realizations, so the rung was the only x every realization shared.

What it costs is now measurable (`v_spread_by_rung.csv`, and `figures/why_the_rung_axis_hides_this.png`):

| rung | `v = g/g*_eig` across the 8 realizations |
|---|---|
| `eig x 0.7` | 0.700 → 0.700 |
| `g*_eig` | 1.000 → 1.000 |
| `g*_MLE` | **1.006 → 25.18** |
| `mle x 1.7` | **1.710 → 42.80** |

Every rung at or below `g*_eig` is a fixed multiple of `g*_eig`, so it sits at a single `v`. Every
rung above it is defined off **`g*_MLE`** — the anchor that turned out not to be a property of the
network — and those rungs average together points from 1× to 25× the critical gain under one label.

## What these figures do instead

`x = v = g / g*_eig`, per realization, from that unit's own `g*_eig` (joined from the same Q2 run,
`q2v2_mle_20261102T120953`; the join is exact, 0 of 8064 rows unmatched, and the `g*_eig` rung lands
on `v = 1.0` to 1e-12). Because each realization now sits at its own x, the aggregate cannot come
from `summary.csv`: each panel draws **one faint line per realization plus a bold median**
interpolated onto a common log-`v` grid, with the median drawn only where at least 4 realizations
have coverage. The spread the rung axis concealed is now on the page.

Vertical markers: solid at `v = 1` (`g*_eig`), dotted at `g*_mass(1%)/g*_eig` — the **stretch scale**,
the gain at which 1% of eigenvalues have crossed. Unlike `g*_MLE` it is exact: one eigenvalue solve,
no simulation, no starting state.

| figure | what it shows |
|---|---|
| `why_the_rung_axis_hides_this.png` | the table above, as a figure |
| `dg_M/dg_M_<metric>_M*.png` | D vs `v` at fixed M, faceted by α (8 α cannot be 8 categorical colours) |
| `dgM_a/dgM_a_<metric>_a*.png` | D vs `v` at one α, one curve per M (ordinal ramp, capped at 6 steps) |
| `stretch_collapse_<metric>_M2000.png` | **the result** — see below |

## The one result in here

`stretch_collapse_*` asks whether the α-dependence survives rescaling the gain by each network's own
stretch scale, `(v−1)/(stretch−1)`. This is drawn as a question rather than adopted as the axis, on
purpose: the stretch is itself strongly α-dependent (1.39 at α=1 vs 1.02 at α=2), so normalising by
it would divide out part of the effect being measured.

**The curves do not collapse.** Rescaling leaves them at least as spread out as before. So the
α-dependence of dimensionality is **not** accounted for by the spread of the spectral edge — there
is something beyond the spectrum, which is the interesting answer and the one that leaves Q1 with
content.

## A note on the axis choice

Sampling and plotting are separate decisions. For **plotting**, `v = g/g*_eig` normalises nothing
and hides nothing. For **placing future gains to simulate**, a second anchor is still wanted so the
grid stretches with α — and there `g*_mass(p)` replaces `g*_MLE`. You can always re-plot; you can
never re-sample.

## A note on the x-range

97.4% of all points sit at `v <= 2.3`. The tail past it belongs to **three alpha = 1
realizations** (one reaching `v = 42.8`), and it is there because the gains were *placed* using the
`g*_MLE` ladder: when `g*_MLE` was badly misplaced, that realization's upper rungs land far out in
`v`. Letting matplotlib autoscale to them squeezed every curve into the left third of the panel.

The axis is now clamped (`vlim()` / `nice_log_x(..., lim=True)`):

- **faceted figures** (`dg_M/`) share one range, out to where half the realizations still have
  data. Shared on purpose — the point of faceting by alpha is that the panels are comparable.
  Panels whose realizations continue past the edge say so in the corner.
- **single-alpha figures** (`dgM_a/`, `stretch_collapse`) plot medians only, so the range is fitted
  to the drawn curves, with the `g*_mass` marker kept on screen.

Nothing is dropped from the analysis — only from the view, and only where the figure says so.

**One artifact this leaves visible, at alpha = 1 especially:** the bold median is taken over
whichever realizations have coverage at that `v` (minimum 4). Where a realization drops out the
median steps discontinuously — the near-vertical jump around `v = 1.95` in `dgM_a_*_a1p0.png` is
that, not a feature of the data. Requiring all 8 realizations would remove it at the cost of
stopping every alpha = 1 curve at `v = 1.76`.

## Three versions of the bold curve

`--agg` chooses how the 8 realizations are combined, and each writes its own tree so they sit side
by side rather than overwriting each other:

| flag | output | what the bold line means |
|---|---|---|
| `--agg median` (default) | `figures/` | the typical network |
| `--agg mean` | `figures_mean/` | the arithmetic average |
| `--agg geomean` | `figures_geomean/` | average of log D — the mean that matches a log y-axis |

**This is a real choice, not formatting.** At the same gain the realizations differ by up to 37x,
and the three answers differ by up to 2.2x.

The diagnostic that settles it is how many of the 8 realizations fall *below* the bold line at the
dip. A balanced curve has 4 of 8; a curve with 7 of 8 below it describes no network in the sample:

| alpha | mean | below | geomean | below | median | below | biggest realization vs the rest |
|---|---|---|---|---|---|---|---|
| 1.0  | 8.15 | 5/8 | 7.49 | 5/8 | 7.11 | 4/8 | 1.9x |
| 1.5  | 4.97 | 5/8 | 4.58 | 5/8 | 4.14 | 4/8 | 2.4x |
| 1.75 | 3.43 | 5/8 | 2.95 | 4/8 | 3.16 | 4/8 | 2.5x |
| 1.8  | 3.12 | 5/8 | 2.81 | 4/8 | 2.81 | 4/8 | 2.4x |
| 1.85 | 3.57 | **7/8** | 3.09 | 4/8 | 2.92 | 4/8 | 3.6x |
| 1.9  | 2.81 | 5/8 | 2.78 | 4/8 | 2.72 | 4/8 | 1.3x |
| 1.95 | 5.44 | **7/8** | 3.28 | 6/8 | 2.45 | 4/8 | **10.7x** |
| 2.0  | 2.20 | 2/8 | 2.13 | 1/8 | 2.27 | 4/8 | 1.3x |

At alpha = 1.95 one realization's dip is **10.7x** the others, which drags the mean to 5.44 while
seven of the eight networks sit at or below 3. In `figures_mean/dg_M/dg_M_pr_cov_sb_M2000.png` you
can see the bold line floating above nearly all the faint ones in that panel.

So: **median for "what does a network do"** (and it is what the writeup should quote), **mean only
for an ensemble total**, and **geomean if an average is wanted on these log axes** — it is also the
quantity the task-3 variance split is built on, so it is the consistent choice if the two are
reported together.
