# Stage 4 — plots

Corpus-agnostic figures. Anything that hard-codes one corpus's families or parameters
belongs in that study, not here.

**Consumes** `results/metrics/<corpus>/<set>/values.csv`, `results/pcs/<corpus>/`, and
`results/data/<corpus>/index.csv` for the per-recording join (gain, rung label, `u`).

**Produces** `results/plots/<corpus>/<topic>/`. This is the only tree a figure may write to.

**Run**

```bash
python3 research/pipeline/plots/plot_pr.py results/metrics/levy_n3000/covPR --M 3000
python3 research/pipeline/plots/plot_scale_dep.py results/metrics/levy_n3000/scaleDep
python3 research/pipeline/plots/plot_corr_slope.py results/metrics/levy_n3000/scaleDep --m 1024
```

`--axis alpha|family|quad` selects the series axis; see `research/common/series_axis.py`,
which is the one place that knows which corpus is being drawn.

## Conventions these figures hold to

- **Autonomous and driven are never pooled.** Below `g*_eig` an autonomous network has no
  activity and a driven one does; averaging them mixes a measurement with a non-measurement.
- **The x axis is `u = (g − g*_eig)/(g*_MLE − g*_eig)`** when families are compared, because
  `g*_eig` varies by more than a factor of two across families and a shared raw-gain axis
  compares networks at unrelated points in their own transitions.
- **NaN is kept and flagged, never dropped silently.** A figure that drops it cannot
  distinguish "collapsed" from "never computed". Where a line crosses a gap, say so.
- **Read the variance fraction before the shape.** A round blob holding 1% of the variance
  is a shadow of a high-dimensional cloud, not a sphere.
