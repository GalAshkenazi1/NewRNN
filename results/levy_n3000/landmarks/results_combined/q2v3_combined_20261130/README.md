# Q2 v3 — combined run

**DERIVED, NOT SIMULATED.** Built by `tools/combine_q2.jl` on 2026-11-30 18:34. `units.csv` and `eigen_curve.csv` are concatenations of the runs below; `probes/` are symlinks into them. The sources are never written to, so deleting this directory loses nothing — rebuild with:

```
julia --project=. tools/combine_q2.jl --all
```

There is deliberately **no `state.json`** here: that file is a resume ledger written only by a run that actually simulated, and its absence is how a derived directory is told from a measured one.

| source | alphas | units |
|---|---|---|
| `../../results/q2v3_20261118T162235` | 1.0, 1.25, 1.5, 1.75, 1.8, 1.85, 1.9, 1.95, 2.0 | 1350 |
| `../../results_alpha_fill/q2v3_20261123T201603` | 1.05, 1.1, 1.15, 1.2, 1.375, 1.625 | 900 |
| `../../results_alpha_fill2/q2v3_20261125T144643` | 1.3, 1.35, 1.4, 1.45, 1.55, 1.6, 1.65, 1.7 | 1200 |

**The merge is asserted, not assumed.** Every config key except `alphas`, `output_root` and per-run bookkeeping must match across sources, and the alpha sets must be disjoint; otherwise the build raises. Probe filenames are keyed on alpha, so the symlinks cannot collide.

- alphas: 23 — 1.0, 1.05, 1.1, 1.15, 1.2, 1.25, 1.3, 1.35, 1.375, 1.4, 1.45, 1.5, 1.55, 1.6, 1.625, 1.65, 1.7, 1.75, 1.8, 1.85, 1.9, 1.95, 2.0
- units: 3450
- eigen_curve rows: 1380000
- probe symlinks: 3450
