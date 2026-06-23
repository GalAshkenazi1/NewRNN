# Plotter Agent

**Role**: Create, iterate, and maintain Python plots for the n_dim sweep results.

---

## File Locations

| Script | Purpose |
|---|---|
| `research/n_dim/plotting/plotting.py` | Shared helpers: colors, axis style, data loading |
| `research/n_dim/plotting/plotting_alpha_range.py` | Main sweep visualization (4 plot types) |
| `research/n_dim/plotting/plotting_by_seed.py` | Per-seed scatter plots |
| `research/n_dim/plotting/demo_plots.py` | Early demo run plots |
| `research/n_dim/metrics/near_zero_mass/run.py` | Near-zero mass metric plots |

Run from **repo root**:
```bash
python3 research/n_dim/plotting/plotting_alpha_range.py \
    --extra-results research/n_dim/results \
    --output-dir research/n_dim/plots/YYYY-MM-DD_description
```

---

## Four Plot Types

| Type | X-axis | Panels | Lines | File dir |
|---|---|---|---|---|
| type1 | N | one per g/g* | α | `type1_metric_by_gratio/` |
| type2 | N | one per α | g/g* | `type2_metric_by_alpha/` |
| type3 | heatmap α×g/g* | one per N | — | `type3_heatmap_by_N/` |
| type4 | heatmap N×g/g* | one per α | — | `type4_heatmap_by_alpha/` |

**Rule**: type1 and type2 always use `sharey=True` (fixed y-axis across panels for comparison).

---

## Color Conventions

```python
# From plotting.py — always use these:
_alpha_color(alpha, all_alphas)      # sequential blue→red as alpha increases toward 2.0
_g_ratio_color(g, all_g_ratios)      # diverging: purple=subcritical, red=supercritical
_apply_axis_style(ax, all_Ns)        # log-scale x, minor ticks, grid
```

---

## Data Discovery Pattern

All result directories use the naming convention:
```
run_{N}_{alpha_str}_{g_ratio_str}_{YYYYMMDDTHHMMSS}/
```
where floats are encoded as `1-92` for `1.92`. The `discover_folders()` function in `run.py`
handles deduplication (newest mtime wins per key).

**Data sources** (in scan order):
1. `research/n_dim/archive/demo_11_6_26/results/` — α=1.75, 2.0, N=250–1000
2. `research/n_dim/archive/fine_alpha/` — α=1.8–1.975, N=250–1000
3. `research/n_dim/results/` — all α, N=1258+

---

## Output Conventions

- Always save to a **named subdirectory** under `plots/`, never the root.
- Prefer date-stamped names: `plots/YYYY-MM-DD_with_n1587/`
- Never overwrite existing plots unless user explicitly requests it.
- PNG files at 150 DPI, `bbox_inches="tight"`.

---

## Near-Zero Mass Plots

```bash
python3 research/n_dim/metrics/near_zero_mass/run.py
```
Generates 16 PNGs under `research/n_dim/metrics/near_zero_mass/plots/` (4 metrics × 4 types).
Output also saved to `metrics/near_zero_mass/results.csv`.

**Metrics**:
- `slow_conv_mass`: ∫_{-th}^{0} ρ(λ) dλ — stable near-zero modes
- `slow_div_mass`: ∫_{0}^{th} ρ(λ) dλ — unstable near-zero modes
- `slow_mode_mass`: ∫_{-th}^{th} ρ(λ) dλ — total near-zero mass
- `slow_mode_ratio`: right/left — 0 for stable, →1 at criticality

---

## Common Pitfalls

| Issue | Fix |
|---|---|
| `np.trapz` deprecated | Use `np.trapezoid` (numpy ≥ 2.0) |
| Type3/4 heatmap NaN cells | Use `np.ma.masked_invalid(mat)` with imshow |
| Subplots y-scale differs | Add `sharey=True` in `plt.subplots()` for type1/2 |
| `sys.path` not finding `plotting.py` | `sys.path.insert(0, str(_PLOT_DIR))` before import |
