# Plan: Q2 — MLE-based vs eigenvalue-based critical gain

## Context

The thesis needs a definition of "critical gain", and there are two candidates describing two
*different* transitions:

- **Eigenvalue / fixed-point instability** — the gain at which the first eigenvalue of the
  Jacobian at `x = 0` leaves the unit circle. For `x_{t+1} = tanh(Wx)` the Jacobian at the origin
  is exactly `W = g·W₀`, so this is `g*_eig = 1/ρ(W₀)`.
- **MLE / onset of chaos** — the gain at which the largest Lyapunov exponent crosses 0.

For Gaussian weights these should nearly coincide (the MLE at the fixed point *is* `log ρ`). For
Lévy weights they may not: a few outlier eigenvalues can destabilise the fixed point while the
bulk stays inside, so the system can leave the fixed point without becoming chaotic — Xie et al.'s
"slow transition to low-dimensional chaos". Measuring the gap is Q2, and it decides which gain (or
both) the rest of the thesis calibrates against.

**Deliverable:** per α, a plot against gain with two curves on one axis — *number of Lyapunov
exponents > 0* and *number of eigenvalues outside the unit circle* — with both transitions marked.

**Prior art gap (checked):** `research-old/weights_eigen/` already asked this question but counted
`Re(λ) > 1` — a half-plane, not the unit circle — pooled across trials as a percentage. For a
discrete map the correct boundary is `|λ| = 1`, so this study is not a repeat; it fixes the
criterion and adds the Lyapunov side, which no prior script computes (`near_zero_mass/` has KDE
masses but no positive-exponent count or zero-crossing locator).

## Two facts that drive the design

1. **The eigenvalue curve is free.** `eigvals(g·W₀) = g·eigvals(W₀)`, so compute `eigvals(W₀)`
   **once** per realization and every gain is `count(|λ| > 1/g)`. Only the Lyapunov side costs.
2. **Scale convention.** `make_symmetric_stable_sampler` yields `Var = 2σ²`, so `ρ(W₀)|_{g=1} = √2`
   at α=2 (⇒ `g*_eig = 0.707`, matching `predict_critical_gain`'s 0.70729). But
   `make_gaussian_sampler` uses `σ = g/√N` (⇒ `g* = 1`), differing by exactly √2. **α = 2 must come
   from the stable sampler**, or the α-sweep breaks continuity at its own endpoint.

## Experiment design

- **α** (wide + dense near 2, as requested): `1.0, 1.25, 1.5, 1.75, 1.8, 1.85, 1.9, 1.95, 2.0` (9).
- **Gain axis — raw `g`, on a grid shared by every realization of that α** (so the two curves can
  be averaged across realizations at each `g`). The grid is *placed* per α, since `g*` spans ~50×
  across α: draw 3 pilot `W₀` for that α, take `g_anchor = 1/mean(ρ(W₀))` (the mean eigenvalue
  transition), then use ≈30 points over `g_anchor × [0.5, 3.0]`, denser in `×[0.8, 1.6]` where the
  action is (the archived dense scan suggests low α needs up to ~2.7× to cross). The grid is in
  real gain units and is recorded in the config.
  - Each realization keeps its *own* `ρ(W₀)`, so its eigenvalue curve steps at its own `g*_eig`
    rather than at a shared point — the spread across realizations is real signal, and the mean
    curve plus SEM band shows it honestly.
- **N = 2000**, matching the proposal's preliminary runs. `k = N` (full spectrum — we must count
  *all* positive exponents, not just the top few).
- **8 realizations** per (α, gain); fresh `W₀` per realization, `set_gain!` to walk the gain grid
  on the *same* `W₀` (no redraw), so both curves describe one network.
- **T**: 500 warmup + 200 Q-alignment (LYAP-1) + 2000 accumulation steps.

## Compute budget (measured, not guessed)

Measured here (20 cores, 125 GB, BLAS pinned to 1 thread): `N=400,k=400 → 7.33 ms/step`;
`N=800,k=800 → 49.65 ms/step` (≈ N^2.8). Extrapolated **N=2000, k=N → ≈0.63 s/step**.

```
per run      2000 acc-steps × 0.63 s        ≈ 21 min
runs         9 α × 30 gains × 8 realizations = 2160
total        2160 × 1252 s                  ≈ 2.7e6 core-seconds
wall (18 thr)                               ≈ 42 hours
memory       ~160 MB/task × 18              ≈ 2.9 GB   (fine)
```
Comfortably inside 3 days with margin. Levers if it must shrink: fewer realizations (counts
self-average as N grows), or `k < N` (cost is ∝ k — `k = N/4` measured ~7× faster) at the price of
undercounting positives at high gain.

**A calibration step runs first**: time one (α, gain) run at the real N and print the projected
total, so the full sweep is launched with a measured ETA rather than this estimate.

## Files (3)

```
research-new/q2_critical_gain/
  q2.jl      # constants + config, eigen counts, Lyapunov counts, resumable sweep, all output
  plots.jl   # the figures
  run.jl     # CLI: --calibrate | --sweep | --plot
```

Reuses from the package: `make_symmetric_stable_sampler`, `RNN`, `set_gain!` (rescales the same
W₀ without redrawing, `src/weights.jl:139`), `extract_lyapunov_spectrum(...; k=N, align_T=...)`,
and `plot_mle_transition` (`src/visualization.jl:52`) as the template for a gain-sweep figure with
marked transitions.

## Outputs — make a 2-day run re-analysable

Per sweep, in `research-new/q2_critical_gain/results/q2_<timestamp>/`:
- **`config.json`** — full config + provenance (git SHA, Julia version, threads).
- **`counts.csv`** — the main table, one row per (α, realization, g): `alpha, realization, seed,
  rho_W0, g_star_eig, g, n_lyap_positive, n_eig_outside, mle, ks_entropy, d_ky`.
- **`transitions.csv`** — **one row per (α, realization)**, the input to the delta figure, keeping
  the two transition **gain values themselves**, matched within the realization:
  `alpha, realization, seed, rho_W0, g_star_eig` (exact, `1/ρ(W₀)`), `g_star_mle` (interpolated MLE
  zero crossing, not just the first grid point), `g_star_theory` (`predict_critical_gain`),
  **`delta = g_star_mle − g_star_eig`**, and `ratio = g_star_mle / g_star_eig`.
  - Because both gains are stored **as a matched pair per realization** (never only their
    difference), later pairwise plots are possible without re-running: a scatter of `g*_MLE` vs
    `g*_eig` with the identity line, paired/slope plots connecting the two gains per realization,
    or paired statistics across realizations.
  - Deltas are computed **per realization and only then averaged** per α, so the mean and SEM are
    over realization-level deltas.
- **The gain grid itself** is stored both in `config.json` (the exact per-α `g` vector) and as the
  `g` column of every `counts.csv` row, so every curve can be reconstructed or re-binned later.
- **`summary.csv`** — per (α, g): mean and **standard error** across realizations for both counts.
- **`spectra/`** — **the full Lyapunov spectrum of every run** (≈35 MB total at these sizes) and
  `eigvals(W₀)` per realization (~2 MB). This is the key decision: it makes the expensive sweep
  reusable, so thresholds, slow-mode mass, `D_KY` or `h_KS` can be recomputed later without
  re-running two days of compute.

## Plot spec

**Main figures — one plot per α** (no cross-α overlays):
- x = **raw gain `g`**; y = **one shared count axis (0..N)**.
- Two series: `#λ > 0` (Lyapunov) and `#|eig| > 1` (eigenvalues), each the **mean over
  realizations** with a **±1 standard error** band/lines.
- Both transitions marked with vertical lines: mean `g*_eig` and mean `g*_MLE` (each ± SEM),
  plus `g*_theory` (`predict_critical_gain`) as a reference.

**Delta figure — the one that answers Q2:** `delta(α) = g*_MLE − g*_eig` vs α, where each
realization contributes its own delta and the plotted point is the **mean over that α's
realizations, with SEM**. The companion ratio `g*_MLE / g*_eig` is written to the same table and
can be plotted alongside — being dimensionless it stays comparable across α, which the absolute
delta does not (raw `g*` differs ~50× between α=1 and α=2).

## Resumability (a multi-day run needs it)

Adopting the pattern from `research-old/n_dim/sweeps/run_big_n_2000_sweep.jl`: a JSON state file
keyed by `(alpha, realization)` with `status/attempts/elapsed`, written atomically (tmp + `mv`)
under a lock; a resume filter that skips completed work; per-condition `try/catch` that records the
error and continues; incremental CSV append flushed per realization; and a live progress line with
an ETA. A crash or a reboot then costs one condition, not the run.

## Verification

1. **Calibration** (`--calibrate`): one condition at the real N, printing measured ms/step and the
   projected wall time, before committing to the sweep.
2. **α = 2 sanity**: `ρ(W₀) ≈ √2` and `g*_eig ≈ 0.707`, agreeing with `predict_critical_gain` —
   confirms the scale convention is handled correctly.
3. **Transition consistency**: at `g_ratio = 1` the eigenvalue count must step from 0 to 1 *by
   construction* — a direct correctness check on the counting code.
4. **Smoke sweep** at N=200, 2 α, 6 gains, 2 realizations (seconds) to validate the whole path —
   tables, spectra files, plots, resume — before the long run.
5. **Resume test**: interrupt the smoke sweep, re-launch, confirm it skips finished conditions and
   the final tables are identical.
6. Work on a new branch; commit only after consulting the user (`agents/CLAUDE.md` Rule 5).

## Note on the raw-gain axis

Because the x-axis is raw `g` and every realization of an α shares one grid, the counts average
cleanly at each `g`. The per-α grid *placement* still has to come from somewhere — hence the
3-draw pilot that sets `g_anchor` — but the plotted axis is real gain throughout, and nothing is
normalized away. All raw per-realization data is saved, so any later re-scaling (e.g. dividing by
each realization's own `g*_eig`) is a post-hoc plotting choice, not a re-run.
