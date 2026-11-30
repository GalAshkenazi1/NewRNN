# Process Summary — What's Been Done

**Purpose.** Ground truth for the research proposal (`proposal.md`) in this same folder. Written from a full read of the codebase and results on 2026-09-04 — several of the project's own planning docs (`RESEARCH_OVERVIEW.md`, last updated 2026-06-18; `PLAN.md` in `research/subsampling/`) had drifted from what's actually been run since. This file is the corrective: what actually exists on disk, as of this date.

---

## 1. Foundation — `HeavyRNN.jl`

A GPU-capable Julia package (`src/`) implementing the model, simulation loop, and analysis toolkit shared by both aims below:

- Discrete-time dynamics $x_{t+1} = \tanh(W x_t)$, $W_{ij} \sim S_\alpha(g/N^{1/\alpha})$ (symmetric $\alpha$-stable weights).
- Zero-allocation hot loop, analytical Jacobians paired to each dynamics model (`DynamicsBundle`), CUDA support via `similar()`-typed arrays (no separate GPU code path).
- Six dimensionality metrics: $D_{KY}$ (Kaplan-Yorke), slow-mode count, participation ratio (PR), normalized PR, SVCA reliable dimensionality, two-NN intrinsic dimension.
- `predict_critical_gain(N, alpha)` — the analytical $g^*(N,\alpha)$ estimator from Xie et al. (2025) Eq. 7.

Recently added, not yet used by either aim's main pipeline: `src/svca.jl` (104 lines, standalone SVCA spectrum utilities — appears to be groundwork for the log-log-slope metric now used in the Aim 2 sweep).

---

## 2. Aim 1 — N-dim baseline (`research/n_dim/`)

**Question.** Does $D(N) \sim N^\beta$ have a steeper $\beta$ at the edge of chaos ($g/g^*=1$) than off-critical, and how does tail weight $\alpha$ modulate this?

### 2.1 Sweeps completed

| Sweep | Grid | Conditions | Status |
|---|---|---|---|
| Demo run | N∈{250..1000} (7, log-uniform) × α∈{1.0,1.25,1.5,1.75,2.0} × g/g\*∈11 values (0.9–1.1) × 5 seeds | 385 | Complete (2026-06-15) |
| Alpha-fine sweep | same N & g/g\* grid × α∈{1.8,1.85,1.9,1.925,1.95,1.975} × 5 seeds | 462 | Complete |
| Big-N sweep (GPU) | N up to 3500 | — | Complete to N=3500; N=5000 hard-fails (§4) |
| Consolidated archive (`archive/MAIN`) | N∈{250,...,2000} (10, log-uniform) × α∈{1.75,...,2.0} (8) × 11 g/g\* × 5 seeds | 880 | Complete, merged from 3 source dirs on 2026-06-29 |

α∈{1.0,1.25,1.5} runs exist only in the older `archive/demo_11_6_26/results/` — not part of the consolidated MAIN archive.

### 2.2 Preliminary result (verified by viewing the actual plots, not just docs)

`research/n_dim/plots/type2_metric_by_alpha/pr.png`: PR rises with g/g\* across the whole tested window (0.9–1.1) — supercritical conditions (g/g\*≈1.05–1.1) show the largest and noisiest PR; sub-critical (g/g\*<0.95) stays low and flat. This is **not** a clean, isolated peak at g/g\*=1.0 — it reads as closer to monotonic across the window. **The "peaks at criticality" framing in the original hypothesis needs tempering until the actual $\beta(g/g^*,\alpha)$ power-law fit is run** — it's possible for raw PR to keep climbing with g/g\* while $\beta$ (the exponent, not the raw value) still peaks at 1; only the fit distinguishes the two claims.

### 2.3 Side thread: `near_zero_mass` (`research/n_dim/metrics/near_zero_mass/`)

KDE-based refinement of the slow-manifold idea, computed directly from already-saved Lyapunov spectra (no new simulation). Metrics: `slow_conv_mass`, `slow_div_mass`, `slow_mode_mass`, `slow_mode_ratio`, `th_mass_50`. Complete — 881-row `results.csv`, plots generated (4 panel types × 5 metrics).

### 2.4 Side thread: `weights_eigen` (`research/weights_eigen/`) — **open, unresolved**

Investigates the eigenvalue spectrum of $W$ in the complex plane. Finding recorded in `talk.md`: for $\alpha<2$ at the nominal $g/g^*=1$, the empirical spectrum looks visibly condensed toward the center rather than forming the clean unit-circle ring the Gaussian case shows at criticality — suggesting the analytical $g^*$ (Eq. 7) may be systematically miscalibrated for heavy tails. Candidate fixes discussed but not implemented: an empirical $g^* = \max\{\mathrm{Re}(\lambda)\}$ definition, density-based measures (entropy of the eigenvalue distribution, band-around-Re=1 counting), IPR for localized-vs-global chaos. **This is a live risk for every $\alpha<2$ "critical" condition in both Aim 1 and Aim 2 data.**

### 2.5 Not yet done (to close Aim 1)

- Power-law fit $D(N) \approx a N^\beta + c$ per (α, g/g\*), across all four scalar metrics, with bootstrap CIs on β.
- Formal test of $\beta(g/g^*=1) > \beta(g/g^* \neq 1)$ per metric.
- Cross-check against `near_zero_mass`: does slow-mode mass also peak at g/g\*=1?

---

## 3. Aim 2 — M-dim / neuron subsampling (`research/subsampling/`) — **the stated main thesis focus**

**Question.** Does dim(M neurons subsampled from one fixed large-N network) match dim(an actual, independently-simulated M-sized network)? Directly parallels how Manley et al. (2024) actually measure "dimensionality vs. population size" empirically — they subsample a large field of view, they don't record every neuron.

### 3.1 Pipeline

Two-phase, deliberately separated (simulate vs. analyze, per the project's own stated convention in `plan_n_dim.md` §4):

- `simulate.jl` — runs one large network, saves full trajectory + Lyapunov spectrum.
- `subsample.jl` — loads a saved trajectory, draws many independent random M-neuron subsets, computes metrics per subset. Independent of simulation — new M-grids or metrics don't require re-simulating.
- `analyze.py` / `plot.py` — aggregate across seeds/groups, produce metric-vs-M plots.

Note: this evolved from the original `PLAN.md` design (which specified a single `run_sweep.jl` + a 6-metric battery matching Aim 1 exactly, including $D_{KY}$/slow_count via top-M Lyapunov exponents). The **actual, implemented** metric battery is narrower: PR, PR/M, SVCA explained-variance-at-90%-threshold count, and the SVCA log-log spectral slope + $R^2$. $D_{KY}$/slow_count subsampling from the plan was not carried into the implementation.

### 3.2 Completed sweep — `sweep_july2`

| Parameter | Values |
|---|---|
| Source network size N | 2000 (fixed) |
| α | 1.0, 1.25, 1.5, 1.75, 2.0 |
| g/g\* | 0.9, 0.95, 0.98, 1.0, 1.02, 1.05, 1.1 |
| Seeds | 20 |
| Subsample size M | 100–1900, step 100 (19 values) |

13,300 result rows (`data/sweep_july2/results.csv`), fully analyzed and plotted (`data/sweep_july2/plots/`, one figure per g_ratio × 3 metric panels).

### 3.3 Preliminary result (verified by viewing the actual plot, `gratio_1.00.png`)

At criticality (g/g\*=1.00), across all five α:

- **Raw PR saturates with M** — PR/M decays close to a $1/M$ law, meaning raw PR itself levels off well before M reaches N=2000. Subsampling more neurons out of this one fixed network does **not** keep revealing new dimensions the way Manley et al. found in real cortex.
- **SVCA-90%-threshold dimension is roughly flat vs. M** once M is a few hundred, for every α.
- **SVCA log-log spectral slope flattens with M** toward an α-dependent asymptote. Heavier tails (lower α) settle on a *flatter* (less concentrated) spectrum than Gaussian — the opposite ordering from Xie et al.'s $D_{KY}$-vs-α result at fixed N, worth reconciling explicitly rather than treating as a contradiction.

**Important caveat**: none of the above says whether subsampling *matches* the real N-scaling from Aim 1 — it only characterizes the shape of the subsampling curve itself, in isolation.

### 3.4 Not yet done

- **The actual identity-line test.** `PLAN.md` originally scoped a "Plot B" — subsampled dim(M) plotted against real dim(N=M) from `research/n_dim/archive/MAIN`, with an identity line. Checked `research/subsampling/src/plot.py` and `analyze.py` directly: **this comparison does not exist in the code** (no reference to the archive, no scatter/identity plot). Only the metric-vs-M curves (`Plot A`-equivalent) have been built. This is the actual test of the Aim 2 hypothesis and is the single most important missing piece.
- Only one source N (2000) has been swept — can't yet tell whether the subsampling-vs-real-network relationship depends on how large the parent network is.
- 20 seeds here vs. 5 in Aim 1 — better, but the project's own notes (`updates.md`) flag even 5 as insufficient for heavy-tailed robustness; worth revisiting once α∈{1.0,1.25} results are scrutinized closely.
- Metric battery mismatch with Aim 1 (§3.1) — needs reconciling before per-metric Aim1-vs-Aim2 comparison is meaningful.

---

## 4. Known constraints

- **Hardware ceiling**: N=5000 fails reliably with `CUDA_ERROR_LAUNCH_TIMEOUT` on the test GPU (RTX 5080, also driving the desktop) — a per-kernel-launch watchdog, not an OOM or VRAM leak (confirmed via `nvidia-smi`: memory fully released after the failed run). N≤3500 is the practical ceiling for new full-spectrum work on this machine (`docs/big_n_sweep_test_report.md`).
- **Seed-level GPU concurrency** gives only ~1.33× speedup at 3-way concurrency (compute-bound, not VRAM-bound) — don't expect large wins from more parallel seeds on one GPU.

---

## 5. Sources consulted

Primary docs read in full: `README.md`, `TUTORIAL.md`, `IMPLEMENTATION_STATUS.md`, `research/n_dim/docs/{RESEARCH_OVERVIEW,plan_n_dim,lit_review,updates,conventions,big_n_sweep_plan,big_n_sweep_test_report}.md`, `research/n_dim/archive/MAIN/results/DESCRIPTION.md`, `research/subsampling/{PLAN.md,sweep_july2.md}`, `research/weights_eigen/talk.md`. Code inspected directly: `research/n_dim/metrics/near_zero_mass/{run.py,metric.py}`, `research/subsampling/src/{subsample.jl,plot.py,analyze.py,run_sweep.sh}`, `src/svca.jl`. Data inspected directly: `research/n_dim/plots/type2_metric_by_alpha/pr.png`, `research/subsampling/data/sweep_july2/{results.csv,plots/gratio_1.00.png}`, `research/n_dim/metrics/near_zero_mass/results.csv`. Git history: `git log` through commit `65d0ca8` (2026-06-29) plus uncommitted working-tree changes present at read time (`near_zero_mass` edits, `research/subsampling/`, `research/weights_eigen/{data_5x5,generate_5x5.jl,generate_crossing_dense.jl,plot_5x5.py,plot_spectrum_illustration.py,talk.md}`, `src/svca.jl` all untracked or modified as of 2026-09-04).
