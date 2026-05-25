# Plan — Dimensionality scaling in heavy-tailed RNNs near the edge of chaos

*Working document. Will be edited as the research progresses.*

---

## 1. What we are doing

**Research question.** How does the dimensionality of the chaotic attractor of an RNN depend on network size $N$? And is that dependence stronger near the critical gain $g^*$ (edge of chaos) than away from it?

**Hypothesis.** Yes — the strength of the $N$ → dimensionality relationship peaks at $g^*$.

**The twist.** Instead of the usual Gaussian weights, we draw recurrent weights from a Lévy α-stable distribution. This lets us continuously interpolate between Gaussian ($\alpha = 2$) and progressively heavier tails ($\alpha < 2$). Following Xie et al. 2025, heavy-tailed networks are predicted to behave qualitatively differently near $g^*$ — and that is the regime where our hypothesis should be sharpest.

**Conditions we will study.**

| Variable | Role | Planned values (first pass) |
|---|---|---|
| $N$ | Network size — the main scaling axis | 10, 100, 1000, 10000 |
| $\alpha$ | Tail-heaviness of weight distribution | 2.0 (Gaussian), 1.5, 1.0 (Cauchy) |
| $g / g^*$ | Distance from criticality | 0.5, 0.9, 1.0, 1.1, 1.5, 3.0 |
| seed | Realization-to-realization variability | ≥ 20 per condition |

We use the ratio $g / g^*$ rather than absolute $g$ because $g^*$ depends on both $N$ and $\alpha$ (Xie's Eq. 7) and quenched-disorder fluctuations make absolute gains non-comparable across conditions.

**What stays fixed (for now).**
- Activation function: tanh
- Dynamics: discrete-time autonomous (no input drive)
- Network architecture: fully connected, no Dale's law, no plasticity
- Time horizon: enough for the trajectory to relax onto its attractor and produce reliable statistics

---

## 2. The 5 metrics

Five complementary measures chosen to triangulate the attractor from independent angles. Detailed formulas live in `lit_review.md` (sections M3, M4, M5, M10, M13).

### The list

1. **Lyapunov / Kaplan–Yorke dimension** ($D_{KY}$) — counts the directions in which nearby trajectories diverge; a fractal estimate of attractor dim.
2. **Slow-mode density** — the count or histogram of Lyapunov exponents near zero; not a single number but a *shape*. Tells us how big the slow manifold is.
3. **Participation ratio** (PR) and its normalized version PR/$N$ — how variance is distributed across activity-space modes.
4. **SVCA reliable dimensionality** — count of activity directions that carry signal verified across two independent halves of the network. Cross-validated, so robust against noise inflation.
5. **Two-NN intrinsic dimension** — uses the ratio of distances to the first and second nearest neighbors of each trajectory point to estimate the dim of the underlying manifold. Geometric, nonlinear, ambient-dim-insensitive.

### Coverage check

| Requirement | Covered by |
|---|---|
| Linear (covariance-based) | PR, SVCA |
| Nonlinear (geometry/dynamics) | $D_{KY}$, Two-NN |
| Scalar (one number) | $D_{KY}$, PR, SVCA, Two-NN |
| Distributional (a shape) | Slow-mode density |
| Activity-space (where the trajectory goes) | PR, SVCA |
| Neighborhood-based (local geometry) | Two-NN |
| Dynamical (uses Jacobian / flow) | $D_{KY}$, slow-mode density |

### Expected agreement (and what disagreement would mean)

- $D_{KY}$ ≈ Two-NN for well-behaved chaotic attractors. Large gap → multifractal structure or undersampling.
- PR ≥ Two-NN. Gap = manifold curvature; expected to be large for heavy-tailed nets per Xie.
- SVCA ≤ PR. Gap = how much linear variance is unreliable noise.
- Slow-mode density should track the others: more modes near zero → bigger effective attractor → larger $D_{KY}$, PR, SVCA, Two-NN.

**Central hypothesis test.** Fit $D(N) \sim N^{\beta}$ for each of the four scalar dim measures, at each value of $g/g^*$ and $\alpha$. The hypothesis predicts $\beta$ peaks at $g/g^* = 1$. Four independent measures pointing at the same peak → strong evidence.

---

## 3. Study steps (high-level — to be expanded)

### Step 1. Build the simulation skeleton

A modular pipeline that takes a configuration (N, α, distribution sampler, gain, seed, time settings) and produces a recorded trajectory + Jacobian time series. Weight distribution, activation, and dynamics should all be swappable.

### Step 2. Locate $g^*$ for each $(N, \alpha)$

Start from Xie's analytical formula (Eq. 7) as initial guess. Refine numerically: coarse sweep of MLE vs $g$, then binary search around the zero-crossing. Save a $g^*(N, \alpha)$ lookup table. Decide whether to use the seed-averaged $g^*$ or per-seed $g^*$ for ratio construction (probably per-seed — cleaner statistics).

### Step 3. Run the main sweep

For each $(N, \alpha, g/g^*, \text{seed})$ tuple, simulate the network to its steady state and save the trajectory + whatever else is needed downstream (e.g., diagonal entries of QR factors for the Lyapunov spectrum).

### Step 4. Compute metrics

For each saved run, compute all 5 metrics. Keep this stage *separate* from simulation — we want to be able to add new metrics later without re-simulating.

### Step 5. Aggregate and fit

Pool metrics across seeds. For each scalar metric, fit $D(N) \sim N^{\beta}$ at each $(g/g^*, \alpha)$. Get a table of $\beta$ values plus their confidence intervals.

### Step 6. Test the hypothesis

Plot $\beta(g/g^*)$ for each $\alpha$ and each metric. Statistically test "$\beta$ at $g/g^* = 1$ > $\beta$ elsewhere" per metric. Cross-check with slow-mode density behavior — does it also peak at $g/g^* = 1$?

### Step 7. Sanity checks and cross-metric consistency

Verify the expected inequalities ($D_{KY}$ ≈ Two-NN, PR ≥ Two-NN, SVCA ≤ PR). Flag any condition where they break — those are the interesting cases.

### Step 8. Write up

Plots, tables, narrative. Decide what extensions go in a follow-up (avalanche statistics, stimulus-driven case, mixed-α populations, etc.).

---

## 4. Coding remarks — data and progress

These are *principles*, not implementation details. The system we build should make these easy.

### Separate simulation from analysis

Two distinct stages, two distinct outputs. Simulation produces raw trajectories (and Jacobian-derived quantities like QR diagonals). Analysis reads those and produces metrics. If we add a metric in week 6, we want to compute it on already-recorded data, not re-simulate.

### One config = one run = one identifier

Each run is fully specified by a config (all of: $N$, $\alpha$, sampler, $g$, seed, time settings, version of simulator). Hash the config to get a deterministic ID. Save the config alongside the output. Anyone reading the saved data can reconstruct exactly what was run.

### Save raw outputs, not just summaries

Disk is cheap, simulator time isn't (especially at $N = 10000$). Save:
- Trajectory (or its tail, post-warmup)
- Lyapunov spectrum (full or top-$k$)
- Anything else cheap to record at simulation time

Then derived metrics live in a separate table that points back to the raw outputs by run ID.

### Maintain an experiment index

A central table — one row per run — containing: run ID, all config parameters, status (completed / failed / pending), timing, file paths to raw outputs. Makes it trivial to query "give me all $\alpha = 1.5$ runs at $g/g^* = 1$" without scanning directories.

### Configuration files, not hardcoded scripts

Each sweep is defined by a config file that lists the parameter grid. Running the same config later reproduces the same sweep. Avoid scripts where parameters are tweaked inline — those drift silently.

### Resumability

Long sweeps should be safely interruptible. If we kill the process at run 87 of 240, restarting should skip the 87 completed runs. The experiment index makes this trivial: skip any run with status = "completed".

### Defensive numerics

Heavy tails produce extreme weight values. Plan for:
- NaN/Inf detection in trajectories
- Underflow in Lyapunov sums (use log-domain accumulation)
- Per-run sanity checks before metrics are computed (e.g., is the trajectory bounded?)

Each metric computation should fail gracefully on a bad run rather than poisoning a batch.

### Logging

Every run logs: start/end timestamps, peak memory if accessible, warnings (e.g., "trajectory diverged at step 1273"), and any unusual events. A bad result is much easier to debug if we have the run log.

### Version pin the simulator

Tag the version of the simulator that produced each run. If we change the dynamics or the RNG later, we want to know which results came from which version. Either git-commit hash, or an explicit version string in the config.

### Don't optimize prematurely

For the first pass, prioritize *correctness and clarity* over speed. Once the pipeline works end-to-end at small $N$, profile the bottlenecks and optimize. The $N = 10000$ runs will reveal the actual costs.

---

## 5. Open decisions / things to revisit

- Per-seed $g^*$ vs seed-averaged $g^*$ for ratio construction.
- Full Lyapunov spectrum vs top-$k$ at $N = 10000$ — trade-off between $D_{KY}$ accuracy and compute time.
- Whether to add avalanche statistics as a side channel (relevant to Shriki lab's criticality framework).
- Whether the "no input drive" autonomous setting is the right starting point, or whether we should include small noise from the start (Xie report both).
- Statistical test for the central hypothesis — paired bootstrap across seeds is the obvious default but worth thinking about.

---

*Next: expand Step 1 (simulation skeleton) into a concrete design.*