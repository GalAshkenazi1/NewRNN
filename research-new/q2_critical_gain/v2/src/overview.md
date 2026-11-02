# V2 code — overview

A high-level map of the Q2 v2 code: what it simulates, what the main functions are, and when each
"mode" is used. For the research rationale see `research-new/deliberates/`.

## The five files

| file | role |
|---|---|
| `q2.jl` | the simulation engine |
| `analysis.jl` | turns raw output into summary tables |
| `plots.jl` | figures |
| `run.jl` | command-line entry |
| `verify.jl` | the equivalence check against v1 |

---

## What actually gets simulated

A **unit = one (alpha, realization)** — one randomly drawn network. For each unit:

1. **Draw the network** — `draw_W0` makes an `N`-neuron matrix `W₀` with Lévy α-stable weights, at
   unit scale (gain 1).
2. **Eigenvalues, once** — `eigvals(W₀)` gives `ρ` and the whole `|λ|` vector. This is the cheap
   half: because `eigvals(g·W₀) = g·eigvals(W₀)`, that single decomposition answers *every* gain.
   Two critical gains come from it for free:
   - `g*_eig` = `1/ρ` — the first eigenvalue leaves the unit circle
   - `g*_eigenmass` — a fraction `p` of eigenvalues are outside
3. **Run the network at many gains** — `lyap_at` rescales the *same* `W₀` to gain `g` (no redraw),
   perturbs the state off zero, runs `x ← tanh(Wx)` forward, and returns Lyapunov exponents. This
   is the expensive half, repeated across gains, and yields the third critical gain:
   - `g*_MLE` — the largest exponent crosses zero, i.e. chaos begins

So each unit produces **three estimates of the same thing** — "where does this network become
critical?" — and Q2 is the question of whether they agree.

---

## Where the modes come in

The modes differ **only in how step 3 is done**. Steps 1–2 are identical, which is why both modes
always report the eigenvalue criteria.

**Mode A — `:spectrum`**
Walk a *fixed grid* of gains, computing `k_cap` (~600) exponents at each.
→ Gives the full picture: how many exponents are positive at every gain, plus `D_KY` and entropy.
→ Expensive. *Use when you want the count curves.*

**Mode B — `:mle`**
Compute only `mle_k` (~8) exponents, and instead of a grid, **hunt** for the zero crossing by
bisection (`find_g_mle`: probe a few gains, bracket the sign change, halve repeatedly).
→ Gives a precise `g*_MLE` and nothing else on the Lyapunov side. ~250–470× cheaper per evaluation.
→ *Use when you want accurate transition gains over many realizations.*

> **Rule of thumb: Mode A measures the shape, Mode B measures the point.**

| | Mode A `:spectrum` | Mode B `:mle` |
|---|---|---|
| exponents computed | `k_cap = 600` | `mle_k = 8` |
| gains visited | fixed grid (~20) | bisection, ~20 adaptive |
| `acc_T` | 2,000 | 20,000 |
| realizations | 8 | 50–100 |
| gives | `#λ>0` curve, `D_KY`, `h_KS` | precise `g*_MLE` |
| does not give | — | the count curve |
| **both give** | eigenvalue count curve, `g*_eig`, `g*_eigenmass` | ✓ |

---

## The main functions, in the order they run

```
run_sweep_v2          ← orchestrator: loops units, threads, resumes, writes CSVs
  └─ run_unit         ← one network: eigenvalues + whichever mode's Lyapunov work
       ├─ draw_W0
       ├─ g_star_eigenmass_of
       ├─ lyap_at                 (Mode A: once per grid gain)
       └─ find_g_mle              (Mode B: bisection)
            └─ mle_with_se        (one MLE plus its convergence error)
```

Then, on the saved output:

```
retrofit_v1 / summarize_gains     ← tables: median AND mean per alpha
  └─ crossings                    ← first/last zero crossing, not_mono flag
plot_critical_gains               ← one figure, three toggleable gain curves
regenerate_v1_figures             ← rebuilds everything from data on disk
```

---

## Two things that make the design work

- **One `eigvals` per unit covers all gains.** That is why both modes can report the eigenvalue
  criteria at no cost, and why only the Lyapunov side ever needed optimizing.
- **`set_gain!` rescales the same `W₀`** instead of redrawing. Every gain within a unit therefore
  describes *one* network — which is what makes `delta = g*_MLE − g*_eig` a meaningful **paired**
  quantity rather than a comparison between two different draws.

---

## Conventions worth knowing

- **`mle_k = 8`, not 1.** A literal `k=1` is a memory-bandwidth-bound `gemv` that streams all of
  `W` every step; `k=8` is a small `gemm` at nearly the same wall time, and gives a few extra
  exponents as a convergence cross-check.
- **`acc_T` is ten times larger in Mode B.** Near the crossing `|MLE| ~ 1e-4`, and at
  `acc_T = 2000` the MLE carries a *bias* of ~2.5e-4 — larger than the signal. Affordable only
  because Mode B's evaluations are cheap.
- **Bisection stops on noise, not a fixed tolerance.** Once `|MLE|` falls below its own standard
  error, halving further only chases noise.
- **Non-monotonic MLE(g)** happens in ~57% of heavy-tailed units (periodic windows). `find_g_mle`
  counts every sign change, sets `not_mono`, and still returns the **first** crossing.
- **Median is the default statistic.** These are heavy-tailed quantities where one draw dominates
  the mean (α=1 mean ratio 71.9 vs median 1.04). Mean is stored alongside for comparison.

## Current state

- Mode A is validated against v1: identical positive-exponent counts, MLE to ~1e-16, **13.5×
  faster**.
- Mode B runs, but its `not_mono` guard has not yet been exercised on a real windowed case.
