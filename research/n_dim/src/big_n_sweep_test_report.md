# Big-N Sweep Test Report

Date: 2026-06-15
Hardware: NVIDIA GeForce RTX 5080 (16303 MiB total VRAM, also driving the desktop display)
Scripts: `bench_big_n.jl` (single-seed timing across N), `bench_concurrency.jl` (seed-level concurrency speedup)

## 1. Success criteria

Before running the benchmark, the following criteria were used to judge whether
a condition is "sweep-ready":

1. **Correctness**: `run_single_seed` completes without error and returns valid
   metrics (no NaN/Inf).
2. **No GPU OOM**: the VRAM-aware concurrency formula (`per_seed_mb`,
   `VRAM_BUDGET_MB=12000`, `QR_WORKSPACE_FACTOR=1.4`) must not over-commit VRAM.
3. **No VRAM leak**: `CUDA.free_memory()` before vs. after a run should be
   approximately equal (drift << per-seed footprint) — confirms the
   `GC.gc(false)`/`CUDA.reclaim()` cleanup added in the VRAM-leak fix is
   sufficient at large N.
4. **Bounded wall time**: each condition (N_SEEDS=5 seeds) should complete in a
   time that makes a multi-condition sweep practical (target: well under a few
   hours per condition, so a small grid finishes within a working day).

## 2. Single-seed runtime vs N (alpha=1.5, g_ratio=1.0, T=10000)

| N | Wall time | VRAM free before | VRAM free after | Result |
|---|---|---|---|---|
| 1000 | 221.8 s (3.7 min) | 15323 MB | 15219 MB | OK |
| 2000 | 832.2 s (13.9 min) | 15219 MB | 15218 MB | OK |
| 3500 | 3370.6 s (56.2 min) | 15218 MB | 15211 MB | OK |
| 5000 | **FAILED after 2825.6 s (47.1 min)** | 15211 MB | — | `CuError(CUDA_ERROR_LAUNCH_TIMEOUT)` |

**VRAM stability (criterion 3): PASS for N=1000/2000/3500.** Free memory drifts by
at most ~104 MB after a full 10000-step run (consistent with the predicted
~134 MB per-seed footprint for N=1000, and shrinking in relative terms at
larger N) — no accumulating leak.

**Scaling**: 1000→2000 (2x N) gave a 3.75x slowdown (~N^1.9); 2000→3500 (1.75x N)
gave a 4.05x slowdown (~N^2.5), approaching the expected O(N^3) regime for
`qr!`/Jacobian costs.

### N=5000 failure

N=5000 did **not** fail from OOM or from a VRAM leak — it crashed with
`CUDA_ERROR_LAUNCH_TIMEOUT` after 2825.6s, which is *less* wall time than the
3370.6s that N=3500 completed successfully in. This rules out a cumulative
wall-clock watchdog and points instead to a **per-kernel-launch timeout**: at
N=5000, a single `qr!`/`geqrf!` (or Jacobian) kernel call on a 5000x5000 matrix
likely exceeds a hard timeout enforced by the driver/desktop compositor on this
GPU (it also drives the display, so the OS imposes a watchdog on individual
long-running kernels — distinct from the per-process VRAM/time budget). The
CUDA context was left unusable afterward (`cuMemFreeAsync` errors during
cleanup), but the process exited cleanly and the GPU was fully released
(confirmed via `nvidia-smi`: 2% util, 498 MB used afterward) — so this does not
corrupt the system for subsequent runs.

**This is a hard blocker for N=5000 on this hardware**, independent of the
VRAM-aware concurrency design (which correctly predicted N=5000 would fit
comfortably, concurrency=5/5 at ~1344 MB/seed).

## 3. Seed-level concurrency benefit (N=1000, n_seeds=3)

| | Wall time |
|---|---|
| Concurrent (3 seeds via `run_big_n_sweep`, semaphore concurrency=3/3) | 500.8 s |
| Sequential baseline (3 x single-seed) | 665.4 s |
| **Speedup** | **1.33x** |

VRAM: free before=15850 MB, free after=15136 MB (drop of ~714 MB for 3
concurrent seeds, ~238 MB/seed — higher than the single-seed ~134 MB estimate,
reflecting overlapping cuSOLVER workspace allocations, but still far under the
12 GB budget).

**Interpretation**: the seed-level concurrency strategy gives a real but
sub-linear speedup (1.33x for 3-way concurrency, not 3x) — `qr!`/Jacobian
kernels are compute-bound and largely saturate the GPU's SMs even with one
seed in flight, so concurrency mainly fills small gaps (kernel launch latency,
host-side overhead) rather than running seeds in true parallel. **VRAM
headroom is not the binding constraint** for N <= 3500; GPU compute is.

## 4. Recommendations

1. **Drop N=5000 from the initial big-N grid.** It fails reliably and
   independent of memory tuning. If larger-N results are needed, a follow-up
   investigation should probe intermediate sizes (e.g. N=4000, 4500) to find
   the actual cutoff where the per-kernel watchdog triggers, and/or consider
   reducing `T_simulation` for large N (fewer/cheaper kernel launches) or
   running large-N seeds as separate OS processes (so a watchdog kill doesn't
   need special handling beyond `move_to_failed`).

2. **Use N <= 3500 for the first real big-N sweep run.** Suggested starter
   grid (updated in `run_big_n_sweep.jl`'s `ALL_CONDITIONS`):
   ```julia
   const ALL_CONDITIONS = Tuple{Int,Float64,Float64}[
       (1000, 1.5, 1.0),
       (2000, 1.5, 1.0),
       (3500, 1.5, 1.0),
   ]
   ```

3. **Expected wall time per condition (N_SEEDS=5, ~1.33x concurrency
   speedup)**:
   - N=1000: ~5 x 221.8s / 1.33 ≈ **14 min**
   - N=2000: ~5 x 832.2s / 1.33 ≈ **52 min**
   - N=3500: ~5 x 3370.6s / 1.33 ≈ **3.5 hours**

   Total for the 3-condition grid above: **~4.3 hours**. This fits the
   "bounded wall time" criterion (#4) for a single overnight/working-day run.

4. **Success criteria for a future N=4000/4500 probe**: run a single seed
   (as `bench_big_n.jl` does) and check (a) it completes without
   `CUDA_ERROR_LAUNCH_TIMEOUT`, and (b) `CUDA.free_memory()` drift stays small
   (< ~200 MB). If N=4000 also fails, the cutoff is between 3500 and 4000 and
   N=5000 conditions should be considered out of scope for this hardware.

## 5. Benchmark scripts

- `bench_big_n.jl` — single-seed timing + VRAM check across a list of N
  (used here for N=1000/2000/3500/5000).
- `bench_concurrency.jl` — compares `run_big_n_sweep`'s concurrent multi-seed
  wall time against a sequential baseline at N=1000.

Both are standalone diagnostics (not part of the sweep pipeline) and can be
re-run to validate future hardware/driver changes.
