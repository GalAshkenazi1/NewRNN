# `data/` — recorded trajectories

```
data/
  index.csv              one row per recording. THE catalogue. Tracked in git.
  <dataset>/rec/<rec_id>.npz    X (N x T_rec, Float64) and x0. Gitignored.
```

A **recording** is one simulated trajectory saved to disk: the thing a study would
otherwise have to re-simulate. It is also the shape the in-vivo data will arrive in — you
get the recording, and you never get to re-run the animal.

## Why this exists

Until 2026-11-30 nothing here saved a trajectory. Every sweep simulated `X` into a
thread-local buffer, reduced it to scalars, and let the next unit overwrite it.
`save_trajectories` sat in the Q1 config, was written into every `config.json` as `false`,
and was read by no code at all. The cost was invisible but large: **adding a metric meant
re-running the sweep.** The next phase of work has four jobs that assume otherwise.

## Reading one

```julia
using HeavyRNN
recs = select_recordings(alpha = 2.0, drive = "auto", gain_index = 15:18)
X, x0 = read_recording(recs.dataset[1], recs.rec_id[1])      # X is N x T_rec, Float64
```

```python
import numpy as np, pandas as pd
idx = pd.read_csv("data/index.csv")
r = idx[(idx.alpha == 2.0) & (idx.drive == "auto")].iloc[0]
X = np.load("data/" + r.path)["X"]
```

Select **by value, never by path.** `select_recordings` raises on an unknown column rather
than returning nothing, because a silent empty selection is how an analysis quietly
reports on no data.

## Writing them

```
julia --project=. -t 18 studies/q1_dimensionality/v2_autonomous/src/run.jl \
    --sweep --save-trajectories
```

Recording is **off by default, and that is about disk.** At `N = 2000, n_record = 10000,
stride = 1` one recording is **160 MB**. The 144-unit autonomous sweep is 23 GB; a full
8-alpha Q1 sweep would be 143 GB against ~120 GB free. Turn it on deliberately, for the
runs whose trajectories you will actually re-measure.

The knob for file size is `--stride`, and it is the honest one: it shortens `X` itself, so
what is saved is still exactly what was measured. There is no separate "save a smaller
copy" option, because a recording that differs from the matrix the metrics saw would break
the one property that makes this store checkable — that a metric recomputed from a file
reproduces the number the sweep reported.

## Format, and the two decisions inside it

**NPZ**, because it is already a dependency and `NPZ.jl` and `numpy` both read it with no
new install. NPZ cannot hold strings, so the file holds only `X` and `x0` and **all**
metadata lives in `index.csv` — which is also what lets you select recordings without
opening any of them.

**Float64, not Float32.** Float32 would halve the disk and is the obvious saving, and it
is wrong here. A near-saturated `tanh` state stored in Float32 rounds to exactly ±1 and
its variance is erased — that is the high-gain regime Q1 measures and the quantity PR is
built from. (`studies/s7_recover_N_PR/src/sim_gpu.jl` hit this and worked around it by
storing pre-activations instead.) `compute_svca_spectrum` is typed to
`AbstractMatrix{Float64}` besides. `write_recording` refuses anything else, and the
`dtype` column exists so a metric can refuse a file it should not trust.

## The index

| group | columns |
|---|---|
| identity, provenance | `rec_id, dataset, path, sha256, bytes, dtype, created, git_sha` |
| geometry | `N, T_rec, stride, warmup_T, total_T` |
| the network | `alpha, realization, seed, rho_W0` |
| gain axis | `gain_index, g, label, u, g_star_eig, g_star_mle` |
| drive | `drive, sigma, x0_scale` |

`rec_id` is readable and deterministic — `a2_r1_g07_auto` — because these names show up in
metric tables, error messages and figure captions, where an opaque hash costs more than it
saves. `dataset` is the run directory that produced the recording, so every recording
leads back to its `config.json` and `state.json`.

The index is **tracked in git while the arrays are not**. The arrays are large and
regenerable from `seed`; the catalogue is small and is the only thing that says what a
file on disk actually is.

## What is not here

- **No backfill.** Finished sweeps were not re-run to recover their trajectories. Anything
  before 2026-11-30 exists only as the metrics it produced.
- **`research-old/`** is not indexed. For the record: of its 72 GB, 43.8 GB is weight
  matrices regenerable from seeds recorded alongside, 31.2 GB is trajectories of which 419
  of 434 were never analyzed, and 0.1 GB is Lyapunov spectra — the only irreplaceable part.
- **Q2 has no recordings and never will.** It never calls `run_simulation!`; it evolves the
  tangent space and accumulates exponents, so there is no state matrix to save.
