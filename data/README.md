# `data/` — recorded trajectories

```
data/
  index.csv                               the catalogue, one row per recording
  autonomous/                             inputs = nothing
  driven/                                 white-noise drive at sigma
    alpha_1p95/                           two decimals, more only if that would round
      gain_04_gstar-eig/                  the RUNG, zero-padded index + label
        realization_03/
          trajectory.npz                  X (N x T_rec, Float32) and x0
          config.json                     what this recording is
```

Everything except the `.npz` arrays is tracked in git, so the repository records which
recordings exist and what each one is even though it cannot hold them.

A **recording** is one simulated trajectory saved to disk: the thing a study would
otherwise have to re-simulate. It is also the shape the in-vivo data will arrive in — you
get the recording, and you never get to re-run the animal.

## The layout, and the two decisions in it

A recording is addressed by **what it is**, not by which run produced it. Two things follow,
and they are the reason for this shape rather than a flat store.

**The driven/autonomous pairing is a path substitution.** Q1 v1 and v2 draw from the same
Q2 seeds and share rungs 1–14, so

```
driven/alpha_2p00/gain_04_gstar-eig/realization_03/
autonomous/alpha_2p00/gain_04_gstar-eig/realization_03/
```

are the same network at the same gain with only the input removed. The comparison the
autonomous study exists to make is one string replacement.

**The gain folder is keyed on the rung, not on g.** It has to be: `g` is computed per
network from that realization's own `g*_eig` and `g*_MLE`, so the gain *value* differs
across realizations of one rung. Keying folders on `g` would scatter the realizations that
belong together, which is the opposite of what you want to average over. Each realization's
own `g` is in its `config.json`.

Note that rungs 15–18 (`mle x 1.10 … 2.00`) were appended after rung 14 to keep v1's
indices stable, so the folders are not in gain order. The label in each folder name says
where it really sits.

**The collision this creates, and what happens.** There is no run id in the path, so two
runs that record the same `(drive, alpha, rung, realization)` at different `N` or `T` would
land in the same folder. `write_recording` compares against the `config.json` already there
and **refuses**, naming the field that differs, rather than overwriting. Re-recording
something identical is allowed, so a resumed sweep is safe. For scratch and smoke runs,
use `--data-root` and keep them out of the store entirely.

## Why this exists

Until 2026-11-30 nothing here saved a trajectory. Every sweep simulated `X` into a
thread-local buffer, reduced it to scalars, and let the next unit overwrite it.
`save_trajectories` sat in the Q1 config, was written into every `config.json` as `false`,
and was read by no code at all. The cost was invisible but large: **adding a metric meant
re-running the sweep.** The next phase of work has four jobs that assume otherwise.

## Reading one

```julia
using HeavyRNN
recs = select_recordings(alpha = 2.0, drive = "autonomous", gain_index = 15:18)
X, x0 = read_recording(recs[1, :])            # X is N x T_rec, Float64 (widened on read)

# or straight from the path, which is the point of the layout being readable
X, x0 = read_recording("autonomous/alpha_2p00/gain_04_gstar-eig/realization_03")
```

```python
import numpy as np, pandas as pd
idx = pd.read_csv("data/index.csv")
r = idx[(idx.alpha == 2.0) & (idx.drive == "autonomous")].iloc[0]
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

Scratch runs belong somewhere else: `--data-root /tmp/...` keeps a smoke test out of the
store, and avoids the collision described above.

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

**Float32 on disk, Float64 everywhere else.** Changed on 2026-12-01; the first N=3000
corpus (1080 recordings, 389 GB) is Float64 and the `dtype` column is how you tell which
is which. Float32 halves the store to ~180 MB per recording, and since every metric pass
over this corpus is disk-bound rather than core-bound, it roughly halves those too.

The simulation still runs in Float64 and `read_recording` widens the array back to Float64,
so no metric sees a narrower number than before — only the bytes on disk changed.

What it costs: `tanh` output lives in [-1, 1], where Float32 steps by 1.2e-7, so a neuron
driven past |x| ≈ 8.3 stores as exactly ±1 and its fluctuation is gone; Float64 keeps the
distinction out to |x| ≈ 19. That is the high-gain heavy-tail regime, and PR is built from
exactly that variance (`studies/s7_recover_N_PR/src/sim_gpu.jl` hit this and stored
pre-activations instead). If a high-gain result ever looks suspiciously low-dimensional,
this is the first thing to rule out — `set_record_eltype!(Float64)` restores the old
behaviour for a run.

## The index

| group | columns |
|---|---|
| identity, provenance | `rec_id, dataset, path, sha256, bytes, dtype, created, git_sha` |
| geometry | `N, T_rec, stride, warmup_T, total_T` |
| the network | `alpha, realization, seed, rho_W0` |
| gain axis | `gain_index, g, label, u, g_star_eig, g_star_mle` |
| drive | `drive, sigma, x0_scale` |

The same fields are written into each recording's own `config.json`, so a folder copied
elsewhere still says what it is. `index.csv` duplicates them on purpose: it is what lets a
study select across thousands of recordings without opening thousands of files.

`rec_id` is readable and deterministic — `autonomous_a2p00_g07_r01` — because these names
show up in metric tables, error messages and figure captions, where an opaque hash costs
more than it saves. The path is the address; `rec_id` is the name. `dataset` records which
run wrote it, so a recording still leads back to that run's `config.json` and `state.json`
even though the path no longer mentions it.

## What is not here

- **No backfill.** Finished sweeps were not re-run to recover their trajectories. Anything
  before 2026-11-30 exists only as the metrics it produced.
- **`research-old/`** is not indexed. For the record: of its 72 GB, 43.8 GB is weight
  matrices regenerable from seeds recorded alongside, 31.2 GB is trajectories of which 419
  of 434 were never analyzed, and 0.1 GB is Lyapunov spectra — the only irreplaceable part.
- **Q2 has no recordings and never will.** It never calls `run_simulation!`; it evolves the
  tangent space and accumulates exponents, so there is no state matrix to save.
