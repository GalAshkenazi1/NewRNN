# Stage 2 — recordings

Simulates each network along an 18-rung gain ladder and stores the trajectory.

**Consumes** `results/landmarks/<corpus>/<family>/*/units.csv` — the ladder is built from
each realization's own `g*_eig` and `g*_MLE`, so the landmarks must exist first and must
have been measured at this N. The stage checks and refuses otherwise; `g*_eig` is strongly
N-dependent for α < 2, so using landmarks from another N is wrong, not approximate.

**Produces** `results/data/<corpus>/`
- `index.csv` — one row per recording: `rec_id`, path, `seed`, `rho_W0`, `g`, `u`, both
  landmarks, `sha256`, `dtype`. This is the catalogue and the authority.
- `<drive>/<family>_<param>/gain_NN_<label>/realization_NN/`
  - `trajectory.npz` — the recording. **Not tracked**: rebuildable bit-for-bit from `seed`.
  - `config.json` — provenance for that one recording. Tracked.

**Run**

```bash
julia --project=. -t 14 research/pipeline/recordings/src/v2_autonomous/src/run.jl --sweep \
    --autonomous --family dog_spatial --alphas 0.032 --N 625 --family-side 25 \
    --n-realizations 6 --n-record 15000 --warmup-T 2000 --stride 1 \
    --m-values 8,16,32,64,128,256,512,625 \
    --q2-run-dir <landmark run> --q2-v3-run-dir <landmark run> \
    --no-metrics --save-trajectories
```

## The three flags that fail quietly

- `--family-side` defaults to **55**. A 25×25 sheet needs `--family-side 25` or the
  geometry check throws.
- `--q2-v3-run-dir` has **no N check**. Omit it and the N = 2000 default landmarks are
  silently attached.
- `--m-values` defaults to a list ending at 2000, and `validate` rejects any `M > N`.

## The 18 rungs

Three below `g*_eig`, the landmark itself, five inside the window at
`u = 0.05, 0.1, 0.25, 0.5, 0.75`, `g*_MLE`, then eight above it. `gain_index` is **not**
ladder order — rungs 15–18 were appended when the ladder was extended, so index 15 sits
between 11 and 12. Order by `u`, or by the `LADDER` list.

Below `g*_eig` an autonomous state decays to zero and underflows; those recordings are
numerically dead and their metrics are NaN by design.
