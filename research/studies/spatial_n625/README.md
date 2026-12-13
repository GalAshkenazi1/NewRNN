# Spatial connectivity at N = 625 (a 25×25 torus)

Three new ways to put spatial structure into W, plus two controls, all on the same wrapped
sheet and all at **N = 625** so that family and N are never confounded.

## Why this corpus exists

The existing spatial family is one idea — a deterministic distance kernel **added** to a
random matrix, `W = √(1−c)·R + √c·K` with `K ∝ e^(−r/λ)` — and measuring it exposed two
limits that belong to that construction rather than to spatial structure in general:

- **K is dominated by its uniform mode.** Its eigenvalues at side 55, λ = 1 are 303.9,
  297.3, 297.3, and the largest is exactly the k = 0 row sum. Since ρ(K) ≫ ρ(R), the
  structured term sets the spectral radius from c ≈ 0.03, which is why the usable band is
  only `c ≲ 0.05`.
- **It is not how cortex is wired**: real connectivity is sparse, binary-ish, obeys Dale's
  law, and is centre-surround. A dense, all-positive, symmetric kernel is none of those.

## The families

| family | swept | held fixed | idea |
|---|---|---|---|
| `sparse_dale` | λ | degree = 50, E:I = 80:20 | binary connections, probability decays with distance, each neuron purely E or purely I |
| `dog_spatial` | c | λ₁ = 1, λ₂ = 3 | the additive form with a zero-row-sum centre-surround kernel |
| `mult_spatial` | λ | — | distance modulates the **variance** of a random connection rather than adding a mean |
| `gauss` | — | — | control, unstructured |
| `gauss_plus_spatial` | c = 0.032 | λ = 1 | control, the existing additive family at this N |

Each sampler is unit-rms by an **analytic** constant, never by the realised draw, so W stays
a function of its seed alone. The constructions are in `src/weight_families.jl`.

## Layout, and why it is its own data root

The recording path is `<drive>/<family>_<param>/gain_NN/realization_NN/` and carries **no
N**, so an N = 625 `gauss_plus_spatial` at a c the N = 3025 corpus already used would land
in that corpus's folder; `write_recording` would refuse each unit and log a warning rather
than abort, and the sweep would "succeed" having written nothing. Everything here therefore
uses its own root:

```
studies/spatial_n625/
  data/      --data-root for the recording sweep; its own index.csv
  results/   landmark runs, one q2v3_* dir per family, + gate_spectra.txt
  metrics/   metric sets computed from this root
  src/       gate_spectra.jl, launch_landmarks.sh, launch_recordings.sh
```

`.gitignore` gained `**/data/**/*.npz` and `**/metrics/**/values.csv`: the repo-root rules
contain a slash, so git anchored them to the root and neither matched anything under
`studies/`.

## Step 1: the spectral gate (`results/gate_spectra.txt`)

Run before any sweep. A family whose leading eigenvalue is **real and isolated** has no
chaos onset — above `g*_eig` it freezes into a pattern and the MLE never crosses zero — so
landmarks on it would spend hours proving there is nothing to bracket.

**All three pass**: `2nd/ρ` is 0.83–1.00 everywhere, i.e. the leading eigenvalue is never
isolated. What the gate also fixed and chose:

- `sparse_dale` first measured degree 18.9, 34.8, 49.0, 50.2, 50.2 across λ — the `min(p,1)`
  cap was binding at short reach, so λ was sweeping connection *count* as well. Replaced by
  a per-row bisection for `p₀` solving `Σ_j min(p₀·e^(−r/λ), 1) = degree`; degree is now
  50.0–50.2 at every λ.
- `dog_spatial`: ρ(K_DoG) = 96.4 against ρ(K_exp) = 138.2 at side 25, and the predicted
  crossing `√c·ρ(K) = √(1−c)·ρ(R)` moves from c = 0.032 to **c = 0.065**. The same formula
  reproduces the known `c ≲ 0.05` band for the exponential kernel at side 55, so it is
  calibrated. The c grid brackets it: 0.01, 0.032, 0.05, 0.1.
- `mult_spatial`: the generalised circular law predicts ρ = 1 at **every** λ (the variance
  matrix `M²` is circulant and nonnegative, so its top eigenvalue is its row sum = N
  exactly). Measured ρ runs 3.34 → 1.04 as λ goes 0.5 → 8. The departure at short reach is
  the finding: only a handful of entries per row carry real variance, so the matrix is
  effectively sparse and leaves the universality class.

## Running it

```bash
julia --project=. -t 10 research/studies/spatial_n625/src/gate_spectra.jl   # step 1, ~2 min
research/studies/spatial_n625/src/launch_landmarks.sh 8                     # step 2
research/studies/spatial_n625/src/launch_recordings.sh <family> <param>     # step 3
```

Three flags are easy to miss on the recording stage and each fails quietly:
`--family-side 25` (the config default is 55), `--q2-v3-run-dir` (no N check — it would
silently attach N = 2000 landmarks), and `--m-values …,625` (the default list ends at 2000
and validate rejects M > N). The launch script sets all three.

**T stays 15000**, not scaled to N. T/N goes 5 → 24, which is strictly better for every
dimension estimate: the recording length stops capping PR (`1/PR_T = 1/PR + 1/T`), the
correlation-dimension sample ceiling stays at `D ≤ 2·log₁₀(T) = 8.4` instead of dropping to
7.0, and sdPR's rank condition needs 626 of 15000 points per ball (4%) instead of 626 of
3125 (20%, which would collapse the scale window at the top M). 37.5 MB per recording.

Metrics must use `--m-grid 625` (and e.g. `64,256,625`): an out-of-range M is **silently
dropped**, so `--m-grid 3000` yields a set with no metric rows and no error.
