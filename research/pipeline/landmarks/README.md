# Stage 1 — landmarks

Measures the two gain landmarks for each network: `g*_eig = 1/ρ(W₀)`, where the linearized
dynamics lose stability, and `g*_MLE`, where the maximal Lyapunov exponent crosses zero.
Together they define the transition window that every later stage is expressed in.

**Consumes** nothing on disk — it draws W₀ from `(family, param, seed)` via
`build_family_rnn`, which is the single definition the recording stage also uses, so the
two build byte-identical networks.

**Produces** `results/<corpus>/landmarks/<family>/q2v3_<timestamp>/`
- `units.csv` — one row per (param, realization): `g_star_eig`, `g_star_mle`, `rho_W0`,
  `seed`, `ratio`, and the diagnostics that say whether the bisection was trustworthy
  (`not_mono`, `n_sign_changes`, `excluded`)
- `eigen_curve.csv` — ρ against gain, a fine scan. Not tracked: minutes to rebuild.
- `config.json`, `state.json` — what was run, and the fingerprint a resume checks against

**Run**

```bash
julia --project=. -t 10 research/studies/weight_families/src/run_landmarks.jl \
    --family dog_spatial --params 0.01,0.032,0.05,0.1 --N 625 --side 25 \
    --n-realizations 8 --output-root results/spatial_n625/landmarks/dog_spatial
```

## What to know before trusting the output

`units.csv` is the expensive artefact in this repo — hours of bisection — and it is the one
thing that cannot be cheaply remade. It is tracked in git for that reason.

A unit is **unusable** if `g_mle ≤ g_eig` or either is not finite; the recording stage
filters those out and throws if fewer than `n_realizations` survive. Ask for more
realizations than you need: exclusion rates vary by family and are not predictable in
advance (at N = 625, `mult_spatial` at λ = 0.5 gave 0 of 8).

`config_fingerprint` includes N, so resuming into a run from a different N is refused
rather than silently merged.
