"""
    DMPipeline

D(M) subsampling pipeline for Aim 1: effective dimensionality vs. the number of observed
neurons, measured per condition `(alpha, g_ratio)` over many network realizations.

One run = one condition = `n_realizations` networks. Each realization is simulated once at full
`N`; every `M` on the grid comes from subsampling rows of that single trajectory.

# Usage (from a script)
```julia
include("research-new/dm_pipeline/DMPipeline.jl")
using .DMPipeline

cfg = DMConfig(alpha = 1.75, g_ratio = 1.0, N = 2000, n_realizations = 20)
out = run_condition(cfg)          # -> (; outdir, summary, realizations, config)
```
or with plain keywords, taking everything else from `constants.jl`:
```julia
out = run_condition(alpha = 1.75, g_ratio = 1.0, N = 2000)
```

# Usage (from the terminal)
```bash
julia --project=. research-new/dm_pipeline/run.jl --alpha 1.75 --g-ratio 1.0 --N 2000
```

All tunable defaults live in `constants.jl`.
"""
module DMPipeline

include("constants.jl")
include("pipeline.jl")

export DMConfig, run_condition,
       m_grid, validate, to_dict, run_name,
       compute_metrics, simulate_realization, estimate_g_star,
       realization_rows, summarize

end # module
