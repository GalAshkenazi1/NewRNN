"""
    retrieval2.jl

Reconstruction of figures from:
"Slow Transition to Low-Dimensional Chaos in Heavy-Tailed Recurrent Neural Networks"
Xie et al., 2025

Figures implemented:
  1A       — Predicted g* vs N
  1B/1C    — Fraction of small components vs g
  2        — MLE vs g, N ∈ {1000, 3000, 10000}, ±1 std (quenched, tanh)
  3A       — PDF of top-100 Lyapunov exponents, g = g* per α, ±1 std
  3B       — Lyapunov dimension vs g, ±1 std
  3C       — Participation ratio vs g, ±1 std
  4        — MLE vs g, α ∈ {0.5,1.0,1.5,2.0} (no input)
  5        — MLE vs g, α ∈ {0.5,1.0,1.5,2.0} (noisy input, σ=0.1)
  6A/B/C   — 3A/3B/3C with noisy input
  9/10     — Robustness of MLE (no input / noisy), N=1000, 3 panels
  11/12    — Robustness of Lyapunov PDF (no input / noisy), 3 panels
  13/14    — Robustness of Lyapunov dimension (no input / noisy), 3 panels
  15/16    — Robustness of participation ratio (no input / noisy), 3 panels

Usage (CLI):
  julia retrieval2.jl               # all figures
  julia retrieval2.jl 1A            # only Figure 1A
  julia retrieval2.jl 2             # only Figure 2
  julia retrieval2.jl 1A 3A 3B      # multiple figures

REPL / VS Code interactive:
  include("retrieval2.jl")          # loads all functions, does NOT execute
  run_fig_1A()
"""

# ─── Environment ──────────────────────────────────────────────────────────────
import Pkg
Pkg.activate(joinpath(@__DIR__, "..", ".."))

using HeavyRNN
using Dates
using Random
using Serialization
using Statistics
using Plots

# ─── Output directories ───────────────────────────────────────────────────────
const OUTPUT_DIR  = @__DIR__

# ← Change this string to name a run. All outputs (PNGs + data + seeds.txt)
#   will be written to figures/<RUN_NAME>/
const RUN_NAME    = "default"

const FIGURES_DIR = joinpath(OUTPUT_DIR, "figures", RUN_NAME)
mkpath(FIGURES_DIR)

savepath(name) = joinpath(FIGURES_DIR, name)

"""Save raw data (pre-plot arrays) alongside the PNG for reproducibility."""
function save_data(name::String, data)
    serialize(savepath(name * ".jls"), data)
end

# ─── Color conventions (figures.md) ───────────────────────────────────────────
const ALPHA_COLORS   = Dict(2.0 => :pink, 1.5 => :cyan, 1.0 => :yellow, 0.5 => :blue)
const ANNEALED_COLOR = :orange
const QUENCHED_COLOR = :blue

# ─── Reproducibility ──────────────────────────────────────────────────────────
const MASTER_SEED = 42
const SEED_FILE   = savepath("seeds.txt")

"""
    figure_seed(label) -> UInt32

Deterministic, order-independent seed derived from MASTER_SEED + label via
Julia's built-in chained hash (zero allocation). Appends to seeds.txt audit log.
Note: hash() is stable within a Julia minor version.
"""
function figure_seed(label::String)::UInt32
    s = UInt32(hash(label, hash(MASTER_SEED)) & 0xFFFFFFFF)
    open(SEED_FILE, "a") do io; println(io, "$label = $s"); end
    return s
end


# ════════════════════════════════════════════════════════════════════════════════
# Shared compute helpers
# ════════════════════════════════════════════════════════════════════════════════

"""Predict g* for each α at network size N. Seeds internally."""
function _compute_g_crits(N::Int, alphas::Vector{Float64}; n_samples::Int = 500)
    return Dict{Float64, Float64}(α => begin
        Random.seed!(figure_seed("gcrit_N$(N)_α$(α)"))
        predict_critical_gain(N, α; n_samples = n_samples)
    end for α in alphas)
end

"""
Compute the fraction of final-state components |x_i| <= ε after T steps
as a function of gain g (tanh dynamics, annealed + quenched).
Returns (ann_frac, qch_fracs, qch_mean).
"""
function compute_small_fractions(N::Int, α::Float64, T::Int, ε::Float64,
                                  n_real::Int, gains::AbstractVector{<:Real})
    sampler  = make_symmetric_stable_sampler(α)
    dynamics = make_discrete_post_activation(tanh)
    ng = length(gains)

    ann_frac = Vector{Float64}(undef, ng)
    for (gi, g) in enumerate(gains)
        rnn = RNN(N, Float64(g), sampler, dynamics)
        reset_state!(rnn, randn(N))
        run_simulation!(rnn, T, Annealed())
        ann_frac[gi] = mean(abs.(rnn.state) .<= ε)
    end

    qch_fracs = Matrix{Float64}(undef, ng, n_real)
    for r in 1:n_real
        for (gi, g) in enumerate(gains)
            rnn = RNN(N, Float64(g), sampler, dynamics)
            reset_state!(rnn, randn(N))
            run_simulation!(rnn, T, Quenched())
            qch_fracs[gi, r] = mean(abs.(rnn.state) .<= ε)
        end
    end

    return ann_frac, qch_fracs, vec(mean(qch_fracs; dims = 2))
end

"""
MLE vs g sweep. Returns Dict{α => (mean_mle, std_mle)} over gains.

- noise_sigma: if provided, pre-generates an N×T Gaussian noise matrix (σ=noise_sigma)
  per RNN evaluation and passes it as inputs to compute_mle.
"""
function _compute_mle_sweep(N::Int, alphas::Vector{Float64},
                             gains::AbstractVector{Float64},
                             T::Int, K::Int, n_trials::Int, label::String;
                             noise_sigma::Union{Float64, Nothing} = nothing)
    warmup  = T - K
    results = Dict{Float64, Tuple{Vector{Float64}, Vector{Float64}}}()

    for α in alphas
        sampler  = make_symmetric_stable_sampler(α)
        dynamics = make_discrete_post_activation(tanh)
        mle_mat  = zeros(Float64, length(gains), n_trials)

        for trial in 1:n_trials
            Random.seed!(figure_seed("$(label)_α$(α)_trial$(trial)"))
            for (gi, g) in enumerate(gains)
                rnn = RNN(N, g, sampler, dynamics)
                reset_state!(rnn, randn(N))
                inputs = noise_sigma === nothing ? nothing : randn(N, T) .* noise_sigma
                mle_mat[gi, trial] = compute_mle(rnn, T, warmup, Quenched(); inputs = inputs)
            end
        end

        results[α] = (vec(mean(mle_mat; dims = 2)), vec(std(mle_mat; dims = 2)))
    end

    return results
end

"""
Lyapunov dimension vs g sweep. Returns Dict{α => (mean_dim, std_dim)} over gains.

- k_spec: number of exponents computed (determines maximum representable dimension).
"""
function _compute_lyap_dim_sweep(N::Int, alphas::Vector{Float64},
                                  gains::AbstractVector{Float64},
                                  T::Int, K::Int, n_trials::Int, label::String;
                                  noise_sigma::Union{Float64, Nothing} = nothing,
                                  k_spec::Int = min(N, 200))
    warmup  = T - K
    results = Dict{Float64, Tuple{Vector{Float64}, Vector{Float64}}}()

    for α in alphas
        sampler  = make_symmetric_stable_sampler(α)
        dynamics = make_discrete_post_activation(tanh)
        dim_mat  = zeros(Float64, length(gains), n_trials)

        for trial in 1:n_trials
            Random.seed!(figure_seed("$(label)_α$(α)_trial$(trial)"))
            for (gi, g) in enumerate(gains)
                rnn = RNN(N, g, sampler, dynamics)
                reset_state!(rnn, randn(N))
                inputs = noise_sigma === nothing ? nothing : randn(N, T) .* noise_sigma
                spec = extract_lyapunov_spectrum(rnn, T, warmup, Quenched();
                                                  inputs = inputs, k = k_spec)
                dim_mat[gi, trial] = compute_lyapunov_dimension(spec)
            end
        end

        results[α] = (vec(mean(dim_mat; dims = 2)), vec(std(dim_mat; dims = 2)))
    end

    return results
end

"""
Participation ratio vs g sweep. Returns Dict{α => (mean_pr, std_pr)} over gains.

Uses create_full_trajectory_recorder to record the last K steps, then
compute_participation_ratio on the resulting trajectory.
run_simulation! accepts a Function for inputs, so make_white_noise_input works directly.
"""
function _compute_pr_sweep(N::Int, alphas::Vector{Float64},
                            gains::AbstractVector{Float64},
                            T::Int, K::Int, n_trials::Int, label::String;
                            noise_sigma::Union{Float64, Nothing} = nothing)
    warmup  = T - K
    results = Dict{Float64, Tuple{Vector{Float64}, Vector{Float64}}}()

    for α in alphas
        sampler  = make_symmetric_stable_sampler(α)
        dynamics = make_discrete_post_activation(tanh)
        pr_mat   = zeros(Float64, length(gains), n_trials)

        for trial in 1:n_trials
            Random.seed!(figure_seed("$(label)_α$(α)_trial$(trial)"))
            for (gi, g) in enumerate(gains)
                rnn = RNN(N, g, sampler, dynamics)
                reset_state!(rnn, randn(N))
                traj, rec = create_full_trajectory_recorder(rnn.state, K)
                inputs = noise_sigma === nothing ? nothing :
                         make_white_noise_input(N, noise_sigma)
                run_simulation!(rnn, T, Quenched();
                                inputs = inputs, warmup_T = warmup, recorder = rec)
                pr_mat[gi, trial] = compute_participation_ratio(traj)
            end
        end

        results[α] = (vec(mean(pr_mat; dims = 2)), vec(std(pr_mat; dims = 2)))
    end

    return results
end

"""
Compute Lyapunov spectrum PDF data for varying α, each at its own g* (g_per_alpha dict).
Returns Dict{α => Matrix(k_top × n_trials)} of raw exponent arrays.
"""
function _compute_spectrum_pdf(N::Int, alphas::Vector{Float64},
                                g_per_alpha::Dict{Float64, Float64},
                                T::Int, K::Int, n_trials::Int, label::String;
                                noise_sigma::Union{Float64, Nothing} = nothing,
                                k_top::Int = 100)
    warmup     = T - K
    all_spectra = Dict{Float64, Matrix{Float64}}()

    for α in alphas
        sampler    = make_symmetric_stable_sampler(α)
        dynamics   = make_discrete_post_activation(tanh)
        all_trials = zeros(Float64, k_top, n_trials)
        g          = g_per_alpha[α]

        for trial in 1:n_trials
            Random.seed!(figure_seed("$(label)_α$(α)_trial$(trial)"))
            rnn = RNN(N, g, sampler, dynamics)
            reset_state!(rnn, randn(N))
            inputs = noise_sigma === nothing ? nothing : randn(N, T) .* noise_sigma
            spec = extract_lyapunov_spectrum(rnn, T, warmup, Quenched();
                                              inputs = inputs, k = k_top)
            all_trials[:, trial] .= spec
        end

        all_spectra[α] = all_trials
    end

    return all_spectra
end

"""
Estimate empirical quenched g* per α as the mean per-trial gain where MLE first crosses 0.

Matches the paper's Fig 3A methodology: g* is estimated from MLE zero-crossings in
quenched simulations (not the annealed analytical formula). Per-trial crossings are
linearly interpolated between adjacent gain grid points, then averaged.

Falls back to predict_critical_gain for α where MLE never crosses 0 (e.g. α=0.5).
"""
function _empirical_g_crits(N::Int, alphas::Vector{Float64},
                              gains::AbstractVector{Float64},
                              T::Int, K::Int, n_trials::Int, label::String;
                              noise_sigma::Union{Float64, Nothing} = nothing)
    warmup    = T - K
    g_crits   = Dict{Float64, Float64}()

    for α in alphas
        sampler   = make_symmetric_stable_sampler(α)
        dynamics  = make_discrete_post_activation(tanh)
        crossings = Float64[]

        for trial in 1:n_trials
            Random.seed!(figure_seed("$(label)_α$(α)_trial$(trial)"))
            mle_vec = zeros(Float64, length(gains))
            for (gi, g) in enumerate(gains)
                rnn = RNN(N, g, sampler, dynamics)
                reset_state!(rnn, randn(N))
                inputs = noise_sigma === nothing ? nothing : randn(N, T) .* noise_sigma
                mle_vec[gi] = compute_mle(rnn, T, warmup, Quenched(); inputs = inputs)
            end
            idx = findfirst(>=(0.0), mle_vec)
            if idx !== nothing
                if idx == 1
                    push!(crossings, gains[1])
                else
                    g0, g1 = gains[idx - 1], gains[idx]
                    m0, m1 = mle_vec[idx - 1], mle_vec[idx]
                    push!(crossings, g0 + (0.0 - m0) * (g1 - g0) / (m1 - m0))
                end
            end
        end

        if isempty(crossings)
            # α=0.5: MLE never crosses 0 in quenched simulations; use analytical fallback
            Random.seed!(figure_seed("$(label)_gcrit_fallback_α$(α)"))
            g_crits[α] = predict_critical_gain(N, α; n_samples = 500)
            println("  α=$α → no MLE crossing found, analytical fallback g*=$(round(g_crits[α]; digits=4))")
        else
            g_crits[α] = mean(crossings)
            println("  α=$α → ⟨g*⟩=$(round(g_crits[α]; digits=4)) ($(length(crossings))/$(n_trials) crossings)")
        end
    end

    return g_crits
end


# ════════════════════════════════════════════════════════════════════════════════
# Shared plot helpers
# ════════════════════════════════════════════════════════════════════════════════

function make_fig1bc_plot(gains, ann_frac, qch_fracs, qch_mean, title_str::String)
    n_real = size(qch_fracs, 2)
    p = plot(title = title_str,
             xlabel = "g", ylabel = "Fraction of small components (|x_i| ≤ ε)",
             xscale = :log10, legend = :topright,
             xlims  = (minimum(gains), maximum(gains)),
             ylims  = (0.0, 1.05))
    for r in 1:n_real
        plot!(p, gains, qch_fracs[:, r];
              label  = (r == 1 ? "Quenched (single)" : ""),
              color  = QUENCHED_COLOR, seriesalpha = 0.25, linewidth = 0.7)
    end
    plot!(p, gains, qch_mean;
          label = "Quenched (mean)", color = QUENCHED_COLOR, linewidth = 2.5)
    plot!(p, gains, ann_frac;
          label = "Annealed", color = ANNEALED_COLOR, linewidth = 2)
    return p
end

"""
Generic y-vs-g plot with ±1 std shading and vertical g* lines.
results: Dict{α => (mean_y, std_y)}
"""
function _plot_vs_g(gains, results::Dict{Float64, Tuple{Vector{Float64}, Vector{Float64}}},
                    alphas::Vector{Float64}, g_crits::Dict{Float64, Float64},
                    title_str::String, ylabel_str::String)
    # Pre-compute y bounds across all α to prevent axis truncation
    all_lo = Float64[]
    all_hi = Float64[]
    for α in alphas
        mn, sd = results[α]
        append!(all_lo, mn .- sd)
        append!(all_hi, mn .+ sd)
    end
    y_lo = minimum(all_lo)
    y_hi = maximum(all_hi)
    y_pad = 0.05 * (y_hi - y_lo)

    p = plot(title = title_str, xlabel = "g", ylabel = ylabel_str,
             xscale = :log10, legend = :topleft,
             xlims  = (minimum(gains), maximum(gains)),
             ylims  = (y_lo - y_pad, y_hi + y_pad))
    for α in alphas
        mn, sd = results[α]
        plot!(p, gains, mn; ribbon = sd, fillalpha = 0.2,
              label = "α = $α", color = ALPHA_COLORS[α], linewidth = 2)
        vline!(p, [g_crits[α]]; label = "g*(α=$α)",
               color = ALPHA_COLORS[α], linestyle = :dash, linewidth = 1)
    end
    return p
end

"""Normalized histogram density over uniform bin_edges (no external package)."""
function _hist_density(data::AbstractVector{Float64}, bin_edges::Vector{Float64})
    nbins     = length(bin_edges) - 1
    counts    = zeros(Float64, nbins)
    bin_width = bin_edges[2] - bin_edges[1]
    for x in data
        i = searchsortedlast(bin_edges, x)
        1 <= i <= nbins && (counts[i] += 1.0)
    end
    total = sum(counts)
    return total > 0 ? counts ./ (total * bin_width) : counts
end

"""
Plot Lyapunov spectrum PDF with mean ± std across trials.
all_spectra: Dict{α => k_top × n_trials matrix}.
x-axis spans [min(data) - 0.15, max(data) + 0.15].
"""
function _plot_spectrum_pdf(all_spectra::Dict{Float64, Matrix{Float64}},
                             alphas::Vector{Float64}, title_str::String)
    all_vals    = vcat([vec(all_spectra[α]) for α in alphas]...)
    x_lo        = minimum(all_vals) - 0.15
    x_hi        = maximum(all_vals) + 0.15
    n_bins      = 50
    bin_edges   = collect(range(x_lo, x_hi; length = n_bins + 1))
    bin_centers = [(bin_edges[i] + bin_edges[i + 1]) / 2 for i in 1:n_bins]

    p = plot(title = title_str, xlabel = "Lyapunov exponent", ylabel = "Density",
             legend = :topright)

    for α in alphas
        mat      = all_spectra[α]   # k_top × n_trials
        n_trials = size(mat, 2)
        densities = zeros(Float64, n_bins, n_trials)
        for t in 1:n_trials
            densities[:, t] = _hist_density(vec(mat[:, t]), bin_edges)
        end
        mn = vec(mean(densities; dims = 2))
        sd = vec(std(densities; dims = 2))
        plot!(p, bin_centers, mn; ribbon = sd, fillalpha = 0.2,
              label = "α = $α", color = ALPHA_COLORS[α], linewidth = 2)
    end

    xlims!(p, (x_lo, x_hi))
    return p
end


# ════════════════════════════════════════════════════════════════════════════════
# Figure 1A — Predicted critical gain g* vs N
# ════════════════════════════════════════════════════════════════════════════════
function run_fig_1A()
    println("\n═══ Figure 1A — Predicted g* vs N ═══")

    alphas    = [1.0, 1.5, 2.0]
    Ns        = round.(Int, exp10.(range(0, 4; length = 30)))
    n_samples = 1000

    g_crits = Dict{Float64, Vector{Float64}}()
    for α in alphas
        println("  α = $α …")
        Random.seed!(figure_seed("fig1A_α$(α)"))
        g_crits[α] = [predict_critical_gain(N, α; n_samples = n_samples) for N in Ns]
    end

    p = plot(title = "Figure 1A — Predicted critical gain g* vs N",
             xlabel = "N", ylabel = "g*",
             xscale = :log10, yscale = :log10, legend = :topright)
    for α in alphas
        plot!(p, Ns, g_crits[α]; label = "α = $α", color = ALPHA_COLORS[α],
              linewidth = 2, marker = :circle, markersize = 3)
    end
    hline!(p, [1 / sqrt(2)]; label = "Gaussian limit (α=2, N→∞)",
           linestyle = :dot, color = :black, linewidth = 1)

    save_data("fig1A_data", Dict("Ns" => Ns, "g_crits" => g_crits, "alphas" => alphas))
    savefig(p, savepath("fig1A_critical_gain.png"))
    println("  → fig1A_critical_gain.png")
end


# ════════════════════════════════════════════════════════════════════════════════
# Figures 1B / 1C — Fraction of small components vs g
# ════════════════════════════════════════════════════════════════════════════════
function run_fig_1B()
    println("\n═══ Figure 1B — small-fraction vs g, N = 3000 ═══")
    α     = 1.0
    gains = exp10.(range(-2, 1; length = 40))
    Random.seed!(figure_seed("fig1B"))
    ann, qch, mn = compute_small_fractions(3000, α, 100, 0.1, 20, gains)
    p = make_fig1bc_plot(gains, ann, qch, mn,
                         "Figure 1B — tanh net, N=3000, α=$(α), T=100")
    save_data("fig1B_data", Dict("gains" => gains, "ann_frac" => ann,
                                  "qch_fracs" => qch, "qch_mean" => mn))
    savefig(p, savepath("fig1B_small_fraction_N3000.png"))
    println("  → fig1B_small_fraction_N3000.png")
end

function run_fig_1C()
    println("\n═══ Figure 1C — small-fraction vs g, N = 100 ═══")
    α     = 1.0
    gains = exp10.(range(-2, 1; length = 40))
    Random.seed!(figure_seed("fig1C"))
    ann, qch, mn = compute_small_fractions(100, α, 100, 0.1, 20, gains)
    p = make_fig1bc_plot(gains, ann, qch, mn,
                         "Figure 1C — tanh net, N=100, α=$(α), T=100")
    save_data("fig1C_data", Dict("gains" => gains, "ann_frac" => ann,
                                  "qch_fracs" => qch, "qch_mean" => mn))
    savefig(p, savepath("fig1C_small_fraction_N100.png"))
    println("  → fig1C_small_fraction_N100.png")
end


# ════════════════════════════════════════════════════════════════════════════════
# Figure 2 — MLE vs g (quenched, tanh, ±1 std)
#
# Wall-time estimate (single thread): N=1000 ~5 min | N=3000 ~30 min | N=10000 ~3 h
# ════════════════════════════════════════════════════════════════════════════════
function run_fig_2()
    println("\n═══ Figure 2 — MLE vs g ═══")

    alphas   = [1.0, 1.5, 2.0]
    Ns       = [1000, 3000, 10000]
    tags     = ["A", "B", "C"]
    n_trials = 10
    T        = 3000
    K        = 100
    gains    = exp10.(range(-2, 1; length = 30))

    plots_2 = Plots.Plot[]

    for (fi, N) in enumerate(Ns)
        tag = tags[fi]
        println("  Fig 2$tag — N = $N")

        g_crits = _compute_g_crits(N, alphas)
        results = _compute_mle_sweep(N, alphas, gains, T, K, n_trials, "fig2_N$(N)")

        p = _plot_vs_g(gains, results, alphas, g_crits,
                       "Figure 2$tag — MLE vs g  (N = $N)", "MLE")
        hline!(p, [0.0]; label = "MLE = 0", linestyle = :dot, color = :black, linewidth = 1)

        save_data("fig2$(tag)_data", Dict("gains" => gains, "results" => results,
                                           "g_crits" => g_crits, "N" => N))
        savefig(p, savepath("fig2$(tag)_mle_N$(N).png"))
        push!(plots_2, p)
        println("  → fig2$(tag)_mle_N$(N).png")
    end

    p_combined = plot(plots_2...; layout = (1, 3), size = (1500, 500))
    savefig(p_combined, savepath("fig2_mle_combined.png"))
    println("  → fig2_mle_combined.png")
end


# ════════════════════════════════════════════════════════════════════════════════
# Figure 3A — PDF of top-100 Lyapunov exponents, g = g*(N,α), ±1 std
# ════════════════════════════════════════════════════════════════════════════════
function run_fig_3A()
    println("\n═══ Figure 3A — Lyapunov spectrum distribution ═══")

    N        = 1000
    alphas   = [0.5, 1.0, 1.5, 2.0]
    T        = 3000
    K        = 100
    k_top    = 100
    n_trials = 10

    # Empirical quenched g*: average per-trial MLE zero-crossing (paper Fig 2A methodology)
    gains_gcrit = exp10.(range(-2, 1; length = 30))
    println("  Estimating empirical quenched g* from MLE zero-crossings …")
    g_per_alpha = _empirical_g_crits(N, alphas, gains_gcrit, T, K, n_trials, "fig3A_gcrit")
    println("  g* values: ", g_per_alpha)

    all_spectra = _compute_spectrum_pdf(N, alphas, g_per_alpha, T, K, n_trials, "fig3A";
                                         k_top = k_top)

    p = _plot_spectrum_pdf(all_spectra, alphas,
                           "Figure 3A — Top-$(k_top) Lyapunov exponents  (N=$(N), g=g*)")

    save_data("fig3A_data", Dict("all_spectra" => all_spectra, "g_per_alpha" => g_per_alpha,
                                  "N" => N, "T" => T, "K" => K))
    savefig(p, savepath("fig3A_lyapunov_distribution.png"))
    println("  → fig3A_lyapunov_distribution.png")
end


# ════════════════════════════════════════════════════════════════════════════════
# Figure 3B — Lyapunov dimension vs g, ±1 std
# ════════════════════════════════════════════════════════════════════════════════
function run_fig_3B()
    println("\n═══ Figure 3B — Lyapunov dimension vs g ═══")

    N        = 1000
    alphas   = [1.0, 1.5, 2.0]
    T        = 2950
    K        = 50
    n_trials = 5   # computationally intensive: k_spec=200 exponents per call
    gains    = exp10.(range(-1, 1; length = 30))

    g_crits = _compute_g_crits(N, alphas)
    results = _compute_lyap_dim_sweep(N, alphas, gains, T, K, n_trials, "fig3B";
                                       k_spec = N)   # must be N to avoid capping D_KY

    p = _plot_vs_g(gains, results, alphas, g_crits,
                   "Figure 3B — Lyapunov dimension vs g  (N=$N)", "Lyapunov dimension (D_KY)")

    save_data("fig3B_data", Dict("gains" => gains, "results" => results,
                                  "g_crits" => g_crits, "N" => N, "T" => T, "K" => K,
                                  "k_spec" => N))
    savefig(p, savepath("fig3B_lyapunov_dimension.png"))
    println("  → fig3B_lyapunov_dimension.png")
end


# ════════════════════════════════════════════════════════════════════════════════
# Figure 3C — Participation ratio vs g, ±1 std
# T = 2900 + N + 50 = 3950, K = N + 50 = 1050
# ════════════════════════════════════════════════════════════════════════════════
function run_fig_3C()
    println("\n═══ Figure 3C — Participation ratio vs g ═══")

    N        = 1000
    alphas   = [1.0, 1.5, 2.0]
    T        = 3950   # 2900 + N + 50
    K        = 1050   # N + 50
    n_trials = 5
    gains    = exp10.(range(-1, 1; length = 30))

    g_crits = _compute_g_crits(N, alphas)
    results = _compute_pr_sweep(N, alphas, gains, T, K, n_trials, "fig3C")

    p = _plot_vs_g(gains, results, alphas, g_crits,
                   "Figure 3C — Participation ratio vs g  (N=$N)", "Participation Ratio")

    save_data("fig3C_data", Dict("gains" => gains, "results" => results,
                                  "g_crits" => g_crits, "N" => N, "T" => T, "K" => K))
    savefig(p, savepath("fig3C_participation_ratio.png"))
    println("  → fig3C_participation_ratio.png")
end


# ════════════════════════════════════════════════════════════════════════════════
# Figure 4 — MLE vs g, α ∈ {0.5, 1.0, 1.5, 2.0} (no input)
# ════════════════════════════════════════════════════════════════════════════════
function run_fig_4()
    println("\n═══ Figure 4 — MLE vs g (α=0.5 added, no input) ═══")

    alphas   = [0.5, 1.0, 1.5, 2.0]
    Ns       = [1000, 3000, 10000]
    tags     = ["A", "B", "C"]
    n_trials = 10
    T        = 3000
    K        = 100
    gains    = exp10.(range(-2, 1; length = 30))

    plots_4 = Plots.Plot[]

    for (fi, N) in enumerate(Ns)
        tag = tags[fi]
        println("  Fig 4$tag — N = $N")

        g_crits = _compute_g_crits(N, alphas)
        results = _compute_mle_sweep(N, alphas, gains, T, K, n_trials, "fig4_N$(N)")

        p = _plot_vs_g(gains, results, alphas, g_crits,
                       "Figure 4$tag — MLE vs g  (N=$N, no input)", "MLE")
        hline!(p, [0.0]; label = "MLE = 0", linestyle = :dot, color = :black, linewidth = 1)

        save_data("fig4$(tag)_data", Dict("gains" => gains, "results" => results,
                                           "g_crits" => g_crits, "N" => N))
        savefig(p, savepath("fig4$(tag)_mle_N$(N).png"))
        push!(plots_4, p)
        println("  → fig4$(tag)_mle_N$(N).png")
    end

    p_combined = plot(plots_4...; layout = (1, 3), size = (1500, 500))
    savefig(p_combined, savepath("fig4_mle_combined.png"))
    println("  → fig4_mle_combined.png")
end


# ════════════════════════════════════════════════════════════════════════════════
# Figure 5 — MLE vs g, α ∈ {0.5, 1.0, 1.5, 2.0} (white noise input, σ=0.1)
# ════════════════════════════════════════════════════════════════════════════════
function run_fig_5()
    println("\n═══ Figure 5 — MLE vs g (noisy input σ=0.1) ═══")

    alphas     = [0.5, 1.0, 1.5, 2.0]
    Ns         = [1000, 3000, 10000]
    tags       = ["A", "B", "C"]
    n_trials   = 10
    T          = 3000
    K          = 100
    gains      = exp10.(range(-2, 1; length = 30))
    noise_sigma = 0.1   # variance = 0.01

    plots_5 = Plots.Plot[]

    for (fi, N) in enumerate(Ns)
        tag = tags[fi]
        println("  Fig 5$tag — N = $N")

        g_crits = _compute_g_crits(N, alphas)
        results = _compute_mle_sweep(N, alphas, gains, T, K, n_trials, "fig5_N$(N)";
                                      noise_sigma = noise_sigma)

        p = _plot_vs_g(gains, results, alphas, g_crits,
                       "Figure 5$tag — MLE vs g  (N=$N, noise σ=$(noise_sigma))", "MLE")
        hline!(p, [0.0]; label = "MLE = 0", linestyle = :dot, color = :black, linewidth = 1)

        save_data("fig5$(tag)_data", Dict("gains" => gains, "results" => results,
                                           "g_crits" => g_crits, "N" => N,
                                           "noise_sigma" => noise_sigma))
        savefig(p, savepath("fig5$(tag)_mle_noise_N$(N).png"))
        push!(plots_5, p)
        println("  → fig5$(tag)_mle_noise_N$(N).png")
    end

    p_combined = plot(plots_5...; layout = (1, 3), size = (1500, 500))
    savefig(p_combined, savepath("fig5_mle_noise_combined.png"))
    println("  → fig5_mle_noise_combined.png")
end


# ════════════════════════════════════════════════════════════════════════════════
# Figure 6A — Lyapunov spectrum PDF with noisy input (same params as 3A)
# ════════════════════════════════════════════════════════════════════════════════
function run_fig_6A()
    println("\n═══ Figure 6A — Lyapunov spectrum PDF (noisy input) ═══")

    N          = 1000
    alphas     = [0.5, 1.0, 1.5, 2.0]
    T          = 3000
    K          = 100
    k_top      = 100
    n_trials   = 10
    noise_sigma = 0.1

    # Re-use same empirical g* as Fig 3A (same label → same deterministic seeds)
    gains_gcrit = exp10.(range(-2, 1; length = 30))
    g_per_alpha = _empirical_g_crits(N, alphas, gains_gcrit, T, K, n_trials, "fig3A_gcrit")
    all_spectra = _compute_spectrum_pdf(N, alphas, g_per_alpha, T, K, n_trials, "fig6A";
                                         noise_sigma = noise_sigma, k_top = k_top)

    p = _plot_spectrum_pdf(all_spectra, alphas,
                           "Figure 6A — Top-$(k_top) Lyapunov exponents  (N=$(N), g=g*, noise σ=$(noise_sigma))")

    save_data("fig6A_data", Dict("all_spectra" => all_spectra, "g_per_alpha" => g_per_alpha))
    savefig(p, savepath("fig6A_lyapunov_distribution_noise.png"))
    println("  → fig6A_lyapunov_distribution_noise.png")
end


# ════════════════════════════════════════════════════════════════════════════════
# Figure 6B — Lyapunov dimension vs g with noisy input (same params as 3B)
# ════════════════════════════════════════════════════════════════════════════════
function run_fig_6B()
    println("\n═══ Figure 6B — Lyapunov dimension vs g (noisy input) ═══")

    N          = 1000
    alphas     = [1.0, 1.5, 2.0]
    T          = 2950
    K          = 50
    n_trials   = 5
    gains      = exp10.(range(-1, 1; length = 30))
    noise_sigma = 0.1

    g_crits = _compute_g_crits(N, alphas)
    results = _compute_lyap_dim_sweep(N, alphas, gains, T, K, n_trials, "fig6B";
                                       noise_sigma = noise_sigma, k_spec = N)

    p = _plot_vs_g(gains, results, alphas, g_crits,
                   "Figure 6B — Lyapunov dimension vs g  (N=$N, noise σ=$(noise_sigma))",
                   "Lyapunov dimension (D_KY)")

    save_data("fig6B_data", Dict("gains" => gains, "results" => results, "g_crits" => g_crits))
    savefig(p, savepath("fig6B_lyapunov_dimension_noise.png"))
    println("  → fig6B_lyapunov_dimension_noise.png")
end


# ════════════════════════════════════════════════════════════════════════════════
# Figure 6C — Participation ratio vs g with noisy input (same params as 3C)
# ════════════════════════════════════════════════════════════════════════════════
function run_fig_6C()
    println("\n═══ Figure 6C — Participation ratio vs g (noisy input) ═══")

    N          = 1000
    alphas     = [1.0, 1.5, 2.0]
    T          = 3950
    K          = 1050
    n_trials   = 5
    gains      = exp10.(range(-1, 1; length = 30))
    noise_sigma = 0.1

    g_crits = _compute_g_crits(N, alphas)
    results = _compute_pr_sweep(N, alphas, gains, T, K, n_trials, "fig6C";
                                 noise_sigma = noise_sigma)

    p = _plot_vs_g(gains, results, alphas, g_crits,
                   "Figure 6C — Participation ratio vs g  (N=$N, noise σ=$(noise_sigma))",
                   "Participation Ratio")

    save_data("fig6C_data", Dict("gains" => gains, "results" => results, "g_crits" => g_crits))
    savefig(p, savepath("fig6C_participation_ratio_noise.png"))
    println("  → fig6C_participation_ratio_noise.png")
end


# ════════════════════════════════════════════════════════════════════════════════
# Robustness helper — builds a 3-panel figure from (T, K, N) parameter variants
# ════════════════════════════════════════════════════════════════════════════════

function _robustness_mle_fig(panels, alphas, n_trials, label, file_stem;
                              noise_sigma = nothing)
    gains   = exp10.(range(-2, 1; length = 30))
    sub_ps  = Plots.Plot[]

    for (tag, K, T, N) in panels
        println("  Panel $tag — N=$N, T=$T, K=$K")
        g_crits = _compute_g_crits(N, alphas)
        results = _compute_mle_sweep(N, alphas, gains, T, K, n_trials,
                                      "$(label)$(tag)"; noise_sigma = noise_sigma)
        noise_str = noise_sigma === nothing ? "no input" : "noise σ=$(noise_sigma)"
        p = _plot_vs_g(gains, results, alphas, g_crits,
                       "$label Panel $tag — MLE ($(noise_str), N=$N, T=$T, K=$K)", "MLE")
        hline!(p, [0.0]; label = "MLE=0", linestyle = :dot, color = :black, linewidth = 1)
        push!(sub_ps, p)
    end

    p_comb = plot(sub_ps...; layout = (1, 3), size = (1500, 500))
    savefig(p_comb, savepath("$(file_stem).png"))
    println("  → $(file_stem).png")
end

function _robustness_pdf_fig(panels, alphas, n_trials, label, file_stem;
                              noise_sigma = nothing)
    sub_ps = Plots.Plot[]

    for (tag, K, T, N) in panels
        println("  Panel $tag — N=$N, T=$T, K=$K")
        g_per_alpha = _compute_g_crits(N, alphas; n_samples = 500)
        all_spectra = _compute_spectrum_pdf(N, alphas, g_per_alpha, T, K, n_trials,
                                             "$(label)$(tag)"; noise_sigma = noise_sigma,
                                             k_top = 100)
        noise_str = noise_sigma === nothing ? "no input" : "noise σ=$(noise_sigma)"
        p = _plot_spectrum_pdf(all_spectra, alphas,
                               "$label Panel $tag — PDF ($(noise_str), N=$N, T=$T, K=$K)")
        push!(sub_ps, p)
    end

    p_comb = plot(sub_ps...; layout = (1, 3), size = (1500, 500))
    savefig(p_comb, savepath("$(file_stem).png"))
    println("  → $(file_stem).png")
end

function _robustness_dim_fig(panels, alphas, n_trials, label, file_stem;
                              noise_sigma = nothing,
                              k_spec_cap::Int = 200)
    gains  = exp10.(range(-1, 1; length = 30))
    sub_ps = Plots.Plot[]

    for (tag, K, T, N) in panels
        k_spec = min(N, k_spec_cap)
        println("  Panel $tag — N=$N, T=$T, K=$K, k_spec=$k_spec")
        g_crits = _compute_g_crits(N, alphas)
        # k_spec=N is correct for small N (avoids capping D_KY), but O(N³) per step
        # makes it infeasible for N≥3000; cap to k_spec_cap for robustness panels.
        results = _compute_lyap_dim_sweep(N, alphas, gains, T, K, n_trials,
                                           "$(label)$(tag)"; noise_sigma = noise_sigma,
                                           k_spec = k_spec)
        noise_str = noise_sigma === nothing ? "no input" : "noise σ=$(noise_sigma)"
        p = _plot_vs_g(gains, results, alphas, g_crits,
                       "$label Panel $tag — D_KY ($(noise_str), N=$N, T=$T, K=$K)",
                       "Lyapunov dimension (D_KY)")
        push!(sub_ps, p)
    end

    p_comb = plot(sub_ps...; layout = (1, 3), size = (1500, 500))
    savefig(p_comb, savepath("$(file_stem).png"))
    println("  → $(file_stem).png")
end

function _robustness_pr_fig(panels, alphas, n_trials, label, file_stem;
                             noise_sigma = nothing)
    gains  = exp10.(range(-1, 1; length = 30))
    sub_ps = Plots.Plot[]

    for (tag, K, T, N) in panels
        println("  Panel $tag — N=$N, T=$T, K=$K")
        g_crits = _compute_g_crits(N, alphas)
        results = _compute_pr_sweep(N, alphas, gains, T, K, n_trials,
                                     "$(label)$(tag)"; noise_sigma = noise_sigma)
        noise_str = noise_sigma === nothing ? "no input" : "noise σ=$(noise_sigma)"
        p = _plot_vs_g(gains, results, alphas, g_crits,
                       "$label Panel $tag — PR ($(noise_str), N=$N, T=$T, K=$K)",
                       "Participation Ratio")
        push!(sub_ps, p)
    end

    p_comb = plot(sub_ps...; layout = (1, 3), size = (1500, 500))
    savefig(p_comb, savepath("$(file_stem).png"))
    println("  → $(file_stem).png")
end


# ════════════════════════════════════════════════════════════════════════════════
# Figures 9 / 10 — Robustness of MLE (fig 4 parameters, 3 trials)
# ════════════════════════════════════════════════════════════════════════════════
function run_fig_9()
    println("\n═══ Figure 9 — Robustness of MLE (no input) ═══")
    panels = [("A", 100, 3000, 1000),   # (tag, K, T, N)
              ("B", 150, 3000, 1000),
              ("C", 100, 4000, 1000)]
    _robustness_mle_fig(panels, [0.5, 1.0, 1.5, 2.0], 3, "fig9", "fig9_mle_robustness")
end

function run_fig_10()
    println("\n═══ Figure 10 — Robustness of MLE (noisy input) ═══")
    panels = [("A", 100, 3000, 1000),
              ("B", 150, 3000, 1000),
              ("C", 100, 4000, 1000)]
    _robustness_mle_fig(panels, [0.5, 1.0, 1.5, 2.0], 3, "fig10",
                         "fig10_mle_noise_robustness"; noise_sigma = 0.1)
end


# ════════════════════════════════════════════════════════════════════════════════
# Figures 11 / 12 — Robustness of Lyapunov PDF (3A parameters, 3 trials)
# ════════════════════════════════════════════════════════════════════════════════
function run_fig_11()
    println("\n═══ Figure 11 — Robustness of Lyapunov PDF (no input) ═══")
    panels = [("A", 100, 3000, 3000),
              ("B", 150, 3000, 3000),
              ("C", 100, 4000, 3000)]
    _robustness_pdf_fig(panels, [0.5, 1.0, 1.5, 2.0], 3, "fig11",
                         "fig11_pdf_robustness")
end

function run_fig_12()
    println("\n═══ Figure 12 — Robustness of Lyapunov PDF (noisy input) ═══")
    panels = [("A", 100, 3000, 3000),
              ("B", 150, 3000, 3000),
              ("C", 100, 4000, 3000)]
    _robustness_pdf_fig(panels, [0.5, 1.0, 1.5, 2.0], 3, "fig12",
                         "fig12_pdf_noise_robustness"; noise_sigma = 0.1)
end


# ════════════════════════════════════════════════════════════════════════════════
# Figures 13 / 14 — Robustness of Lyapunov dimension (3B parameters, 3 trials)
# ════════════════════════════════════════════════════════════════════════════════
function run_fig_13()
    println("\n═══ Figure 13 — Robustness of Lyapunov dimension (no input) ═══")
    panels = [("A",  50, 2950, 3000),
              ("B", 100, 2950, 1000),
              ("C",  50, 3950, 1000)]
    _robustness_dim_fig(panels, [1.0, 1.5, 2.0], 3, "fig13",
                         "fig13_lyap_dim_robustness")
end

function run_fig_14()
    println("\n═══ Figure 14 — Robustness of Lyapunov dimension (noisy input) ═══")
    panels = [("A",  50, 2950, 3000),
              ("B", 100, 2950, 1000),
              ("C",  50, 3950, 1000)]
    _robustness_dim_fig(panels, [1.0, 1.5, 2.0], 3, "fig14",
                         "fig14_lyap_dim_noise_robustness"; noise_sigma = 0.1)
end


# ════════════════════════════════════════════════════════════════════════════════
# Figures 15 / 16 — Robustness of Participation Ratio (3C parameters, 3 trials)
# ════════════════════════════════════════════════════════════════════════════════
function run_fig_15()
    println("\n═══ Figure 15 — Robustness of Participation Ratio (no input) ═══")
    panels = [("A", 1050, 3950, 3000),
              ("B", 1100, 3950, 1000),
              ("C", 1050, 4950, 1000)]
    _robustness_pr_fig(panels, [1.0, 1.5, 2.0], 3, "fig15",
                        "fig15_pr_robustness")
end

function run_fig_16()
    println("\n═══ Figure 16 — Robustness of Participation Ratio (noisy input) ═══")
    panels = [("A", 1050, 3950, 3000),
              ("B", 1100, 3950, 1000),
              ("C", 1050, 4950, 1000)]
    _robustness_pr_fig(panels, [1.0, 1.5, 2.0], 3, "fig16",
                        "fig16_pr_noise_robustness"; noise_sigma = 0.1)
end


# ════════════════════════════════════════════════════════════════════════════════
# Dispatch table and entry point
# ════════════════════════════════════════════════════════════════════════════════

const FIGURE_MAP = Dict{String, Vector{Function}}(
    "1A"  => [run_fig_1A],
    "1B"  => [run_fig_1B],
    "1C"  => [run_fig_1C],
    "1"   => [run_fig_1A, run_fig_1B, run_fig_1C],
    "2"   => [run_fig_2],
    "3A"  => [run_fig_3A],
    "3B"  => [run_fig_3B],
    "3C"  => [run_fig_3C],
    "3"   => [run_fig_3A, run_fig_3B, run_fig_3C],
    "4"   => [run_fig_4],
    "5"   => [run_fig_5],
    "6A"  => [run_fig_6A],
    "6B"  => [run_fig_6B],
    "6C"  => [run_fig_6C],
    "6"   => [run_fig_6A, run_fig_6B, run_fig_6C],
    "9"   => [run_fig_9],
    "10"  => [run_fig_10],
    "11"  => [run_fig_11],
    "12"  => [run_fig_12],
    "13"  => [run_fig_13],
    "14"  => [run_fig_14],
    "15"  => [run_fig_15],
    "16"  => [run_fig_16],
)

function parse_and_run(args::Vector{String})
    # Append session header — never overwrite seed history
    open(SEED_FILE, "a") do io
        println(io, "\n=== $(Dates.now())  args: $(isempty(args) ? "all" : join(args, " ")) ===")
    end

    all_fns = [run_fig_1A, run_fig_1B, run_fig_1C, run_fig_2,
               run_fig_3A, run_fig_3B, run_fig_3C,
               run_fig_4, run_fig_5,
               run_fig_6A, run_fig_6B, run_fig_6C,
               run_fig_9, run_fig_10,
               run_fig_11, run_fig_12, run_fig_13, run_fig_14,
               run_fig_15, run_fig_16]

    if isempty(args)
        for f in all_fns; f(); end
        println("\n═══ All figures complete ═══")
        return
    end

    # Validate ALL tokens before running any figure
    fns = Function[]
    for token in args
        haskey(FIGURE_MAP, token) || error(
            "Unknown figure: \"$token\". Valid keys: " *
            join(sort(collect(keys(FIGURE_MAP))), ", "))
        append!(fns, FIGURE_MAP[token])
    end

    # Deduplicate preserving first-seen order
    seen = Set{Function}()
    for f in fns
        if f ∉ seen
            push!(seen, f)
            f()
        end
    end
    println("\n═══ Done ═══")
end

# REPL-safe entry-point guard:
# `include("retrieval2.jl")` in the REPL/VS Code loads all functions without executing.
if abspath(PROGRAM_FILE) == @__FILE__
    parse_and_run(ARGS)
end
