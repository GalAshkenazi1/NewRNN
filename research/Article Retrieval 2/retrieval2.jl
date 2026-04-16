"""
    retrieval2.jl

Reconstruction of figures from:
"Slow Transition to Low-Dimensional Chaos in Heavy-Tailed Recurrent Neural Networks"
Xie et al., 2025

Figures:
  1A  — Predicted critical gain g* vs N for α ∈ {1.0, 1.5, 2.0}
  1B  — Fraction of small final-state components vs g, tanh net, N = 3000
  1C  — Same as 1B, N = 100
  2   — MLE vs g for N ∈ {1000, 3000, 10000}, mean across 10 trials (quenched, tanh)
  3A  — Distribution of top-100 Lyapunov exponents for α ∈ {0.5, 1.0, 1.5, 2.0}

RNN dynamics (all figures):
  x_i(t+1) = φ( Σ_j W_ij x_j(t) + I_i(t) )
  with post-activation discrete map (make_discrete_post_activation(tanh)).

Usage:
  julia retrieval2.jl          # run all figures
  julia retrieval2.jl 1A       # run only Figure 1A
  julia retrieval2.jl 2        # run only Figure 2
  julia retrieval2.jl 1A 3A    # run Figure 1A then Figure 3A
  julia retrieval2.jl 1        # run Figures 1A + 1B + 1C

REPL / VS Code interactive:
  include("retrieval2.jl")     # loads all functions, does NOT execute
  run_fig_1A()                 # call any figure directly
"""

# ─── Environment ──────────────────────────────────────────────────────────────
import Pkg
Pkg.activate(joinpath(@__DIR__, "..", ".."))

using HeavyRNN
using Dates
using Random
using Statistics
using Plots

const OUTPUT_DIR = @__DIR__
savepath(name) = joinpath(OUTPUT_DIR, name)

# ─── Color conventions (figures.md) ───────────────────────────────────────────
#   alpha: 2.0 → pink | 1.5 → cyan | 1.0 → yellow | 0.5 → blue
#   annealed → orange | quenched → blue
const ALPHA_COLORS   = Dict(2.0 => :pink, 1.5 => :cyan, 1.0 => :yellow, 0.5 => :blue)
const ANNEALED_COLOR = :orange
const QUENCHED_COLOR = :blue

# ─── Reproducibility ──────────────────────────────────────────────────────────
# figure_seed(label) derives a deterministic UInt32 seed from MASTER_SEED + label.
# Order-independent: the same seed is returned for a given label regardless of
# which other figures are run. Seeds are appended to seeds.txt for audit.
# Note: Julia's hash() is stable within a minor version but not across major versions.
const MASTER_SEED = 42
const SEED_FILE   = savepath("seeds.txt")

"""
    figure_seed(label) -> UInt32

Return a deterministic, order-independent seed for `label` derived from MASTER_SEED.
Appends `label = seed` to seeds.txt as an audit log entry.
"""
function figure_seed(label::String)::UInt32
    s = UInt32(hash(label, hash(MASTER_SEED)) & 0xFFFFFFFF)
    open(SEED_FILE, "a") do io; println(io, "$label = $s"); end
    return s
end


# ════════════════════════════════════════════════════════════════════════════════
# Shared helpers (module-level: pure functions used by multiple figures)
# ════════════════════════════════════════════════════════════════════════════════

"""
Compute the fraction of final-state components |x_i| <= ε after T steps for a
tanh RNN, as a function of gain g.

Returns (ann_frac, qch_fracs, qch_mean) where:
  ann_frac   : length(gains) vector  — annealed, one run per g
  qch_fracs  : length(gains) × n_real matrix — individual quenched realizations
  qch_mean   : length(gains) vector  — mean over quenched realizations
"""
function compute_small_fractions(N::Int, α::Float64, T::Int, ε::Float64,
                                  n_real::Int, gains::AbstractVector{<:Real})
    sampler  = make_symmetric_stable_sampler(α)
    dynamics = make_discrete_post_activation(tanh)
    ng = length(gains)

    # Annealed: one simulation per gain value
    ann_frac = Vector{Float64}(undef, ng)
    for (gi, g) in enumerate(gains)
        rnn = RNN(N, Float64(g), sampler, dynamics)
        reset_state!(rnn, randn(N))
        run_simulation!(rnn, T, Annealed())
        ann_frac[gi] = mean(abs.(rnn.state) .<= ε)
    end

    # Quenched: n_real independent realizations, each with a fresh W
    qch_fracs = Matrix{Float64}(undef, ng, n_real)
    for r in 1:n_real
        for (gi, g) in enumerate(gains)
            rnn = RNN(N, Float64(g), sampler, dynamics)
            reset_state!(rnn, randn(N))
            run_simulation!(rnn, T, Quenched())
            qch_fracs[gi, r] = mean(abs.(rnn.state) .<= ε)
        end
    end

    return ann_frac, qch_fracs, vec(mean(qch_fracs; dims=2))
end

function make_fig1bc_plot(gains, ann_frac, qch_fracs, qch_mean, title_str::String)
    n_real = size(qch_fracs, 2)
    p = plot(title=title_str,
             xlabel="g", ylabel="Fraction of small components (|x_i| ≤ ε)",
             xscale=:log10, legend=:topright)

    # Individual quenched realizations — thin, semi-transparent
    for r in 1:n_real
        plot!(p, gains, qch_fracs[:, r];
              label=(r == 1 ? "Quenched (single)" : ""),
              color=QUENCHED_COLOR, seriesalpha=0.25, linewidth=0.7)
    end
    # Quenched mean — thick
    plot!(p, gains, qch_mean;
          label="Quenched (mean)", color=QUENCHED_COLOR, linewidth=2.5)
    # Annealed — orange
    plot!(p, gains, ann_frac;
          label="Annealed", color=ANNEALED_COLOR, linewidth=2)

    return p
end


# ════════════════════════════════════════════════════════════════════════════════
# Figure functions
# ════════════════════════════════════════════════════════════════════════════════

function run_fig_1A()
    println("\n═══ Figure 1A — Predicted g* vs N ═══")

    alphas    = [1.0, 1.5, 2.0]
    Ns        = round.(Int, exp10.(range(0, 4; length=30)))
    n_samples = 1000

    g_crits = Dict{Float64, Vector{Float64}}()
    for α in alphas
        println("  α = $α …")
        Random.seed!(figure_seed("fig1A_α$(α)"))
        g_crits[α] = [predict_critical_gain(N, α; n_samples=n_samples) for N in Ns]
    end

    p = plot(title="Figure 1A — Predicted critical gain g* vs N",
             xlabel="N", ylabel="g*",
             xscale=:log10, yscale=:log10, legend=:topright)
    for α in alphas
        plot!(p, Ns, g_crits[α];
              label="α = $α", color=ALPHA_COLORS[α], linewidth=2,
              marker=:circle, markersize=3)
    end
    hline!(p, [1/sqrt(2)]; label="Gaussian limit (α=2, N→∞)",
           linestyle=:dot, color=:black, linewidth=1)

    savefig(p, savepath("fig1A_critical_gain.png"))
    println("  → fig1A_critical_gain.png")
end


function run_fig_1B()
    println("\n═══ Figure 1B — small-fraction vs g, N = 3000 ═══")

    α     = 1.0
    gains = exp10.(range(-2, 1; length=40))

    Random.seed!(figure_seed("fig1B"))
    ann, qch, mn = compute_small_fractions(3000, α, 100, 0.1, 20, gains)
    p = make_fig1bc_plot(gains, ann, qch, mn,
                         "Figure 1B — tanh net, N=3000, α=$(α), T=100")
    savefig(p, savepath("fig1B_small_fraction_N3000.png"))
    println("  → fig1B_small_fraction_N3000.png")
end


function run_fig_1C()
    println("\n═══ Figure 1C — small-fraction vs g, N = 100 ═══")

    α     = 1.0
    gains = exp10.(range(-2, 1; length=40))

    Random.seed!(figure_seed("fig1C"))
    ann, qch, mn = compute_small_fractions(100, α, 100, 0.1, 20, gains)
    p = make_fig1bc_plot(gains, ann, qch, mn,
                         "Figure 1C — tanh net, N=100, α=$(α), T=100")
    savefig(p, savepath("fig1C_small_fraction_N100.png"))
    println("  → fig1C_small_fraction_N100.png")
end


function run_fig_2()
    # ─── NOTE: computationally intensive ────────────────────────────────────────
    # Each compute_mle call does K=100 Jacobian updates at O(N²) cost.
    # Expected rough wall-time per sub-figure (single thread):
    #   N=1000  → ~5  min  |  N=3000 → ~30 min  |  N=10000 → ~3 h
    println("\n═══ Figure 2 — MLE vs g ═══")

    alphas   = [1.0, 1.5, 2.0]
    Ns       = [1000, 3000, 10000]
    tags     = ["A", "B", "C"]
    n_trials = 10
    T        = 3000
    K        = 100
    warmup   = T - K       # 2900 warmup steps
    gains    = exp10.(range(-2, 1; length=30))

    plots_2 = Plots.Plot[]

    for (fi, N) in enumerate(Ns)
        tag = tags[fi]
        println("  Fig 2$tag — N = $N")

        g_crits = Dict(α => predict_critical_gain(N, α; n_samples=500) for α in alphas)

        p = plot(title="Figure 2$tag — MLE vs g  (N = $N)",
                 xlabel="g", ylabel="MLE",
                 xscale=:log10, legend=:topleft)
        hline!(p, [0.0]; label="MLE = 0", linestyle=:dot, color=:black, linewidth=1)

        for α in alphas
            sampler  = make_symmetric_stable_sampler(α)
            dynamics = make_discrete_post_activation(tanh)
            mle_mat  = zeros(Float64, length(gains), n_trials)

            for trial in 1:n_trials
                print("    α=$(α)  trial $(trial)/$(n_trials)\r")
                Random.seed!(figure_seed("fig2_N$(N)_α$(α)_trial$(trial)"))
                for (gi, g) in enumerate(gains)
                    rnn = RNN(N, g, sampler, dynamics)
                    reset_state!(rnn, randn(N))
                    mle_mat[gi, trial] = compute_mle(rnn, T, warmup, Quenched())
                end
            end
            println()

            mean_mle = vec(mean(mle_mat; dims=2))
            plot!(p, gains, mean_mle;
                  label="α = $α", color=ALPHA_COLORS[α], linewidth=2)
            vline!(p, [g_crits[α]];
                   label="g*(α=$α)", color=ALPHA_COLORS[α], linestyle=:dash, linewidth=1)
        end

        push!(plots_2, p)
        savefig(p, savepath("fig2$(tag)_mle_N$(N).png"))
        println("  → fig2$(tag)_mle_N$(N).png")
    end

    p_combined = plot(plots_2...; layout=(1, 3), size=(1500, 500))
    savefig(p_combined, savepath("fig2_mle_combined.png"))
    println("  → fig2_mle_combined.png")
end


function run_fig_3A()
    println("\n═══ Figure 3A — Lyapunov spectrum distribution ═══")

    N        = 3000
    alphas   = [0.5, 1.0, 1.5, 2.0]
    g        = 2.0       # clearly chaotic: well above g* for all α
    T        = 2000
    warmup   = 1000
    k_top    = 100
    n_trials = 10

    # Collect all mean spectra first so we can compute shared bin edges
    mean_specs = Dict{Float64, Vector{Float64}}()

    for α in alphas
        sampler  = make_symmetric_stable_sampler(α)
        dynamics = make_discrete_post_activation(tanh)
        all_trials = zeros(Float64, k_top, n_trials)

        println("  α = $α …")
        for trial in 1:n_trials
            Random.seed!(figure_seed("fig3A_α$(α)_trial$(trial)"))
            rnn  = RNN(N, g, sampler, dynamics)
            reset_state!(rnn, randn(N))
            spec = extract_lyapunov_spectrum(rnn, T, warmup, Quenched(); k=k_top)
            all_trials[:, trial] .= spec
        end

        mean_specs[α] = vec(mean(all_trials; dims=2))
    end

    # Shared bin edges across all α (clip far-left tail at -0.5)
    all_vals    = vcat(values(mean_specs)...)
    x_lo        = max(-0.5, minimum(all_vals))
    x_hi        = maximum(all_vals)
    shared_bins = range(x_lo, x_hi; length=21)   # 20 bins

    p = plot(title="Figure 3A — Top-$(k_top) Lyapunov exponents  (N=$(N), g=$(g))",
             xlabel="Lyapunov exponent", ylabel="Density", legend=:topright)
    for α in alphas
        histogram!(p, mean_specs[α];
                   label="α = $α", color=ALPHA_COLORS[α], fillalpha=0.5,
                   normalize=:pdf, bins=collect(shared_bins))
    end
    xlims!(p, (x_lo, x_hi))

    savefig(p, savepath("fig3A_lyapunov_distribution.png"))
    println("  → fig3A_lyapunov_distribution.png")
end


# ════════════════════════════════════════════════════════════════════════════════
# Dispatch table and entry point
# ════════════════════════════════════════════════════════════════════════════════

const FIGURE_MAP = Dict{String, Vector{Function}}(
    "1A" => [run_fig_1A],
    "1B" => [run_fig_1B],
    "1C" => [run_fig_1C],
    "1"  => [run_fig_1A, run_fig_1B, run_fig_1C],
    "2"  => [run_fig_2],
    "3A" => [run_fig_3A],
    "3"  => [run_fig_3A],
)

function parse_and_run(args::Vector{String})
    # Append a session header — never overwrite seed history
    open(SEED_FILE, "a") do io
        println(io, "\n=== $(Dates.now())  args: $(isempty(args) ? "all" : join(args, " ")) ===")
    end

    if isempty(args)
        for f in [run_fig_1A, run_fig_1B, run_fig_1C, run_fig_2, run_fig_3A]
            f()
        end
        println("\n═══ All figures complete ═══")
        return
    end

    # Validate ALL tokens before running any figure
    fns = Function[]
    for token in args
        haskey(FIGURE_MAP, token) || error(
            "Unknown figure: \"$token\". Valid keys: $(join(sort(collect(keys(FIGURE_MAP))), ", "))")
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
# `include("retrieval2.jl")` in the REPL loads all functions without executing.
# Call run_fig_1A(), run_fig_2(), etc. interactively after include.
if abspath(PROGRAM_FILE) == @__FILE__
    parse_and_run(ARGS)
end
