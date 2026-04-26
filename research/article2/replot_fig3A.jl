"""
Regenerate fig3A_lyapunov_distribution.png from saved fig3A_data.jls.
Run from the article2 directory:
    julia replot_fig3A.jl
"""

using Serialization
using Statistics
using Plots

const DATA_FILE = joinpath(@__DIR__, "figures", "default", "fig3A_data.jls")
const OUT_FILE  = joinpath(@__DIR__, "figures", "default", "fig3A_lyapunov_distribution.png")

const ALPHA_COLORS = Dict(2.0 => :pink, 1.5 => :cyan, 1.0 => :yellow, 0.5 => :blue)

function hist_density(data::AbstractVector{Float64}, bin_edges::Vector{Float64})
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

data        = deserialize(DATA_FILE)
all_spectra = data["all_spectra"]
N           = data["N"]

alphas   = sort(collect(keys(all_spectra)))
all_vals = vcat([vec(all_spectra[α]) for α in alphas]...)
x_lo     = minimum(all_vals) - 0.15
x_hi     = maximum(all_vals) + 0.15

n_bins      = 50
bin_edges   = collect(range(x_lo, x_hi; length = n_bins + 1))
bin_centers = [(bin_edges[i] + bin_edges[i+1]) / 2 for i in 1:n_bins]

k_top = size(first(values(all_spectra)), 1)
p = plot(title  = "Figure 3A — Top-$(k_top) Lyapunov exponents  (N=$(N), g=g*)",
         xlabel = "Lyapunov exponent",
         ylabel = "Density",
         legend = :topright)

for α in alphas
    mat      = all_spectra[α]
    n_trials = size(mat, 2)
    densities = zeros(Float64, n_bins, n_trials)
    for t in 1:n_trials
        densities[:, t] = hist_density(vec(mat[:, t]), bin_edges)
    end
    mn = vec(mean(densities; dims = 2))
    sd = vec(std(densities; dims = 2))
    plot!(p, bin_centers, mn; ribbon = sd, fillalpha = 0.2,
          label = "α = $α", color = ALPHA_COLORS[α], linewidth = 2)
end

xlims!(p, (x_lo, x_hi))
savefig(p, OUT_FILE)
println("Saved → $OUT_FILE")
