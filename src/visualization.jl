# visualization.jl — Plotting utilities for HeavyRNN analysis

"""
    plot_network_activity(trajectory::AbstractMatrix; neurons::Int=50) -> Plot

Plot a heatmap of network activity over time.

Displays the first `neurons` rows of the trajectory matrix as a color-coded heatmap,
where rows are neurons and columns are timesteps.

# Arguments
- `trajectory::AbstractMatrix`: N×T matrix of recorded states (rows = neurons, cols = time).
- `neurons::Int`: Maximum number of neurons to display (default 50). Clamped to actual N.
"""
function plot_network_activity(trajectory::AbstractMatrix; neurons::Int = 50)
    n_plot = min(neurons, size(trajectory, 1))
    heatmap(trajectory[1:n_plot, :],
        xlabel = "Time step",
        ylabel = "Neuron index",
        title  = "Network Activity Heatmap",
        color  = :viridis)
end

"""
    plot_network_norm(trajectory::AbstractMatrix) -> Plot

Plot the ℓ₂ norm of the network state over time (one value per column of `trajectory`).
Useful for spotting collapse to the fixed point or runaway growth.
"""
function plot_network_norm(trajectory::AbstractMatrix)
    norms = vec(norm.(eachcol(trajectory), 2))
    plot(norms,
        xlabel = "Time step",
        ylabel = "Norm",
        title  = "Network State Norm",
        legend = false)
end

"""
    plot_mle_transition(gains, mles, g_crit::Float64) -> Plot

Plot the Maximal Lyapunov Exponent (MLE) as a function of gain, marking the critical gain.

Draws a vertical dashed line at `g_crit` (the predicted chaos transition) and a horizontal
dotted line at zero (the boundary between stable and chaotic regimes).

# Arguments
- `gains`: Vector of gain values (x-axis).
- `mles`: Vector of MLE values corresponding to each gain (y-axis).
- `g_crit::Float64`: Predicted critical gain from `predict_critical_gain`.
"""
function plot_mle_transition(gains, mles, g_crit::Float64)
    p = plot(gains, mles,
        xlabel = "Gain g",
        ylabel = "MLE λ₁",
        title  = "MLE vs Gain (chaos transition)",
        legend = false)
    vline!(p, [g_crit],
        linestyle = :dash,
        color     = :red,
        label     = "g* = $(round(g_crit, digits=3))")
    hline!(p, [0.0], linestyle = :dot, color = :gray)
    return p
end

"""
    plot_lyapunov_spectrum(spectrum::Vector{Float64}) -> Plot

Scatter plot of the full Lyapunov spectrum sorted in descending order.

Exponents are plotted by index k, with a dashed horizontal line at zero to visually
separate positive (chaotic) from negative (stable) directions.

# Arguments
- `spectrum::Vector{Float64}`: Lyapunov exponents from `extract_lyapunov_spectrum`.
"""
function plot_lyapunov_spectrum(spectrum::Vector{Float64})
    sorted = sort(spectrum, rev = true)
    p = scatter(1:length(sorted), sorted,
        xlabel = "Index k",
        ylabel = "λₖ",
        title  = "Lyapunov Spectrum",
        legend = false,
        marker = :circle)
    hline!(p, [0.0], linestyle = :dash, color = :gray)
    return p
end

"""
    plot_critical_slowing_down(autocorr::Vector{Float64}; log_y::Bool=false) -> Plot

Plot the temporal autocorrelation decay, useful for detecting critical slowing down
near the edge of chaos.

# Arguments
- `autocorr::Vector{Float64}`: Autocorrelation values from `compute_autocorrelation`.
  Index 1 corresponds to lag 0 (value 1.0).
- `log_y::Bool`: If true, use a log-scale y-axis (plots |C(τ)|). Default false.
"""
function plot_critical_slowing_down(autocorr::Vector{Float64}; log_y::Bool = false)
    lags = 0:(length(autocorr) - 1)
    if log_y
        plot(lags, abs.(autocorr),
            xlabel = "Lag τ",
            ylabel = "|C(τ)| (log scale)",
            title  = "Autocorrelation Decay",
            yscale = :log10,
            legend = false)
    else
        plot(lags, autocorr,
            xlabel = "Lag τ",
            ylabel = "C(τ)",
            title  = "Autocorrelation Decay",
            legend = false)
    end
end

"""
    plot_trajectory_divergence(distances::Vector{Float64}) -> Plot

Plot trajectory divergence on a log-scale y-axis.

Visualizes how quickly two initially nearby trajectories separate, which is a
direct signature of chaos. Exponential growth in distance corresponds to a
positive Lyapunov exponent.

# Arguments
- `distances::Vector{Float64}`: Euclidean distances from `compute_trajectory_divergence`.
"""
function plot_trajectory_divergence(distances::Vector{Float64})
    plot(1:length(distances), distances,
        xlabel = "Time step t",
        ylabel = "||x(t) - x'(t)||₂ (log scale)",
        title  = "Trajectory Divergence",
        yscale = :log10,
        legend = false)
end

"""
    plot_scale_curve(r, D; ylabel, r_min=NaN, r_max=NaN, title="") -> Plot

Plot a scale-dependent metric against `r` on a log scale, with its two scale limits.

The limits are drawn because a scale-dependent curve read without them invites the mistake
Recanatesi et al. warn about: the left end bending is undersampling and the right end falling
to zero is the cloud becoming a point, and neither of those is a dimension. `scale_bounds`
supplies both.
"""
function plot_scale_curve(r, D; ylabel::AbstractString, r_min::Float64 = NaN,
                          r_max::Float64 = NaN, title::AbstractString = "")
    p = plot(r, D;
        xscale = :log10, xlabel = "scale r", ylabel = ylabel,
        title = isempty(title) ? ylabel : title,
        lw = 2, marker = :circle, ms = 2.5, label = ylabel, legend = :best)
    isfinite(r_min) && r_min > 0 && vline!(p, [r_min]; linestyle = :dash, color = :gray,
                                           label = "r_min")
    isfinite(r_max) && r_max > 0 && vline!(p, [r_max]; linestyle = :dash, color = :red,
                                           label = "r_max (diameter)")
    return p
end
